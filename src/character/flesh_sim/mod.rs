//! Soft flesh (docs/specs/04-flesh.md): each soft spot (a breast, a buttock)
//! a small elastic block of particles riding a bone, stepped on the GPU
//! (flesh.wgsl), whose displacement the vertex shader moves every layer by.
//!
//! A block is a lattice of [`NODES`]³ nodes in its bone's bind space. Nodes
//! deep inside her body are pinned where the bone carries them; the rest lag as she moves, spring back, hold their distances to
//! their neighbours, and give way where a collider meets her skin (samples of
//! her skin in the block, moved by it, pushed out and their push spread back
//! onto their nodes).

mod sim;

use glam::Vec3;

use crate::character::format::VChar;
use crate::character::hair_sim::her_skin;
use crate::character::skeleton::find_bone;

pub use sim::FleshSim;

/// Nodes along each side of a block.
pub const NODES: usize = 6;
/// Nodes in a block.
pub const PER_SPOT: usize = NODES * NODES * NODES;
/// Blocks at most.
pub const MAX_SPOTS: usize = 6;
/// Skin samples a block collides by, at most.
pub const MAX_SAMPLES: usize = 1024;
/// Bones a spot can leave out (`FleshSpot::limbs`), counted from the first.
pub const LIMB_BONES: usize = 256;
/// A block's side, over its spot's reach.
const SIZE: f32 = 3.2;

/// One soft spot, as the caller names it.
#[derive(Clone, Copy, Debug)]
pub struct FleshSpot {
    /// The bone it rides.
    pub bone: &'static str,
    /// Its middle, bind space (metres).
    pub at: Vec3,
    /// How far from its middle the flesh moves (metres).
    pub reach: f32,
    /// How hard it springs back to rest (per second², a spring's k over its mass).
    pub stiff: f32,
    /// How deep inside her skin a node is pinned (her ribs, her pelvis, her
    /// femur), over its reach: deeper than a breast's own middle (0.9), so the
    /// breast moves whole; shallower in a thigh, whose bone is close under.
    pub core: f32,
    /// How fast its swing dies away (per second).
    pub damp: f32,
    /// The furthest it swings from rest as she moves (metres).
    pub max: f32,
    /// The furthest a collider pushes it from rest (metres): flesh an arm lies
    /// on gives way more than it bounces.
    pub push: f32,
    /// How far it sags bent over level (metres): gravity turned from her rest
    /// pose's pulls it that way, its deep part (pinned) staying put.
    pub droop: f32,
    /// Bones whose flesh (theirs and all below them) takes none of it, "" for
    /// none: an arm lying on a breast isn't moved by the breast.
    pub limbs: [&'static str; 2],
}

/// A block laid out for the GPU.
#[derive(Clone, Debug, Default)]
pub(crate) struct Built {
    /// Each node's rest (bind space), w 1 where pinned; [`PER_SPOT`] a spot.
    pub nodes: Vec<[f32; 4]>,
    /// Each skin sample: bind position (f32 bits), then its joints (u16 pairs) and weights
    /// (unorm8x4). All u32: small integers read as f32 are denormals a GPU may flush to zero.
    pub samples: Vec<[u32; 8]>,
    /// Each spot: bone, first sample, samples, first node.
    pub spots: Vec<[u32; 4]>,
    /// Each spot's box (corner, bind space; node spacing), as the vertex shader reads it.
    pub boxes: Vec<[f32; 4]>,
    /// Each spot's limb bones (theirs and all below them), one bit a bone (the first [`LIMB_BONES`]).
    pub limbs: Vec<[u32; 8]>,
}

/// Lays out `spots` (the first [`MAX_SPOTS`]) on `c`; `None` if a bone isn't there or she has no skin.
pub(crate) fn build(c: &VChar, spots: &[FleshSpot]) -> Option<Built> {
    let names: Vec<&str> = c.bones.iter().map(|b| b.name.as_str()).collect();
    let pos = |v: usize| Vec3::from(c.positions[v]);
    // Her skin's vertices and their normals.
    let n = c.positions.len();
    let mut skin = vec![false; n];
    let mut nrm = vec![Vec3::ZERO; n];
    for s in &c.submeshes {
        if !c.materials.get(s.material as usize).is_some_and(her_skin) { continue; }
        for t in c.indices[s.first as usize..(s.first + s.count) as usize].chunks(3) {
            let [a, b, d] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let f = (pos(b) - pos(a)).cross(pos(d) - pos(a));
            for v in [a, b, d] { skin[v] = true; nrm[v] += f; }
        }
    }
    if !skin.iter().any(|&s| s) { return None; }
    // Whether bone `b` is `root` or below it (not a run of indices: a limb's twist bones come last).
    let under = |mut b: usize, root: usize| loop {
        if b == root { break true; }
        let p = c.bones[b].parent;
        if p < 0 { break false; }
        b = p as usize;
    };
    let mut out = Built::default();
    for s in spots.iter().take(MAX_SPOTS) {
        let bone = find_bone(&names, s.bone)?;
        let side = s.reach * SIZE;
        let cell = side / (NODES - 1) as f32;
        let corner = s.at - Vec3::splat(side * 0.5);
        let inside = |p: Vec3, pad: f32| (p - corner).cmpge(Vec3::splat(-pad)).all() && (p - corner).cmple(Vec3::splat(side + pad)).all();
        let near: Vec<usize> = (0..n).filter(|&v| skin[v] && inside(pos(v), cell)).collect();
        let roots: Vec<usize> = s.limbs.iter().filter(|l| !l.is_empty()).filter_map(|l| find_bone(&names, l)).collect();
        let limb: Vec<bool> = (0..c.bones.len()).map(|b| roots.iter().any(|&r| under(b, r))).collect();
        let on_limb = |v: usize| {
            let pv = &c.vertices[v];
            pv.joints.iter().zip(pv.weights).filter(|(j, _)| limb[**j as usize]).map(|(_, w)| w as f32 / 255.0).sum::<f32>() > 0.5
        };
        out.spots.push([bone as u32, out.samples.len() as u32, 0, out.nodes.len() as u32]);
        for k in 0..PER_SPOT {
            let ijk = [k % NODES, k / NODES % NODES, k / (NODES * NODES)];
            let p = corner + Vec3::new(ijk[0] as f32, ijk[1] as f32, ijk[2] as f32) * cell;
            // Deep inside her: behind her nearest skin (its normal facing away) and far from it.
            let core = near.iter().map(|&v| (pos(v).distance_squared(p), v)).min_by(|a, b| a.0.total_cmp(&b.0))
                .is_some_and(|(d2, v)| (p - pos(v)).dot(nrm[v]) < 0.0 && d2.sqrt() > s.reach * s.core);
            out.nodes.push([p.x, p.y, p.z, core as u32 as f32]);
        }
        // Samples: her skin in the block, not her limbs', one a voxel, the voxel grown till they fit.
        let mine: Vec<usize> = near.iter().copied().filter(|&v| inside(pos(v), 0.0) && !on_limb(v)).collect();
        let mut voxel = 0.01f32;
        let picked = loop {
            let mut seen = std::collections::HashSet::new();
            let got: Vec<usize> = mine.iter().copied().filter(|&v| seen.insert((pos(v) / voxel).floor().as_ivec3().to_array())).collect();
            if got.len() <= MAX_SAMPLES { break got; }
            voxel *= 1.25;
        };
        for v in picked {
            let pv = &c.vertices[v];
            let j = pv.joints.map(u32::from);
            let p = pos(v);
            out.samples.push([p.x.to_bits(), p.y.to_bits(), p.z.to_bits(), 0, j[0] | j[1] << 16, j[2] | j[3] << 16, u32::from_le_bytes(pv.weights), 0]);
        }
        let last = out.spots.last_mut().unwrap();
        last[2] = out.samples.len() as u32 - last[1];
        out.boxes.push([corner.x, corner.y, corner.z, cell]);
        let mut bits = [0u32; 8];
        for b in (0..limb.len().min(LIMB_BONES)).filter(|&b| limb[b]) { bits[b / 32] |= 1 << (b % 32); }
        out.limbs.push(bits);
    }
    Some(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::character::format::{Bone, Material, PackedVertex, Submesh, MAT_SKIN};

    /// A skin ball (radius 0.06, centre z 0.06) on a flat chest (z 0), all on one bone; the spot at the ball's middle.
    pub(crate) fn ball() -> (VChar, FleshSpot) {
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let (rings, around) = (16, 24);
        for r in 0..=rings {
            let th = r as f32 / rings as f32 * std::f32::consts::PI;
            for a in 0..around {
                let ph = a as f32 / around as f32 * std::f32::consts::TAU;
                positions.push([0.06 * th.sin() * ph.cos(), 1.2 + 0.06 * th.cos(), 0.06 + 0.06 * th.sin() * ph.sin()]);
            }
        }
        for r in 0..rings as u32 {
            for a in 0..around as u32 {
                let (p, q) = (r * around as u32 + a, r * around as u32 + (a + 1) % around as u32);
                let (p2, q2) = (p + around as u32, q + around as u32);
                indices.extend([p, q, p2, q, q2, p2]);
            }
        }
        let mat = Material { name: "Body".into(), base_tex: -1, normal_tex: -1, rough_tex: -1, color: [1.0; 4], flags: MAT_SKIN };
        let c = VChar {
            vertices: vec![PackedVertex { weights: [255, 0, 0, 0], ..Default::default() }; positions.len()],
            submeshes: vec![Submesh { material: 0, first: 0, count: indices.len() as u32 }],
            materials: vec![mat],
            bones: vec![Bone { name: "spine3".into(), parent: -1, rest: glam::Mat4::IDENTITY.to_cols_array() }],
            positions, indices, ..Default::default()
        };
        let spot = FleshSpot { bone: "spine3", at: Vec3::new(0.0, 1.2, 0.06), reach: 0.06, core: 0.9, stiff: 300.0, damp: 11.0, max: 0.02, push: 0.04, droop: 0.0, limbs: ["", ""] };
        (c, spot)
    }

    #[test]
    fn a_block_samples_its_skin() {
        let (c, spot) = ball();
        let b = build(&c, &[spot]).unwrap();
        assert_eq!(b.nodes.len(), PER_SPOT);
        let free = b.nodes.iter().filter(|n| n[3] == 0.0).count();
        assert_eq!(free, PER_SPOT, "every node free (none deep enough to be core)");
        assert!(b.spots[0][2] > 50 && b.spots[0][2] as usize <= MAX_SAMPLES, "samples {}", b.spots[0][2]);
    }
}
