//! Lays a character's cloth out as particles (docs/specs/02-cloth.md,
//! "Building"): one per occupied voxel of each garment, joined through its
//! triangles, pinned where it lies on her skin, each held within its
//! distance through the cloth of its nearest pin.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use glam::{Mat3, Vec3};

use crate::character::format::VChar;
use crate::character::hair_sim::{around, cell, her_skin, mesh_points, shapes_for, MeshPt, BodyShape, Cell, Kind, VOXEL};
use crate::character::swing::bind_four;

use super::ClothRole;

/// A particle this close to her skin (anywhere but her legs, which part
/// under a skirt, her hips, which a skirt hangs over from her waist, and her
/// arms, which hang beside it) is pinned there.
const PIN_DIST: f32 = 0.015;
/// How far cloth `d` through it from its pin may leave where it's skinned:
/// little at first, growing to `d` (less [`EASE`]) further down, so a skirt
/// turns from its pinned top into its swing over a hand's breadth (allowed
/// `d` at once, it bent all of it at the pins' edge: a crease).
fn reach(d: f32) -> f32 { d * d / (d + EASE) }
/// See [`reach`]. At 0.1 a skirt's top few cm sagged down her hips, which
/// widen under it, and her hips showed through just under its waist.
const EASE: f32 = 0.25;
/// How far cloth folds before its bend edges push back: their length as a
/// share of laid flat (0.7: about a right angle).
const FOLD: f32 = 0.7;
/// How much wider than her skin cloth's body shapes are (each axis): fitted
/// close, her thighs showed through the skirt between the cloth's particles.
const BODY_PAD: f32 = 0.02;
/// The hips' pad instead: with her legs thickened her hips just under the
/// waist showed through the skirt there.
const HIP_PAD: f32 = 0.035;
/// The breasts' pad: an ellipsoid round each already stands off its skin.
const BREAST_PAD: f32 = 0.005;
/// An edge's flag in [`Built::edges`]: bend (soft), not stretch.
pub(super) const BEND: u32 = 1 << 31;
/// The shapes cloth keeps out of (see the hair's `BODY`): her hips, waist,
/// legs and breasts (a top's sheet that hangs from them fell through her
/// without); the rest of her chest a skirt never meets.
const CLOTH_BODY: [(&str, Kind, f32); 9] = [
    ("pelvis", Kind::Round, 1.0), ("spine", Kind::Round, 1.0), ("spine-1", Kind::Stop, 1.0),
    ("pectoral.L", Kind::Breast, 1.0), ("pectoral.R", Kind::Breast, 1.0),
    ("thigh.bend.L", Kind::Along, 1.0), ("thigh.bend.R", Kind::Along, 1.0),
    ("shin.bend.L", Kind::Along, 1.0), ("shin.bend.R", Kind::Along, 1.0),
];

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Particle {
    /// xyz rest (bind) position, w its distance through the cloth to its
    /// pin (0: pinned).
    pub(super) rest: [f32; 4],
    /// Its bones (u16 pairs) and how much (unorm8x4).
    pub(super) joints: [u32; 2],
    pub(super) weights: u32,
    /// The pinned particle it hangs from.
    pub(super) pin: u32,
    /// How far from where it's skinned it may go, metres.
    pub(super) reach: f32,
    /// Its garment (an index into [`Built::garments`]).
    pub(super) garment: u32,
    /// Its edges in [`Built::edges`]: the first, and how many.
    pub(super) e0: u32,
    pub(super) en: u32,
}

pub(crate) struct Built {
    pub(super) parts: Vec<Particle>,
    /// Two u32 an edge: the particle at its other end ([`BEND`] set for a
    /// bend edge), and its rest length (f32 bits).
    pub(super) edges: Vec<[u32; 2]>,
    /// Three u32 per vertex up to the last cloth vertex (see [`crate::character::swing`]).
    pub(super) bind: Vec<u32>,
    pub(super) body: Vec<BodyShape>,
    /// Her skin below the head as points, for [`super::ClothSim::set_body`]'s mesh collider.
    pub(super) mesh: Vec<MeshPt>,
    /// Each garment's name ("Outfit X | Piece") and its `Sim` materials.
    pub(super) garments: Vec<(String, Vec<u32>)>,
    /// The voxel the particles were laid out on, bind space (grown from
    /// [`VOXEL`] when over budget): how far apart they sit.
    pub(super) voxel: f32,
}

/// A material's garment: its name up to its second " | " (all of it with fewer).
fn garment(name: &str) -> &str {
    match name.match_indices(" | ").nth(1) { Some((i, _)) => &name[..i], None => name }
}

/// Its outfit: up to its first " | ".
fn outfit(name: &str) -> &str { name.split(" | ").next().unwrap_or(name) }

/// Each vertex on its garment's waist seam: the highest (on average) loop of
/// open edges round the garment's triangles, vertices where they coincide
/// (split for their texture) counted as one.
/// Each particle's distance through the cloth (along `adj`) to its nearest
/// of `from` (infinite: none reaches it), and which one (micrometre steps).
fn through(from: &[bool], adj: &[HashSet<u32>], at: &[Vec3]) -> (Vec<f32>, Vec<u32>) {
    let mut dist = vec![f32::INFINITY; from.len()];
    let mut pin = vec![u32::MAX; from.len()];
    let mut heap = BinaryHeap::new();
    for i in 0..from.len() { if from[i] { dist[i] = 0.0; pin[i] = i as u32; heap.push(Reverse((0u32, i as u32))); } }
    while let Some(Reverse((d, i))) = heap.pop() {
        let d = d as f32 * 1e-6;
        if d > dist[i as usize] { continue; }
        for &j in &adj[i as usize] {
            let l = d + at[i as usize].distance(at[j as usize]);
            if l < dist[j as usize] {
                dist[j as usize] = l;
                pin[j as usize] = pin[i as usize];
                heap.push(Reverse(((l * 1e6) as u32, j)));
            }
        }
    }
    (dist, pin)
}

fn waist_seam(tris: &[[u32; 3]], pos: &dyn Fn(usize) -> Vec3, gv: &[u32], garments: usize) -> Vec<bool> {
    let mut ids: HashMap<[i32; 3], u32> = HashMap::new();
    let mut one = vec![u32::MAX; gv.len()];
    for t in tris {
        for &v in t {
            let k = (pos(v as usize) * 1e4).round().as_ivec3().to_array();
            let next = ids.len() as u32;
            one[v as usize] = *ids.entry(k).or_insert(next);
        }
    }
    let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
    for t in tris {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (one[a as usize], one[b as usize]);
            if a != b { *uses.entry((a.min(b), a.max(b))).or_default() += 1; }
        }
    }
    // The open edges' loops (union-find).
    let mut root: Vec<u32> = (0..ids.len() as u32).collect();
    fn find(r: &mut [u32], mut x: u32) -> u32 { while r[x as usize] != x { r[x as usize] = r[r[x as usize] as usize]; x = r[x as usize]; } x }
    let open: Vec<(u32, u32)> = uses.iter().filter(|(_, n)| **n == 1).map(|(e, _)| *e).collect();
    for &(a, b) in &open { let (a, b) = (find(&mut root, a), find(&mut root, b)); root[a as usize] = b; }
    // Each loop's garment, height summed and size; the highest a garment's.
    let mut garment_of = vec![u32::MAX; ids.len()];
    let mut ys = vec![0f32; ids.len()];
    for (v, &o) in one.iter().enumerate() { if o != u32::MAX { garment_of[o as usize] = gv[v]; ys[o as usize] = pos(v).y; } }
    let mut loops: HashMap<u32, (f32, u32)> = HashMap::new();
    for &(a, b) in &open {
        let l = loops.entry(find(&mut root, a)).or_default();
        l.0 += ys[a as usize] + ys[b as usize];
        l.1 += 2;
    }
    let mut best: Vec<Option<(f32, u32)>> = vec![None; garments];
    for (&r, &(sum, k)) in &loops {
        let g = garment_of[r as usize] as usize;
        if g >= garments { continue; }
        let y = sum / k as f32;
        if best[g].is_none_or(|(by, _)| y > by) { best[g] = Some((y, r)); }
    }
    // Every vertex of that loop: its top row, by its edges alone (picked by
    // height round it, the row dropped out where a ruffle at her waist hung
    // lower, and there it sank into her).
    one.iter().map(|&o| o != u32::MAX && {
        let r = find(&mut root, o);
        best.get(garment_of[o as usize] as usize).copied().flatten().is_some_and(|(_, b)| b == r) && loops.contains_key(&r)
    }).collect()
}

pub(super) fn build(c: &VChar, role: fn(&str) -> ClothRole, budget: usize) -> Option<Built> {
    let n = c.positions.len();
    let pos = |v: usize| Vec3::from(c.positions[v]);
    let mut garments: Vec<(String, Vec<u32>)> = Vec::new();
    let mut loose: Vec<bool> = Vec::new();
    // Each vertex's garment and strength (`Sim`), or outfit (`Follow`).
    let mut gv = vec![u32::MAX; n];
    let mut strength = vec![0f32; n];
    let mut follows: Vec<(usize, &str)> = Vec::new();
    let mut skin = vec![false; n];
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for s in &c.submeshes {
        let m = &c.materials[s.material as usize];
        let idx = &c.indices[s.first as usize..(s.first + s.count) as usize];
        if her_skin(m) { for &v in idx { skin[v as usize] = true; } }
        let r = role(&m.name);
        match r {
            ClothRole::Sim(_) | ClothRole::Loose => {
                let k = if let ClothRole::Sim(k) = r { k } else { 1.0 };
                let g = garment(&m.name);
                let gi = match garments.iter().position(|(x, _)| x == g) { Some(i) => i, None => { garments.push((g.to_string(), Vec::new())); loose.push(false); garments.len() - 1 } };
                loose[gi] |= r == ClothRole::Loose;
                garments[gi].1.push(s.material);
                for &v in idx { gv[v as usize] = gi as u32; strength[v as usize] = k.max(0.0); }
                tris.extend(idx.as_chunks::<3>().0.iter().copied());
            }
            ClothRole::Follow => follows.extend(idx.iter().map(|&v| (v as usize, outfit(&m.name)))),
            ClothRole::Skinned => {}
        }
    }
    if tris.is_empty() { return None; }

    // Painted garments lie on their own vertices; the rest on voxel cells.
    let paint = |v: usize| c.cloth.get(v).copied().unwrap_or(0);
    let mut painted = vec![false; garments.len()];
    for v in 0..n { if gv[v] != u32::MAX && paint(v) > 0 { painted[gv[v] as usize] = true; } }
    let mut lay = Layout { part_of: vec![u32::MAX; n], ..Default::default() };
    if painted.iter().any(|p| *p) {
        lay.mesh(&gv, &strength, &tris, &painted, &pos, &paint);
        if lay.at.len() > budget {
            eprintln!("cloth: {} painted particles over the budget of {budget}, laid out in voxels", lay.at.len());
            painted.fill(false);
            lay = Layout { part_of: vec![u32::MAX; n], ..Default::default() };
        }
    }
    let mut voxel = lay.voxels(&gv, &strength, &painted, &pos, budget)?;
    let Layout { part_of, at, strength: pstr, garment: pgar, seam, mesh, full } = lay;
    let np = at.len();
    let of = |v: usize| part_of[v] as usize;
    let tris: Vec<[u32; 3]> = tris.into_iter().filter(|t| t.iter().all(|&v| part_of[v as usize] != u32::MAX)).collect();

    // Each particle's bones: its vertices' weights summed, its top four.
    let mut bw: Vec<HashMap<u16, f32>> = vec![HashMap::new(); np];
    for v in 0..n {
        if part_of[v] == u32::MAX { continue; }
        let pv = &c.vertices[v];
        for (j, w) in pv.joints.iter().zip(pv.weights) { if w > 0 { *bw[of(v)].entry(*j).or_default() += w as f32; } }
    }
    let skinned: Vec<([u32; 2], u32)> = bw.iter().map(|m| {
        let mut top: Vec<(u16, f32)> = m.iter().map(|(j, w)| (*j, *w)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.resize(4, (0, 0.0));
        let sum: f32 = top.iter().map(|t| t.1).sum::<f32>().max(1e-6);
        let mut q: [u8; 4] = std::array::from_fn(|i| (top[i].1 / sum * 255.0).round() as u8);
        q[0] = q[0].wrapping_add(255u8.wrapping_sub(q.iter().fold(0u8, |a, b| a.wrapping_add(*b))));
        ([top[0].0 as u32 | (top[1].0 as u32) << 16, top[2].0 as u32 | (top[3].0 as u32) << 16], u32::from_le_bytes(q))
    }).collect();

    // Stretch edges: particles a triangle joins. Bend edges: two apart.
    let mut adj: Vec<HashSet<u32>> = vec![HashSet::new(); np];
    for t in &tris {
        let p = t.map(|v| of(v as usize) as u32);
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            if a != b { adj[a as usize].insert(b); adj[b as usize].insert(a); }
        }
    }
    let bend: Vec<HashSet<u32>> = (0..np).map(|i| {
        adj[i].iter().flat_map(|&j| adj[j as usize].iter().copied()).filter(|&k| k as usize != i && !adj[i].contains(&k)).collect()
    }).collect();

    // Pins: particles on her skin (not her legs', hips' or arms'), and any with no
    // strength.
    let free: Vec<bool> = (0..c.bones.len()).map(|mut b| loop {
        let name = &c.bones[b].name;
        let limb = name.strip_prefix("l_").or_else(|| name.strip_prefix("r_")).unwrap_or(name);
        if limb.starts_with("thigh") || name == "pelvis" || limb.starts_with("upper_arm") || limb.starts_with("upperarm") { break true; }
        let p = c.bones[b].parent;
        if p < 0 { break false; }
        b = p as usize;
    }).collect();
    let mut grid: HashMap<Cell, Vec<u32>> = HashMap::new();
    for (v, _) in skin.iter().enumerate().take(n).filter(|(_, &s)| s) {
        let pv = &c.vertices[v];
        let j = *pv.joints.iter().zip(pv.weights).max_by_key(|(_, w)| *w).unwrap().0 as usize;
        if free.get(j) == Some(&true) { continue; }
        grid.entry(cell(pos(v), PIN_DIST)).or_default().push(v as u32);
    }
    let on_skin = |p: Vec3| around(cell(p, PIN_DIST), 1).any(|k| grid.get(&k).into_iter().flatten().any(|&v| pos(v as usize).distance(p) < PIN_DIST));
    // A painted garment's pins are its seam, and where it's only partly
    // painted, its skin: painted all the way, it hangs free even where it
    // lies on her (pinned there, a chainmail sheet under her breasts stayed
    // stuck to her belly).
    // A voxel garment all along its top edge, on her skin or not (a
    // waistband is sewn on): pinned wherever a skirt touched her (her belly,
    // a hand's breadth below her waist), it stood stiff down to there and
    // creased where it began to hang; pinned only where its pleats touched
    // her, it hung loose from its waist between them and creased there.
    // Its top edge is its waist seam: of the open edges round its mesh, the
    // loop that's highest (the other's its hem). Pinned by height instead
    // (each spot's top), a skirt modelled flaring out from her hip was
    // pinned down that flare too, and stood out there.
    let waist = waist_seam(&tris, &pos, &gv, garments.len());
    let mut pinned: Vec<bool> = (0..np).map(|i| !loose[pgar[i] as usize] && (seam[i] || pstr[i] < 1e-3 || mesh[i] && !full[i] && on_skin(at[i]))).collect();
    for v in 0..n { if waist[v] && part_of[v] != u32::MAX && !mesh[of(v)] && !loose[pgar[of(v)] as usize] { pinned[of(v)] = true; } }

    // Each particle's distance through the cloth to its nearest pin; a piece
    // no pin reaches is pinned itself.
    let (mut dist, mut pin) = through(&pinned, &adj, &at);
    for i in 0..np {
        // Loose: tethered to nothing (as far as a float goes).
        if loose[pgar[i] as usize] { dist[i] = 1e9; pin[i] = i as u32; }
        else if dist[i].is_infinite() { dist[i] = 0.0; pin[i] = i as u32; }
    }

    // Each particle's facing at rest, the way its triangles wind.
    let mut face = vec![Vec3::ZERO; np];
    for t in &tris {
        let [a, b, d] = t.map(|v| pos(v as usize));
        let n = (b - a).cross(d - a);
        for v in t { face[of(*v as usize)] += n; }
    }

    let mut edges: Vec<[u32; 2]> = Vec::new();
    let parts: Vec<Particle> = (0..np).map(|i| {
        let e0 = edges.len() as u32;
        let mut ends: Vec<u32> = adj[i].iter().copied().collect();
        ends.sort();
        // First, the two ends that best span it, turning the way it faces
        // (cloth.wgsl facing() keeps that way however it folds).
        let turn = |j: u32, k: u32| (at[j as usize] - at[i]).normalize_or_zero().cross((at[k as usize] - at[i]).normalize_or_zero()).dot(face[i].normalize_or_zero());
        let pair = ends.iter().flat_map(|&j| ends.iter().map(move |&k| (j, k))).max_by(|a, b| turn(a.0, a.1).total_cmp(&turn(b.0, b.1)));
        if let Some((j, k)) = pair.filter(|(j, k)| turn(*j, *k) > 0.1) {
            ends.retain(|e| *e != j && *e != k);
            ends.splice(0..0, [j, k]);
        }
        let mut soft: Vec<u32> = bend[i].iter().copied().collect();
        soft.sort();
        for &j in &ends { edges.push([j, at[i].distance(at[j as usize]).to_bits()]); }
        // A bend edge only stops a crease (it pushes, never pulls), from
        // [`FOLD`] of the cloth laid flat between its ends (through their
        // nearest shared neighbour), not as modelled: a garment modelled blown
        // out (a skirt flared to one side) held that shape; pushed flat, it
        // stood out like card.
        for &j in &soft {
            let flat = adj[i].intersection(&adj[j as usize]).map(|&m| at[i].distance(at[m as usize]) + at[m as usize].distance(at[j as usize])).fold(f32::MAX, f32::min);
            edges.push([j | BEND, (flat.min(at[i].distance(at[j as usize]) * 2.0) * FOLD).to_bits()]);
        }
        let p = at[i];
        Particle {
            rest: [p.x, p.y, p.z, dist[i]], joints: skinned[i].0, weights: skinned[i].1, pin: pin[i],
            reach: (reach(dist[i]) * pstr[i]).min(dist[i]), garment: pgar[i], e0, en: edges.len() as u32 - e0,
        }
    }).collect();
    // Painted cloth is as thick (self-collision) as its vertices are apart.
    let a = &at;
    let mut apart: Vec<f32> = (0..np).filter(|&i| mesh[i]).flat_map(|i| adj[i].iter().map(move |&j| a[i].distance(a[j as usize]))).collect();
    if !apart.is_empty() {
        let mid = apart.len() / 2;
        voxel = *apart.select_nth_unstable_by(mid, f32::total_cmp).1;
    }

    // A painted vertex wholly to its own particle. A voxel garment's vertex
    // to its own particle and the nearest three joined to it (not merely
    // near: a layer or panel beside it moves its own way). Each lining's to
    // its outfit's nearest.
    let end = (0..n).rev().find(|&v| part_of[v] != u32::MAX).max(follows.iter().map(|f| f.0).max()).map_or(0, |v| v + 1);
    let mut bind = vec![0u32; end * 3];
    let mut near: HashMap<Cell, Vec<u32>> = HashMap::new();
    for (i, p) in at.iter().enumerate() { near.entry(cell(*p, VOXEL)).or_default().push(i as u32); }
    let nearest = |p: Vec3, ok: &dyn Fn(u32) -> bool| {
        let mut best = [(f32::MAX, 0u32); 4];
        for k in around(cell(p, VOXEL), 2) {
            for &j in near.get(&k).into_iter().flatten().filter(|&&j| ok(pgar[j as usize])) {
                let d = p.distance(at[j as usize]);
                if d < best[3].0 { best[3] = (d, j); best.sort_by(|a, b| a.0.total_cmp(&b.0)); }
            }
        }
        best
    };
    for v in 0..n {
        if part_of[v] == u32::MAX { continue; }
        let own = of(v) as u32;
        // Its waist seam too, sewn to the waistband: weighed with the swing
        // below, it pulled off the band and her skin showed along it.
        if mesh[own as usize] || waist[v] && pinned[own as usize] { bind[v * 3..v * 3 + 3].copy_from_slice(&[own, 0, 255]); continue; }
        let ring: Vec<u32> = std::iter::once(own).chain(adj[own as usize].iter().copied()).collect();
        if let Some(b) = bind_bary(pos(v), &ring, &at, &adj) { bind[v * 3..v * 3 + 3].copy_from_slice(&b); continue; }
        let mut best = [(f32::MAX, 0u32); 4];
        for &j in &ring {
            let d = pos(v).distance(at[j as usize]);
            if d < best[3].0 { best[3] = (d, j); best.sort_by(|a, b| a.0.total_cmp(&b.0)); }
        }
        bind[v * 3..v * 3 + 3].copy_from_slice(&bind_four(&best, 1));
    }
    for &(v, o) in &follows {
        if gv[v] != u32::MAX { continue; }
        let best = nearest(pos(v), &|x| outfit(&garments[x as usize].0) == o);
        if best[0].0 < f32::MAX { bind[v * 3..v * 3 + 3].copy_from_slice(&bind_four(&best, 1)); }
    }
    let mut body = shapes_for(c, &CLOTH_BODY);
    for s in &mut body {
        let pad = match c.bones[s.bone as usize].name.as_str() { "pelvis" => HIP_PAD, n if n.contains("pectoral") => BREAST_PAD, _ => BODY_PAD };
        let grow = |a: Vec3| a * (a.length() + pad) / a.length().max(1e-6);
        s.axes = Mat3::from_cols(grow(s.axes.x_axis), grow(s.axes.y_axis), grow(s.axes.z_axis));
    }
    Some(Built { parts, edges, bind, body, mesh: mesh_points(c, true), garments, voxel })
}

/// A vertex at `p`'s bind words from the triangle of `ring`'s particles it
/// lies over (projected into its plane), weighted by its barycentric
/// coordinates: unlike [`bind_four`]'s distance weights these follow an
/// offset that changes steadily across the cloth exactly, so a smoothly
/// hanging sheet stays smooth between its particles (distance weights left
/// each vertex a few millimetres off, every one differently: the triangles
/// showed as crumples). Only the cloth's own triangles (particles joined
/// each to each), so the vertices around one pick it alike: any three let
/// neighbours pick different, overlapping ones, and their offsets jumped
/// (jagged where a skirt's pinned waist met its swing). The smallest it's
/// inside; past the sheet's edge, the one it's least outside, clamped (by
/// distance, the edge followed its pins). `None` when there's none.
fn bind_bary(p: Vec3, ring: &[u32], at: &[Vec3], adj: &[HashSet<u32>]) -> Option<[u32; 3]> {
    let mut best: Option<(f32, [u32; 3], [f32; 3])> = None;
    for (x, &a) in ring.iter().enumerate() {
        for (y, &b) in ring.iter().enumerate().skip(x + 1) {
            if !adj[a as usize].contains(&b) { continue; }
            for &c in &ring[y + 1..] {
                if !adj[a as usize].contains(&c) || !adj[b as usize].contains(&c) { continue; }
                let (pa, pb, pc) = (at[a as usize], at[b as usize], at[c as usize]);
                let n = (pb - pa).cross(pc - pa);
                let area2 = n.length();
                if area2 < 1e-8 { continue; }
                let n = n / area2;
                let q = p - n * n.dot(p - pa);
                let wa = (pb - q).cross(pc - q).dot(n) / area2;
                let wb = (pc - q).cross(pa - q).dot(n) / area2;
                let wc = 1.0 - wa - wb;
                // Inside before outside; then compact, and near its plane.
                let out = -wa.min(wb).min(wc);
                let size = pa.distance(pb) + pb.distance(pc) + pc.distance(pa) + 4.0 * n.dot(p - pa).abs();
                let size = if out < 0.02 { size } else { 1e3 + out };
                if best.as_ref().is_none_or(|b| size < b.0) { best = Some((size, [a, b, c], [wa, wb, wc])); }
            }
        }
    }
    let (_, ids, w) = best?;
    let w = w.map(|x| x.max(0.0));
    let sum: f32 = w.iter().sum();
    let mut q: [u8; 4] = [0; 4];
    for k in 0..3 { q[k] = (w[k] / sum * 255.0).round() as u8; }
    // The heaviest first: the vertex shader reads a vertex as unbound when
    // its first weight is zero.
    let top = (0..3).max_by_key(|&k| q[k]).unwrap();
    let mut order = [0usize, 1, 2];
    order.swap(0, top);
    let (ids, mut q) = (order.map(|k| ids[k]), [q[order[0]], q[order[1]], q[order[2]], 0]);
    q[0] = q[0].wrapping_add(255u8.wrapping_sub(q.iter().fold(0u8, |a, b| a.wrapping_add(*b))));
    Some([ids[0] | ids[1] << 16, ids[2] | ids[0] << 16, u32::from_le_bytes(q)])
}

/// Where a build's particles are: each vertex's particle (`u32::MAX` for
/// none) and, per particle, its rest place, strength, garment, whether it's
/// a painted garment's seam (pinned), whether it's painted cloth's, and
/// whether painted all the way (free even where it lies on her).
#[derive(Default)]
struct Layout {
    part_of: Vec<u32>,
    at: Vec<Vec3>,
    strength: Vec<f32>,
    garment: Vec<u32>,
    seam: Vec<bool>,
    mesh: Vec<bool>,
    full: Vec<bool>,
}

impl Layout {
    fn push(&mut self, at: Vec3, strength: f32, garment: u32, seam: bool, mesh: bool) -> u32 {
        self.at.push(at);
        self.strength.push(strength);
        self.garment.push(garment);
        self.seam.push(seam);
        self.mesh.push(mesh);
        self.full.push(false);
        self.at.len() as u32 - 1
    }

    /// The painted garments: a particle per painted vertex (welded where only
    /// a seam splits them) and per unpainted one a triangle joins to it.
    fn mesh(&mut self, gv: &[u32], strength: &[f32], tris: &[[u32; 3]], painted: &[bool], pos: &dyn Fn(usize) -> Vec3, paint: &dyn Fn(usize) -> u8) {
        let mut near = vec![false; gv.len()];
        for t in tris {
            if painted[gv[t[0] as usize] as usize] && t.iter().any(|&v| paint(v as usize) > 0) {
                for &v in t { near[v as usize] = true; }
            }
        }
        // One particle per garment and place, to a twentieth of a millimetre.
        let mut at: HashMap<(u32, [i32; 3]), u32> = HashMap::new();
        for v in (0..gv.len()).filter(|&v| near[v]) {
            let q = (pos(v) * 2e4).round().as_ivec3().to_array();
            let i = *at.entry((gv[v], q)).or_insert_with(|| self.push(pos(v), 0.0, gv[v], true, true)) as usize;
            self.part_of[v] = i as u32;
            if paint(v) > 0 { self.seam[i] = false; }
            if paint(v) == 255 { self.full[i] = true; }
            self.strength[i] = self.strength[i].max(strength[v] * paint(v) as f32 / 255.0);
        }
    }

    /// The other garments: a particle per occupied voxel cell at its
    /// vertices' centroid, the cell grown until they fit `budget` beside the
    /// painted ones. The voxel, or `None` when they can't fit.
    fn voxels(&mut self, gv: &[u32], strength: &[f32], painted: &[bool], pos: &dyn Fn(usize) -> Vec3, budget: usize) -> Option<f32> {
        let room = budget.checked_sub(self.at.len())?;
        let free: Vec<usize> = (0..gv.len()).filter(|&v| gv[v] != u32::MAX && !painted[gv[v] as usize]).collect();
        let mut voxel = VOXEL;
        let (cells, sums) = loop {
            let mut cells: HashMap<(u32, Cell), u32> = HashMap::new();
            let mut sums: Vec<(Vec3, f32, f32, u32)> = Vec::new();
            for &v in &free {
                let k = (gv[v], cell(pos(v), voxel));
                let i = *cells.entry(k).or_insert_with(|| { sums.push((Vec3::ZERO, 0.0, 0.0, gv[v])); (sums.len() - 1) as u32 }) as usize;
                sums[i].0 += pos(v);
                sums[i].1 += strength[v];
                sums[i].2 += 1.0;
            }
            if sums.len() <= room || voxel > 1.0 { break (cells, sums); }
            voxel *= 1.5;
        };
        if sums.len() > room { return None; }
        let base = self.at.len() as u32;
        for (p, k, m, g) in &sums { self.push(*p / *m, k / m, *g, false, false); }
        for &v in &free { self.part_of[v] = base + cells[&(gv[v], cell(pos(v), voxel))]; }
        Some(voxel)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::character::format::{Bone, Material, PackedVertex, Submesh, MAT_SKIN};

    /// A tube skirt round a body cylinder: `rings` rings of `around` vertices
    /// 2 cm apart from the waist (y 1.0) down, 0.16 m across, then the skin
    /// (a dense ring at the waist, 1 cm inside the skirt). With `split`, the skirt
    /// is two panels (front, back) that share no vertices.
    pub(in crate::character::cloth_sim) fn skirt(rings: usize, split: bool) -> VChar {
        let ar = 24;
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let panel = |positions: &mut Vec<[f32; 3]>, indices: &mut Vec<u32>, a0: usize, a1: usize| {
            let base = positions.len() as u32;
            let w = (a1 - a0 + 1) as u32;
            for r in 0..rings {
                for a in a0..=a1 {
                    let t = a as f32 / ar as f32 * std::f32::consts::TAU;
                    positions.push([0.16 * t.cos(), 1.0 - r as f32 * 0.02, 0.16 * t.sin()]);
                }
            }
            for r in 0..rings as u32 - 1 {
                for a in 0..w - 1 {
                    let (p, q) = (base + r * w + a, base + (r + 1) * w + a);
                    indices.extend([p, q, p + 1, p + 1, q, q + 1]);
                }
            }
        };
        if split { panel(&mut positions, &mut indices, 0, ar / 2 - 1); panel(&mut positions, &mut indices, ar / 2 + 1, ar - 1); }
        else { panel(&mut positions, &mut indices, 0, ar); }
        let cloth = indices.len() as u32;
        let sk = positions.len() as u32;
        let ring = 96;
        for a in 0..ring {
            let t = a as f32 / ring as f32 * std::f32::consts::TAU;
            positions.push([0.15 * t.cos(), 1.0, 0.15 * t.sin()]);
        }
        for a in 0..ring as u32 { indices.extend([sk + a, sk + (a + 1) % ring as u32, sk]); }
        let mat = |name: &str, flags| Material { name: name.into(), base_tex: -1, normal_tex: -1, rough_tex: -1, color: [1.0; 4], flags };
        let pv = PackedVertex { weights: [255, 0, 0, 0], ..Default::default() };
        VChar {
            vertices: vec![pv; positions.len()],
            submeshes: vec![Submesh { material: 0, first: 0, count: cloth }, Submesh { material: 1, first: cloth, count: indices.len() as u32 - cloth }],
            materials: vec![mat("Outfit T | Skirt | Cloth", 0), mat("Body", MAT_SKIN)],
            bones: vec![Bone { name: "hip".into(), parent: -1, rest: glam::Mat4::IDENTITY.to_cols_array() }],
            positions, indices, ..Default::default()
        }
    }

    pub(in crate::character::cloth_sim) fn role(name: &str) -> ClothRole { if name.starts_with("Outfit") { ClothRole::Sim(1.0) } else { ClothRole::Skinned } }

    #[test]
    fn waist_is_pinned_and_reach_grows_down_the_skirt() {
        let b = build(&skirt(30, false), role, 65535).unwrap();
        let waist: Vec<&Particle> = b.parts.iter().filter(|p| p.rest[1] > 0.985).collect();
        assert!(!waist.is_empty() && waist.iter().all(|p| p.rest[3] == 0.0));
        let hem: Vec<&Particle> = b.parts.iter().filter(|p| p.rest[1] < 0.45).collect();
        assert!(!hem.is_empty());
        // The hem's distance to its pin is about the skirt's length.
        for p in hem { assert!(p.rest[3] > 0.5 && p.rest[3] < 0.8, "{}", p.rest[3]); }
        // Every particle's pin is pinned.
        for p in &b.parts { assert_eq!(b.parts[p.pin as usize].rest[3], 0.0); }
    }

    #[test]
    fn panels_that_share_no_triangle_share_no_edge() {
        let b = build(&skirt(10, true), role, 65535).unwrap();
        // The panels part at z = 0: no edge's ends lie either side of it.
        for (i, p) in b.parts.iter().enumerate() {
            for e in &b.edges[p.e0 as usize..(p.e0 + p.en) as usize] {
                let q = &b.parts[(e[0] & !BEND) as usize];
                assert!(p.rest[2] * q.rest[2] >= -1e-4, "edge {i} crosses the parting");
            }
        }
    }

    #[test]
    fn bind_weights_sum_to_one_and_skin_is_unbound() {
        let c = skirt(20, false);
        let b = build(&c, role, 65535).unwrap();
        let cloth_end = c.submeshes[0].count;
        let cloth: HashSet<u32> = c.indices[..cloth_end as usize].iter().copied().collect();
        for v in 0..c.positions.len() {
            let w = b.bind.get(v * 3 + 2).copied().unwrap_or(0).to_le_bytes();
            let sum: u32 = w.iter().map(|x| *x as u32).sum();
            assert_eq!(sum, if cloth.contains(&(v as u32)) { 255 } else { 0 }, "vertex {v}");
        }
    }

    #[test]
    fn painted_cloth_lies_on_its_vertices_pinned_at_its_seam() {
        let mut c = skirt(30, false);
        let cloth_end = c.submeshes[0].count as usize;
        let cloth: HashSet<u32> = c.indices[..cloth_end].iter().copied().collect();
        // Painted below 0.9 m: the top 5 rings stay skinned.
        c.cloth = (0..c.positions.len()).map(|v| if cloth.contains(&(v as u32)) && c.positions[v][1] < 0.9 { 255 } else { 0 }).collect();
        let b = build(&c, role, 65535).unwrap();
        // A particle per place painted (the panel's first and last column
        // weld) and per place on the ring just above: 24 rings and the seam, 24 round.
        assert_eq!(b.parts.len(), 25 * 24);
        for p in &b.parts { assert_eq!(p.rest[3] == 0.0, p.rest[1] > 0.89, "{:?}", p.rest); }
        // Painted vertices bind wholly to their own particle; the skirt above
        // the seam to none.
        for v in 0..c.positions.len() {
            let w = b.bind.get(v * 3 + 2).copied().unwrap_or(0);
            if c.positions[v][1] > 0.915 || !cloth.contains(&(v as u32)) { assert_eq!(w, 0, "vertex {v}"); continue; }
            assert_eq!(w, 255);
            let p = &b.parts[(b.bind[v * 3] & 0xffff) as usize];
            assert!(Vec3::from_slice(&p.rest[..3]).distance(Vec3::from(c.positions[v])) < 1e-4);
        }
        // As thick as its vertices are apart (4.2 cm round, 2 down), not a voxel.
        assert!((b.voxel - 0.042).abs() < 0.002, "{}", b.voxel);
    }

    #[test]
    fn budget_grows_the_voxel() {
        let c = skirt(30, false);
        let full = build(&c, role, 65535).unwrap().count();
        let small = build(&c, role, full as usize / 2).unwrap().count();
        assert!(small <= full / 2 && small > 0, "{full} -> {small}");
    }
}


