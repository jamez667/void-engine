//! Shapes the hair keeps out of: ellipsoids/capsules fitted to her skin
//! around the head, neck, torso and upper arms ([`body_shapes`]), plus her
//! skin itself, below the head, as a point cloud ([`mesh_points`]).

use glam::{DMat4, DVec3, DVec4, Mat3, Vec3};

use crate::character::format::{Material, MAT_SKIN, VChar};
use crate::character::skeleton::find_bone;

use super::cell;

/// A particle stands for hair this far around it (hair.wgsl's `PART_R`).
const PART_R: f32 = 0.01;
/// How far from the shoulder joint an upper arm's skin counts as the
/// shoulder's round, metres.
const SHOULDER: f32 = 0.09;
/// Her skin as a collider is thinned to a point per cell this size, metres.
const MESH_CELL: f32 = 0.015;

/// Her own skin: a skin material that isn't a garment's (tagged
/// "Outfit X | Piece | ..."). Some outfits' bodysuits carry the skin flag
/// too; counted as her, a breast's shape fitted to a top over it stood
/// a couple of cm off her.
/// Her skin hidden under a garment ("<skin> under <garment>,...": `masks`) is still hers.
pub(crate) fn her_skin(m: &Material) -> bool {
    let own = m.name.split(crate::character::masks::UNDER).next().unwrap_or_default();
    m.flags & MAT_SKIN != 0 && !own.contains(" | ")
}

/// How a [`BODY`] collider is shaped.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    /// An ellipsoid square to her (bind x, y, z): the head, the torso.
    Round,
    /// A capsule standing up: the neck.
    Upright,
    /// A capsule along the skin's longest extent: an upper arm.
    Along,
    /// A capsule from the neck's foot out to the shoulder joint, as high and
    /// deep as all her skin around that line, whatever bone carries it: the
    /// top of a shoulder and the trapezius over it.
    Ridge,
    /// A [`Kind::Round`] through all her skin from its bone's joint up to
    /// the neck's foot, between the shoulder joints: the upper chest and
    /// back, whatever bone carries that skin.
    Band,
    /// A ball fitted to the round of a breast: the bone's skin near its
    /// most forward point (fitted round all a pectoral bone's skin, it ran
    /// half across her chest), and a small one at that point, her nipple.
    /// Both on her skin: the caller pads them.
    Breast,
    /// No shape: only stops the bone above from taking this one's skin (a
    /// list that ends at the waist).
    Stop,
}
/// Her body's colliders: the bone whose skin each is fitted to (with every
/// bone under it that isn't one of these; an arm's own skin only), carrying
/// it; its shape; and how much taller (longer, for a capsule) than the skin
/// it's made, so a torso's stacked sections overlap without gaps (the top one
/// not at all: taller, it rose past her shoulders and held hair off her). Each
/// shoulder also gets a ball (see [`SHOULDER`]).
const BODY: [(&str, Kind, f32); 10] = [
    ("head", Kind::Round, 1.0), ("neck", Kind::Upright, 1.6), ("chest-1", Kind::Band, 1.0), ("chest", Kind::Round, 1.3),
    ("spine-1", Kind::Round, 1.3), ("spine", Kind::Round, 1.3), ("clavicle.L", Kind::Ridge, 1.0), ("clavicle.R", Kind::Ridge, 1.0),
    ("upper_arm.bend.L", Kind::Along, 1.0), ("upper_arm.bend.R", Kind::Along, 1.0),
];

/// A collider fitted to her skin, bind space, carried by `bone`: a capsule
/// whose middle runs `half` along its first axis each way from its centre
/// `c`, its axes as long as its radius (a particle's [`PART_R`] included). With
/// `half` 0 it's an ellipsoid; with equal axes too, a ball. `half` is in radii.
#[derive(Clone, Copy, Debug)]
pub struct BodyShape { pub c: Vec3, pub axes: Mat3, pub half: f32, pub bone: u32 }

impl BodyShape {
    /// How far `p` is from its middle, in radii (1: on its surface).
    pub(super) fn reach(&self, p: Vec3) -> f32 {
        let u = self.axes.inverse() * (p - self.c);
        (u - Vec3::X * u.x.clamp(-self.half, self.half)).length()
    }
}

fn pct(v: &mut [f32], q: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * q).round() as usize]
}

/// A shape through the points' extent (see [`Kind`]), `tall` times as high
/// (as long).
fn fit(pts: &[Vec3], kind: Kind, tall: f32) -> Option<(Vec3, Mat3, f32)> {
    if pts.len() < 20 { return None; }
    let m = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let span = |d: Vec3| {
        let mut t: Vec<f32> = pts.iter().map(|p| (*p - m).dot(d)).collect();
        // (A band's flat back would fall inside an ellipsoid through most of it: all of it.)
        let q = if kind == Kind::Band { 0.0 } else { 0.05 };
        (pct(&mut t, q), pct(&mut t, 1.0 - q))
    };
    if kind == Kind::Round || kind == Kind::Band {
        let mut c = m;
        let mut axes = [Vec3::ZERO; 3];
        for (k, d) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            let (lo, hi) = span(d);
            c += d * (lo + hi) / 2.0;
            axes[k] = d * ((hi - lo) / 2.0 * if k == 1 { tall } else { 1.0 } + PART_R);
        }
        return Some((c, Mat3::from_cols(axes[0], axes[1], axes[2]), 0.0));
    }
    let ax = if kind == Kind::Upright { Vec3::Y } else {
        let mut cov = Mat3::ZERO;
        for p in pts {
            let d = *p - m;
            cov += Mat3::from_cols(d * d.x, d * d.y, d * d.z);
        }
        let mut ax = Vec3::new(0.3, 1.0, 0.2).normalize();
        for _ in 0..64 { ax = (cov * ax).normalize_or(Vec3::Y); }
        ax
    };
    let (lo, hi) = span(ax);
    let c = m + ax * (lo + hi) / 2.0;
    // Its radius: how far most of the skin lies from the line through it.
    let mut out: Vec<f32> = pts.iter().map(|p| { let d = *p - c; (d - ax * d.dot(ax)).length() }).collect();
    // (A neck flares into her shoulders at its foot: its middle, there.)
    let r = pct(&mut out, if kind == Kind::Upright { 0.5 } else { 0.85 }) + PART_R;
    let half = ((hi - lo) / 2.0 * tall + PART_R - r).max(0.0) / r;
    let side = ax.cross(Vec3::Z).normalize_or(Vec3::X);
    Some((c, Mat3::from_cols(ax * r, side * r, ax.cross(side) * r), half))
}

/// Skin this close to a nipple is its breast's round (a [`Kind::Breast`]).
const MOUND: f32 = 0.05;
/// A nipple's ball: its radius, its front on her nipple's tip (the cloth's
/// pad stands it off).
const NIPPLE_R: f32 = 0.004;

/// A [`Kind::Breast`]: the ball that best fits (least squares) the skin
/// within [`MOUND`] of its most forward point (her front is +z).
fn breast(pts: &[Vec3]) -> Option<(Vec3, Mat3, f32)> {
    let tip = *pts.iter().max_by(|a, b| a.z.total_cmp(&b.z))?;
    let near: Vec<DVec3> = pts.iter().filter(|p| p.distance(tip) < MOUND).map(|p| p.as_dvec3()).collect();
    if near.len() < 20 { return None; }
    // |p|^2 = 2 c.p + k, for c and k: the normal equations.
    let (mut a, mut b) = (DMat4::ZERO, DVec4::ZERO);
    for p in &near {
        let row = DVec4::new(2.0 * p.x, 2.0 * p.y, 2.0 * p.z, 1.0);
        a += DMat4::from_cols(row * row.x, row * row.y, row * row.z, row * row.w);
        b += row * p.length_squared();
    }
    if a.determinant().abs() < 1e-18 { return None; }
    let s = a.inverse() * b;
    let c = s.truncate();
    let r = (s.w + c.length_squared()).max(0.0).sqrt();
    // A flat patch fits a huge ball (and a bad fit lands far from the tip).
    if !(0.02..0.15).contains(&r) || (c.distance(tip.as_dvec3()) - r).abs() > 0.01 { return None; }
    Some((c.as_vec3(), Mat3::from_diagonal(Vec3::splat(r as f32)), 0.0))
}

/// A [`Kind::Ridge`] from `a` (the neck's foot) to `b` (a shoulder joint):
/// along the middle stretch of the line, how far up, forward and back her
/// skin first lies from it, and the middle of those along it.
fn ridge(skin: &[Vec3], a: Vec3, b: Vec3) -> Option<(Vec3, Mat3, f32)> {
    const BINS: usize = 8;
    const SLAB: f32 = 0.025;
    let len = a.distance(b);
    let ax = (b - a) / len;
    let fwd = (Vec3::Z - ax * ax.z).normalize();
    let up = (Vec3::Y - ax * ax.y - fwd * fwd.y).normalize();
    // Nearest skin above, in front and behind, per stretch of the line.
    let mut near = [[f32::MAX; 3]; BINS];
    for p in skin {
        let d = *p - a;
        let t = d.dot(ax) / len;
        if !(0.35..0.95).contains(&t) { continue; }
        let k = (((t - 0.35) / 0.6) * BINS as f32) as usize;
        let (h, f) = (d.dot(up), d.dot(fwd));
        if f.abs() < SLAB && h > 0.0 { near[k][0] = near[k][0].min(h); }
        if h.abs() < SLAB && f > 0.0 { near[k][1] = near[k][1].min(f); }
        if h.abs() < SLAB && f < 0.0 { near[k][2] = near[k][2].min(-f); }
    }
    let mid = |i: usize| {
        let mut v: Vec<f32> = near.iter().map(|n| n[i]).filter(|x| *x < 0.2).collect();
        (v.len() >= BINS / 2).then(|| pct(&mut v, 0.5))
    };
    let (high, front, back) = (mid(0)?, mid(1)?, mid(2)?);
    let deep = (front + back) / 2.0 + PART_R;
    let high = high + PART_R;
    let r = high.min(deep);
    let c = (a + b) / 2.0 + fwd * (front - back) / 2.0;
    Some((c, Mat3::from_cols(ax * r, up * high, fwd * deep), len / 2.0 / r))
}

/// Colliders fitted to her skin around each [`BODY`] bone, then a ball for
/// each shoulder.
pub fn body_shapes(c: &VChar) -> Vec<BodyShape> { shapes_for(c, &BODY) }

/// Colliders fitted to her skin around each listed bone (see [`BODY`]).
pub(crate) fn shapes_for(c: &VChar, list: &[(&str, Kind, f32)]) -> Vec<BodyShape> {
    let names: Vec<&str> = c.bones.iter().map(|b| b.name.as_str()).collect();
    let named = |n: &str| find_bone(&names, n);
    let groups: Vec<Option<usize>> = list.iter().map(|(n, _, _)| named(n)).collect();
    // Each bone's group: its own, or its nearest ancestor's.
    let of: Vec<Option<usize>> = (0..c.bones.len()).map(|mut b| loop {
        if let Some(g) = groups.iter().position(|x| *x == Some(b)) { break Some(g); }
        let p = c.bones[b].parent;
        if p < 0 { break None; }
        b = p as usize;
    }).collect();
    let mut skin = vec![false; c.positions.len()];
    for s in &c.submeshes {
        if her_skin(&c.materials[s.material as usize]) {
            for &v in &c.indices[s.first as usize..(s.first + s.count) as usize] { skin[v as usize] = true; }
        }
    }
    let mut pts: Vec<Vec<Vec3>> = vec![Vec::new(); list.len()];
    for (v, pv) in c.vertices.iter().enumerate() {
        if !skin[v] { continue; }
        let (j, _) = pv.joints.iter().zip(pv.weights).max_by_key(|(_, w)| *w).unwrap();
        let Some(g) = of.get(*j as usize).copied().flatten() else { continue };
        // A limb's own skin only (an upper arm's, not its forearm's and
        // hand's): bones named as its bone is, up to the first '.'.
        let limb = groups[g].map_or("", |b| c.bones[b].name.split('.').next().unwrap_or(""));
        if list[g].1 == Kind::Along && !c.bones[*j as usize].name.starts_with(limb) { continue; }
        pts[g].push(Vec3::from(c.positions[v]));
    }
    let joint = |n: &str| named(n).map(|b| Vec3::new(c.bones[b].rest[12], c.bones[b].rest[13], c.bones[b].rest[14]));
    let all: Vec<Vec3> = (0..c.positions.len()).filter(|v| skin[*v]).map(|v| Vec3::from(c.positions[v])).collect();
    let mut shapes: Vec<BodyShape> = pts.iter().zip(&groups).zip(list.iter().copied()).filter_map(|((p, bone), (name, kind, tall))| {
        let shape = if kind == Kind::Stop { None } else if kind == Kind::Ridge {
            let arm = joint(&format!("upper_arm.bend{}", &name[name.len() - 2..]));
            joint("neck").zip(arm).and_then(|(a, b)| ridge(&all, a, b))
        } else if kind == Kind::Band {
            let (lo, top) = (bone.and_then(|b| joint(&c.bones[b].name))?, joint("neck")?);
            let wide = joint("upper_arm.bend.L")?.x.abs().min(joint("upper_arm.bend.R")?.x.abs());
            let band: Vec<Vec3> = all.iter().copied().filter(|q| q.y > lo.y && q.y < top.y && (q.x - top.x).abs() < wide).collect();
            fit(&band, Kind::Band, tall)
        } else if kind == Kind::Breast { breast(p) } else { fit(p, kind, tall) };
        shape.zip(*bone).map(|((c, axes, half), bone)| BodyShape { c, axes, half, bone: bone as u32 })
    }).collect();
    // Each nipple: a ball just behind the most forward point of its breast.
    for (k, (_, kind, _)) in list.iter().enumerate() {
        let Some(bone) = groups[k].filter(|_| *kind == Kind::Breast) else { continue };
        let Some(tip) = pts[k].iter().copied().max_by(|a, b| a.z.total_cmp(&b.z)) else { continue };
        shapes.push(BodyShape { c: tip - Vec3::Z * NIPPLE_R, axes: Mat3::from_diagonal(Vec3::splat(NIPPLE_R)), half: 0.0, bone: bone as u32 });
    }
    // The round of each shoulder, which the long upper-arm shape's tapered
    // end misses: a ball through the arm's skin near the shoulder joint.
    for (k, (name, _, _)) in list.iter().enumerate() {
        let Some(bone) = groups[k].filter(|_| name.starts_with("upper_arm")) else { continue };
        let r = &c.bones[bone].rest;
        let joint = Vec3::new(r[12], r[13], r[14]);
        let near: Vec<Vec3> = pts[k].iter().copied().filter(|p| p.distance(joint) < SHOULDER).collect();
        if near.len() < 20 { continue; }
        let m = near.iter().copied().sum::<Vec3>() / near.len() as f32;
        let mut d: Vec<f32> = near.iter().map(|p| p.distance(m)).collect();
        let rad = pct(&mut d, 0.9) + PART_R;
        shapes.push(BodyShape { c: m, axes: Mat3::from_diagonal(Vec3::splat(rad)), half: 0.0, bone: bone as u32 });
    }
    shapes
}

/// A point of her skin, as a collider: bind position and normal, and the
/// bones carrying it (u16 pairs) and how much (unorm8x4).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshPt { pub pos: [f32; 4], pub nrm: [f32; 4], pub joints: [u32; 2], pub weights: u32, _pad: u32 }

impl MeshPt {
    /// Bind position and outward normal.
    pub fn at(&self) -> (Vec3, Vec3) { (Vec3::new(self.pos[0], self.pos[1], self.pos[2]), Vec3::new(self.nrm[0], self.nrm[1], self.nrm[2])) }

    /// The four bones carrying it and how much (summing to 1).
    pub fn bones(&self) -> [(usize, f32); 4] {
        let w = self.weights.to_le_bytes();
        let j = [self.joints[0] & 0xffff, self.joints[0] >> 16, self.joints[1] & 0xffff, self.joints[1] >> 16];
        std::array::from_fn(|k| (j[k] as usize, w[k] as f32 / 255.0))
    }
}

/// Her skin below the head, arms and hands included, down to the top of
/// her hips (the longest hair reaches her waist), or with `legs` all of it
/// to her feet (cloth), as a point per [`MESH_CELL`]: the vertex nearest
/// each cell's middle, with the cell's mean normal. The head keeps its own
/// shape (its scalp hair grows from under it).
pub fn mesh_points(c: &VChar, legs: bool) -> Vec<MeshPt> {
    let names: Vec<&str> = c.bones.iter().map(|b| b.name.as_str()).collect();
    let named = |n: &str| find_bone(&names, n);
    let under = |mut b: usize, top: usize| loop {
        if b == top { break true; }
        let p = c.bones[b].parent;
        if p < 0 { break false; }
        b = p as usize;
    };
    let (Some(spine), Some(head)) = (named("spine"), named("head")) else { return Vec::new() };
    let hip = named("hip").or_else(|| named("pelvis"));
    let pos = |v: usize| Vec3::from(c.positions[v]);
    let mut nrm = vec![Vec3::ZERO; c.positions.len()];
    let mut keep = vec![false; c.positions.len()];
    for s in &c.submeshes {
        if !her_skin(&c.materials[s.material as usize]) { continue; }
        let idx = &c.indices[s.first as usize..(s.first + s.count) as usize];
        for t in idx.chunks(3) {
            let (a, b, d) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let n = (pos(b) - pos(a)).cross(pos(d) - pos(a));
            for v in [a, b, d] { nrm[v] += n; keep[v] = true; }
        }
    }
    let mut cells: std::collections::HashMap<super::Cell, Vec<usize>> = std::collections::HashMap::new();
    for (v, pv) in c.vertices.iter().enumerate() {
        if !keep[v] { continue; }
        let j = *pv.joints.iter().zip(pv.weights).max_by_key(|(_, w)| *w).unwrap().0 as usize;
        if j >= c.bones.len() || under(j, head) { continue; }
        if !(legs || under(j, spine) || Some(j) == hip) { continue; }
        cells.entry(cell(pos(v), MESH_CELL)).or_default().push(v);
    }
    let mut out: Vec<MeshPt> = cells.values().filter_map(|vs| {
        let mid = vs.iter().map(|&v| pos(v)).sum::<Vec3>() / vs.len() as f32;
        let n = vs.iter().map(|&v| nrm[v].normalize_or_zero()).sum::<Vec3>().normalize_or_zero();
        if n == Vec3::ZERO { return None; }
        let v = *vs.iter().min_by(|a, b| pos(**a).distance(mid).total_cmp(&pos(**b).distance(mid)))?;
        let pv = &c.vertices[v];
        let p = pos(v);
        Some(MeshPt {
            pos: [p.x, p.y, p.z, 0.0], nrm: [n.x, n.y, n.z, 0.0],
            joints: [pv.joints[0] as u32 | (pv.joints[1] as u32) << 16, pv.joints[2] as u32 | (pv.joints[3] as u32) << 16],
            weights: u32::from_le_bytes(pv.weights), _pad: 0,
        })
    }).collect();
    out.sort_by(|a, b| a.pos[1].total_cmp(&b.pos[1]));
    out
}

