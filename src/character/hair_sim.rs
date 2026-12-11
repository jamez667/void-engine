//! Hair that moves: strands of particles through each hairstyle, stepped on
//! the GPU (hair.wgsl), that the vertex shader moves her hair by.
//!
//! Her hair is cards skinned rigidly to the head bone, so on its own it turns
//! with her head like a helmet. Here each style (its `Hair <Style> | ...`
//! materials) is cut into [`VOXEL`] cells, a particle at each cell's centroid.
//! The particles on her scalp are roots, carried by the head; every other
//! particle hangs from the one before it along the shortest way back through
//! the hair to a root, so the hair is strands (a tree of them, branching from
//! the scalp) that bend at every link. Each 60 Hz step a particle keeps its
//! momentum and falls under gravity, then, strand by strand from the roots
//! out, it's put back at its rest length from the one it hangs from and bent
//! a little toward its rest angle there: stiffly at the roots, hardly at all
//! further along (by distance along the hair from the scalp). So hair turns
//! with her head at the scalp but hangs where gravity takes it further down.
//! It keeps out of ellipsoids fitted to her head, neck, chest, back,
//! shoulders and upper arms, each carried by its bone, and out of any
//! capsules the caller adds (her hands). Each hair vertex follows its nearest four particles.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;
use std::time::Instant;

use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::format::{VChar, MAT_SKIN};

/// Lattice cell, metres (grown if a character would need over 65535 particles).
const VOXEL: f32 = 0.025;
/// A particle this close to head-skinned skin is a root, held to the head.
const ROOT_DIST: f32 = 0.015;
/// The bend back toward rest per step at the loosest and at the roots, and
/// the momentum kept per step, unless [`HairSim::set_motion`] says otherwise.
const BEND_TIP: f32 = 0.02;
const BEND_ROOT: f32 = 0.5;
const DAMP: f32 = 0.95;
/// How far along the hair from the scalp (metres) the bend eases from
/// [`BEND_ROOT`] to [`BEND_TIP`], unless [`HairSim::set_motion`] says otherwise.
const LOOSE_AT: f32 = 0.12;
/// Steps at most per frame (a slow frame runs several).
const MAX_STEPS: u32 = 4;
/// Capsules [`HairSim::set_colliders`] takes at most.
pub const MAX_CAPS: usize = 64;
/// How far from the shoulder joint an upper arm's skin counts as the
/// shoulder's round, metres.
const SHOULDER: f32 = 0.09;
/// Body shapes at most (four bits each in a particle's `link.zw`).
const MAX_BODY: usize = 16;
/// A particle stands for hair this far around it (hair.wgsl's `PART_R`).
const PART_R: f32 = 0.01;
/// Her skin as a collider is thinned to a point per cell this size, metres.
const MESH_CELL: f32 = 0.015;
/// No parent: a root.
const NONE: u32 = u32::MAX;
/// How a [`BODY`] collider is shaped.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Particle {
    /// xyz rest (bind) position, w its distance along the hair from the
    /// scalp, metres (0: a root).
    rest: [f32; 4],
    /// x the particle it hangs from ([`NONE`]: a root), y its style (an index
    /// into [`Built::styles`]), z and w how
    /// close to each body shape's middle it may go: four bits a shape (shape
    /// k in word z + k / 8, bits 4 * (k % 8)), fifteenths of its radius. A
    /// particle resting partly inside the head keeps that depth and goes no
    /// deeper; every other shape keeps it fully out (15); a root ignores them (0).
    link: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimU {
    head: u32, count: u32, reset: u32, levels: u32,
    bend_tip: f32, damp: f32, bend_root: f32, loose_at: f32,
    air: f32, time: f32, still: f32, ncaps: u32,
    nbody: u32, hold: f32, _pad: [u32; 2],
}

/// A collider fitted to her skin, bind space, carried by `bone`: a capsule
/// whose middle runs `half` along its first axis each way from its centre
/// `c`, its axes as long as its radius (a particle's [`PART_R`] included). With
/// `half` 0 it's an ellipsoid; with equal axes too, a ball. `half` is in radii.
#[derive(Clone, Copy, Debug)]
pub struct BodyShape { pub c: Vec3, pub axes: Mat3, pub half: f32, pub bone: u32 }

impl BodyShape {
    /// How far `p` is from its middle, in radii (1: on its surface).
    fn reach(&self, p: Vec3) -> f32 {
        let u = self.axes.inverse() * (p - self.c);
        (u - Vec3::X * u.x.clamp(-self.half, self.half)).length()
    }
}

/// A point of her skin, as a collider: bind position and normal, and the
/// bones carrying it (u16 pairs) and how much (unorm8x4).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshPt { pos: [f32; 4], nrm: [f32; 4], joints: [u32; 2], weights: u32, _pad: u32 }

struct Built {
    parts: Vec<Particle>,
    /// Her arms and body below the head as points ([`mesh_points`]).
    mesh: Vec<MeshPt>,
    /// Where each strand level starts in `parts`, and its end.
    levels: Vec<u32>,
    body: Vec<BodyShape>,
    /// Each style's name (its materials' name before " | ").
    styles: Vec<String>,
    /// Three u32 per vertex up to the last hair vertex: particle indices
    /// (u16 pairs) and weights (unorm8x4, all zero off the hair).
    bind: Vec<u32>,
    head: u32,
}

type Cell = (i32, i32, i32);
fn cell(p: Vec3, s: f32) -> Cell { ((p.x / s).floor() as i32, (p.y / s).floor() as i32, (p.z / s).floor() as i32) }
fn around(c: Cell, r: i32) -> impl Iterator<Item = Cell> {
    (-r..=r).flat_map(move |x| (-r..=r).flat_map(move |y| (-r..=r).map(move |z| (c.0 + x, c.1 + y, c.2 + z))))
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
pub fn body_shapes(c: &VChar) -> Vec<BodyShape> {
    let named = |n: &str| c.bones.iter().position(|b| b.name == n);
    let groups: Vec<Option<usize>> = BODY.iter().map(|(n, _, _)| named(n)).collect();
    // Each bone's group: its own, or its nearest ancestor's.
    let of: Vec<Option<usize>> = (0..c.bones.len()).map(|mut b| loop {
        if let Some(g) = groups.iter().position(|x| *x == Some(b)) { break Some(g); }
        let p = c.bones[b].parent;
        if p < 0 { break None; }
        b = p as usize;
    }).collect();
    let mut skin = vec![false; c.positions.len()];
    for s in &c.submeshes {
        if c.materials[s.material as usize].flags & MAT_SKIN != 0 {
            for &v in &c.indices[s.first as usize..(s.first + s.count) as usize] { skin[v as usize] = true; }
        }
    }
    let mut pts: Vec<Vec<Vec3>> = vec![Vec::new(); BODY.len()];
    for (v, pv) in c.vertices.iter().enumerate() {
        if !skin[v] { continue; }
        let (j, _) = pv.joints.iter().zip(pv.weights).max_by_key(|(_, w)| *w).unwrap();
        let Some(g) = of.get(*j as usize).copied().flatten() else { continue };
        // An arm's own skin only: its forearm and hand move on their own.
        if BODY[g].1 == Kind::Along && !c.bones[*j as usize].name.starts_with("upper_arm") { continue; }
        pts[g].push(Vec3::from(c.positions[v]));
    }
    let joint = |n: &str| named(n).map(|b| Vec3::new(c.bones[b].rest[12], c.bones[b].rest[13], c.bones[b].rest[14]));
    let all: Vec<Vec3> = (0..c.positions.len()).filter(|v| skin[*v]).map(|v| Vec3::from(c.positions[v])).collect();
    let mut shapes: Vec<BodyShape> = pts.iter().zip(&groups).zip(BODY).filter_map(|((p, bone), (name, kind, tall))| {
        let shape = if kind == Kind::Ridge {
            let arm = joint(&format!("upper_arm.bend{}", &name[name.len() - 2..]));
            joint("neck").zip(arm).and_then(|(a, b)| ridge(&all, a, b))
        } else if kind == Kind::Band {
            let (lo, top) = (bone.and_then(|b| joint(&c.bones[b].name))?, joint("neck")?);
            let wide = joint("upper_arm.bend.L")?.x.abs().min(joint("upper_arm.bend.R")?.x.abs());
            let band: Vec<Vec3> = all.iter().copied().filter(|q| q.y > lo.y && q.y < top.y && (q.x - top.x).abs() < wide).collect();
            fit(&band, Kind::Band, tall)
        } else { fit(p, kind, tall) };
        shape.zip(*bone).map(|((c, axes, half), bone)| BodyShape { c, axes, half, bone: bone as u32 })
    }).collect();
    // The round of each shoulder, which the long upper-arm shape's tapered
    // end misses: a ball through the arm's skin near the shoulder joint.
    for (k, (name, _, _)) in BODY.iter().enumerate() {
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

/// Her skin below the head, arms and hands included, down to the top of
/// her hips (the longest hair reaches her waist), as a point per
/// [`MESH_CELL`]: the vertex nearest each cell's middle, with the cell's
/// mean normal. The head keeps its own shape (its scalp hair grows from
/// under it).
fn mesh_points(c: &VChar) -> Vec<MeshPt> {
    let named = |n: &str| c.bones.iter().position(|b| b.name == n);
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
        if c.materials[s.material as usize].flags & MAT_SKIN == 0 { continue; }
        let idx = &c.indices[s.first as usize..(s.first + s.count) as usize];
        for t in idx.chunks(3) {
            let (a, b, d) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let n = (pos(b) - pos(a)).cross(pos(d) - pos(a));
            for v in [a, b, d] { nrm[v] += n; keep[v] = true; }
        }
    }
    let mut cells: HashMap<Cell, Vec<usize>> = HashMap::new();
    for (v, pv) in c.vertices.iter().enumerate() {
        if !keep[v] { continue; }
        let j = *pv.joints.iter().zip(pv.weights).max_by_key(|(_, w)| *w).unwrap().0 as usize;
        if j >= c.bones.len() || under(j, head) { continue; }
        if !(under(j, spine) || Some(j) == hip) { continue; }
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

fn build(c: &VChar) -> Option<Built> {
    let head = c.bones.iter().position(|b| b.name == "head")? as u32;
    let head_at = Vec3::new(c.bones[head as usize].rest[12], c.bones[head as usize].rest[13], c.bones[head as usize].rest[14]);
    let n = c.positions.len();
    let mut style = vec![u16::MAX; n];
    let mut styles: Vec<&str> = Vec::new();
    let mut body = vec![false; n];
    for s in &c.submeshes {
        let m = &c.materials[s.material as usize];
        let idx = &c.indices[s.first as usize..(s.first + s.count) as usize];
        if m.name.starts_with("Hair ") {
            let st = m.name.split(" | ").next().unwrap_or(&m.name);
            let id = match styles.iter().position(|x| *x == st) { Some(i) => i, None => { styles.push(st); styles.len() - 1 } } as u16;
            for &v in idx { style[v as usize] = id; }
        } else if m.flags & MAT_SKIN != 0 {
            for &v in idx { body[v as usize] = true; }
        }
    }
    let hair_end = style.iter().rposition(|s| *s != u16::MAX)? + 1;
    let pos = |v: usize| Vec3::from(c.positions[v]);

    // A particle per occupied cell of each style, at its vertices' centroid.
    let mut voxel = VOXEL;
    let (cells, keys, centroids) = loop {
        let mut cells: HashMap<(u16, Cell), u32> = HashMap::new();
        let mut keys = Vec::new();
        let mut acc: Vec<(Vec3, f32)> = Vec::new();
        for v in 0..hair_end {
            if style[v] == u16::MAX { continue; }
            let k = (style[v], cell(pos(v), voxel));
            let i = *cells.entry(k).or_insert_with(|| { keys.push(k); acc.push((Vec3::ZERO, 0.0)); (acc.len() - 1) as u32 });
            acc[i as usize].0 += pos(v);
            acc[i as usize].1 += 1.0;
        }
        if acc.len() < 65536 { break (cells, keys, acc.iter().map(|(s, k)| *s / *k).collect::<Vec<Vec3>>()); }
        voxel *= 1.5;
    };
    let np = centroids.len();

    // Roots: particles on head-skinned skin.
    let rc = ROOT_DIST;
    let mut grid: HashMap<Cell, Vec<u32>> = HashMap::new();
    for v in 0..n {
        if !body[v] { continue; }
        let pv = &c.vertices[v];
        let hw: f32 = pv.joints.iter().zip(pv.weights).filter(|(j, _)| **j as u32 == head).map(|(_, w)| w as f32 / 255.0).sum();
        if hw > 0.5 { grid.entry(cell(pos(v), rc)).or_default().push(v as u32); }
    }
    let root = |p: Vec3| around(cell(p, rc), 1).any(|k| grid.get(&k).into_iter().flatten().any(|&v| pos(v as usize).distance(p) < rc));

    // Ties to the (up to 26) neighbouring cells of the same style: the ways
    // a strand may run.
    let adj: Vec<Vec<(u32, f32)>> = keys.iter().enumerate().map(|(i, &(st, k))| {
        around(k, 1).filter(|&o| o != k).filter_map(|o| cells.get(&(st, o))).map(|&j| (j, centroids[i].distance(centroids[j as usize]))).collect()
    }).collect();

    // Shortest ways back to a root (micrometre steps); a piece of hair no
    // root reaches hangs from its particle nearest her head.
    let mut depth = vec![f32::INFINITY; np];
    let mut parent = vec![NONE; np];
    let mut level = vec![0u32; np];
    let mut heap = BinaryHeap::new();
    for i in 0..np {
        if root(centroids[i]) { depth[i] = 0.0; heap.push(Reverse((0u32, i as u32))); }
    }
    loop {
        while let Some(Reverse((d, i))) = heap.pop() {
            let d = d as f32 * 1e-6;
            if d > depth[i as usize] { continue; }
            if parent[i as usize] != NONE { level[i as usize] = level[parent[i as usize] as usize] + 1; }
            for &(j, l) in &adj[i as usize] {
                if d + l < depth[j as usize] {
                    depth[j as usize] = d + l;
                    parent[j as usize] = i;
                    heap.push(Reverse((((d + l) * 1e6) as u32, j)));
                }
            }
        }
        let Some(i) = (0..np).filter(|&i| depth[i].is_infinite()).min_by(|&a, &b| centroids[a].distance(head_at).total_cmp(&centroids[b].distance(head_at))) else { break };
        depth[i] = 0.0;
        heap.push(Reverse((0, i as u32)));
    }

    // Level by level, so a step can settle each strand from its root out.
    let mut order: Vec<u32> = (0..np as u32).collect();
    order.sort_by_key(|&i| level[i as usize]);
    let mut new = vec![0u32; np];
    for (k, &i) in order.iter().enumerate() { new[i as usize] = k as u32; }
    let nlev = level.iter().max().copied().unwrap_or(0) as usize + 1;
    let mut levels = vec![0u32; nlev + 1];
    for &l in &level { levels[l as usize + 1] += 1; }
    for k in 1..=nlev { levels[k] += levels[k - 1]; }

    let body = body_shapes(c);
    let parts: Vec<Particle> = order.iter().map(|&i| {
        let i = i as usize;
        let p = centroids[i];
        let mut keep = [0u32; 2];
        if parent[i] != NONE {
            for (k, sh) in body.iter().enumerate().take(MAX_BODY) {
                // Only the head (shape 0) may keep hair partly inside: its scalp hair grows from
                // under the ball. Every body shape pushes hair fully out, even hair whose rest
                // pose overlaps it, or that hair just stays sunk in her back and shoulders.
                let at = if k == 0 { sh.reach(p) } else { 1.0 };
                keep[k / 8] |= ((at.min(1.0) * 15.0).floor() as u32) << (4 * (k % 8));
            }
        }
        let par = if parent[i] == NONE { NONE } else { new[parent[i] as usize] };
        Particle { rest: [p.x, p.y, p.z, depth[i]], link: [par, keys[i].0 as u32, keep[0], keep[1]] }
    }).collect();

    // Each hair vertex to its nearest four particles of its own style.
    let mut bind = vec![0u32; hair_end * 3];
    for v in 0..hair_end {
        if style[v] == u16::MAX { continue; }
        let p = pos(v);
        let mut best = [(f32::MAX, 0u32); 4];
        for k in around(cell(p, voxel), 1) {
            let Some(&j) = cells.get(&(style[v], k)) else { continue };
            let d = p.distance(centroids[j as usize]);
            if d < best[3].0 {
                best[3] = (d, new[j as usize]);
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
        let w: Vec<f32> = best.iter().map(|(d, _)| if *d < f32::MAX { 1.0 / (d + 0.003).powi(2) } else { 0.0 }).collect();
        let sum: f32 = w.iter().sum();
        let mut q: [u8; 4] = std::array::from_fn(|i| (w[i] / sum * 255.0).round() as u8);
        q[0] = q[0].wrapping_add(255u8.wrapping_sub(q.iter().fold(0u8, |a, b| a.wrapping_add(*b))));
        bind[v * 3] = best[0].1 | best[1].1 << 16;
        bind[v * 3 + 1] = best[2].1 | best[3].1 << 16;
        bind[v * 3 + 2] = u32::from_le_bytes(q);
    }
    // Every particle keeps a particle's width out of her skin, even one whose rest pose is in it
    // (a clump of hair's middle, on her curved back): allowed in, it just stays sunk there.
    let mesh = mesh_points(c);
    let styles = styles.iter().map(|s| s.to_string()).collect();
    Some(Built { parts, levels, body, styles, bind, head, mesh })
}

struct Sim {
    count: u32,
    head: u32,
    levels: u32,
    nbody: u32,
    uni: wgpu::Buffer,
    caps: wgpu::Buffer,
    ncaps: Mutex<u32>,
    g0: wgpu::BindGroup,
    step: wgpu::ComputePipeline,
    /// Her skin as a collider ([`mesh_points`]): its bind group, the pass
    /// that carries its points to this frame, the one that pushes the hair
    /// out of it after each step, and how many points.
    g1: wgpu::BindGroup,
    mesh_skin: wgpu::ComputePipeline,
    mesh_push: wgpu::ComputePipeline,
    nmesh: u32,
    last: Mutex<Option<Instant>>,
    /// (bend_tip, damp, bend_root, loose_at), and [`HairSim::set_air`]'s.
    motion: Mutex<(f32, f32, f32, f32)>,
    air: Mutex<f32>,
    /// [`HairSim::set_friction`]'s, m/s.
    still: Mutex<f32>,
    /// [`HairSim::set_hold`]'s.
    hold: Mutex<f32>,
    /// Seconds simulated, for the air's gusts.
    time: Mutex<f32>,
    /// For [`HairSim::snapshot`]: the particle positions, each body shape's
    /// unit space to world (written every step), each particle's parent and
    /// each shape's middle's half length.
    x: wgpu::Buffer,
    shapes: wgpu::Buffer,
    parents: Vec<u32>,
    halves: Vec<f32>,
    /// Each particle's style, as a name.
    styles: Vec<String>,
}

/// Where the hair and her body's colliders are, world space
/// ([`HairSim::snapshot`]): for looking at how they meet.
pub struct HairSnapshot {
    pub points: Vec<Vec3>,
    /// Each point's parent ([`u32::MAX`]: a root).
    pub parents: Vec<u32>,
    /// Each point's hair style (its materials' name before " | ").
    pub styles: Vec<String>,
    /// Each shape's unit space (radius 1) to world, and its middle's half
    /// length along x, radii.
    pub shapes: Vec<(Mat4, f32)>,
}

pub struct HairSim {
    /// [`Built::bind`], for the vertex shader.
    pub bind: wgpu::Buffer,
    /// Each particle's offset from where the head carries it, world metres.
    pub disp: wgpu::Buffer,
    sim: Option<Sim>,
    /// Bytes on the GPU.
    pub bytes: u64,
}

impl HairSim {
    /// `scene` and `bones` are [`super::gpu::CharacterGpu`]'s: the model
    /// matrix first, then the skin matrices.
    pub fn new(device: &wgpu::Device, c: &VChar, scene: &wgpu::Buffer, bones: &wgpu::Buffer) -> Self {
        let mut bytes = 0u64;
        let mut buf = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            bytes += contents.len() as u64;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let st = wgpu::BufferUsages::STORAGE;
        let Some(b) = build(c) else {
            // No hair: nothing moves (one vertex's worth, weighted zero).
            let bind = buf("hair bind", bytemuck::cast_slice(&[0u32; 3]), st);
            let disp = buf("hair disp", &[0u8; 16], st);
            return HairSim { bind, disp, sim: None, bytes };
        };
        let np = b.parts.len();
        let zeros = vec![0u8; np * 16];
        let parts = buf("hair particles", bytemuck::cast_slice(&b.parts), st);
        let levels = buf("hair levels", bytemuck::cast_slice(&b.levels), st);
        // Four per shape: its axes (the first's w its middle's half length),
        // then its centre and its bone (bits).
        let mut body: Vec<[f32; 4]> = b.body.iter().flat_map(|k| {
            let (x, y, z) = (k.axes.x_axis, k.axes.y_axis, k.axes.z_axis);
            [[x.x, x.y, x.z, k.half], [y.x, y.y, y.z, 0.0], [z.x, z.y, z.z, 0.0], [k.c.x, k.c.y, k.c.z, f32::from_bits(k.bone)]]
        }).collect();
        if body.is_empty() { body.push([0.0; 4]); }
        let body = buf("hair body", bytemuck::cast_slice(&body), st);
        let state = buf("hair state", &vec![0u8; np * 32], st);
        let x = buf("hair x", &zeros, st | wgpu::BufferUsages::COPY_SRC);
        let shapes = buf("hair shapes", &vec![0u8; b.body.len().max(1) * 64], st | wgpu::BufferUsages::COPY_SRC);
        let disp = buf("hair disp", &zeros, st);
        let bind = buf("hair bind", bytemuck::cast_slice(&b.bind), st);
        let nlev = b.levels.len() as u32 - 1;
        let nbody = b.body.len() as u32;
        let u0 = SimU { head: b.head, count: np as u32, reset: 1, levels: nlev, bend_tip: BEND_TIP, damp: DAMP, bend_root: BEND_ROOT, loose_at: LOOSE_AT, air: 0.0, time: 0.0, still: 0.0, ncaps: 0, nbody, hold: 0.0, _pad: [0; 2] };
        let uni = buf("hair sim", bytemuck::bytes_of(&u0), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let caps = buf("hair caps", &vec![0u8; MAX_CAPS * 32], wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);

        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let sb = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let ub = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let l0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hair sim"),
            entries: &[e(0, sb(true)), e(1, sb(true)), e(2, sb(true)), e(3, ub), e(4, ub), e(5, sb(false)), e(6, sb(false)), e(7, sb(false)), e(8, ub), e(9, sb(true)), e(10, sb(false))],
        });
        fn res(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() } }
        let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hair sim"), layout: &l0,
            entries: &[
                res(0, &parts), res(1, &levels), res(2, bones),
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: scene, offset: 0, size: wgpu::BufferSize::new(64) }) },
                res(4, &uni), res(5, &state), res(6, &disp), res(7, &x), res(8, &caps), res(9, &body), res(10, &shapes),
            ],
        });
        // Her skin as a collider: its points, and where they are this frame
        // (two each: position, normal).
        let nmesh = b.mesh.len() as u32;
        let mut mesh = b.mesh.clone();
        if mesh.is_empty() { mesh.push(bytemuck::Zeroable::zeroed()); }
        let mesh = buf("hair mesh", bytemuck::cast_slice(&mesh), st);
        let mesh_at = buf("hair mesh at", &vec![0u8; mesh.size() as usize], st);
        // A group of its own: with group 0's eight that's ten storage buffers in a stage, over
        // the default limit of eight, which wgpu 22 checks per group (it takes the max, not the
        // sum). A wgpu that sums them needs the device to ask for more.
        let l1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hair mesh"),
            entries: &[e(0, sb(true)), e(1, sb(false))],
        });
        let g1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hair mesh"), layout: &l1,
            entries: &[res(0, &mesh), res(1, &mesh_at)],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hair sim"), source: wgpu::ShaderSource::Wgsl(include_str!("hair.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hair sim"), bind_group_layouts: &[&l0, &l1], push_constant_ranges: &[] });
        let pipe = |entry_point: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hair sim"), layout: Some(&layout), module: &shader, entry_point, compilation_options: Default::default(), cache: None,
        });
        let (step, mesh_skin, mesh_push) = (pipe("cs_step"), pipe("cs_mesh_skin"), pipe("cs_mesh"));
        let sim = Sim {
            count: np as u32, head: b.head, levels: nlev, nbody, uni, caps, ncaps: Mutex::new(0), g0, step, last: Mutex::new(None),
            g1, mesh_skin, mesh_push, nmesh,
            motion: Mutex::new((BEND_TIP, DAMP, BEND_ROOT, LOOSE_AT)), air: Mutex::new(0.0), still: Mutex::new(0.0), hold: Mutex::new(0.0), time: Mutex::new(0.0),
            x, shapes, parents: b.parts.iter().map(|p| p.link[0]).collect(), halves: b.body.iter().map(|k| k.half).collect(),
            styles: b.parts.iter().map(|p| b.styles[p.link[1] as usize].clone()).collect(),
        };
        HairSim { bind, disp, sim: Some(sim), bytes }
    }

    /// How the hair moves: how far each link bends back toward its rest
    /// angle per 60 Hz step at the hair's loosest (`bend_tip`; near 0 hangs
    /// free under gravity) and at the roots (`bend_root`; 1 holds the hair's
    /// shape there like gel), the momentum kept per step (higher swings for
    /// longer), and how far along the hair from the scalp (metres) the bend
    /// eases from root to loosest. Defaults 0.02, 0.95, 0.5 and 0.12.
    pub fn set_motion(&self, bend_tip: f32, damp: f32, bend_root: f32, loose_at: f32) {
        if let Some(s) = &self.sim { *s.motion.lock().unwrap() = (bend_tip.clamp(0.0, 1.0), damp.clamp(0.0, 0.999), bend_root.clamp(0.0, 1.0), loose_at.max(0.005)); }
    }

    /// How much of gravity the hair's rest shape already hangs under, so
    /// doesn't sag further: 0 (the default) all of it pulls, 1 only the
    /// head's tilt from upright does.
    pub fn set_hold(&self, hold: f32) {
        if let Some(s) = &self.sim { *s.hold.lock().unwrap() = hold.clamp(0.0, 1.0); }
    }

    /// Moving air through the hair: slow gusts, this strong (m/s^2) at its
    /// loosest and nothing at the roots. Default 0, still.
    pub fn set_air(&self, air: f32) {
        if let Some(s) = &self.sim { *s.air.lock().unwrap() = air.max(0.0); }
    }

    /// Hair-on-hair friction: hair swinging slower than `still` (m/s)
    /// against her head stops, so small head moves carry it without a
    /// wobble; twice that and faster swings freely. Default 0, none.
    pub fn set_friction(&self, still: f32) {
        if let Some(s) = &self.sim { *s.still.lock().unwrap() = still.max(0.0); }
    }

    /// Capsules the hair keeps out of from the next step on, world space:
    /// each end and the radius, metres (her hands and forearms, so a hand
    /// through her hair pushes it aside). Past [`MAX_CAPS`] are dropped;
    /// none, the default, for none. Her body's own are built in.
    pub fn set_colliders(&self, queue: &wgpu::Queue, caps: &[(Vec3, Vec3, f32)]) {
        let Some(s) = &self.sim else { return };
        let n = caps.len().min(MAX_CAPS);
        let data: Vec<[f32; 4]> = caps[..n].iter().flat_map(|(a, b, r)| [[a.x, a.y, a.z, *r], [b.x, b.y, b.z, 0.0]]).collect();
        if n > 0 { queue.write_buffer(&s.caps, 0, bytemuck::cast_slice(&data)); }
        *s.ncaps.lock().unwrap() = n as u32;
    }

    /// Reads back where the hair and her colliders are now (waits for the
    /// GPU; for testing).
    pub fn snapshot(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<HairSnapshot> {
        let s = self.sim.as_ref()?;
        let read = |b: &wgpu::Buffer| -> Vec<f32> {
            let tmp = device.create_buffer(&wgpu::BufferDescriptor { label: Some("hair snapshot"), size: b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(b, 0, &tmp, 0, b.size());
            queue.submit([enc.finish()]);
            tmp.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            let v = bytemuck::cast_slice::<u8, f32>(&tmp.slice(..).get_mapped_range()).to_vec();
            v
        };
        let x = read(&s.x);
        let m = read(&s.shapes);
        Some(HairSnapshot {
            points: x.chunks(4).map(|p| Vec3::new(p[0], p[1], p[2])).collect(),
            parents: s.parents.clone(),
            styles: s.styles.clone(),
            shapes: s.halves.iter().enumerate().map(|(k, h)| (Mat4::from_cols_slice(&m[k * 16..k * 16 + 16]), *h)).collect(),
        })
    }

    /// Particles simulated (0 for none).
    pub fn particles(&self) -> u32 { self.sim.as_ref().map_or(0, |s| s.count) }

    /// Step the hair to now: `dt` seconds since the last call, or `None` for
    /// the wall clock's. The first call, and any after a gap over a quarter
    /// second, starts it at rest. Encode after this frame's
    /// [`super::gpu::CharacterGpu::upload`] (it reads its bones) and before drawing.
    pub fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, dt: Option<f32>) {
        let Some(s) = &self.sim else { return };
        let now = Instant::now();
        let since = s.last.lock().unwrap().replace(now).map(|t| (now - t).as_secs_f32());
        let dt = dt.or(since);
        let reset = dt.is_none_or(|d| d > 0.25);
        let steps = if reset { 1 } else { ((dt.unwrap_or(0.0) * 60.0).round() as u32).clamp(1, MAX_STEPS) };
        let (bend_tip, damp, bend_root, loose_at) = *s.motion.lock().unwrap();
        let air = *s.air.lock().unwrap();
        let still = *s.still.lock().unwrap();
        let hold = *s.hold.lock().unwrap();
        let ncaps = *s.ncaps.lock().unwrap();
        let time = { let mut t = s.time.lock().unwrap(); *t = (*t + steps as f32 / 60.0) % 3600.0; *t };
        queue.write_buffer(&s.uni, 0, bytemuck::bytes_of(&SimU {
            head: s.head, count: s.count, reset: reset as u32, levels: s.levels, bend_tip, damp, bend_root, loose_at,
            air, time, still: still / 60.0, ncaps, nbody: s.nbody, hold, _pad: [0; 2],
        }));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hair sim"), timestamp_writes: None });
        pass.set_bind_group(0, &s.g0, &[]);
        pass.set_bind_group(1, &s.g1, &[]);
        if s.nmesh > 0 {
            pass.set_pipeline(&s.mesh_skin);
            pass.dispatch_workgroups(s.nmesh.div_ceil(64), 1, 1);
        }
        // A step is one workgroup, settling the strands level by level; then
        // her skin pushes out what got into her, all over the GPU at once.
        for _ in 0..steps {
            pass.set_pipeline(&s.step);
            pass.dispatch_workgroups(1, 1, 1);
            if s.nmesh > 0 {
                pass.set_pipeline(&s.mesh_push);
                pass.dispatch_workgroups(s.count.div_ceil(64), 1, 1);
            }
        }
    }
}
