//! Lays a character's hairstyles out as strands of particles: one per
//! occupied voxel, linked back toward whichever scalp particle (root) it's
//! shortest to reach through the hair, plus the colliders ([`body_shapes`])
//! and skin point cloud ([`mesh_points`]) the sim keeps the hair out of.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use glam::Vec3;

use crate::character::format::{MAT_SKIN, VChar};

use super::body_shapes;
use super::colliders::{mesh_points, BodyShape, MeshPt};
use super::{around, cell, Cell, VOXEL};

/// A particle this close to head-skinned skin is a root, held to the head.
const ROOT_DIST: f32 = 0.015;
/// Body shapes at most (four bits each in a particle's `link.zw`).
const MAX_BODY: usize = 16;
/// No parent: a root.
const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Particle {
    /// xyz rest (bind) position, w its distance along the hair from the
    /// scalp, metres (0: a root).
    pub(super) rest: [f32; 4],
    /// x the particle it hangs from ([`NONE`]: a root), y its style (an index
    /// into [`Built::styles`]), z and w how
    /// close to each body shape's middle it may go: four bits a shape (shape
    /// k in word z + k / 8, bits 4 * (k % 8)), fifteenths of its radius. A
    /// particle resting partly inside the head keeps that depth and goes no
    /// deeper; every other shape keeps it fully out (15); a root ignores them (0).
    pub(super) link: [u32; 4],
}

pub(super) struct Built {
    pub(super) parts: Vec<Particle>,
    /// Her arms and body below the head as points ([`mesh_points`]).
    pub(super) mesh: Vec<MeshPt>,
    /// Where each strand level starts in `parts`, and its end.
    pub(super) levels: Vec<u32>,
    pub(super) body: Vec<BodyShape>,
    /// Each style's name (its materials' name before " | ").
    pub(super) styles: Vec<String>,
    /// Three u32 per vertex up to the last hair vertex: particle indices
    /// (u16 pairs) and weights (unorm8x4, all zero off the hair).
    pub(super) bind: Vec<u32>,
    pub(super) head: u32,
}

pub(super) fn build(c: &VChar) -> Option<Built> {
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
