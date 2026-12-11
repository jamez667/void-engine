//! Hair that moves: a lattice of particles through each hairstyle, stepped
//! on the GPU (hair.wgsl), that the vertex shader moves her hair by.
//!
//! Her hair is cards skinned rigidly to the head bone, so on its own it turns
//! with her head like a helmet. Here each style (its `Hair <Style> | ...`
//! materials) is cut into [`VOXEL`] cells, a particle at each cell's centroid
//! tied to its neighbours at their rest distances. Every 60 Hz step a particle
//! keeps its momentum and is pulled back toward where the head carries its
//! rest position: fully at the roots (cells on the scalp), less and less
//! further along the hair (by distance along it from the scalp, so hair lying
//! on her shoulders is still loose): that's the lag and the sway. Gravity
//! acts only by how far the head's tilted from the rest pose, whose drape
//! already has it. Each particle stays on its side of the body surface
//! nearest it at rest, skinned with the body, so swinging hair doesn't sink
//! into her neck or chest and her breathing lifts what lies on it. Each hair
//! vertex follows its nearest four particles.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;
use std::time::Instant;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::format::{VChar, MAT_SKIN};

/// Lattice cell, metres (grown if a character would need over 65535 particles).
const VOXEL: f32 = 0.025;
/// A particle this close to head-skinned skin is a root, held to the head.
const ROOT_DIST: f32 = 0.015;
/// How far from a particle the body surface it keeps out of may be.
const BODY_REACH: f32 = 0.06;
/// How close to that surface a particle may come (if it rests further out).
const BODY_GAP: f32 = 0.003;
/// Resting closer than this, a particle keeps its rest distance, so hair
/// lying on her rides her chest as she breathes.
const RIDE: f32 = 0.015;
/// The pull back to rest per 60 Hz step at the hair's loosest, and the
/// momentum kept per step, unless [`HairSim::set_motion`] says otherwise:
/// these settle quickly, swaying a little.
const K_TIP: f32 = 0.08;
const DAMP: f32 = 0.9;
/// How much a tie resists being pushed shorter than its rest length (1: as
/// much as stretching, the block of hair stiff; low lets it bend and bunch).
const SLACK: f32 = 1.0;
/// How far along the hair from the scalp (metres) the pull eases from 1 at
/// the roots to the loosest, unless [`HairSim::set_motion`] says otherwise.
const LOOSE_AT: f32 = 0.2;
/// Steps at most per frame (a slow frame runs several), and the passes over
/// the neighbour ties per step (even, so the result lands back in `a`).
const MAX_STEPS: u32 = 4;
/// Capsules [`HairSim::set_colliders`] takes at most.
pub const MAX_CAPS: usize = 64;
const ITERS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Particle {
    /// xyz rest (bind) position, w its distance along the hair from the
    /// scalp, metres (0: a root).
    rest: [f32; 4],
    /// xyz the nearest body point (bind; the sim reads it morphed, from its
    /// vertex), w how close to it the particle may come along its normal
    /// (below -1: none near).
    body: [f32; 4],
    /// xyz that point's normal (bind), w its vertex index (as bits).
    bnrm: [f32; 4],
    /// That point's joints (u16 pairs) and weights (unorm8x4); w the
    /// particle's neighbours, `first << 5 | count`.
    bskin: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimU { head: u32, count: u32, reset: u32, _pad: u32, k_tip: f32, damp: f32, slack: f32, loose_at: f32, air: f32, time: f32, still: f32, ncaps: u32 }

struct Built {
    parts: Vec<Particle>,
    /// (particle, rest length bits).
    nbrs: Vec<[u32; 2]>,
    /// Three u32 per vertex up to the last hair vertex: particle indices
    /// (u16 pairs) and weights (unorm8x4, all zero off the hair).
    bind: Vec<u32>,
    head: u32,
}

fn oct(e: [i16; 2]) -> Vec3 {
    let (x, y) = ((e[0] as f32 / 32767.0).max(-1.0), (e[1] as f32 / 32767.0).max(-1.0));
    let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
    let t = (-n.z).max(0.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    n.normalize()
}

type Cell = (i32, i32, i32);
fn cell(p: Vec3, s: f32) -> Cell { ((p.x / s).floor() as i32, (p.y / s).floor() as i32, (p.z / s).floor() as i32) }
fn around(c: Cell, r: i32) -> impl Iterator<Item = Cell> {
    (-r..=r).flat_map(move |x| (-r..=r).flat_map(move |y| (-r..=r).map(move |z| (c.0 + x, c.1 + y, c.2 + z))))
}

fn build(c: &VChar) -> Option<Built> {
    let head = c.bones.iter().position(|b| b.name == "head")? as u32;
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

    // The body's skin near the hair, for roots and what to keep out of.
    let (lo, hi) = centroids.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), p| (a.min(*p), b.max(*p)));
    let (lo, hi) = (lo - Vec3::splat(BODY_REACH + voxel), hi + Vec3::splat(BODY_REACH + voxel));
    let bc = BODY_REACH / 2.0;
    let mut grid: HashMap<Cell, Vec<u32>> = HashMap::new();
    for v in 0..n {
        let p = pos(v);
        if body[v] && p.cmpge(lo).all() && p.cmple(hi).all() { grid.entry(cell(p, bc)).or_default().push(v as u32); }
    }
    let near: Vec<Option<(u32, f32)>> = centroids.iter().map(|&p| {
        let mut best: Option<(u32, f32)> = None;
        for k in around(cell(p, bc), 2) {
            for &v in grid.get(&k).into_iter().flatten() {
                let d = pos(v as usize).distance(p);
                if d < BODY_REACH && best.is_none_or(|(_, b)| d < b) { best = Some((v, d)); }
            }
        }
        best
    }).collect();
    let head_w = |v: usize| {
        let pv = &c.vertices[v];
        pv.joints.iter().zip(pv.weights).filter(|(j, _)| **j as u32 == head).map(|(_, w)| w as f32 / 255.0).sum::<f32>()
    };

    // Ties to the (up to 26) neighbouring cells of the same style.
    let adj: Vec<Vec<(u32, f32)>> = keys.iter().enumerate().map(|(i, &(st, k))| {
        around(k, 1).filter(|&o| o != k).filter_map(|o| cells.get(&(st, o))).map(|&j| (j, centroids[i].distance(centroids[j as usize]))).collect()
    }).collect();

    // Distance along the hair from the nearest root (micrometre steps).
    let mut depth = vec![f32::INFINITY; np];
    let mut heap = BinaryHeap::new();
    for i in 0..np {
        if let Some((v, d)) = near[i] {
            if d < ROOT_DIST && head_w(v as usize) > 0.5 { depth[i] = 0.0; heap.push(Reverse((0u32, i as u32))); }
        }
    }
    while let Some(Reverse((d, i))) = heap.pop() {
        let d = d as f32 * 1e-6;
        if d > depth[i as usize] { continue; }
        for &(j, l) in &adj[i as usize] {
            if d + l < depth[j as usize] { depth[j as usize] = d + l; heap.push(Reverse((((d + l) * 1e6) as u32, j))); }
        }
    }

    let mut parts = Vec::with_capacity(np);
    let mut nbrs = Vec::new();
    for i in 0..np {
        // Out of reach of any root: as loose as hair gets.
        let k = if depth[i] < 0.004 { 0.0 } else { depth[i].min(10.0) };
        let p = centroids[i];
        let (bp, bn, bs) = match near[i] {
            Some((v, _)) => {
                let b = pos(v as usize);
                let pv = &c.vertices[v as usize];
                let nn = oct(pv.normal);
                let h = (p - b).dot(nn);
                let gap = if h < RIDE { h } else { BODY_GAP };
                ([b.x, b.y, b.z, gap], [nn.x, nn.y, nn.z, f32::from_bits(v)],
                 [pv.joints[0] as u32 | (pv.joints[1] as u32) << 16, pv.joints[2] as u32 | (pv.joints[3] as u32) << 16, u32::from_le_bytes(pv.weights)])
            }
            None => ([0.0, 0.0, 0.0, -2.0], [0.0; 4], [0; 3]),
        };
        let first = nbrs.len() as u32;
        nbrs.extend(adj[i].iter().map(|&(j, l)| [j, l.to_bits()]));
        parts.push(Particle { rest: [p.x, p.y, p.z, k], body: bp, bnrm: bn, bskin: [bs[0], bs[1], bs[2], first << 5 | adj[i].len() as u32] });
    }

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
                best[3] = (d, j);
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
    Some(Built { parts, nbrs, bind, head })
}

struct Sim {
    count: u32,
    head: u32,
    uni: wgpu::Buffer,
    caps: wgpu::Buffer,
    ncaps: Mutex<u32>,
    g0: wgpu::BindGroup,
    /// Group 1 reading `a` writing `b`, and the other way.
    ab: wgpu::BindGroup,
    ba: wgpu::BindGroup,
    predict: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    last: Mutex<Option<Instant>>,
    /// (k_tip, damp, slack, loose_at), and [`HairSim::set_air`]'s.
    motion: Mutex<(f32, f32, f32, f32)>,
    air: Mutex<f32>,
    /// [`HairSim::set_friction`]'s, m/s.
    still: Mutex<f32>,
    /// Seconds simulated, for the air's gusts.
    time: Mutex<f32>,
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
    pub fn new(device: &wgpu::Device, c: &VChar, scene: &wgpu::Buffer, bones: &wgpu::Buffer, pos: &wgpu::Buffer) -> Self {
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
        let nbrs = if b.nbrs.is_empty() { vec![[0u32; 2]] } else { b.nbrs };
        let nbrs = buf("hair ties", bytemuck::cast_slice(&nbrs), st);
        let state = buf("hair state", &vec![0u8; np * 32], st);
        let a = buf("hair a", &zeros, st);
        let bb = buf("hair b", &zeros, st);
        let disp = buf("hair disp", &zeros, st);
        let bind = buf("hair bind", bytemuck::cast_slice(&b.bind), st);
        let uni = buf("hair sim", bytemuck::bytes_of(&SimU { head: b.head, count: np as u32, reset: 1, _pad: 0, k_tip: K_TIP, damp: DAMP, slack: SLACK, loose_at: LOOSE_AT, air: 0.0, time: 0.0, still: 0.0, ncaps: 0 }), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);

        let caps = buf("hair caps", &vec![0u8; MAX_CAPS * 32], wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let sb = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let ub = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let l0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hair sim"),
            entries: &[e(0, sb(true)), e(1, sb(true)), e(2, sb(true)), e(3, ub), e(4, ub), e(5, sb(false)), e(6, sb(false)), e(7, sb(true)), e(8, ub)],
        });
        let l1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hair sim io"), entries: &[e(0, sb(true)), e(1, sb(false))] });
        let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hair sim"), layout: &l0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: parts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: nbrs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: scene, offset: 0, size: wgpu::BufferSize::new(64) }) },
                wgpu::BindGroupEntry { binding: 4, resource: uni.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: pos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: caps.as_entire_binding() },
            ],
        });
        let io = |i: &wgpu::Buffer, o: &wgpu::Buffer| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hair sim io"), layout: &l1,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: i.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: o.as_entire_binding() }],
        });
        let (ab, ba) = (io(&a, &bb), io(&bb, &a));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hair sim"), source: wgpu::ShaderSource::Wgsl(include_str!("hair.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hair sim"), bind_group_layouts: &[&l0, &l1], push_constant_ranges: &[] });
        let pipe = |entry_point| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hair sim"), layout: Some(&layout), module: &shader, entry_point, compilation_options: Default::default(), cache: None,
        });
        let sim = Sim { count: np as u32, head: b.head, uni, caps, ncaps: Mutex::new(0), g0, ab, ba, predict: pipe("cs_predict"), solve: pipe("cs_solve"), last: Mutex::new(None), motion: Mutex::new((K_TIP, DAMP, SLACK, LOOSE_AT)), air: Mutex::new(0.0), still: Mutex::new(0.0), time: Mutex::new(0.0) };
        HairSim { bind, disp, sim: Some(sim), bytes }
    }

    /// How the hair moves: the pull back to rest per 60 Hz step at its
    /// loosest (lower swings slower and further; about 0.01 is a pendulum
    /// of hair a foot long) and the momentum kept per step (higher swings
    /// for longer), and how much it resists bunching up (`slack`: 1 as much
    /// as stretching, which holds the hair stiff as a block; low lets it
    /// bend like hair), and how far along the hair from the scalp (metres)
    /// the pull eases to `k_tip` (shorter frees more of it). Defaults 0.08,
    /// 0.9, 1 and 0.2.
    pub fn set_motion(&self, k_tip: f32, damp: f32, slack: f32, loose_at: f32) {
        if let Some(s) = &self.sim { *s.motion.lock().unwrap() = (k_tip.clamp(0.0, 1.0), damp.clamp(0.0, 0.999), slack.clamp(0.0, 1.0), loose_at.max(0.005)); }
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
    /// none, the default, for none.
    pub fn set_colliders(&self, queue: &wgpu::Queue, caps: &[(Vec3, Vec3, f32)]) {
        let Some(s) = &self.sim else { return };
        let n = caps.len().min(MAX_CAPS);
        let data: Vec<[f32; 4]> = caps[..n].iter().flat_map(|(a, b, r)| [[a.x, a.y, a.z, *r], [b.x, b.y, b.z, 0.0]]).collect();
        if n > 0 { queue.write_buffer(&s.caps, 0, bytemuck::cast_slice(&data)); }
        *s.ncaps.lock().unwrap() = n as u32;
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
        let (k_tip, damp, slack, loose_at) = *s.motion.lock().unwrap();
        let air = *s.air.lock().unwrap();
        let still = *s.still.lock().unwrap();
        let ncaps = *s.ncaps.lock().unwrap();
        let time = { let mut t = s.time.lock().unwrap(); *t = (*t + steps as f32 / 60.0) % 3600.0; *t };
        queue.write_buffer(&s.uni, 0, bytemuck::bytes_of(&SimU { head: s.head, count: s.count, reset: reset as u32, _pad: 0, k_tip, damp, slack, loose_at, air, time, still: still / 60.0, ncaps }));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hair sim"), timestamp_writes: None });
        let wg = s.count.div_ceil(64);
        pass.set_bind_group(0, &s.g0, &[]);
        for _ in 0..steps {
            pass.set_pipeline(&s.predict);
            pass.set_bind_group(1, &s.ba, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
            pass.set_pipeline(&s.solve);
            for k in 0..ITERS {
                pass.set_bind_group(1, if k % 2 == 0 { &s.ab } else { &s.ba }, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
    }
}
