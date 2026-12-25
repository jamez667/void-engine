//! Stepping the cloth on the GPU each frame: [`ClothSim`] owns the compute
//! pipelines and buffers built from [`super::build::build`]'s particles, and
//! [`ClothSim::encode`] runs them.

use std::sync::Mutex;
use std::time::Instant;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::build::{Built, BEND};
use crate::character::hair_sim::{BodyShape, MeshPt};

/// Momentum kept per step, and how far each solve moves a stretch and a
/// bend edge back toward its length.
/// How a fabric moves: each a share kept (or how hard pulled) per 60 Hz step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fabric {
    /// Its swing kept.
    pub damp: f32,
    /// Its swing across the cloth kept on top of that (air: what holds a
    /// flat sheet up and lets one edge on fall).
    pub air: f32,
    /// Its speed kept while touching a box or the floor (friction).
    pub grip: f32,
    /// How hard its edges pull back to their lengths, each solve (1: all
    /// the way).
    pub stretch: f32,
    /// How much of a bend it straightens out a step (however many solves
    /// that takes: a share per solve would stiffen it with every substep).
    pub bend: f32,
}

impl Fabric {
    /// Light and soft, a little give and some cling: tuned live on her
    /// Dancing Dress skirt in memosy's viewer.
    pub const NYLON: Fabric = Fabric { damp: 0.87, air: 0.88, grip: 0.52, stretch: 0.73, bend: 0.2 };
}

impl Default for Fabric {
    fn default() -> Self { Fabric::NYLON }
}
/// Substeps a 60 Hz step: many short steps hold the cloth's lengths far
/// better than as many solves in one long one ("small steps").
const SUB: u32 = 16;
/// Solves a substep (even: each reads one buffer and writes the other, so an
/// even count ends where the substep began).
const ITERS: u32 = 2;
/// How many times over the shown cloth is smoothed, past the first (each
/// twice: there and back), its offsets averaged two rings round each time.
const SMOOTH: u32 = 1;
/// How many times over the shown turns are smoothed (each twice, there and
/// back), averaged two rings round each time.
const TURN_SMOOTH: u32 = 3;
/// Steps at most per frame (a slow frame runs several).
const MAX_STEPS: u32 = 4;
/// How far off her skin the cloth is kept, until [`ClothSim::set_skin_gap`].
pub const SKIN_GAP: f32 = 0.015;
/// Each substep's uniforms sit this far apart (a dynamic offset).
const UNI_STRIDE: u64 = 256;
/// How close two bits of cloth may come (self-collision), in voxels.
const THICK: f32 = 0.8;
/// Capsules and boxes [`ClothSim::set_colliders`] takes at most (cloth.wgsl's `Coll`).
pub const MAX_CAPS: usize = 16;
pub const MAX_BOXES: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimU {
    count: u32, base: u32, reset: u32, nbody: u32,
    ncaps: u32, nboxes: u32, worn: [u32; 2],
    fresh: [u32; 2], damp: f32, stretch: f32,
    bend: f32, floor: f32, has_floor: u32, nhash: u32,
    frac: f32, grav: f32, grip: f32, thick: f32,
    air: f32, grab: u32, mesh_on: u32, mhash: u32,
    grab_at: [f32; 4],
    skin_gap: f32, _pad: [u32; 3],
}

struct Colliders { caps: u32, boxes: u32, floor: Option<f32> }

/// Where the cloth is, world space ([`ClothSim::snapshot`]): for looking at
/// how it hangs.
pub struct ClothSnapshot {
    pub points: Vec<Vec3>,
    /// Where each point's skin carries it.
    pub targets: Vec<Vec3>,
    /// Each point pinned (on her skin, moving with it exactly).
    pub pinned: Vec<bool>,
    /// Each point's edges' other ends, and their rest lengths (stretch only).
    pub edges: Vec<Vec<(u32, f32)>>,
    /// Each point's garment.
    pub garments: Vec<u32>,
}

pub struct ClothSim {
    count: u32,
    base: u32,
    nbody: u32,
    /// Her body's shapes it keeps out of (bind space, carried by their bones).
    body_shapes: Vec<BodyShape>,
    /// Her skin as a collider: its points, their bind group, and its passes.
    mesh: Vec<MeshPt>,
    gm: wgpu::BindGroup,
    mesh_clear: wgpu::ComputePipeline,
    mesh_skin: wgpu::ComputePipeline,
    mhash: u32,
    mesh_push: wgpu::ComputePipeline,
    /// [`ClothSim::set_body`]: the body shapes, her skin, and how far off her skin.
    use_body: Mutex<(bool, bool)>,
    skin_gap: Mutex<f32>,
    /// Self-collision's hash table: its cells, and how close cloth may come (bind space).
    nhash: u32,
    thick: f32,
    uni: wgpu::Buffer,
    coll: wgpu::Buffer,
    colliders: Mutex<Colliders>,
    grab: Mutex<Option<(u32, Vec3)>>,
    fabric: Mutex<Fabric>,
    /// Solve reads one of the two positions and writes the other: group A
    /// first, B second.
    ga: wgpu::BindGroup,
    gb: wgpu::BindGroup,
    clear: wgpu::ComputePipeline,
    target: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    smooth: [wgpu::ComputePipeline; 3],
    show: wgpu::ComputePipeline,
    turns: [wgpu::ComputePipeline; 2],
    rest: wgpu::ComputePipeline,
    /// [`ClothSim::set_off`].
    off: Mutex<bool>,
    /// Each garment's `Sim` materials, and which were worn last step.
    garments: Vec<Vec<u32>>,
    worn: Mutex<Option<[u32; 2]>>,
    last: Mutex<Option<Instant>>,
    owed: Mutex<f32>,
    /// For [`ClothSim::snapshot`].
    x: wgpu::Buffer,
    state: wgpu::Buffer,
    pinned: Vec<bool>,
    edges: Vec<Vec<(u32, f32)>>,
    part_garment: Vec<u32>,
    /// Bytes on the GPU.
    pub bytes: u64,
}

impl ClothSim {
    /// `b` is [`super::plan`]'s cloth; `scene` and `bones` are
    /// [`crate::character::gpu::CharacterGpu`]'s. Each step writes particle
    /// `i`'s offset to `disp[base + i]` ([`crate::character::swing`]).
    pub(crate) fn new(device: &wgpu::Device, b: Built, scene: &wgpu::Buffer, bones: &wgpu::Buffer, disp: &wgpu::Buffer, base: u32) -> Self {
        let mut bytes = 0u64;
        let mut buf = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            bytes += contents.len() as u64;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let st = wgpu::BufferUsages::STORAGE;
        let np = b.parts.len();
        let parts = buf("cloth particles", bytemuck::cast_slice(&b.parts), st);
        let mut edges = b.edges.clone();
        if edges.is_empty() { edges.push([0; 2]); }
        let edge_buf = buf("cloth edges", bytemuck::cast_slice(&edges), st);
        let mut body: Vec<[f32; 4]> = b.body.iter().flat_map(|k| {
            let (x, y, z) = (k.axes.x_axis, k.axes.y_axis, k.axes.z_axis);
            [[x.x, x.y, x.z, k.half], [y.x, y.y, y.z, 0.0], [z.x, z.y, z.z, 0.0], [k.c.x, k.c.y, k.c.z, f32::from_bits(k.bone)]]
        }).collect();
        let nbody = b.body.len().min(16) as u32;
        if body.is_empty() { body.push([0.0; 4]); }
        let body = buf("cloth body", bytemuck::cast_slice(&body), st);
        let state = buf("cloth state", &vec![0u8; np * 32], st | wgpu::BufferUsages::COPY_SRC);
        let xa = buf("cloth x", &vec![0u8; np * 16], st | wgpu::BufferUsages::COPY_SRC);
        let xb = buf("cloth y", &vec![0u8; np * 16], st);
        let uni = buf("cloth sim", &vec![0u8; (MAX_STEPS * SUB) as usize * UNI_STRIDE as usize], wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let coll = buf("cloth colliders", &[0u8; 64 * 16], wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        // Each hash cell's first particle, then each particle's next in its cell.
        let nhash = (np as u32 * 2).next_power_of_two();
        // Then the same for her skin's points (a hash of their own, `cs_mesh_skin`).
        let nmesh = b.mesh.len().max(1);
        let mhash = (nmesh as u32 * 2).next_power_of_two();
        let grid = buf("cloth grid", &vec![0u8; (nhash as usize + np + mhash as usize + nmesh) * 4], st);

        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let sb = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let ub = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sub_u = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloth sim"),
            entries: &[e(0, sb(true)), e(1, sb(true)), e(2, sb(true)), e(3, ub), e(4, sub_u), e(5, sb(false)), e(6, sb(false)), e(7, sb(false)), e(8, sb(false)), e(9, sb(true)), e(10, ub), e(11, sb(false))],
        });
        fn res(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() } }
        let group = |x: &wgpu::Buffer, y: &wgpu::Buffer| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloth sim"), layout: &layout,
            entries: &[
                res(0, &parts), res(1, &edge_buf), res(2, bones),
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: scene, offset: 0, size: wgpu::BufferSize::new(64) }) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &uni, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<SimU>() as u64) }) },
                res(5, &state), res(6, x), res(7, y), res(8, disp), res(9, &body), res(10, &coll), res(11, &grid),
            ],
        });
        let (ga, gb) = (group(&xa, &xb), group(&xb, &xa));
        // Her skin's points, and where they are this frame (two each: position, normal).
        let mut mesh = b.mesh.clone();
        if mesh.is_empty() { mesh.push(bytemuck::Zeroable::zeroed()); }
        let mesh_buf = buf("cloth mesh", bytemuck::cast_slice(&mesh), st);
        let mesh_at = buf("cloth mesh at", &vec![0u8; mesh_buf.size() as usize], st);
        let lm = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloth mesh"), entries: &[e(0, sb(true)), e(1, sb(false))] });
        let gm = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cloth mesh"), layout: &lm, entries: &[res(0, &mesh_buf), res(1, &mesh_at)] });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cloth sim"), source: wgpu::ShaderSource::Wgsl(include_str!("../cloth.wgsl").into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cloth sim"), bind_group_layouts: &[&layout, &lm], push_constant_ranges: &[] });
        let pipe = |entry_point: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cloth sim"), layout: Some(&pl), module: &shader, entry_point, compilation_options: Default::default(), cache: None,
        });
        let edges_of = b.parts.iter().map(|p| b.edges[p.e0 as usize..(p.e0 + p.en) as usize].iter()
            .filter(|e| e[0] & BEND == 0).map(|e| (e[0], f32::from_bits(e[1]))).collect()).collect();
        ClothSim {
            count: np as u32, base, nbody, body_shapes: b.body[..nbody as usize].to_vec(), mesh: b.mesh, gm, mesh_clear: pipe("cs_mesh_clear"), mesh_skin: pipe("cs_mesh_skin"), mesh_push: pipe("cs_mesh"), mhash, use_body: Mutex::new((false, true)), skin_gap: Mutex::new(SKIN_GAP), nhash, thick: b.voxel * THICK, uni, coll, colliders: Mutex::new(Colliders { caps: 0, boxes: 0, floor: None }), grab: Mutex::new(None), fabric: Mutex::new(Fabric::default()),
            ga, gb, clear: pipe("cs_clear"), target: pipe("cs_target"), solve: pipe("cs_solve"), finish: pipe("cs_finish"), smooth: ["cs_smooth", "cs_smooth_disp", "cs_smooth_ys"].map(pipe), show: pipe("cs_show"), turns: ["cs_turn_ys", "cs_turn_disp"].map(pipe), rest: pipe("cs_rest"), off: Mutex::new(false),
            garments: b.garments.iter().map(|(_, m)| m.clone()).collect(), worn: Mutex::new(None),
            last: Mutex::new(None), owed: Mutex::new(0.0),
            x: xa, state, pinned: b.parts.iter().map(|p| p.rest[3] <= 0.0).collect(), edges: edges_of,
            part_garment: b.parts.iter().map(|p| p.garment).collect(), bytes,
        }
    }

    /// Particles simulated.
    pub fn particles(&self) -> u32 { self.count }

    /// The materials it moves.
    pub fn materials(&self) -> impl Iterator<Item = u32> + '_ { self.garments.iter().flatten().copied() }

    /// Start the cloth at rest again on the next step (as on its first).
    /// Her body's shapes the cloth keeps out of, to show them: each in its
    /// bone's bind space (world: model * skin matrix * [axes | c]).
    pub fn body(&self) -> &[BodyShape] { &self.body_shapes }

    /// Her skin as a collider, where it is: each point world space, given her
    /// model matrix and skin matrices (as [`ClothSim::body`]'s), to show it.
    pub fn skin_points(&self, model: glam::Mat4, skin: &[glam::Mat4]) -> Vec<Vec3> {
        self.mesh.iter().map(|p| {
            let m = p.bones().iter().fold(glam::Mat4::ZERO, |m, &(j, w)| m + skin.get(j).copied().unwrap_or(glam::Mat4::IDENTITY) * w);
            (model * m).transform_point3(p.at().0)
        }).collect()
    }

    /// What of her the cloth keeps out of, from the next step on: her body's
    /// shapes ([`ClothSim::body`]), her skin itself (below the head, as
    /// points 1.5 cm apart), or both. Her skin only until set: the shapes,
    /// capsules and ellipsoids, never fit her closely.
    pub fn set_body(&self, shapes: bool, skin: bool) {
        *self.use_body.lock().unwrap() = (shapes, skin);
    }

    /// How far off her skin the cloth is kept (metres, bind space), from the
    /// next step on; [`SKIN_GAP`] until set.
    pub fn set_skin_gap(&self, gap: f32) {
        *self.skin_gap.lock().unwrap() = gap.max(0.0);
    }

    pub fn restart(&self) {
        *self.last.lock().unwrap() = None;
    }

    /// Off: the garments as exported, skinned with her and never swung (its
    /// offsets zero each step), to compare the sim against; back on, it
    /// starts at rest.
    pub fn set_off(&self, off: bool) {
        *self.off.lock().unwrap() = off;
    }

    /// What the cloth is made of, from the next step on ([`Fabric::NYLON`]
    /// until set).
    pub fn set_fabric(&self, f: Fabric) {
        *self.fabric.lock().unwrap() = f;
    }

    /// Hold particle `i` (and the cloth around it) at a place, world space,
    /// from the next step on; `None` lets go (it keeps the hand's swing).
    pub fn grab(&self, held: Option<(u32, Vec3)>) {
        *self.grab.lock().unwrap() = held.filter(|&(i, _)| i < self.count);
    }

    /// Capsules (each end and the radius: her hands and forearms) and boxes
    /// (three half axes and the centre: the seat she's on) the cloth keeps
    /// out of from the next step on, world space, metres; and the floor's
    /// height (`None`: where her model stands). Past [`MAX_CAPS`] and
    /// [`MAX_BOXES`] are dropped.
    pub fn set_colliders(&self, queue: &wgpu::Queue, caps: &[(Vec3, Vec3, f32)], boxes: &[[Vec3; 4]], floor: Option<f32>) {
        let (nc, nb) = (caps.len().min(MAX_CAPS), boxes.len().min(MAX_BOXES));
        let mut data = vec![[0f32; 4]; 64];
        for (k, (a, b, r)) in caps[..nc].iter().enumerate() { data[k * 2] = [a.x, a.y, a.z, *r]; data[k * 2 + 1] = [b.x, b.y, b.z, 0.0]; }
        for (k, bx) in boxes[..nb].iter().enumerate() {
            for (m, v) in bx.iter().enumerate() { data[MAX_CAPS * 2 + k * 4 + m] = [v.x, v.y, v.z, 0.0]; }
        }
        queue.write_buffer(&self.coll, 0, bytemuck::cast_slice(&data));
        *self.colliders.lock().unwrap() = Colliders { caps: nc as u32, boxes: nb as u32, floor };
    }

    /// Step the cloth to now (see [`crate::character::hair_sim::HairSim::encode`]):
    /// `dt` seconds since the last call, or `None` for the wall clock's.
    /// `hidden` is [`crate::character::gpu::CharacterGpu::hidden`]: a
    /// garment with every `Sim` material hidden isn't stepped, and starts at
    /// rest when shown again.
    pub fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, dt: Option<f32>, hidden: &[bool]) {
        if *self.off.lock().unwrap() {
            *self.last.lock().unwrap() = None;
            let u = SimU { count: self.count, base: self.base, ..bytemuck::Zeroable::zeroed() };
            queue.write_buffer(&self.uni, 0, bytemuck::bytes_of(&u));
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cloth off"), timestamp_writes: None });
            pass.set_bind_group(0, &self.ga, &[0]);
            pass.set_bind_group(1, &self.gm, &[]);
            pass.set_pipeline(&self.rest);
            pass.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
            return;
        }
        let now = Instant::now();
        let since = self.last.lock().unwrap().replace(now).map(|t| (now - t).as_secs_f32());
        let dt = dt.or(since);
        let reset = dt.is_none_or(|d| d > 0.25);
        let steps = {
            let mut owed = self.owed.lock().unwrap();
            if reset { *owed = 0.0; 1 } else {
                let t = *owed + dt.unwrap_or(0.0) * 60.0;
                let n = (t.floor() as u32).min(MAX_STEPS);
                *owed = if n == MAX_STEPS { 0.0 } else { t - n as f32 };
                n
            }
        };
        let mut worn = [0u32; 2];
        for (g, mats) in self.garments.iter().enumerate() {
            let on = mats.iter().any(|&m| hidden.get(m as usize) != Some(&true));
            if on { worn[g.min(63) / 32] |= 1 << (g.min(63) % 32); }
        }
        if steps == 0 { return; }
        let was = self.worn.lock().unwrap().replace(worn).unwrap_or([0; 2]);
        let fresh = [worn[0] & !was[0], worn[1] & !was[1]];
        if worn == [0; 2] { return; }
        // Each substep its own uniforms: only the first puts the cloth back
        // on its skin, and each carries it its share of the way to where
        // her skin is now.
        let c = self.colliders.lock().unwrap();
        let held = *self.grab.lock().unwrap();
        let f = *self.fabric.lock().unwrap();
        let (shapes, skin) = *self.use_body.lock().unwrap();
        let skin_gap = *self.skin_gap.lock().unwrap();
        let skin = skin && !self.mesh.is_empty();
        let per_sub = |k: f32| k.powf(1.0 / SUB as f32);
        let subs = steps * SUB;
        let mut data = vec![0u8; (subs as u64 * UNI_STRIDE) as usize];
        for k in 0..subs {
            let first = k == 0;
            let u = SimU {
                count: self.count, base: self.base, reset: (reset && first) as u32, nbody: if shapes { self.nbody } else { 0 }, ncaps: c.caps, nboxes: c.boxes,
                worn, fresh: if first { fresh } else { [0; 2] }, damp: per_sub(f.damp), stretch: f.stretch, bend: 1.0 - (1.0 - f.bend).powf(1.0 / (SUB * ITERS) as f32),
                floor: c.floor.unwrap_or(0.0), has_floor: c.floor.is_some() as u32, nhash: self.nhash,
                frac: 1.0 / (subs - k) as f32, grav: 1.0 / (SUB * SUB) as f32, grip: per_sub(f.grip), thick: self.thick,
                air: per_sub(f.air), grab: held.map_or(0, |(i, _)| i + 1), mesh_on: skin as u32, mhash: self.mhash,
                grab_at: held.map_or([0.0; 4], |(_, at)| [at.x, at.y, at.z, 0.0]),
                skin_gap, _pad: [0; 3],
            };
            let at = (k as u64 * UNI_STRIDE) as usize;
            data[at..at + std::mem::size_of::<SimU>()].copy_from_slice(bytemuck::bytes_of(&u));
        }
        drop(c);
        queue.write_buffer(&self.uni, 0, &data);
        let groups = self.count.div_ceil(64);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cloth sim"), timestamp_writes: None });
        pass.set_bind_group(1, &self.gm, &[]);
        if skin {
            pass.set_bind_group(0, &self.ga, &[0]);
            pass.set_pipeline(&self.mesh_clear);
            pass.dispatch_workgroups(self.mhash.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.mesh_skin);
            pass.dispatch_workgroups((self.mesh.len() as u32).div_ceil(64), 1, 1);
        }
        for k in 0..subs {
            let off = [(k as u64 * UNI_STRIDE) as u32];
            pass.set_bind_group(0, &self.ga, &off);
            pass.set_pipeline(&self.clear);
            pass.dispatch_workgroups(self.nhash.div_ceil(64), 1, 1);
            pass.set_pipeline(&self.target);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.solve);
            for i in 0..ITERS {
                pass.set_bind_group(0, if i % 2 == 0 { &self.ga } else { &self.gb }, &off);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            pass.set_bind_group(0, &self.ga, &off);
            if skin {
                pass.set_pipeline(&self.mesh_push);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            pass.set_pipeline(&self.finish);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let [first, to_disp, to_ys] = &self.smooth;
        let passes = std::iter::once(first).chain([to_disp, to_ys].into_iter().cycle().take(2 * SMOOTH as usize));
        let turns = self.turns.iter().cycle().take(2 * TURN_SMOOTH as usize);
        for p in passes.chain([&self.show]).chain(turns) {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }

    /// Reads back where the cloth is now (waits for the GPU; for testing).
    pub fn snapshot(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> ClothSnapshot {
        let read = |b: &wgpu::Buffer| -> Vec<f32> {
            let tmp = device.create_buffer(&wgpu::BufferDescriptor { label: Some("cloth snapshot"), size: b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(b, 0, &tmp, 0, b.size());
            queue.submit([enc.finish()]);
            tmp.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            let v = bytemuck::cast_slice::<u8, f32>(&tmp.slice(..).get_mapped_range()).to_vec();
            v
        };
        let x = read(&self.x);
        let s = read(&self.state);
        ClothSnapshot {
            points: x.chunks(4).map(|p| Vec3::new(p[0], p[1], p[2])).collect(),
            targets: s.chunks(8).map(|p| Vec3::new(p[4], p[5], p[6])).collect(),
            pinned: self.pinned.clone(), edges: self.edges.clone(), garments: self.part_garment.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use super::super::build::tests::{role, skirt};
    use crate::character::gpu::{CharacterGpu, CharacterGpuOpts, Lighting};

    /// A device with the sims' storage buffers; `None` (skip) with no adapter
    /// or too few.
    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let limits = CharacterGpu::required_limits(&adapter);
        if limits.max_storage_buffers_per_shader_stage < 11 { return None; }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("cloth test"), required_features: wgpu::Features::empty(), required_limits: limits, memory_hints: Default::default() }, None)).ok()
    }

    /// Two seconds of the tube skirt swung sideways and back past a post
    /// through its middle: nothing blows up, the waist stays on her skin, the
    /// cloth keeps its lengths, and none of it is left inside the post.
    #[test]
    fn skirt_swings_holds_together_and_keeps_out_of_a_capsule() {
        let Some((device, queue)) = device() else { eprintln!("no GPU with 10 storage buffers: skipped"); return };
        let c = skirt(30, false);
        let mut gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, cloth: Some(role), ..Default::default() });
        gpu.hair_dt = Some(1.0 / 60.0);
        let cloth = gpu.cloth.as_ref().expect("the skirt is cloth");
        assert!(cloth.particles() > 0);
        let post = (Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.0, 1.2, 0.0), 0.12);
        cloth.set_colliders(&queue, &[post], &[], Some(0.0));
        for f in 0..120 {
            let x = 0.1 * (f as f32 / 120.0 * std::f32::consts::TAU).sin();
            gpu.upload(&queue, &[Mat4::IDENTITY], Mat4::from_translation(Vec3::new(x, 0.0, 0.0)), &Lighting::default(), &[(Mat4::IDENTITY, Vec3::ZERO)]);
            let mut enc = device.create_command_encoder(&Default::default());
            gpu.encode_morphs(&queue, &mut enc, &[]);
            queue.submit([enc.finish()]);
        }
        let s = gpu.cloth.as_ref().unwrap().snapshot(&device, &queue);
        assert!(s.points.iter().all(|p| p.is_finite()), "NaN in the cloth");
        for (i, p) in s.points.iter().enumerate() {
            if s.pinned[i] { assert!(p.distance(s.targets[i]) < 1e-4, "pin {i} off its skin by {}", p.distance(s.targets[i])); }
            let r = Vec3::new(p.x, 0.0, p.z).length();
            if (0.3..1.2).contains(&p.y) { assert!(r > 0.12, "particle {i} inside the post (r {r})"); }
        }
        let worst = s.edges.iter().enumerate().flat_map(|(i, es)| es.iter().map(move |&(j, l)| (i, j, l)))
            .map(|(i, j, l)| s.points[i].distance(s.points[j as usize]) / l).fold(0f32, f32::max);
        assert!(worst < 1.3, "an edge stretched {worst}x");
    }
}
