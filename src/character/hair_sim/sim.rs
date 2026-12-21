//! Stepping the hair on the GPU each frame: [`HairSim`] owns the compute
//! pipelines and buffers built from [`super::build::build`]'s particles, and
//! [`HairSim::encode`] runs them.

use std::sync::Mutex;
use std::time::Instant;

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::build::build;
use super::MAX_CAPS;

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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimU {
    head: u32, count: u32, reset: u32, levels: u32,
    bend_tip: f32, damp: f32, bend_root: f32, loose_at: f32,
    air: f32, time: f32, still: f32, ncaps: u32,
    nbody: u32, hold: f32, _pad: [u32; 2],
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
    /// Her skin as a collider ([`super::colliders::mesh_points`]): its bind
    /// group, the pass that carries its points to this frame, the one that
    /// pushes the hair out of it after each step, and how many points.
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
    /// [`super::build::Built::bind`], for the vertex shader.
    pub bind: wgpu::Buffer,
    /// Each particle's offset from where the head carries it, world metres.
    pub disp: wgpu::Buffer,
    sim: Option<Sim>,
    /// Bytes on the GPU.
    pub bytes: u64,
}

impl HairSim {
    /// `scene` and `bones` are [`super::super::gpu::CharacterGpu`]'s: the
    /// model matrix first, then the skin matrices. `enabled` turns off the
    /// compute pipelines below (hair is then skinned rigidly, no physics) —
    /// the caller passes `false` when it asked for no hair sim, or when the
    /// device can't afford it (`CharacterGpuOpts::hair_sim` docs the exact
    /// limit). Takes the same "no hair" stub as a character with none at
    /// all: the vertex shader's `hair_bind` read is already guarded by
    /// `arrayLength`, so real hair geometry simply gets no displacement.
    pub fn new(device: &wgpu::Device, c: &crate::character::format::VChar, scene: &wgpu::Buffer, bones: &wgpu::Buffer, enabled: bool) -> Self {
        let mut bytes = 0u64;
        let mut buf = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            bytes += contents.len() as u64;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let st = wgpu::BufferUsages::STORAGE;
        let b = if enabled { build(c) } else { None };
        let Some(b) = b else {
            // No hair, or physics disabled: nothing moves (one vertex's
            // worth, weighted zero).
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hair sim"), source: wgpu::ShaderSource::Wgsl(include_str!("../hair.wgsl").into()) });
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
    /// [`super::super::gpu::CharacterGpu::upload`] (it reads its bones) and before drawing.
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
