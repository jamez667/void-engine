//! Stepping the blocks on the GPU (flesh.wgsl) and handing their nodes'
//! displacements to the vertex shader (copied into the scene block, after
//! the spots' boxes: see [`crate::character::gpu::CharacterGpu::add_flesh`]).

use std::sync::Mutex;
use std::time::Instant;

use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::{Built, FleshSpot, MAX_SPOTS, PER_SPOT};

/// Capsules and boxes the flesh keeps out of, at most.
pub const MAX_CAPS: usize = 16;
pub const MAX_BOXES: usize = 4;
/// Substeps a second (each frame takes its share, at least one).
const RATE: f32 = 480.0;
/// Substeps a frame at most.
const MAX_SUB: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SpotU { a: [u32; 4], bx: [f32; 4], k: [f32; 4], g: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FleshU {
    frame: [f32; 16],
    unframe: [f32; 16],
    info: [u32; 4],
    t: [f32; 4],
    spots: [SpotU; MAX_SPOTS],
    caps: [[f32; 4]; MAX_CAPS * 2],
    boxes: [[f32; 4]; MAX_BOXES * 4],
}

/// The flesh's blocks on the GPU.
pub struct FleshSim {
    pipe: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    uni: wgpu::Buffer,
    pub(crate) out: wgpu::Buffer,
    spots: Vec<SpotU>,
    pinned: Vec<bool>,
    /// Each spot's skin samples.
    samples: Vec<u32>,
    frame: Mutex<Mat4>,
    colliders: Mutex<(Vec<(Vec3, Vec3, f32)>, Vec<[Vec3; 4]>)>,
    last: Mutex<Option<Instant>>,
    reset: Mutex<bool>,
    off: Mutex<bool>,
    give: Mutex<[f32; MAX_SPOTS]>,
    /// Bytes on the GPU.
    pub bytes: u64,
}

impl FleshSim {
    /// `scene` and `bones` are [`crate::character::gpu::CharacterGpu`]'s.
    pub(crate) fn new(device: &wgpu::Device, b: Built, spots: &[FleshSpot], scene: &wgpu::Buffer, bones: &wgpu::Buffer) -> Self {
        let mut bytes = 0u64;
        let mut buf = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            bytes += contents.len() as u64;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let st = wgpu::BufferUsages::STORAGE;
        let nn = b.nodes.len();
        let nodes = buf("flesh nodes", bytemuck::cast_slice(&b.nodes), st);
        let mut samples = b.samples.clone();
        if samples.is_empty() { samples.push([0; 8]); }
        let samples = buf("flesh samples", bytemuck::cast_slice(&samples), st);
        let uni = buf("flesh sim", bytemuck::bytes_of(&<FleshU as bytemuck::Zeroable>::zeroed()), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let state = buf("flesh state", &vec![0u8; nn * 48], st | wgpu::BufferUsages::COPY_SRC);
        let out = buf("flesh out", &vec![0u8; nn * 16], st | wgpu::BufferUsages::COPY_SRC);
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let sb = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let ub = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flesh sim"),
            entries: &[e(0, sb(true)), e(1, sb(true)), e(2, sb(true)), e(3, ub), e(4, ub), e(5, sb(false)), e(6, sb(false))],
        });
        fn res(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() } }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flesh sim"), layout: &layout,
            entries: &[
                res(0, &nodes), res(1, &samples), res(2, bones),
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: scene, offset: 0, size: wgpu::BufferSize::new(64) }) },
                res(4, &uni), res(5, &state), res(6, &out),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("flesh sim"), source: wgpu::ShaderSource::Wgsl(include_str!("../flesh.wgsl").into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("flesh sim"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("flesh sim"), layout: Some(&pl), module: &shader, entry_point: "cs_step", compilation_options: Default::default(), cache: None,
        });
        let spots_u = b.spots.iter().zip(&b.boxes).zip(spots).map(|((a, bx), s)| SpotU { a: *a, bx: *bx, k: [s.stiff, s.damp, s.max, s.push], g: [s.droop, 0.0, 0.0, 0.0] }).collect();
        FleshSim {
            pipe, group, uni, out, spots: spots_u, pinned: b.nodes.iter().map(|n| n[3] > 0.5).collect(), samples: b.spots.iter().map(|s| s[2]).collect(),
            frame: Mutex::new(Mat4::IDENTITY), colliders: Mutex::new((Vec::new(), Vec::new())),
            last: Mutex::new(None), reset: Mutex::new(true), off: Mutex::new(false), give: Mutex::new([1.0; MAX_SPOTS]), bytes,
        }
    }

    /// Nodes simulated.
    pub fn nodes(&self) -> usize { self.pinned.len() }

    /// How many of her skin's vertices each spot collides by.
    pub fn samples(&self) -> &[u32] { &self.samples }

    /// The stable frame the flesh swings in, from the next step on: world to
    /// it (the room's, when the world moves with the player: his walking
    /// shouldn't shake her). The identity until set.
    pub fn set_frame(&self, frame: Mat4) { *self.frame.lock().unwrap() = frame; }

    /// Capsules (each end and radius: her arms and hands, his) and boxes
    /// (three half axes and the centre: a seat, a lap) her flesh keeps out
    /// of, world space, from the next step on; past [`MAX_CAPS`] and [`MAX_BOXES`] dropped.
    pub fn set_colliders(&self, caps: &[(Vec3, Vec3, f32)], boxes: &[[Vec3; 4]]) {
        *self.colliders.lock().unwrap() = (caps.iter().take(MAX_CAPS).copied().collect(), boxes.iter().take(MAX_BOXES).copied().collect());
    }

    /// How freely each spot swings, from the next step on: 1 as built, less
    /// held in (clothes over it): its swing and droop that much shorter, its
    /// spring that much stiffer and damped. Pushes are unchanged.
    pub fn set_give(&self, give: &[f32]) {
        let mut g = self.give.lock().unwrap();
        for (o, v) in g.iter_mut().zip(give) { *o = v.clamp(0.05, 1.0); }
    }

    /// Start at rest on the next step.
    pub fn restart(&self) { *self.reset.lock().unwrap() = true; }

    /// Off: no flesh moves (its displacements held at zero); back on, it starts at rest.
    pub fn set_off(&self, off: bool) { *self.off.lock().unwrap() = off; }

    /// Step to now: `dt` seconds since the last call, or `None` for the wall clock's.
    pub(crate) fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, dt: Option<f32>) {
        let now = Instant::now();
        let since = self.last.lock().unwrap().replace(now).map(|t| (now - t).as_secs_f32());
        let dt = dt.or(since);
        let mut reset = std::mem::take(&mut *self.reset.lock().unwrap()) || dt.is_none_or(|d| d > 0.25);
        let off = *self.off.lock().unwrap();
        if off { *self.reset.lock().unwrap() = true; reset = true; }
        let dt = if reset { 1.0 / RATE } else { dt.unwrap_or(0.0) };
        if dt <= 0.0 { return; }
        let sub = ((dt * RATE).ceil() as u32).clamp(1, MAX_SUB);
        let frame = *self.frame.lock().unwrap();
        let mut u: FleshU = bytemuck::Zeroable::zeroed();
        u.frame = frame.to_cols_array();
        u.unframe = frame.inverse().to_cols_array();
        let (caps, boxes) = &*self.colliders.lock().unwrap();
        // Off: everything pinned still (max 0), so it sits where skinning puts it.
        let give = *self.give.lock().unwrap();
        for ((o, s), g) in u.spots.iter_mut().zip(&self.spots).zip(give) {
            *o = *s;
            o.k[0] /= g;
            o.k[1] /= g;
            o.k[2] *= g;
            o.g[0] *= g;
            if off { o.k[2] = 0.0; o.k[3] = 0.0; o.g[0] = 0.0; }
        }
        for (k, (a, b, r)) in caps.iter().enumerate() {
            let (a, b) = (frame.transform_point3(*a), frame.transform_point3(*b));
            u.caps[k * 2] = [a.x, a.y, a.z, *r];
            u.caps[k * 2 + 1] = [b.x, b.y, b.z, 0.0];
        }
        for (k, bx) in boxes.iter().enumerate() {
            for (m, v) in bx.iter().enumerate() {
                let v = if m == 3 { frame.transform_point3(*v) } else { frame.transform_vector3(*v) };
                u.boxes[k * 4 + m] = [v.x, v.y, v.z, 0.0];
            }
        }
        u.info = [sub, reset as u32, caps.len() as u32, boxes.len() as u32];
        u.t = [dt / sub as f32, 0.0, 0.0, 0.0];
        queue.write_buffer(&self.uni, 0, bytemuck::bytes_of(&u));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("flesh sim"), timestamp_writes: None });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.spots.len() as u32, 1, 1);
    }

    /// Each node's displacement (world) and whether it's pinned (waits for the GPU; for testing).
    pub fn snapshot(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<(Vec3, bool)> {
        let tmp = device.create_buffer(&wgpu::BufferDescriptor { label: Some("flesh snapshot"), size: self.out.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.out, 0, &tmp, 0, self.out.size());
        queue.submit([enc.finish()]);
        tmp.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let v = bytemuck::cast_slice::<u8, [f32; 4]>(&tmp.slice(..).get_mapped_range()).to_vec();
        v.iter().zip(&self.pinned).map(|(d, &p)| (Vec3::new(d[0], d[1], d[2]), p)).collect()
    }
}

#[allow(dead_code)]
const _: () = assert!(PER_SPOT <= 256, "a block's nodes must fit one workgroup");

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};

    use crate::character::gpu::{CharacterGpu, CharacterGpuOpts, Lighting};

    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let limits = CharacterGpu::required_limits(&adapter);
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("flesh test"), required_features: wgpu::Features::empty(), required_limits: limits, memory_hints: Default::default() }, None)).ok()
    }

    fn step(gpu: &CharacterGpu, device: &wgpu::Device, queue: &wgpu::Queue, model: Mat4) {
        gpu.upload(queue, &[Mat4::IDENTITY], model, &Lighting::default(), &[(Mat4::IDENTITY, Vec3::ZERO)]);
        let mut enc = device.create_command_encoder(&Default::default());
        gpu.encode_morphs(queue, &mut enc, &[]);
        queue.submit([enc.finish()]);
    }

    /// A post pushed 2 cm into the ball's side moves the flesh there away
    /// from it, the ball's far side moves with it, pins don't move; taken
    /// away, it all springs back.
    #[test]
    fn a_capsule_pushes_the_flesh_aside_and_it_springs_back() {
        let Some((device, queue)) = device() else { eprintln!("no GPU: skipped"); return };
        let (c, spot) = super::super::tests::ball();
        let mut gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, ..Default::default() });
        assert!(gpu.add_flesh(&device, &queue, &c, &[spot]));
        gpu.hair_dt = Some(1.0 / 90.0);
        // Upright, 3 cm round, its surface 1 cm into the ball's +x side.
        let post = (Vec3::new(0.08, 1.1, 0.06), Vec3::new(0.08, 1.3, 0.06), 0.03);
        gpu.flesh.as_ref().unwrap().set_colliders(&[post], &[]);
        for _ in 0..90 { step(&gpu, &device, &queue, Mat4::IDENTITY); }
        let s = gpu.flesh.as_ref().unwrap().snapshot(&device, &queue);
        assert!(s.iter().all(|(d, _)| d.is_finite()), "NaN");
        assert!(s.iter().filter(|(_, p)| *p).all(|(d, _)| d.length() < 1e-5), "a pin moved");
        let most = s.iter().map(|(d, _)| -d.x).fold(0f32, f32::max);
        eprintln!("pushed -x {most:.4} m");
        assert!(most > 0.01, "the post barely moved the flesh ({most})");
        let wrong = s.iter().map(|(d, _)| d.x).fold(0f32, f32::max);
        assert!(wrong < 0.003, "flesh moved towards the post ({wrong})");
        gpu.flesh.as_ref().unwrap().set_colliders(&[], &[]);
        for _ in 0..180 { step(&gpu, &device, &queue, Mat4::IDENTITY); }
        let s = gpu.flesh.as_ref().unwrap().snapshot(&device, &queue);
        let left = s.iter().map(|(d, _)| d.length()).fold(0f32, f32::max);
        assert!(left < 0.001, "didn't spring back ({left})");
    }

    /// Bounced 3 cm at 2 Hz, the ball swings (over a centimetre) and settles once it stops.
    #[test]
    fn a_bounce_swings_it_and_it_settles() {
        let Some((device, queue)) = device() else { eprintln!("no GPU: skipped"); return };
        let (c, spot) = super::super::tests::ball();
        let mut gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, ..Default::default() });
        assert!(gpu.add_flesh(&device, &queue, &c, &[spot]));
        gpu.hair_dt = Some(1.0 / 90.0);
        let mut most = 0f32;
        for f in 0..180 {
            let y = 0.03 * (f as f32 / 90.0 * std::f32::consts::TAU * 2.0).sin();
            step(&gpu, &device, &queue, Mat4::from_translation(Vec3::Y * y));
            if f % 10 == 0 { most = most.max(gpu.flesh.as_ref().unwrap().snapshot(&device, &queue).iter().map(|(d, _)| d.length()).fold(0.0, f32::max)); }
        }
        eprintln!("most swing {most:.4} m");
        assert!(most > 0.01, "barely swung ({most})");
        for _ in 0..270 { step(&gpu, &device, &queue, Mat4::IDENTITY); }
        let left = gpu.flesh.as_ref().unwrap().snapshot(&device, &queue).iter().map(|(d, _)| d.length()).fold(0f32, f32::max);
        assert!(left < 0.002, "didn't settle ({left})");
    }
}
