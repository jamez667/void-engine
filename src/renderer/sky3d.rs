//! The sky behind the 3D scene (feature `render3d`): a fullscreen pass drawn
//! first into the scene's high-range target, at the far plane, writing no
//! depth, so everything 3D covers it. Its air (`sky_fn.wgsl`) is the same
//! the 3D shader fogs towards, so far hills melt into it.
//!
//! What's in it is the game's to say (`Renderer::set_sky`): the air's
//! colours, the sun, a moon, a ringed planet, how far into night (the
//! galaxy's stars and nebula come out), how the stars have turned, and the
//! clouds.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3};

use super::depth::DEPTH_FORMAT;

/// What's in the sky this frame. Colours are linear; bright ones (the sun)
/// go well past 1 and bloom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    /// Towards the sun, its colour times its strength, and its disc's
    /// brightness (a multiple of that).
    pub sun_dir: Vec3,
    pub sun_colour: [f32; 3],
    pub sun_disc: f32,
    /// Towards the moon, its colour, how bright its lit face is, and its
    /// angular radius (radians).
    pub moon_dir: Vec3,
    pub moon_colour: [f32; 3],
    pub moon_brightness: f32,
    pub moon_radius: f32,
    /// Towards the ringed planet, and its angular radius.
    pub giant_dir: Vec3,
    pub giant_radius: f32,
    /// How far into night, 0 to 1, and the galaxy's strength.
    pub night: f32,
    pub galaxy: f32,
    /// How the stars have turned.
    pub rotation: Mat3,
    /// Cloud cover 0 to 1, their clock (seconds), and the wind's way.
    pub cloud_cover: f32,
    pub cloud_time: f32,
    pub wind: Vec2,
    /// How strong the god rays are: shafts from the sun while it's up, from
    /// the moon at night. 0 for none.
    pub rays: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SkyUniform {
    inv_view_proj: [[f32; 4]; 4],
    sky_rot: [[f32; 4]; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    moon: [f32; 4],
    moon_colour: [f32; 4],
    giant: [f32; 4],
    zenith: [f32; 4],
    horizon: [f32; 4],
    clouds: [f32; 4],
}

impl SkyUniform {
    /// `sky` seen through `view_proj` (camera-relative).
    pub fn new(sky: &Sky, view_proj: Mat4) -> Self {
        let v = |d: Vec3, w: f32| {
            let d = d.normalize_or_zero();
            [d.x, d.y, d.z, w]
        };
        let c = |c: [f32; 3], w: f32| [c[0], c[1], c[2], w];
        Self {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            sky_rot: Mat4::from_mat3(sky.rotation).to_cols_array_2d(),
            sun: v(sky.sun_dir, sky.sun_disc),
            sun_colour: c(sky.sun_colour, 0.0),
            moon: v(sky.moon_dir, sky.moon_brightness),
            moon_colour: c(sky.moon_colour, sky.moon_radius),
            giant: v(sky.giant_dir, sky.giant_radius),
            zenith: c(sky.zenith, sky.night),
            horizon: c(sky.horizon, sky.galaxy),
            clouds: [sky.cloud_cover, sky.cloud_time, sky.wind.x, sky.wind.y],
        }
    }
}

pub struct SkyPass {
    pub pipeline: wgpu::RenderPipeline,
    pub bg: wgpu::BindGroup,
    pub uniform: wgpu::Buffer,
}

impl SkyPass {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky_uniform"),
            size: std::mem::size_of::<SkyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky.wgsl"),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("sky_fn.wgsl"), include_str!("sky.wgsl")).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: "vs_sky", buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_sky",
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            // In the scene pass, with its depth: tested always, written
            // never, so the scene drawn after covers it.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self { pipeline, bg, uniform }
    }
}
