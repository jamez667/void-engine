//! The 3D scene's own high-range target (feature `render3d`), its god rays,
//! its bloom, and its resolve.
//!
//! 3D geometry used to draw straight into the swapchain, in the same pass
//! as the 2D batch: low range, so nothing could be brighter than white, and
//! nothing could grade the scene without grading the HUD over it. Now the 3D
//! scene draws into an `Rgba16Float` target of its own. From it come god
//! rays (`godray3d.wgsl`: a mask of the bright open sky near the light,
//! marched back towards it) and bloom (`bloom3d.wgsl`: what's over white,
//! shrunk and grown back). A **resolve** pass writes it all to the swapchain
//! (the rays and bloom added, exposure, then an optional tone map). The
//! main pass then draws only the 2D batch over it, loading what the resolve
//! wrote, so the HUD is never touched.
//!
//! A frame with no 3D in it skips all of this and draws exactly as before.

use bytemuck::{Pod, Zeroable};

/// The scene target's format: half floats, blendable, so see-through meshes
/// still blend and a bright sun can go past 1.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Bloom's levels below the scene: a half, a quarter, an eighth and a
/// sixteenth of its size.
const BLOOM_LEVELS: usize = 4;

/// The resolve's settings.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ResolveUniform {
    /// x: exposure, y: tone map (0 off, 1 ACES), z: god rays (0 off, 1 on),
    /// w: bloom's strength (0 off).
    pub exposure_tonemap: [f32; 4],
    /// x: how far from the first grade to the second (0 to 1), y: graded
    /// (0 off, 1 on).
    pub grade: [f32; 4],
}

/// The god rays' settings (`godray3d.wgsl` `Rays`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RaysUniform {
    /// xy: the light on screen (uv), z: strength, w: fade.
    pub light: [f32; 4],
    /// rgb: the light's colour, w: the sky's brightness threshold.
    pub colour: [f32; 4],
    /// x: decay a step, y: how far it marches, z: a step's weight.
    pub params: [f32; 4],
}

/// Bloom's settings (`bloom3d.wgsl` `Bloom`): x threshold, y knee.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BloomUniform {
    pub params: [f32; 4],
}

fn target(device: &wgpu::Device, label: &str, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Targets at a size: the scene; the rays' two at half of it; bloom's
/// levels.
struct Targets {
    _hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _mask: wgpu::Texture,
    mask_view: wgpu::TextureView,
    _rays: wgpu::Texture,
    rays_view: wgpu::TextureView,
    bloom: Vec<(wgpu::Texture, wgpu::TextureView)>,
}

impl Targets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let (_hdr, hdr_view) = target(device, "scene3d_hdr", width, height);
        let (_mask, mask_view) = target(device, "scene3d_rays_mask", width / 2, height / 2);
        let (_rays, rays_view) = target(device, "scene3d_rays", width / 2, height / 2);
        let bloom = (0..BLOOM_LEVELS).map(|i| target(device, "scene3d_bloom", width >> (i + 1), height >> (i + 1))).collect();
        Self { _hdr, hdr_view, _mask, mask_view, _rays, rays_view, bloom }
    }
}

/// The layouts, sampler and buffers the bind groups are made from.
struct Layouts {
    sampler: wgpu::Sampler,
    resolve: wgpu::BindGroupLayout,
    source: wgpu::BindGroupLayout,
    depth: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    rays_uniform: wgpu::Buffer,
    bloom_uniform: wgpu::Buffer,
}

/// The bind groups over a set of targets.
struct Groups {
    resolve: wgpu::BindGroup,
    mask: wgpu::BindGroup,
    depth: Option<wgpu::BindGroup>,
    march: wgpu::BindGroup,
    prefilter: wgpu::BindGroup,
    /// Reading level i, for the pass down into i + 1.
    down: Vec<wgpu::BindGroup>,
    /// Reading level i + 1, for the pass up into i.
    up: Vec<wgpu::BindGroup>,
}

fn groups(device: &wgpu::Device, l: &Layouts, t: &Targets, luts: &[super::grade3d::LutTexture; 2], depth: Option<&wgpu::TextureView>) -> Groups {
    let source = |label: &str, buf: &wgpu::Buffer, view: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &l.source,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&l.sampler) },
            ],
        })
    };
    Groups {
        resolve: device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene3d_resolve_bg"),
            layout: &l.resolve,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: l.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&l.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&t.rays_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.bloom[0].1) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&luts[0].view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&luts[1].view) },
            ],
        }),
        mask: source("scene3d_rays_mask_bg", &l.rays_uniform, &t.hdr_view),
        depth: depth.map(|d| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene3d_rays_depth_bg"),
                layout: &l.depth,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(d) }],
            })
        }),
        march: source("scene3d_rays_march_bg", &l.rays_uniform, &t.mask_view),
        prefilter: source("scene3d_bloom_prefilter_bg", &l.bloom_uniform, &t.hdr_view),
        down: (0..BLOOM_LEVELS - 1).map(|i| source("scene3d_bloom_down_bg", &l.bloom_uniform, &t.bloom[i].1)).collect(),
        up: (0..BLOOM_LEVELS - 1).map(|i| source("scene3d_bloom_up_bg", &l.bloom_uniform, &t.bloom[i + 1].1)).collect(),
    }
}

pub struct Scene3D {
    targets: Targets,
    /// The two grades' tables the resolve blends between.
    luts: [super::grade3d::LutTexture; 2],
    layouts: Layouts,
    groups: Groups,
    resolve_pipeline: wgpu::RenderPipeline,
    mask_pipeline: wgpu::RenderPipeline,
    march_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

fn lut_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}

fn uniform_buffer<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: std::mem::size_of::<T>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

#[allow(clippy::too_many_arguments)]
fn fullscreen(device: &wgpu::Device, label: &str, layouts: &[&wgpu::BindGroupLayout], shader: &wgpu::ShaderModule, vs: &str, fs: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: layouts, push_constant_ranges: &[] });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: shader, entry_point: vs, buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: fs,
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// A fullscreen pass into `view`: cleared first, or added onto.
fn pass(encoder: &mut wgpu::CommandEncoder, label: &str, view: &wgpu::TextureView, clear: bool, pipeline: &wgpu::RenderPipeline, groups: &[&wgpu::BindGroup]) {
    let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load };
    let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    p.set_pipeline(pipeline);
    for (i, g) in groups.iter().enumerate() {
        p.set_bind_group(i as u32, g, &[]);
    }
    p.draw(0..3, 0..1);
}

impl Scene3D {
    /// The targets, rays, bloom and the resolve into `surface_format`,
    /// reading `depth` for the open sky. `None` on a zero-size surface.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat, width: u32, height: u32, depth: Option<&wgpu::TextureView>) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let layouts = Layouts {
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("scene3d_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            }),
            resolve: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scene3d_resolve_bgl"),
                entries: &[uniform_entry(0), texture_entry(1), sampler_entry(2), texture_entry(3), texture_entry(4), lut_entry(5), lut_entry(6)],
            }),
            source: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("scene3d_source_bgl"), entries: &[uniform_entry(0), texture_entry(1), sampler_entry(2)] }),
            depth: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scene3d_depth_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                }],
            }),
            uniform: uniform_buffer::<ResolveUniform>(device, "scene3d_resolve_uniform"),
            rays_uniform: uniform_buffer::<RaysUniform>(device, "scene3d_rays_uniform"),
            bloom_uniform: uniform_buffer::<BloomUniform>(device, "scene3d_bloom_uniform"),
        };
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("resolve.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("resolve.wgsl").into()) });
        let rays_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("godray3d.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("godray3d.wgsl").into()) });
        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bloom3d.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("bloom3d.wgsl").into()) });
        let add = Some(wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        });
        let resolve_pipeline = fullscreen(device, "scene3d_resolve", &[&layouts.resolve], &resolve_shader, "vs_fullscreen", "fs_resolve", surface_format, None);
        let mask_pipeline = fullscreen(device, "scene3d_rays_mask", &[&layouts.source, &layouts.depth], &rays_shader, "vs_rays", "fs_mask", HDR_FORMAT, None);
        let march_pipeline = fullscreen(device, "scene3d_rays_march", &[&layouts.source], &rays_shader, "vs_rays", "fs_march", HDR_FORMAT, None);
        let prefilter_pipeline = fullscreen(device, "scene3d_bloom_prefilter", &[&layouts.source], &bloom_shader, "vs_bloom", "fs_prefilter", HDR_FORMAT, None);
        let down_pipeline = fullscreen(device, "scene3d_bloom_down", &[&layouts.source], &bloom_shader, "vs_bloom", "fs_down", HDR_FORMAT, None);
        let up_pipeline = fullscreen(device, "scene3d_bloom_up", &[&layouts.source], &bloom_shader, "vs_bloom", "fs_up", HDR_FORMAT, add);
        let targets = Targets::new(device, width, height);
        let luts = [super::grade3d::LutTexture::new(device, queue), super::grade3d::LutTexture::new(device, queue)];
        let groups = groups(device, &layouts, &targets, &luts, depth);
        Some(Self { targets, luts, layouts, groups, resolve_pipeline, mask_pipeline, march_pipeline, prefilter_pipeline, down_pipeline, up_pipeline })
    }

    /// The targets at a new size, and the bind groups onto them (and onto
    /// the new `depth`).
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32, depth: Option<&wgpu::TextureView>) {
        if width == 0 || height == 0 {
            return;
        }
        self.targets = Targets::new(device, width, height);
        self.groups = groups(device, &self.layouts, &self.targets, &self.luts, depth);
    }

    pub fn hdr_view(&self) -> &wgpu::TextureView {
        &self.targets.hdr_view
    }

    /// The god rays into their target, from the scene drawn this frame.
    /// False if they can't be (no depth to read).
    pub fn draw_rays(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let Some(depth) = self.groups.depth.as_ref() else { return false };
        pass(encoder, "scene3d_rays_mask", &self.targets.mask_view, true, &self.mask_pipeline, &[&self.groups.mask, depth]);
        pass(encoder, "scene3d_rays_march", &self.targets.rays_view, true, &self.march_pipeline, &[&self.groups.march]);
        true
    }

    /// Bloom from the scene drawn this frame: over the threshold into the
    /// top level, down the levels, and back up adding each onto the one
    /// above.
    pub fn draw_bloom(&self, encoder: &mut wgpu::CommandEncoder) {
        let b = &self.targets.bloom;
        pass(encoder, "scene3d_bloom_prefilter", &b[0].1, true, &self.prefilter_pipeline, &[&self.groups.prefilter]);
        for i in 0..BLOOM_LEVELS - 1 {
            pass(encoder, "scene3d_bloom_down", &b[i + 1].1, true, &self.down_pipeline, &[&self.groups.down[i]]);
        }
        for i in (0..BLOOM_LEVELS - 1).rev() {
            pass(encoder, "scene3d_bloom_up", &b[i].1, false, &self.up_pipeline, &[&self.groups.up[i]]);
        }
    }

    /// The resolve into `view` (the swapchain).
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        pass(encoder, "scene3d_resolve", view, true, &self.resolve_pipeline, &[&self.groups.resolve]);
    }

    /// The two grades' tables, rebaked if they've changed.
    pub fn set_grades(&mut self, queue: &wgpu::Queue, a: &super::grade3d::Grade, b: &super::grade3d::Grade) {
        self.luts[0].set(queue, a);
        self.luts[1].set(queue, b);
    }

    pub fn write_uniforms(&self, queue: &wgpu::Queue, u: &ResolveUniform) {
        queue.write_buffer(&self.layouts.uniform, 0, bytemuck::bytes_of(u));
    }

    pub fn write_rays(&self, queue: &wgpu::Queue, u: &RaysUniform) {
        queue.write_buffer(&self.layouts.rays_uniform, 0, bytemuck::bytes_of(u));
    }

    pub fn write_bloom(&self, queue: &wgpu::Queue, u: &BloomUniform) {
        queue.write_buffer(&self.layouts.bloom_uniform, 0, bytemuck::bytes_of(u));
    }
}
