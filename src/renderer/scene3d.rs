//! The 3D scene's own high-range target (feature `render3d`), its god rays,
//! and its resolve.
//!
//! 3D geometry used to draw straight into the swapchain, in the same pass
//! as the 2D batch: low range, so nothing could be brighter than white, and
//! nothing could grade the scene without grading the HUD over it. Now the 3D
//! scene draws into an `Rgba16Float` target of its own; god rays are drawn
//! from it (`godray3d.wgsl`: a mask of the bright open sky near the light,
//! marched back towards it); and a **resolve** pass writes it all to the
//! swapchain (exposure, the rays added, then an optional tone map). The main
//! pass then draws only the 2D batch over it, loading what the resolve
//! wrote, so the HUD is never touched.
//!
//! A frame with no 3D in it skips all of this and draws exactly as before.

use bytemuck::{Pod, Zeroable};

/// The scene target's format: half floats, blendable, so see-through meshes
/// still blend and a bright sun can go past 1.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The resolve's settings.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ResolveUniform {
    /// x: exposure, y: tone map (0 off, 1 ACES), z: god rays (0 off, 1 on),
    /// w: reserved.
    pub exposure_tonemap: [f32; 4],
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

/// Targets at a size: the scene, and the rays' two at half of it.
struct Targets {
    _hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _mask: wgpu::Texture,
    mask_view: wgpu::TextureView,
    _rays: wgpu::Texture,
    rays_view: wgpu::TextureView,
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

impl Targets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let (_hdr, hdr_view) = target(device, "scene3d_hdr", width, height);
        let (_mask, mask_view) = target(device, "scene3d_rays_mask", width / 2, height / 2);
        let (_rays, rays_view) = target(device, "scene3d_rays", width / 2, height / 2);
        Self { _hdr, hdr_view, _mask, mask_view, _rays, rays_view }
    }
}

/// The bind groups over a set of targets.
struct Groups {
    resolve: wgpu::BindGroup,
    mask: wgpu::BindGroup,
    depth: Option<wgpu::BindGroup>,
    march: wgpu::BindGroup,
}

pub struct Scene3D {
    targets: Targets,
    groups: Groups,
    sampler: wgpu::Sampler,
    resolve_bgl: wgpu::BindGroupLayout,
    rays_bgl: wgpu::BindGroupLayout,
    depth_bgl: wgpu::BindGroupLayout,
    pub resolve_pipeline: wgpu::RenderPipeline,
    pub mask_pipeline: wgpu::RenderPipeline,
    pub march_pipeline: wgpu::RenderPipeline,
    pub uniform: wgpu::Buffer,
    pub rays_uniform: wgpu::Buffer,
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

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}

fn buffer_size<T>() -> u64 {
    std::mem::size_of::<T>() as u64
}

fn fullscreen(device: &wgpu::Device, label: &str, layouts: &[&wgpu::BindGroupLayout], shader: &wgpu::ShaderModule, vs: &str, fs: &str, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: layouts, push_constant_ranges: &[] });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: shader, entry_point: vs, buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: fs,
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

impl Scene3D {
    /// The targets, the rays and the resolve into `surface_format`, reading
    /// `depth` for the open sky. `None` on a zero-size surface.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat, width: u32, height: u32, depth: Option<&wgpu::TextureView>) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene3d_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("scene3d_resolve_uniform"), size: buffer_size::<ResolveUniform>(), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let rays_uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("scene3d_rays_uniform"), size: buffer_size::<RaysUniform>(), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d_resolve_bgl"),
            entries: &[uniform_entry(0), texture_entry(1), sampler_entry(2), texture_entry(3)],
        });
        let rays_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("scene3d_rays_bgl"), entries: &[uniform_entry(0), texture_entry(1), sampler_entry(2)] });
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene3d_depth_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("resolve.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("resolve.wgsl").into()) });
        let rays_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("godray3d.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("godray3d.wgsl").into()) });
        let resolve_pipeline = fullscreen(device, "scene3d_resolve", &[&resolve_bgl], &resolve_shader, "vs_fullscreen", "fs_resolve", surface_format);
        let mask_pipeline = fullscreen(device, "scene3d_rays_mask", &[&rays_bgl, &depth_bgl], &rays_shader, "vs_rays", "fs_mask", HDR_FORMAT);
        let march_pipeline = fullscreen(device, "scene3d_rays_march", &[&rays_bgl], &rays_shader, "vs_rays", "fs_march", HDR_FORMAT);
        let targets = Targets::new(device, width, height);
        let mut me = Self {
            groups: Groups {
                // Stand-ins, replaced just below once `me` can build them.
                resolve: device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &rays_bgl, entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: rays_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.mask_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                ] }),
                mask: device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &rays_bgl, entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: rays_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.mask_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                ] }),
                depth: None,
                march: device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &rays_bgl, entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: rays_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.mask_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                ] }),
            },
            targets,
            sampler,
            resolve_bgl,
            rays_bgl,
            depth_bgl,
            resolve_pipeline,
            mask_pipeline,
            march_pipeline,
            uniform,
            rays_uniform,
        };
        me.groups = me.groups_for(device, depth);
        Some(me)
    }

    fn groups_for(&self, device: &wgpu::Device, depth: Option<&wgpu::TextureView>) -> Groups {
        let t = &self.targets;
        let group = |label: &str, layout: &wgpu::BindGroupLayout, buf: &wgpu::Buffer, views: &[(u32, &wgpu::TextureView)]| {
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) }];
            for (b, v) in views {
                entries.push(wgpu::BindGroupEntry { binding: *b, resource: wgpu::BindingResource::TextureView(v) });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        Groups {
            resolve: group("scene3d_resolve_bg", &self.resolve_bgl, &self.uniform, &[(1, &t.hdr_view), (3, &t.rays_view)]),
            mask: group("scene3d_rays_mask_bg", &self.rays_bgl, &self.rays_uniform, &[(1, &t.hdr_view)]),
            depth: depth.map(|d| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scene3d_rays_depth_bg"),
                    layout: &self.depth_bgl,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(d) }],
                })
            }),
            march: group("scene3d_rays_march_bg", &self.rays_bgl, &self.rays_uniform, &[(1, &t.mask_view)]),
        }
    }

    /// The targets at a new size, and the bind groups onto them (and onto
    /// the new `depth`).
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32, depth: Option<&wgpu::TextureView>) {
        if width == 0 || height == 0 {
            return;
        }
        self.targets = Targets::new(device, width, height);
        self.groups = self.groups_for(device, depth);
    }

    pub fn hdr_view(&self) -> &wgpu::TextureView {
        &self.targets.hdr_view
    }

    pub fn resolve_bg(&self) -> &wgpu::BindGroup {
        &self.groups.resolve
    }

    /// The god rays into their target, from the scene drawn this frame. False
    /// if they can't be (no depth to read).
    pub fn draw_rays(&self, encoder: &mut wgpu::CommandEncoder) -> bool {
        let Some(depth) = self.groups.depth.as_ref() else { return false };
        let pass = |encoder: &mut wgpu::CommandEncoder, label: &str, view: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, groups: &[&wgpu::BindGroup]| {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            p.set_pipeline(pipeline);
            for (i, g) in groups.iter().enumerate() {
                p.set_bind_group(i as u32, g, &[]);
            }
            p.draw(0..3, 0..1);
        };
        pass(encoder, "scene3d_rays_mask", &self.targets.mask_view, &self.mask_pipeline, &[&self.groups.mask, depth]);
        pass(encoder, "scene3d_rays_march", &self.targets.rays_view, &self.march_pipeline, &[&self.groups.march]);
        true
    }

    pub fn write_uniforms(&self, queue: &wgpu::Queue, u: &ResolveUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(u));
    }

    pub fn write_rays(&self, queue: &wgpu::Queue, u: &RaysUniform) {
        queue.write_buffer(&self.rays_uniform, 0, bytemuck::bytes_of(u));
    }
}
