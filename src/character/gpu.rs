//! GPU side of one character: buffers, textures, two render pipelines
//! (opaque, cutout) and the morph compute pass.
//!
//! Independent of [`crate::renderer::Renderer`]: it takes a device, a queue
//! and a colour format, and draws into whatever pass it is handed — a
//! window, an offscreen PNG target, or an OpenXR eye.

use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use super::format::{Submesh, TexFormat, VChar, MAT_CUTOUT, MAT_DOUBLE_SIDED};

/// Views per frame (2 eyes; 4 leaves room for a desktop mirror/shots).
pub const MAX_VIEWS: u32 = 4;
const CAM_STRIDE: u64 = 256;
const MORPH_STRIDE: u64 = 256;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CamU { view_proj: [f32; 16], eye: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneU {
    model: [f32; 16],
    key_dir: [f32; 4],
    key_col: [f32; 4],
    fill_dir: [f32; 4],
    fill_col: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatU { color: [f32; 4], flags: [u32; 4] }

/// Lights for the one figure. Defaults: warm key from front-left-above,
/// cool fill from the right, soft sky.
#[derive(Clone, Copy, Debug)]
pub struct Lighting {
    pub key_dir: Vec3,
    pub key_col: Vec3,
    pub fill_dir: Vec3,
    pub fill_col: Vec3,
    pub sky: Vec3,
    pub ground: Vec3,
    pub exposure: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Lighting {
            key_dir: Vec3::new(0.5, 0.8, 0.9),
            key_col: Vec3::new(2.3, 2.1, 1.9),
            fill_dir: Vec3::new(-0.8, 0.3, 0.6),
            fill_col: Vec3::new(0.45, 0.5, 0.6),
            sky: Vec3::new(0.30, 0.32, 0.36),
            ground: Vec3::new(0.14, 0.12, 0.10),
            exposure: 1.0,
        }
    }
}

pub struct CharacterGpu {
    pos_base: wgpu::Buffer,
    pos_work: wgpu::Buffer,
    attrs: wgpu::Buffer,
    index: wgpu::Buffer,
    morph_ranges: Vec<(u32, u32)>,
    morph_params: wgpu::Buffer,
    morph_bg: Option<wgpu::BindGroup>,
    morph_pipe: wgpu::ComputePipeline,
    bones: wgpu::Buffer,
    cam: wgpu::Buffer,
    scene: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    mats: Vec<(wgpu::BindGroup, u32)>,
    /// Untextured stand-ins for the opaque materials (clay view).
    plain: Vec<wgpu::BindGroup>,
    /// Material names, file order (for [`CharacterGpu::hidden`]).
    pub mat_names: Vec<String>,
    /// Per material: skip it when drawing (layer tests, outfit toggles).
    pub hidden: Vec<bool>,
    /// Draw opaque materials untextured in a neutral clay; cutouts keep
    /// their textures, since their alpha is the shape.
    pub untextured: bool,
    submeshes: Vec<Submesh>,
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    pos_bytes: u64,
    pub samples: u32,
    /// Bytes this character holds on the GPU (buffers + textures).
    pub gpu_bytes: u64,
}

fn tex_format(f: TexFormat) -> wgpu::TextureFormat {
    match f { TexFormat::Bc7Srgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb, TexFormat::Bc5 => wgpu::TextureFormat::Bc5RgUnorm }
}

fn solid(device: &wgpu::Device, queue: &wgpu::Queue, px: [u8; 4], format: wgpu::TextureFormat) -> wgpu::TextureView {
    let t = device.create_texture_with_data(queue, &wgpu::TextureDescriptor {
        label: Some("char solid"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    }, wgpu::util::TextureDataOrder::LayerMajor, &px);
    t.create_view(&Default::default())
}

impl CharacterGpu {
    /// Features the device must have been created with.
    pub fn required_features() -> wgpu::Features { wgpu::Features::TEXTURE_COMPRESSION_BC }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, c: &VChar, color: wgpu::TextureFormat, samples: u32) -> Self {
        let mut gpu_bytes = 0u64;
        let mut buf = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            gpu_bytes += contents.len() as u64;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let pos_bytes: &[u8] = bytemuck::cast_slice(&c.positions);
        let pos_base = buf("char pos base", pos_bytes, wgpu::BufferUsages::COPY_SRC);
        let pos_work = buf("char pos", pos_bytes, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let attrs = buf("char attrs", bytemuck::cast_slice(&c.vertices), wgpu::BufferUsages::VERTEX);
        let index = buf("char index", bytemuck::cast_slice(&c.indices), wgpu::BufferUsages::INDEX);
        let mut entries: Vec<u32> = Vec::new();
        let mut morph_ranges = Vec::new();
        for m in &c.morphs {
            morph_ranges.push(((entries.len() / 3) as u32, m.entries.len() as u32));
            entries.extend(m.entries.iter().flatten());
        }
        let morph_entries = (!entries.is_empty()).then(|| buf("char morphs", bytemuck::cast_slice(&entries), wgpu::BufferUsages::STORAGE));
        let bones_size = (c.bones.len().max(1) * 64) as u64;
        gpu_bytes += bones_size + CAM_STRIDE * MAX_VIEWS as u64 + MORPH_STRIDE * c.morphs.len().max(1) as u64;
        let bones = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char bones"), size: bones_size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let cam = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char cam"), size: CAM_STRIDE * MAX_VIEWS as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let scene = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char scene"), size: std::mem::size_of::<SceneU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let morph_params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char morph params"), size: MORPH_STRIDE * c.morphs.len().max(1) as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        // Textures.
        let mut views = Vec::new();
        for t in &c.textures {
            let fmt = tex_format(t.format);
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("char tex"),
                size: wgpu::Extent3d { width: t.width, height: t.height, depth_or_array_layers: 1 },
                mip_level_count: t.mips.len() as u32, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: fmt, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
            });
            for (l, data) in t.mips.iter().enumerate() {
                let (w, h) = ((t.width >> l).max(4), (t.height >> l).max(4));
                queue.write_texture(
                    wgpu::ImageCopyTexture { texture: &tex, mip_level: l as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w / 4 * 16), rows_per_image: Some(h / 4) },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                gpu_bytes += data.len() as u64;
            }
            views.push(tex.create_view(&Default::default()));
        }
        let white = solid(device, queue, [255; 4], wgpu::TextureFormat::Rgba8UnormSrgb);
        let flat = solid(device, queue, [128, 128, 255, 255], wgpu::TextureFormat::Rgba8Unorm);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char sampler"),
            address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8, ..Default::default()
        });

        // Layouts.
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<CamU>() as u64) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char material"),
            entries: &[
                tex_entry(0), tex_entry(1),
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char frame"), layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &cam, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<CamU>() as u64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: scene.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
            ],
        });
        let mats = c.materials.iter().map(|m| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("char mat"),
                contents: bytemuck::bytes_of(&MatU { color: m.color, flags: [m.flags, 0, 0, 0] }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let pick = |i: i32, d| if i >= 0 { &views[i as usize] } else { d };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("char mat"), layout: &mat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(pick(m.base_tex, &white)) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(pick(m.normal_tex, &flat)) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
                ],
            });
            (bg, m.flags)
        }).collect();
        let plain = c.materials.iter().map(|m| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("char mat plain"),
                contents: bytemuck::bytes_of(&MatU { color: [0.72, 0.70, 0.68, 1.0], flags: [m.flags, 0, 0, 0] }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("char mat plain"), layout: &mat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&white) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&flat) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
                ],
            })
        }).collect();

        // Pipelines.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("character"), source: wgpu::ShaderSource::Wgsl(include_str!("character.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("char"), bind_group_layouts: &[&frame_layout, &mat_layout], push_constant_ranges: &[] });
        let vbufs = [
            wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] },
            wgpu::VertexBufferLayout { array_stride: 20, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![1 => Snorm16x2, 2 => Unorm16x2, 3 => Uint16x4, 4 => Unorm8x4] },
        ];
        let make = |cutout: bool| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if cutout { "char cutout" } else { "char opaque" }),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: "vs_main", buffers: &vbufs, compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader, entry_point: "fs_main", compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: color, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: if cutout { None } else { Some(wgpu::Face::Back) }, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: cutout && samples > 1 },
            multiview: None,
            cache: None,
        });
        let opaque = make(false);
        let cutout = make(true);

        let morph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("char morph"), source: wgpu::ShaderSource::Wgsl(include_str!("morph.wgsl").into()) });
        let morph_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char morph"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) }, count: None },
            ],
        });
        let morph_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("char morph"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&morph_layout], push_constant_ranges: &[] })),
            module: &morph_shader, entry_point: "cs_morph", compilation_options: Default::default(), cache: None,
        });
        let morph_bg = morph_entries.as_ref().map(|e| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char morph"), layout: &morph_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: e.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pos_work.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &morph_params, offset: 0, size: wgpu::BufferSize::new(16) }) },
            ],
        }));

        CharacterGpu {
            pos_base, pos_work, attrs, index, morph_ranges, morph_params, morph_bg, morph_pipe, bones, cam, scene, frame_bg, mats, plain,
            mat_names: c.materials.iter().map(|m| m.name.clone()).collect(), hidden: vec![false; c.materials.len()], untextured: false,
            submeshes: c.submeshes.clone(), opaque, cutout, pos_bytes: pos_bytes.len() as u64, samples, gpu_bytes,
        }
    }

    /// Upload this frame's state: skin matrices, the model transform,
    /// lights and the views (`(view_proj, eye)` each).
    pub fn upload(&self, queue: &wgpu::Queue, skin: &[Mat4], model: Mat4, light: &Lighting, views: &[(Mat4, Vec3)]) {
        queue.write_buffer(&self.bones, 0, bytemuck::cast_slice(skin));
        let v4 = |v: Vec3, w: f32| Vec4::new(v.x, v.y, v.z, w).to_array();
        let s = SceneU {
            model: model.to_cols_array(),
            key_dir: v4(light.key_dir, 0.0), key_col: v4(light.key_col, 0.0),
            fill_dir: v4(light.fill_dir, 0.0), fill_col: v4(light.fill_col, 0.0),
            sky: v4(light.sky, 0.0), ground: v4(light.ground, 0.0),
            params: [light.exposure, if self.samples > 1 { 1.0 } else { 0.0 }, 0.0, 0.0],
        };
        queue.write_buffer(&self.scene, 0, bytemuck::bytes_of(&s));
        for (i, (vp, eye)) in views.iter().take(MAX_VIEWS as usize).enumerate() {
            let c = CamU { view_proj: vp.to_cols_array(), eye: v4(*eye, 1.0) };
            queue.write_buffer(&self.cam, i as u64 * CAM_STRIDE, bytemuck::bytes_of(&c));
        }
    }

    /// Reset positions and apply morph `weights` (index = morph order in
    /// the file). Must be encoded before any pass that draws.
    pub fn encode_morphs(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, weights: &[f32]) {
        enc.copy_buffer_to_buffer(&self.pos_base, 0, &self.pos_work, 0, self.pos_bytes);
        let Some(bg) = &self.morph_bg else { return };
        let active: Vec<usize> = (0..self.morph_ranges.len()).filter(|&i| weights.get(i).is_some_and(|w| w.abs() > 1e-3)).collect();
        if active.is_empty() { return; }
        for &i in &active {
            let (first, count) = self.morph_ranges[i];
            let p: [u32; 4] = [first, count, weights[i].to_bits(), 0];
            queue.write_buffer(&self.morph_params, i as u64 * MORPH_STRIDE, bytemuck::bytes_of(&p));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("char morph"), timestamp_writes: None });
        pass.set_pipeline(&self.morph_pipe);
        for &i in &active {
            pass.set_bind_group(0, bg, &[(i as u64 * MORPH_STRIDE) as u32]);
            pass.dispatch_workgroups(self.morph_ranges[i].1.div_ceil(64), 1, 1);
        }
    }

    /// Draw into an open pass using view slot `view`.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, view: u32) {
        pass.set_bind_group(0, &self.frame_bg, &[(view as u64 * CAM_STRIDE) as u32]);
        pass.set_vertex_buffer(0, self.pos_work.slice(..));
        pass.set_vertex_buffer(1, self.attrs.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        for cut in [false, true] {
            pass.set_pipeline(if cut { &self.cutout } else { &self.opaque });
            for s in &self.submeshes {
                let m = s.material as usize;
                let (bg, flags) = &self.mats[m];
                if ((flags & (MAT_CUTOUT | MAT_DOUBLE_SIDED)) != 0) != cut || self.hidden.get(m) == Some(&true) { continue; }
                let plain = self.untextured && flags & MAT_CUTOUT == 0;
                pass.set_bind_group(1, if plain { &self.plain[m] } else { bg }, &[]);
                pass.draw_indexed(s.first..s.first + s.count, 0, 0..1);
            }
        }
    }
}

/// Colour (MSAA) + depth attachments for one view size.
pub struct Targets {
    pub msaa: Option<wgpu::TextureView>,
    pub depth: wgpu::TextureView,
    pub size: (u32, u32),
}

impl Targets {
    pub fn new(device: &wgpu::Device, size: (u32, u32), color: wgpu::TextureFormat, samples: u32) -> Self {
        let mk = |format, label| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label), size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        }).create_view(&Default::default());
        Targets { msaa: (samples > 1).then(|| mk(color, "char msaa")), depth: mk(DEPTH_FORMAT, "char depth"), size }
    }

    /// Begin a pass that renders here and resolves into `out`.
    pub fn pass<'e>(&'e self, enc: &'e mut wgpu::CommandEncoder, out: &'e wgpu::TextureView, clear: wgpu::Color) -> wgpu::RenderPass<'e> {
        let (view, resolve) = match &self.msaa { Some(m) => (m, Some(out)), None => (out, None) };
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("char"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view, resolve_target: resolve,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store } },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: None, occlusion_query_set: None,
        })
    }
}
