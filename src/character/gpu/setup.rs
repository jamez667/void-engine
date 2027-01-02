//! Builds a [`CharacterGpu`]: buffers, textures, bind group layouts/groups
//! and every render/compute pipeline, all from one [`VChar`].

use wgpu::util::DeviceExt;

use crate::character::format::{TexFormat, VChar, MAT_DOUBLE_SIDED};
use crate::character::cloth_sim::{self, ClothRole, ClothSim};
use crate::character::hair_sim::{self, HairSim};
use crate::character::swing::{self, Swing, MAX_PARTICLES};

use super::{
    CamU, CharacterGpu, LightsU, MatU, SceneU, SURF_STOCK, CAM_STRIDE, DENTS_SIZE, DEPTH_FORMAT, FLESH_SIZE, LUT_SIZE, MAX_VIEWS, MORPH_STRIDE, SHADOW_SIZE,
};

fn tex_format(f: TexFormat) -> wgpu::TextureFormat {
    match f {
        TexFormat::Bc7Srgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        TexFormat::Bc5 => wgpu::TextureFormat::Bc5RgUnorm,
        TexFormat::Bc4 => wgpu::TextureFormat::Bc4RUnorm,
        // Mobile/PowerVR counterparts: no BC support, ASTC instead (see
        // `required_features`), or plain RGBA8 on a device with neither.
        TexFormat::Astc4x4Srgb => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B4x4, channel: wgpu::AstcChannel::UnormSrgb },
        TexFormat::Astc4x4Unorm => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B4x4, channel: wgpu::AstcChannel::Unorm },
        // Coarser footprints for surfaces that don't need 4x4's detail (mobile.rs's bake picks
        // these for clothing, keeping 4x4 for face/eyes/hair) -- same wgpu feature either way.
        TexFormat::Astc6x6Srgb => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B6x6, channel: wgpu::AstcChannel::UnormSrgb },
        TexFormat::Astc6x6Unorm => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B6x6, channel: wgpu::AstcChannel::Unorm },
        TexFormat::Astc8x8Srgb => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B8x8, channel: wgpu::AstcChannel::UnormSrgb },
        TexFormat::Astc8x8Unorm => wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B8x8, channel: wgpu::AstcChannel::Unorm },
        TexFormat::Rgba8Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TexFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
    }
}

fn solid(device: &wgpu::Device, queue: &wgpu::Queue, px: &[u8], format: wgpu::TextureFormat) -> wgpu::TextureView {
    let t = device.create_texture_with_data(queue, &wgpu::TextureDescriptor {
        label: Some("char solid"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    }, wgpu::util::TextureDataOrder::LayerMajor, px);
    t.create_view(&Default::default())
}

/// Depth state for anything drawn into the shadow map: slope-scaled bias
/// against acne (receivers also offset along their normal).
pub fn shadow_depth() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::LessEqual, stencil: Default::default(),
        bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
    }
}

/// [`CharacterGpu::new_with`] options beyond the device/character/target
/// `new` already took. Defaulted so `new` keeps working unchanged.
#[derive(Clone, Copy, Debug)]
pub struct CharacterGpuOpts {
    /// Run the hair compute pipelines (strand physics). When `false`, or
    /// when the device's `max_storage_buffers_per_shader_stage` is below
    /// what the hair sim's two bind groups need (currently 10 — see
    /// `hair_sim::sim`), hair is skinned rigidly with no physics instead;
    /// the sim is simply never built, the same path an asset with no hair
    /// at all already takes.
    pub hair_sim: bool,
    /// Build and keep lighting her from a real shadow map. When `false`, the
    /// map shrinks to 1x1 and is cleared once, at setup, to the far plane
    /// (`1.0`): every comparison-sampler tap then reads "no occluder", i.e.
    /// fully lit, so a caller that also skips calling
    /// [`CharacterGpu::shadow_pass`]/[`CharacterGpu::draw_shadow`] each frame
    /// gets fixed, shadowless lighting with no per-frame shadow pass and no
    /// `SHADOW_SIZE`² allocation — for a tile GPU (mobile) where a live
    /// shadow map isn't worth its cost. Desktop is unaffected: this defaults
    /// to `true`, and `new` (which every existing caller still uses) doesn't
    /// expose it.
    pub shadows: bool,
    /// Build and use the `cutout_masked` pipeline (`fs_masked`, a manual
    /// `@builtin(sample_mask)` fragment output standing in for hardware
    /// alpha-to-coverage — see its doc comment) when `premultiply_cutout` is
    /// set on a 4x target. `false` falls back to the plain alpha-to-coverage
    /// `cutout` pipeline instead (`CharacterGpu::draw`'s `masked.unwrap_or`),
    /// which still honours `premultiply_cutout` through `fs_main`'s own
    /// `scene.params.z` term, just without `fs_masked`'s extra fix-up for a
    /// frame that's read back and alpha-composited in software (Windows'
    /// `UpdateLayeredWindow`, the one thing that actually needs it). PowerVR's
    /// driver (`vulkan.powervr.so`, seen on a Pixel's "PowerVR D-Series
    /// DXT-48-1536 MC1") has been seen to SIGSEGV its own fragment shader
    /// compiler specifically on `fs_masked`'s `sample_mask` output, so mobile
    /// turns this off. Desktop is unaffected: this defaults to `true`.
    pub sample_mask: bool,
    /// Which materials are cloth (docs/specs/02-cloth.md): each material's
    /// name to its [`ClothRole`]. `None` (the default) for no cloth sim;
    /// it's also skipped on a device short of storage buffers, as the hair's
    /// is, and every garment is then skinned as exported.
    pub cloth: Option<fn(&str) -> ClothRole>,
    /// Draw cutouts (her hair) in two passes on a 1x target: depth only
    /// (`fs_cut_depth`, just the alpha test), then shaded at depth `Equal`,
    /// so each pixel is shaded once however many hair cards cover it. For a
    /// GPU where fragment shading is the cost (the Pi's V3D: layered hair
    /// cards were ~70% of its frame). Ignored with MSAA, whose alpha to
    /// coverage needs every card's partial coverage. Defaults to `false`.
    pub cutout_prepass: bool,
    /// A cheaper shader for a small GPU (the Pi's V3D, where this halved
    /// the frame), for a view where nothing touches her and her arms stay
    /// put: no fingertip dents, soft-flesh jiggle, soft flesh or arm
    /// press (their per-vertex loops), and no normal map, roughness map or
    /// room point lights. Defaults to `false`.
    pub lite: bool,
    /// Drawn as cut paper: flat colours in a few shades, and the frame's alpha is how near each
    /// point is (the shader's `height`), not coverage, for the caller's own pass to lay shadows by.
    /// For a 1x target. Defaults to `false`.
    pub paper: bool,
}

impl Default for CharacterGpuOpts {
    fn default() -> Self { Self { hair_sim: true, shadows: true, sample_mask: true, cloth: None, cutout_prepass: false, lite: false, paper: false } }
}

impl CharacterGpu {
    /// Features the device must have been created with, for `c`'s actual
    /// textures — BC for any BC7/BC5/BC4 texture, ASTC for any ASTC one.
    /// Uncompressed RGBA8 textures need neither. A character packed with a
    /// mix (unusual, but not disallowed) needs both.
    pub fn required_features(c: &VChar) -> wgpu::Features {
        let mut f = wgpu::Features::empty();
        for t in &c.textures {
            match t.format {
                TexFormat::Bc7Srgb | TexFormat::Bc5 | TexFormat::Bc4 => f |= wgpu::Features::TEXTURE_COMPRESSION_BC,
                // One wgpu feature covers every ASTC block footprint (4x4 through 12x12), so
                // 6x6/8x8 need nothing beyond what 4x4 already asked for.
                TexFormat::Astc4x4Srgb | TexFormat::Astc4x4Unorm
                | TexFormat::Astc6x6Srgb | TexFormat::Astc6x6Unorm
                | TexFormat::Astc8x8Srgb | TexFormat::Astc8x8Unorm => f |= wgpu::Features::TEXTURE_COMPRESSION_ASTC,
                TexFormat::Rgba8Srgb | TexFormat::Rgba8Unorm => {}
            }
        }
        f
    }

    /// Limits to create the device with: wgpu's defaults, but every storage
    /// buffer the adapter has per shader stage (up to 16). A device reports
    /// the limits it was asked for, not the adapter's, and the defaults' 8 is
    /// under what the hair sim needs (see `new_with`), so a device made with
    /// plain defaults runs her with no hair physics.
    pub fn required_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        let most = adapter.limits().max_storage_buffers_per_shader_stage.min(16);
        wgpu::Limits { max_storage_buffers_per_shader_stage: most, ..wgpu::Limits::default() }
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, c: &VChar, color: wgpu::TextureFormat, samples: u32) -> Self {
        Self::new_with(device, queue, c, color, samples, CharacterGpuOpts::default())
    }

    pub fn new_with(device: &wgpu::Device, queue: &wgpu::Queue, c: &VChar, color: wgpu::TextureFormat, samples: u32, opts: CharacterGpuOpts) -> Self {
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
        let scene = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char scene"), size: (std::mem::size_of::<SceneU>() + DENTS_SIZE) as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let flesh_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char flesh"), size: FLESH_SIZE as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        gpu_bytes += FLESH_SIZE as u64;
        let lights = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char lights"), size: std::mem::size_of::<LightsU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // No live shadow map when `opts.shadows` is off: a 1x1 texture, cleared once below to the
        // far plane so every comparison-sampler tap reads "no occluder" (fully lit), instead of
        // the full `SHADOW_SIZE`² allocation a caller that never renders into it wouldn't use.
        let shadow_size = if opts.shadows { SHADOW_SIZE } else { 1 };
        let shadow_view = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("char shadow map"),
            size: wgpu::Extent3d { width: shadow_size, height: shadow_size, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        }).create_view(&Default::default());
        gpu_bytes += shadow_size as u64 * shadow_size as u64 * 4;
        if !opts.shadows {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("char shadow clear") });
            enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("char shadow clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None,
            });
            queue.submit(Some(enc.finish()));
        }
        // Comparison sampler: hardware PCF, four taps blended per sample.
        let shadow_smp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char shadow"),
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default()
        });
        // Hair sim needs 10 storage buffers in a stage across its two bind
        // groups (see `hair_sim::sim`), over wgpu's default-limits guarantee
        // of 8; skip it on `opts.hair_sim == false` or a device that falls
        // short, same as having no hair at all (rigid skin, no physics).
        // Cloth is laid out first (up to half the particles) and the hair
        // takes what's left; in the index space, hair's come first (`swing`).
        let sims = device.limits().max_storage_buffers_per_shader_stage >= 10;
        // Cloth's stage takes eleven: its nine, and her skin's two (cloth_sim::sim).
        let cloth_plan = opts.cloth.filter(|_| device.limits().max_storage_buffers_per_shader_stage >= 11).and_then(|role| cloth_sim::plan(c, role, MAX_PARTICLES / 2));
        let nc = cloth_plan.as_ref().map_or(0, |b| b.count());
        let hair_plan = if opts.hair_sim && sims { hair_sim::plan(c, MAX_PARTICLES - nc as usize) } else { None };
        let nh = hair_plan.as_ref().map_or(0, |b| b.count());
        let bind = swing::merge(&[(hair_plan.as_ref().map_or(&[][..], |b| b.bind()), nh), (cloth_plan.as_ref().map_or(&[][..], |b| b.bind()), nc)]);
        let swing = Swing::new(device, &bind, nh + nc);
        let hair = HairSim::new(device, hair_plan, &scene, &bones, &swing.disp);
        let cloth = cloth_plan.map(|b| ClothSim::new(device, b, &scene, &bones, &swing.disp, nh));
        gpu_bytes += swing.bytes + hair.bytes + cloth.as_ref().map_or(0, |s| s.bytes);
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
            // Generalized over the block size so this covers every block
            // format (BC and every ASTC footprint) and the 1x1 "block"
            // uncompressed RGBA8 fallback with the same arithmetic.
            // `div_ceil`, not plain division: a power-of-two mip dimension
            // (after the `.max(dim)` floor below) is always an exact
            // multiple of 4 or 8, but never generally of 6 -- a 6x6 texture
            // whose mip is e.g. 8 texels wide still covers 2 blocks across
            // (the second one partly past the edge), not 1. Already-exact
            // divisions (every other format here) are unaffected.
            let dim = t.format.block_dim();
            for (l, data) in t.mips.iter().enumerate() {
                let (w, h) = ((t.width >> l).max(dim), (t.height >> l).max(dim));
                queue.write_texture(
                    wgpu::ImageCopyTexture { texture: &tex, mip_level: l as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    data,
                    wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w.div_ceil(dim) * t.format.block_bytes()), rows_per_image: Some(h.div_ceil(dim)) },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                gpu_bytes += data.len() as u64;
            }
            views.push(tex.create_view(&Default::default()));
        }
        let white = solid(device, queue, &[255; 4], wgpu::TextureFormat::Rgba8UnormSrgb);
        let flat = solid(device, queue, &[128, 128, 255, 255], wgpu::TextureFormat::Rgba8Unorm);
        let no_rough = solid(device, queue, &[128], wgpu::TextureFormat::R8Unorm);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char sampler"),
            address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8, ..Default::default()
        });

        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("char display lut"),
            size: wgpu::Extent3d { width: LUT_SIZE, height: LUT_SIZE, depth_or_array_layers: LUT_SIZE },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8UnormSrgb, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        gpu_bytes += (LUT_SIZE * LUT_SIZE * LUT_SIZE * 4) as u64;
        let lut_smp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char display lut"),
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
        });

        // Layouts.
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<CamU>() as u64) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 10, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        // The shadow pass can't bind the map it's drawing into.
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                // The hair sim's swing, for the shadow passes.
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 10, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char shadow"), layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: scene.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: swing.bind.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: swing.disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: flesh_buf.as_entire_binding() },
            ],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char material"),
            entries: &[
                tex_entry(0), tex_entry(1), tex_entry(4),
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char frame"), layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &cam, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<CamU>() as u64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: scene.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_smp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&lut.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&lut_smp) },
                wgpu::BindGroupEntry { binding: 8, resource: swing.bind.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: swing.disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: flesh_buf.as_entire_binding() },
            ],
        });
        let (mut mats, mat_bufs): (Vec<(wgpu::BindGroup, u32)>, Vec<_>) = c.materials.iter().map(|m| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("char mat"),
                contents: bytemuck::bytes_of(&MatU { color: m.color, flags: [m.flags, u32::from(m.name.contains("Hair")), 0, 0], iris: [0.0; 4], thin: [0.0; 4], surf: [SURF_STOCK[0], if m.rough_tex >= 0 { 1.0 } else { 0.0 }, 0.0, 0.0] }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let pick = |i: i32, d| if i >= 0 { &views[i as usize] } else { d };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("char mat"), layout: &mat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(pick(m.base_tex, &white)) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(pick(m.normal_tex, &flat)) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(pick(m.rough_tex, &no_rough)) },
                ],
            });
            ((bg, m.flags), u)
        }).unzip();
        // Simulated cloth folds over and shows its back: drawn two sided.
        for m in cloth.iter().flat_map(|c| c.materials()) { mats[m as usize].1 |= MAT_DOUBLE_SIDED; }
        let plain = c.materials.iter().map(|m| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("char mat plain"),
                contents: bytemuck::bytes_of(&MatU { color: [0.72, 0.70, 0.68, 1.0], flags: [m.flags, 0, 0, 0], iris: [0.0; 4], thin: [0.0; 4], surf: SURF_STOCK }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("char mat plain"), layout: &mat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&white) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&flat) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&no_rough) },
                ],
            })
        }).collect();

        // Pipelines.
        // `lite`: source edits, not override constants (naga 22's SPIR-V writer panics on an
        // override as a loop bound).
        let src = include_str!("../character.wgsl");
        let src: std::borrow::Cow<str> = if !opts.lite { src.into() } else {
            src.replace("const DENTS: i32 = 16;", "const DENTS: i32 = 0;").replace("const JIGGLES: i32 = 4;", "const JIGGLES: i32 = 0;")
                .replace("const ARMS: i32 = 6;", "const ARMS: i32 = 0;").replace("const LITE: bool = false;", "const LITE: bool = true;").into()
        };
        let src = if opts.paper { src.replace("const PAPER: bool = false;", "const PAPER: bool = true;").into() } else { src };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("character"), source: wgpu::ShaderSource::Wgsl(src) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("char"), bind_group_layouts: &[&frame_layout, &mat_layout], push_constant_ranges: &[] });
        let vbufs = [
            wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] },
            wgpu::VertexBufferLayout { array_stride: 20, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![1 => Snorm16x2, 2 => Unorm16x2, 3 => Uint16x4, 4 => Unorm8x4] },
        ];
        // `masked`: the cutout pass writing its own sample mask (fs_masked)
        // in place of hardware alpha to coverage.
        let make = |cutout: bool, masked: bool| {
            let label = if masked { "char cutout masked" } else if cutout { "char cutout" } else { "char opaque" };
            log::info!("char gpu: creating render pipeline {label:?}");
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: "vs_main", buffers: &vbufs, compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader, entry_point: if masked { "fs_masked" } else { "fs_main" }, compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: color, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { cull_mode: if cutout { None } else { Some(wgpu::Face::Back) }, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: cutout && !masked && samples > 1 },
                multiview: None,
                cache: None,
            })
        };
        let opaque = make(false, false);
        let cutout = make(true, false);
        let cutout_masked = (samples == 4 && opts.sample_mask).then(|| make(true, true));
        // `cutout_prepass`'s two pipelines: depth only, then shaded at depth Equal.
        let cutout_prepass = (samples == 1 && opts.cutout_prepass).then(|| {
            let make = |depth: bool| {
                let label = if depth { "char cutout depth" } else { "char cutout equal" };
                log::info!("char gpu: creating render pipeline {label:?}");
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState { module: &shader, entry_point: "vs_main", buffers: &vbufs, compilation_options: Default::default() },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader, entry_point: if depth { "fs_cut_depth" } else { "fs_cut_equal" }, compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState { format: color, blend: None, write_mask: if depth { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL } })],
                    }),
                    primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT, depth_write_enabled: depth,
                        depth_compare: if depth { wgpu::CompareFunction::Less } else { wgpu::CompareFunction::Equal },
                        stencil: Default::default(), bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
                    multiview: None,
                    cache: None,
                })
            };
            (make(true), make(false))
        });
        // Premultiplied over what's there, testing depth but not writing it.
        log::info!("char gpu: creating render pipeline \"char cutout soft\"");
        let soft = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("char cutout soft"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: "vs_main", buffers: &vbufs, compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader, entry_point: "fs_soft", compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: color, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH_FORMAT, depth_write_enabled: false, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });
        // Skipped entirely when shadows are off, not just unused: a tile GPU
        // (mobile) that never calls `shadow_pass`/`draw_shadow` gets nothing
        // out of having built them, and PowerVR's driver has been seen to
        // SIGSEGV in its own fragment shader compiler on `shadow_cut_pipe`'s
        // `fs_shadow_cut` (a depth-only alpha-tested fragment shader with no
        // colour target) -- see `CharacterGpuOpts::shadows`.
        let (shadow_pipe, shadow_cut_pipe) = if opts.shadows {
            log::info!("char gpu: creating render pipeline \"char shadow\"");
            let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("char shadow"),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("char shadow"), bind_group_layouts: &[&shadow_layout], push_constant_ranges: &[] })),
                vertex: wgpu::VertexState { module: &shader, entry_point: "vs_shadow", buffers: &vbufs, compilation_options: Default::default() },
                fragment: None,
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(shadow_depth()),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });
            log::info!("char gpu: creating render pipeline \"char shadow cutout\"");
            let shadow_cut_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("char shadow cutout"),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("char shadow cutout"), bind_group_layouts: &[&shadow_layout, &mat_layout], push_constant_ranges: &[] })),
                vertex: wgpu::VertexState { module: &shader, entry_point: "vs_shadow_cut", buffers: &vbufs, compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: "fs_shadow_cut", targets: &[], compilation_options: Default::default() }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(shadow_depth()),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });
            (Some(shadow_pipe), Some(shadow_cut_pipe))
        } else {
            log::info!("char gpu: skipping shadow/shadow-cutout pipelines (opts.shadows=false)");
            (None, None)
        };

        let morph_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("char morph"), source: wgpu::ShaderSource::Wgsl(include_str!("../morph.wgsl").into()) });
        let morph_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char morph"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) }, count: None },
            ],
        });
        log::info!("char gpu: creating compute pipeline \"char morph\"");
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
            pos_base, pos_work, attrs, index, morph_ranges, morph_params, morph_bg, morph_pipe, bones, cam, scene, flesh_buf, frame_bg, mats, mat_bufs, plain,
            mat_colors: c.materials.iter().map(|m| m.color).collect(),
            mat_names: c.materials.iter().map(|m| m.name.clone()).collect(), hidden: vec![false; c.materials.len()], rigid: vec![false; c.materials.len()], untextured: false, premultiply_cutout: false, debug_view: 0,
            submeshes: c.submeshes.clone(), opaque, cutout, cutout_masked, cutout_prepass, soft, soft_on: Default::default(), lights, shadow_view, shadow_smp, shadow_bg, shadow_pipe, shadow_cut_pipe, lut, hair, cloth, flesh: None, hair_dt: None, pos_bytes: pos_bytes.len() as u64, samples, gpu_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_textures(textures: Vec<crate::character::format::Texture>) -> VChar {
        VChar { textures, ..Default::default() }
    }

    #[test]
    fn required_features_is_empty_for_a_characterless_vchar() {
        assert_eq!(CharacterGpu::required_features(&VChar::default()), wgpu::Features::empty());
    }

    #[test]
    fn required_features_asks_for_bc_when_textures_are_bc() {
        let c = with_textures(vec![
            crate::character::format::Texture { format: TexFormat::Bc7Srgb, width: 4, height: 4, mips: vec![vec![0; 16]] },
            crate::character::format::Texture { format: TexFormat::Bc5, width: 4, height: 4, mips: vec![vec![0; 16]] },
        ]);
        let f = CharacterGpu::required_features(&c);
        assert!(f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC));
        assert!(!f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC));
    }

    #[test]
    fn required_features_asks_for_astc_when_textures_are_astc() {
        let c = with_textures(vec![
            crate::character::format::Texture { format: TexFormat::Astc4x4Srgb, width: 4, height: 4, mips: vec![vec![0; 16]] },
            crate::character::format::Texture { format: TexFormat::Astc4x4Unorm, width: 4, height: 4, mips: vec![vec![0; 16]] },
        ]);
        let f = CharacterGpu::required_features(&c);
        assert!(f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC));
        assert!(!f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC));
    }

    #[test]
    fn required_features_asks_for_neither_when_textures_are_rgba8() {
        let c = with_textures(vec![
            crate::character::format::Texture { format: TexFormat::Rgba8Srgb, width: 4, height: 4, mips: vec![vec![0; 64]] },
            crate::character::format::Texture { format: TexFormat::Rgba8Unorm, width: 4, height: 4, mips: vec![vec![0; 64]] },
        ]);
        assert_eq!(CharacterGpu::required_features(&c), wgpu::Features::empty());
    }

    #[test]
    fn new_tex_formats_map_to_correct_wgpu_formats() {
        assert_eq!(tex_format(TexFormat::Astc4x4Srgb), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B4x4, channel: wgpu::AstcChannel::UnormSrgb });
        assert_eq!(tex_format(TexFormat::Astc4x4Unorm), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B4x4, channel: wgpu::AstcChannel::Unorm });
        assert_eq!(tex_format(TexFormat::Astc6x6Srgb), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B6x6, channel: wgpu::AstcChannel::UnormSrgb });
        assert_eq!(tex_format(TexFormat::Astc6x6Unorm), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B6x6, channel: wgpu::AstcChannel::Unorm });
        assert_eq!(tex_format(TexFormat::Astc8x8Srgb), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B8x8, channel: wgpu::AstcChannel::UnormSrgb });
        assert_eq!(tex_format(TexFormat::Astc8x8Unorm), wgpu::TextureFormat::Astc { block: wgpu::AstcBlock::B8x8, channel: wgpu::AstcChannel::Unorm });
        assert_eq!(tex_format(TexFormat::Rgba8Srgb), wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(tex_format(TexFormat::Rgba8Unorm), wgpu::TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn required_features_asks_for_astc_when_textures_are_astc_6x6_or_8x8() {
        let c = with_textures(vec![
            crate::character::format::Texture { format: TexFormat::Astc6x6Srgb, width: 6, height: 6, mips: vec![vec![0; 16]] },
            crate::character::format::Texture { format: TexFormat::Astc8x8Unorm, width: 8, height: 8, mips: vec![vec![0; 16]] },
        ]);
        let f = CharacterGpu::required_features(&c);
        assert!(f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC));
        assert!(!f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC));
    }

    /// An 8-texel-wide mip of a 6x6-block texture isn't a multiple of 6 (no power of two ever
    /// is) -- `div_ceil`, not the plain division this upload used before, must round that up to
    /// 2 blocks across so `write_texture`'s declared layout matches the full-block-per-edge data
    /// `imgio`'s encoder actually produced. A real device validates this; a wrong stride here
    /// would be a validation error (debug) or silently wrong pixels (release), not a panic from
    /// this crate's own code, so this test only proves it builds without the GPU rejecting it.
    #[test]
    fn character_gpu_uploads_astc_6x6_with_a_non_aligned_mip() {
        let Some((device, queue)) = headless_device_with(wgpu::Features::TEXTURE_COMPRESSION_ASTC) else { return };
        let c = with_textures(vec![crate::character::format::Texture {
            format: TexFormat::Astc6x6Srgb,
            width: 8, height: 8,
            // mip0: div_ceil(8,6) = 2 blocks/side = 4 blocks * 16 bytes. mip1 (4 -> floored to
            // the 6-texel block minimum): 1 block * 16 bytes.
            mips: vec![vec![0; 64], vec![0; 16]],
        }]);
        let _gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, shadows: false, sample_mask: false, cloth: None, cutout_prepass: false, lite: false, paper: false });
    }

    #[test]
    fn character_gpu_opts_default_keeps_shadows_on() {
        assert!(CharacterGpuOpts::default().shadows);
    }

    #[test]
    fn character_gpu_opts_default_keeps_sample_mask_on() {
        assert!(CharacterGpuOpts::default().sample_mask);
    }

    /// Headless device, skipped (not failed) when no adapter is available — same convention as
    /// `tests/materials_render.rs`, so CI without a GPU stays green.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        headless_device_with(wgpu::Features::empty())
    }

    /// `headless_device`, requesting `features` — also skipped (not failed) when the adapter
    /// can't grant them (e.g. no ASTC support), same reasoning as a missing adapter entirely.
    fn headless_device_with(features: wgpu::Features) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor { label: Some("char gpu opts test"), required_features: features, required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::default() },
            None,
        )).ok()
    }

    /// `shadows: false` builds without a live shadow map and without crashing — the path a
    /// real device (`new_with`'s shadow texture shrink + one-time clear) must take without a
    /// panic or a validation error for the mobile head to use it at all.
    #[test]
    fn character_gpu_builds_with_shadows_off() {
        let Some((device, queue)) = headless_device() else { return };
        let c = VChar::default();
        let _gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, shadows: false, sample_mask: false, cloth: None, cutout_prepass: false, lite: false, paper: false });
    }

    /// `lite` edits the shader's source (see `new_with`): the edited shader, with `cutout_prepass`'s
    /// pipelines, must still pass validation.
    #[test]
    fn character_gpu_builds_lite_with_cutout_prepass() {
        let Some((device, queue)) = headless_device() else { return };
        let c = VChar::default();
        let src = include_str!("../character.wgsl");
        for line in ["const DENTS: i32 = 16;", "const JIGGLES: i32 = 4;", "const ARMS: i32 = 6;", "const LITE: bool = false;"] { assert!(src.contains(line), "{line}"); }
        let gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, shadows: false, sample_mask: false, cloth: None, cutout_prepass: true, lite: true, paper: false });
        assert!(gpu.cutout_prepass.is_some());
    }

    /// `paper` edits the shader's source too, on its own and along with `lite`.
    #[test]
    fn character_gpu_builds_paper() {
        assert!(include_str!("../character.wgsl").contains("const PAPER: bool = false;"));
        let Some((device, queue)) = headless_device() else { return };
        let c = VChar::default();
        for lite in [false, true] {
            let _gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts { hair_sim: false, shadows: false, sample_mask: false, cloth: None, cutout_prepass: true, lite, paper: true });
        }
    }

    /// The default path (`shadows: true`, same as plain `new`) still builds, so this option
    /// can't have broken desktop's real shadow map.
    #[test]
    fn character_gpu_builds_with_shadows_on() {
        let Some((device, queue)) = headless_device() else { return };
        let c = VChar::default();
        let _gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 1, CharacterGpuOpts::default());
    }

    /// `sample_mask: false` at 4x MSAA skips `cutout_masked` (no `fs_masked` compile at all) and
    /// still builds cleanly — the path mobile's PowerVR workaround needs.
    #[test]
    fn character_gpu_builds_with_sample_mask_off_at_4x_msaa() {
        let Some((device, queue)) = headless_device() else { return };
        let c = VChar::default();
        let _gpu = CharacterGpu::new_with(&device, &queue, &c, wgpu::TextureFormat::Rgba8UnormSrgb, 4, CharacterGpuOpts { hair_sim: false, shadows: false, sample_mask: false, cloth: None, cutout_prepass: false, lite: false, paper: false });
    }
}
