//! GPU side of one character: buffers, textures, two render pipelines
//! (opaque, cutout) and the morph compute pass.
//!
//! Independent of [`crate::renderer::Renderer`]: it takes a device, a queue
//! and a colour format, and draws into whatever pass it is handed — a
//! window, an offscreen PNG target, or an OpenXR eye.

use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use super::format::{Submesh, TexFormat, VChar, MAT_CUTOUT, MAT_DOUBLE_SIDED, MAT_EYE};
use super::hair_sim::HairSim;

/// Views per frame (2 eyes; 4 leaves room for a desktop mirror/shots).
pub const MAX_VIEWS: u32 = 4;
const CAM_STRIDE: u64 = 256;
const MORPH_STRIDE: u64 = 256;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Point lights per frame (the caller picks which; the rest are left out).
pub const MAX_LIGHTS: usize = 16;
/// The one shadow map's size, texels a side.
pub const SHADOW_SIZE: u32 = 2048;

/// A point light, world metres: lights what's within `radius`, fading to
/// nothing there (`(1 - d/r)^2`, as the engine's 3D renderer).
#[derive(Clone, Copy, Debug)]
pub struct PointLight { pub pos: Vec3, pub radius: f32, pub color: Vec3 }

/// The lights block, shared with any other pipeline drawn alongside her
/// (see [`CharacterGpu::lit`]). Must match `Lights` in character.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LightsU {
    /// x count, y shadow map on.
    info: [f32; 4],
    shadow: [f32; 16],
    /// xyz position, w radius; rgb colour.
    lights: [[f32; 8]; MAX_LIGHTS],
}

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
    front_dir: [f32; 4],
    front_col: [f32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    params: [f32; 4],
    /// x display LUT on, y cutout softness, z environment reflection (see [`Lighting`]).
    look: [f32; 4],
}

/// Presses after the scene block (see [`CharacterGpu::set_dents`]): six per
/// hand (five fingertips and the palm) and four more (a lap under her).
pub const DENTS: usize = 16;
/// Soft spots swinging on springs, after the dents (see [`CharacterGpu::set_jiggles`]).
pub const JIGGLES: usize = 4;
const DENTS_SIZE: usize = DENTS * 48 + JIGGLES * 32;

/// Something pressing on her, for [`CharacterGpu::set_dents`]. A zero `r` is none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dent {
    /// Centre, world metres.
    pub at: Vec3,
    /// Her body's outward normal there.
    pub out: Vec3,
    /// Its radius: layers within it of the centre are pushed out to it.
    pub r: f32,
    /// How wide the dent spreads over her (metres); 0 for a fingertip's.
    pub wide: f32,
    /// How far it sinks into her skin: that much flesh squishes out around it.
    pub sink: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatU { color: [f32; 4], flags: [u32; 4], iris: [f32; 4], thin: [f32; 4], surf: [f32; 4] }

/// `MatU::surf` until [`CharacterGpu::set_roughness`]: x roughness, below 0 for the stock gloss;
/// y 1 when the material has a roughness map (its texel then stands in for x, wherever x is set).
const SURF_STOCK: [f32; 4] = [-1.0, 0.0, 0.0, 0.0];

/// Lights for the one figure. Defaults: warm key from front-left-above,
/// cool fill from the right, soft sky.
#[derive(Clone, Copy, Debug)]
pub struct Lighting {
    pub key_dir: Vec3,
    pub key_col: Vec3,
    pub fill_dir: Vec3,
    pub fill_col: Vec3,
    /// A third light square-on from the camera (e.g. a webcam ring light):
    /// off by default (`front_col` black) since only the companion wants
    /// it, to soften `self_shadow`'s shadows on the side facing the viewer.
    pub front_dir: Vec3,
    pub front_col: Vec3,
    pub sky: Vec3,
    pub ground: Vec3,
    pub exposure: f32,
    /// Gate the key light itself through the shadow map (`CharacterGpu::set_lights`'s
    /// `shadow`), so her own nose/brow/chin cast onto her rather than just
    /// dimming point lights the way [`crate::lighting`]'s office rig uses it.
    /// Off by default: existing callers that pass a shadow matrix for point
    /// lights (the office rig) don't also want their key/fill re-shadowed.
    pub self_shadow: bool,
    /// Map the lit colour through the display LUT ([`CharacterGpu::set_display_lut`],
    /// e.g. Blender's AgX view) instead of the built-in ACES curve. Off by
    /// default; the LUT starts black, so only turn it on once one is set.
    pub display_lut: bool,
    /// How soft cutout (hair) edges are, 0..1: 0 draws the mask as a crisp
    /// cutout at alpha 0.4 (the default); above 0 a second, blended pass
    /// fades in the fringe below that with the mask's own alpha, as
    /// Blender's hashed transparency averages thin strands; above 0.5 the
    /// solid cutout starts higher too (up to 0.65 at 1), more see-through.
    pub cutout_soft: f32,
    /// How much of the sky/ground every surface reflects (with Fresnel),
    /// 0..1: 0 is off (the default), 1 a plain dielectric's worth, as under
    /// Blender's uniform world light.
    pub env_spec: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Lighting {
            key_dir: Vec3::new(0.5, 0.8, 0.9),
            key_col: Vec3::new(2.3, 2.1, 1.9),
            fill_dir: Vec3::new(-0.8, 0.3, 0.6),
            fill_col: Vec3::new(0.45, 0.5, 0.6),
            front_dir: Vec3::new(0.0, 0.0, 1.0),
            front_col: Vec3::ZERO,
            sky: Vec3::new(0.30, 0.32, 0.36),
            ground: Vec3::new(0.14, 0.12, 0.10),
            exposure: 1.0,
            self_shadow: false,
            display_lut: false,
            cutout_soft: 0.0,
            env_spec: 0.0,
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
    /// Each material's uniform (`MatU`), for [`CharacterGpu::set_iris`] and
    /// [`CharacterGpu::set_tint`].
    mat_bufs: Vec<wgpu::Buffer>,
    /// Each material's own `color`, file order, so [`CharacterGpu::set_tint`]
    /// can multiply from the original rather than compounding onto whatever
    /// it last wrote.
    mat_colors: Vec<[f32; 4]>,
    /// Untextured stand-ins for the opaque materials (clay view).
    plain: Vec<wgpu::BindGroup>,
    /// Material names, file order (for [`CharacterGpu::hidden`]).
    pub mat_names: Vec<String>,
    /// Per material: skip it when drawing (layer tests, outfit toggles).
    pub hidden: Vec<bool>,
    /// Per material: hard (a watch, shoes), so fingertips don't dent it.
    pub rigid: Vec<bool>,
    /// Draw opaque materials untextured in a neutral clay; cutouts keep
    /// their textures, since their alpha is the shape.
    pub untextured: bool,
    /// Premultiply cutout (hair) fragments' RGB by their own alpha, instead
    /// of the default straight alpha. Opaque silhouette edges already come
    /// out premultiplied for free from the MSAA resolve (an uncovered
    /// subsample is exactly zero), but a cutout's partial alpha comes from
    /// its mask texture, not geometric coverage, so it isn't premultiplied
    /// unless asked for here. Everything on screen composites straight
    /// alpha onto an opaque backdrop, where the distinction is invisible;
    /// only `memosy.ai-vr`'s `--companion` mode reads this frame back and
    /// feeds it to `UpdateLayeredWindow`, which wants it premultiplied, so
    /// it's the one caller that sets this.
    pub premultiply_cutout: bool,
    submeshes: Vec<Submesh>,
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    /// `cutout` writing opaque samples under its own coverage mask
    /// (`fs_masked`), used in its place when `premultiply_cutout` is set on
    /// a 4x target.
    cutout_masked: Option<wgpu::RenderPipeline>,
    /// Cutouts' blended fringe ([`Lighting::cutout_soft`]).
    soft: wgpu::RenderPipeline,
    /// Whether the last [`CharacterGpu::upload`] asked for `soft`.
    soft_on: std::sync::atomic::AtomicBool,
    /// Point lights + the shadow map's matrix (`LightsU`).
    lights: wgpu::Buffer,
    shadow_view: wgpu::TextureView,
    shadow_smp: wgpu::Sampler,
    /// Her depth-only pass into the shadow map (no shadow map bound).
    shadow_bg: wgpu::BindGroup,
    shadow_pipe: wgpu::RenderPipeline,
    /// The same for cutouts (her hair): alpha-tested, so strands cast strand shadows.
    shadow_cut_pipe: wgpu::RenderPipeline,
    /// The display LUT ([`CharacterGpu::set_display_lut`]).
    lut: wgpu::Texture,
    /// Her hair's physics, stepped in [`CharacterGpu::encode_morphs`].
    pub hair: HairSim,
    /// Seconds per frame for the hair (offline renders); `None` for the wall clock.
    pub hair_dt: Option<f32>,
    pos_bytes: u64,
    pub samples: u32,
    /// Bytes this character holds on the GPU (buffers + textures).
    pub gpu_bytes: u64,
}

/// Texels per side of the display LUT ([`CharacterGpu::set_display_lut`]).
pub const LUT_SIZE: u32 = 33;
/// The display LUT's input range, log2 of the exposed linear colour per
/// channel: texel `i` along an axis is input `2^(LUT_LO + i / (LUT_SIZE - 1) * (LUT_HI - LUT_LO))`.
pub const LUT_LO: f32 = -10.0;
pub const LUT_HI: f32 = 6.5;

fn tex_format(f: TexFormat) -> wgpu::TextureFormat {
    match f { TexFormat::Bc7Srgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb, TexFormat::Bc5 => wgpu::TextureFormat::Bc5RgUnorm, TexFormat::Bc4 => wgpu::TextureFormat::Bc4RUnorm }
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
        let scene = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char scene"), size: (std::mem::size_of::<SceneU>() + DENTS_SIZE) as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let lights = device.create_buffer(&wgpu::BufferDescriptor { label: Some("char lights"), size: std::mem::size_of::<LightsU>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let shadow_view = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("char shadow map"),
            size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        }).create_view(&Default::default());
        gpu_bytes += SHADOW_SIZE as u64 * SHADOW_SIZE as u64 * 4;
        // Comparison sampler: hardware PCF, four taps blended per sample.
        let shadow_smp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char shadow"),
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default()
        });
        let hair = HairSim::new(device, c, &scene, &bones, &pos_work);
        gpu_bytes += hair.bytes;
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
                    wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w / 4 * t.format.block_bytes()), rows_per_image: Some(h / 4) },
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
            ],
        });
        // The shadow pass can't bind the map it's drawing into.
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                // The hair sim's swing, for the cutout shadow pass.
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char shadow"), layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: scene.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: hair.bind.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: hair.disp.as_entire_binding() },
            ],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char material"),
            entries: &[
                tex_entry(0), tex_entry(1), tex_entry(4),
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
                wgpu::BindGroupEntry { binding: 3, resource: lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&shadow_smp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&lut.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&lut_smp) },
                wgpu::BindGroupEntry { binding: 8, resource: hair.bind.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: hair.disp.as_entire_binding() },
            ],
        });
        let (mats, mat_bufs): (Vec<_>, Vec<_>) = c.materials.iter().map(|m| {
            let u = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("char mat"),
                contents: bytemuck::bytes_of(&MatU { color: m.color, flags: [m.flags, 0, 0, 0], iris: [0.0; 4], thin: [0.0; 4], surf: [SURF_STOCK[0], if m.rough_tex >= 0 { 1.0 } else { 0.0 }, 0.0, 0.0] }),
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("character"), source: wgpu::ShaderSource::Wgsl(include_str!("character.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("char"), bind_group_layouts: &[&frame_layout, &mat_layout], push_constant_ranges: &[] });
        let vbufs = [
            wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] },
            wgpu::VertexBufferLayout { array_stride: 20, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![1 => Snorm16x2, 2 => Unorm16x2, 3 => Uint16x4, 4 => Unorm8x4] },
        ];
        // `masked`: the cutout pass writing its own sample mask (fs_masked)
        // in place of hardware alpha to coverage.
        let make = |cutout: bool, masked: bool| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if masked { "char cutout masked" } else if cutout { "char cutout" } else { "char opaque" }),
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
        });
        let opaque = make(false, false);
        let cutout = make(true, false);
        let cutout_masked = (samples == 4).then(|| make(true, true));
        // Premultiplied over what's there, testing depth but not writing it.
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
            pos_base, pos_work, attrs, index, morph_ranges, morph_params, morph_bg, morph_pipe, bones, cam, scene, frame_bg, mats, mat_bufs, plain,
            mat_colors: c.materials.iter().map(|m| m.color).collect(),
            mat_names: c.materials.iter().map(|m| m.name.clone()).collect(), hidden: vec![false; c.materials.len()], rigid: vec![false; c.materials.len()], untextured: false, premultiply_cutout: false,
            submeshes: c.submeshes.clone(), opaque, cutout, cutout_masked, soft, soft_on: Default::default(), lights, shadow_view, shadow_smp, shadow_bg, shadow_pipe, shadow_cut_pipe, lut, hair, hair_dt: None, pos_bytes: pos_bytes.len() as u64, samples, gpu_bytes,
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
            front_dir: v4(light.front_dir, 0.0), front_col: v4(light.front_col, 0.0),
            sky: v4(light.sky, 0.0), ground: v4(light.ground, 0.0),
            params: [light.exposure, if self.samples > 1 { 1.0 } else { 0.0 }, if self.premultiply_cutout { 1.0 } else { 0.0 }, if light.self_shadow { 1.0 } else { 0.0 }],
            look: [if light.display_lut { 1.0 } else { 0.0 }, light.cutout_soft.clamp(0.0, 1.0), light.env_spec.max(0.0), 0.0],
        };
        queue.write_buffer(&self.scene, 0, bytemuck::bytes_of(&s));
        self.soft_on.store(light.cutout_soft > 0.0, std::sync::atomic::Ordering::Relaxed);
        for (i, (vp, eye)) in views.iter().take(MAX_VIEWS as usize).enumerate() {
            let c = CamU { view_proj: vp.to_cols_array(), eye: v4(*eye, 1.0) };
            queue.write_buffer(&self.cam, i as u64 * CAM_STRIDE, bytemuck::bytes_of(&c));
        }
    }

    /// Set the display LUT [`Lighting::display_lut`] maps through: `LUT_SIZE`^3
    /// RGBA8 texels, red fastest then green then blue, each the sRGB-encoded
    /// display colour for the inputs [`LUT_LO`]/[`LUT_HI`] describe. Kept until set again.
    pub fn set_display_lut(&self, queue: &wgpu::Queue, rgba: &[u8]) {
        let n = LUT_SIZE;
        assert_eq!(rgba.len(), (n * n * n * 4) as usize, "display LUT must be {n}^3 RGBA8");
        queue.write_texture(
            wgpu::ImageCopyTexture { texture: &self.lut, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            rgba,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
            wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
        );
    }

    /// Recolour the irises of every eye material: the iris (where the base
    /// texture's alpha is set) takes `hue`'s colour at its own lightness,
    /// `amount` of the way (0 = the texture as is). Kept until set again.
    pub fn set_iris(&self, queue: &wgpu::Queue, hue: Vec3, amount: f32) {
        let iris = hue.extend(amount.clamp(0.0, 1.0)).to_array();
        let at = std::mem::offset_of!(MatU, iris) as u64;
        for (u, (_, flags)) in self.mat_bufs.iter().zip(&self.mats) {
            if flags & MAT_EYE != 0 { queue.write_buffer(u, at, bytemuck::bytes_of(&iris)); }
        }
    }

    /// Multiply every material whose name `matches` by `factor` (below 1
    /// darkens, since this writes straight into `mat.color`, unlike
    /// `set_iris`'s own blend, which re-normalises so it can only ever
    /// shift hue, not brightness). From each material's own original
    /// colour, so repeated calls don't compound. Kept until set again.
    pub fn set_tint(&self, queue: &wgpu::Queue, matches: impl Fn(&str) -> bool, factor: Vec3) {
        let at = std::mem::offset_of!(MatU, color) as u64;
        for ((u, name), orig) in self.mat_bufs.iter().zip(&self.mat_names).zip(&self.mat_colors) {
            if matches(name) {
                let c = [orig[0] * factor.x, orig[1] * factor.y, orig[2] * factor.z, orig[3]];
                queue.write_buffer(u, at, bytemuck::bytes_of(&c));
            }
        }
    }

    /// Make every material whose name `matches` a thin wall, as DAZ's hair
    /// shader in Blender (its "DAZ Thin Wall" group): `weight` of the
    /// surface (0 = none, the default) is a clear sheet of index `ior` and
    /// `roughness`, glossy where Fresnel reflects and letting through the
    /// rest. On hair that's the ashy sheen over its colour. `open` (0..1) is
    /// how much of that reflection sees the room rather than more of the
    /// same hair (what Blender's ray tracing finds): 1 a lone sheet, lower
    /// for a thick head of hair. Kept until set again.
    pub fn set_thin_wall(&self, queue: &wgpu::Queue, matches: impl Fn(&str) -> bool, weight: f32, ior: f32, roughness: f32, open: f32) {
        let at = std::mem::offset_of!(MatU, thin) as u64;
        let t = [weight.clamp(0.0, 1.0), ior.max(1.0001), roughness.clamp(0.0, 1.0), open.clamp(0.0, 1.0)];
        for (u, name) in self.mat_bufs.iter().zip(&self.mat_names) {
            if matches(name) { queue.write_buffer(u, at, bytemuck::bytes_of(&t)); }
        }
    }

    /// Give materials a roughness (0 a mirror, 1 chalk), as Blender's Principled BSDF: `roughness`
    /// says each material's by name, `None` to leave it. The rougher, the broader and dimmer its
    /// highlights and the less its edges catch the room, so cotton doesn't take a smooth sheet's
    /// sheen at its silhouette. Below 0 (the default) is the stock gloss. Skin and eyes keep their
    /// own. A material with a roughness map (`Material::rough_tex`) takes its roughness per texel
    /// from the map instead, but only where this gives it a value: the value itself is then
    /// ignored, and `None` (or below 0) leaves it the stock gloss. Kept until set again.
    pub fn set_roughness(&self, queue: &wgpu::Queue, roughness: impl Fn(&str) -> Option<f32>) {
        let at = std::mem::offset_of!(MatU, surf) as u64;
        for (u, name) in self.mat_bufs.iter().zip(&self.mat_names) {
            let Some(r) = roughness(name) else { continue };
            // Only x: y says whether it has a roughness map.
            queue.write_buffer(u, at, bytemuck::bytes_of(&(if r < 0.0 { -1.0f32 } else { r.min(1.0) })));
        }
    }

    /// Fingertips (or anything) pressing on her, the first [`DENTS`]; left
    /// out for none. Every layer under one (skin, a baggy top) moves in along
    /// `-out` to its far side, so keep the centre from sinking too far into
    /// her body; what sinks into her skin bulges out around it. Kept until
    /// set again.
    pub fn set_dents(&self, queue: &wgpu::Queue, dents: &[Dent]) {
        let mut d = [[0.0f32; 4]; DENTS * 3];
        for (o, t) in d.chunks_mut(3).zip(dents) {
            o[0] = t.at.extend(t.r.max(0.0)).to_array();
            o[1] = t.out.extend(t.wide.max(0.0)).to_array();
            o[2] = [t.sink.max(0.0), 0.0, 0.0, 0.0];
        }
        queue.write_buffer(&self.scene, std::mem::size_of::<SceneU>() as u64, bytemuck::cast_slice(&d));
    }

    /// Soft spots swung off their rest (her bottom bouncing), the first
    /// [`JIGGLES`]: `(centre, radius, swing)` each, world metres; the flesh
    /// around each centre moves by `swing`, easing off over `radius`. Kept
    /// until set again.
    pub fn set_jiggles(&self, queue: &wgpu::Queue, jiggles: &[(Vec3, f32, Vec3)]) {
        let mut d = [[0.0f32; 4]; JIGGLES * 2];
        for (o, (c, r, v)) in d.chunks_mut(2).zip(jiggles) {
            o[0] = c.extend(r.max(0.0)).to_array();
            o[1] = v.extend(0.0).to_array();
        }
        queue.write_buffer(&self.scene, (std::mem::size_of::<SceneU>() + DENTS * 48) as u64, bytemuck::cast_slice(&d));
    }

    /// This frame's point lights (the first [`MAX_LIGHTS`]) and the shadow
    /// map's world-to-clip matrix (depth 0..1, nearest the light first), or
    /// `None` for no shadows. Shared with whatever binds [`CharacterGpu::lit`].
    pub fn set_lights(&self, queue: &wgpu::Queue, lights: &[PointLight], shadow: Option<Mat4>) {
        let mut u = LightsU { info: [0.0; 4], shadow: shadow.unwrap_or(Mat4::IDENTITY).to_cols_array(), lights: [[0.0; 8]; MAX_LIGHTS] };
        let n = lights.len().min(MAX_LIGHTS);
        for (o, l) in u.lights.iter_mut().zip(lights) {
            *o = [l.pos.x, l.pos.y, l.pos.z, l.radius, l.color.x, l.color.y, l.color.z, 0.0];
        }
        u.info = [n as f32, shadow.is_some() as u32 as f32, 0.0, 0.0];
        queue.write_buffer(&self.lights, 0, bytemuck::bytes_of(&u));
    }

    /// The lights block, shadow map and its comparison sampler, for other
    /// pipelines to light and shadow themselves the same way (bind them as
    /// a uniform, `texture_depth_2d` and `sampler_comparison`).
    pub fn lit(&self) -> (&wgpu::Buffer, &wgpu::TextureView, &wgpu::Sampler) { (&self.lights, &self.shadow_view, &self.shadow_smp) }

    /// Begin this frame's shadow pass (cleared): draw her into it with
    /// [`CharacterGpu::draw_shadow`], then any other casters. Encode it
    /// after the morphs and `set_lights`, before the passes that sample it.
    pub fn shadow_pass<'e>(&'e self, enc: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("char shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None, occlusion_query_set: None,
        })
    }

    /// Her opaque materials into the shadow pass (cutouts like hair don't cast).
    pub fn draw_shadow<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.shadow_pipe);
        pass.set_bind_group(0, &self.shadow_bg, &[]);
        pass.set_vertex_buffer(0, self.pos_work.slice(..));
        pass.set_vertex_buffer(1, self.attrs.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        for s in &self.submeshes {
            let m = s.material as usize;
            if self.mats[m].1 & MAT_CUTOUT != 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.draw_indexed(s.first..s.first + s.count, 0, 0..1);
        }
        pass.set_pipeline(&self.shadow_cut_pipe);
        for s in &self.submeshes {
            let m = s.material as usize;
            let (bg, flags) = &self.mats[m];
            if flags & MAT_CUTOUT == 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(s.first..s.first + s.count, 0, 0..1);
        }
    }

    /// Reset positions and apply morph `weights` (index = morph order in
    /// the file), and step her hair ([`HairSim`]). Must be encoded after
    /// [`CharacterGpu::upload`] and before any pass that draws.
    pub fn encode_morphs(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, weights: &[f32]) {
        enc.copy_buffer_to_buffer(&self.pos_base, 0, &self.pos_work, 0, self.pos_bytes);
        self.encode_deltas(queue, enc, weights);
        self.hair.encode(queue, enc, self.hair_dt);
    }

    fn encode_deltas(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, weights: &[f32]) {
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
            let masked = self.cutout_masked.as_ref().filter(|_| self.premultiply_cutout);
            pass.set_pipeline(if cut { masked.unwrap_or(&self.cutout) } else { &self.opaque });
            for s in &self.submeshes {
                let m = s.material as usize;
                let (bg, flags) = &self.mats[m];
                if ((flags & (MAT_CUTOUT | MAT_DOUBLE_SIDED)) != 0) != cut || self.hidden.get(m) == Some(&true) { continue; }
                let plain = self.untextured && flags & MAT_CUTOUT == 0;
                pass.set_bind_group(1, if plain { &self.plain[m] } else { bg }, &[]);
                // Instance 1 tells the vertex shader it's rigid.
                let r = (self.rigid.get(m) == Some(&true)) as u32;
                pass.draw_indexed(s.first..s.first + s.count, 0, r..r + 1);
            }
        }
        if !self.soft_on.load(std::sync::atomic::Ordering::Relaxed) { return; }
        pass.set_pipeline(&self.soft);
        for s in &self.submeshes {
            let m = s.material as usize;
            let (bg, flags) = &self.mats[m];
            if flags & MAT_CUTOUT == 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.set_bind_group(1, bg, &[]);
            let r = (self.rigid.get(m) == Some(&true)) as u32;
            pass.draw_indexed(s.first..s.first + s.count, 0, r..r + 1);
        }
    }
}

/// Depth state for anything drawn into the shadow map: slope-scaled bias
/// against acne (receivers also offset along their normal).
pub fn shadow_depth() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::LessEqual, stencil: Default::default(),
        bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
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
