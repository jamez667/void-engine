//! GPU side of one character: buffers, textures, two render pipelines
//! (opaque, cutout) and the morph compute pass.
//!
//! Independent of [`crate::renderer::Renderer`]: it takes a device, a queue
//! and a colour format, and draws into whatever pass it is handed — a
//! window, an offscreen PNG target, or an OpenXR eye.

use super::format::Submesh;
use super::cloth_sim::ClothSim;
use super::flesh_sim::{FleshSim, MAX_SPOTS, PER_SPOT};
use super::hair_sim::HairSim;

mod draw;
mod frame;
mod setup;
mod types;

pub use draw::Targets;
pub use setup::{shadow_depth, CharacterGpuOpts};
pub use types::{Dent, Lighting, PointLight};

/// Views per frame (2 eyes; 4 leaves room for a desktop mirror/shots).
pub const MAX_VIEWS: u32 = 4;
const CAM_STRIDE: u64 = 256;
const MORPH_STRIDE: u64 = 256;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Point lights per frame (the caller picks which; the rest are left out).
pub const MAX_LIGHTS: usize = 16;
/// The one shadow map's size, texels a side.
pub const SHADOW_SIZE: u32 = 2048;

/// Presses after the scene block (see [`CharacterGpu::set_dents`]): six per
/// hand (five fingertips and the palm) and four more (a lap under her).
pub const DENTS: usize = 16;
/// Soft spots swinging on springs, after the dents (see [`CharacterGpu::set_jiggles`]).
pub const JIGGLES: usize = 4;
/// Her arm capsules, after the jiggles (see [`CharacterGpu::set_arms`]): upper arm, forearm
/// and palm a side.
pub const ARMS: usize = 6;
const DENTS_SIZE: usize = DENTS * 48 + JIGGLES * 32 + (ARMS * 2 + 4) * 16;
/// The soft flesh's blocks (see [`CharacterGpu::add_flesh`]), a storage buffer of their own (too
/// big for a downlevel GPU's 16 KiB uniforms): each spot's box (a vec4), its limb bones (two, a
/// bit a bone), then every node's displacement (a vec4).
const FLESH_SIZE: usize = (MAX_SPOTS * 3 + MAX_SPOTS * PER_SPOT) * 16;

/// Texels per side of the display LUT ([`CharacterGpu::set_display_lut`]).
pub const LUT_SIZE: u32 = 33;
/// The display LUT's input range, log2 of the exposed linear colour per
/// channel: texel `i` along an axis is input `2^(LUT_LO + i / (LUT_SIZE - 1) * (LUT_HI - LUT_LO))`.
pub const LUT_LO: f32 = -10.0;
pub const LUT_HI: f32 = 6.5;

/// The lights block, shared with any other pipeline drawn alongside her
/// (see [`CharacterGpu::lit`]). Must match `Lights` in character.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct LightsU {
    /// x count, y shadow map on.
    pub(super) info: [f32; 4],
    pub(super) shadow: [f32; 16],
    /// xyz position, w radius; rgb colour.
    pub(super) lights: [[f32; 8]; MAX_LIGHTS],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CamU { pub(super) view_proj: [f32; 16], pub(super) eye: [f32; 4] }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SceneU {
    pub(super) model: [f32; 16],
    pub(super) key_dir: [f32; 4],
    pub(super) key_col: [f32; 4],
    pub(super) fill_dir: [f32; 4],
    pub(super) fill_col: [f32; 4],
    pub(super) front_dir: [f32; 4],
    pub(super) front_col: [f32; 4],
    pub(super) sky: [f32; 4],
    pub(super) ground: [f32; 4],
    pub(super) params: [f32; 4],
    /// x display LUT on, y cutout softness, z environment reflection (see [`Lighting`]).
    pub(super) look: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct MatU { pub(super) color: [f32; 4], pub(super) flags: [u32; 4], pub(super) iris: [f32; 4], pub(super) thin: [f32; 4], pub(super) surf: [f32; 4] }

/// `MatU::surf` until [`CharacterGpu::set_roughness`]: x roughness, below 0 for the stock gloss;
/// y 1 when the material has a roughness map (its texel then stands in for x, wherever x is set).
pub(super) const SURF_STOCK: [f32; 4] = [-1.0, 0.0, 0.0, 0.0];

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
    /// The soft flesh's blocks, as the vertex shader reads them (`FLESH_SIZE`).
    flesh_buf: wgpu::Buffer,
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
    /// A debug view in place of her shading (0 off; character.wgsl
    /// `debug_view` lists the rest: clay, facets, normals, shadow, swing,
    /// particles, contours).
    pub debug_view: u32,
    submeshes: Vec<Submesh>,
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    /// `cutout` writing opaque samples under its own coverage mask
    /// (`fs_masked`), used in its place when `premultiply_cutout` is set on
    /// a 4x target.
    cutout_masked: Option<wgpu::RenderPipeline>,
    /// `CharacterGpuOpts::cutout_prepass`'s depth-only and depth-Equal
    /// pipelines, drawn in place of `cutout` when set.
    cutout_prepass: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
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
    /// `None` when `CharacterGpuOpts::shadows` is off: skipped entirely at
    /// setup rather than built and left unused, since a tile GPU (mobile)
    /// may never even get to draw with them. (The PowerVR crash that
    /// motivated this flag turned out to be `cutout_masked`'s `fs_masked`,
    /// not these — see `CharacterGpuOpts::sample_mask` — but a shadow map
    /// nothing draws into is still dead weight on a tile GPU, so this stays.)
    shadow_pipe: Option<wgpu::RenderPipeline>,
    /// The same for cutouts (her hair): alpha-tested, so strands cast strand shadows.
    shadow_cut_pipe: Option<wgpu::RenderPipeline>,
    /// The display LUT ([`CharacterGpu::set_display_lut`]).
    lut: wgpu::Texture,
    /// Her hair's physics, stepped in [`CharacterGpu::encode_morphs`].
    pub hair: HairSim,
    /// Her cloth's (`None`: no cloth, or `CharacterGpuOpts::cloth` unset), after the hair.
    pub cloth: Option<ClothSim>,
    /// Her soft flesh's ([`CharacterGpu::add_flesh`]; `None` until added), after the cloth.
    pub flesh: Option<FleshSim>,
    /// Seconds per frame for the hair and cloth (offline renders); `None` for the wall clock.
    pub hair_dt: Option<f32>,
    pos_bytes: u64,
    pub samples: u32,
    /// Bytes this character holds on the GPU (buffers + textures).
    pub gpu_bytes: u64,
}
