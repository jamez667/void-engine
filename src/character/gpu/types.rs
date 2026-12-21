//! Small value types configuring a [`super::CharacterGpu`]: point lights,
//! presses on her skin (dents) and the scene's lighting rig.

use glam::Vec3;

/// A point light, world metres: lights what's within `radius`, fading to
/// nothing there (`(1 - d/r)^2`, as the engine's 3D renderer).
#[derive(Clone, Copy, Debug)]
pub struct PointLight { pub pos: Vec3, pub radius: f32, pub color: Vec3 }

/// Something pressing on her, for [`super::CharacterGpu::set_dents`]. A zero `r` is none.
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
    /// Map the lit colour through the display LUT ([`super::CharacterGpu::set_display_lut`],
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
