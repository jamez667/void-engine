//! Per-frame state pushed to the GPU: skin matrices, the scene/camera
//! uniforms, lights and shadow matrix, and the slower-changing material
//! knobs (iris tint, thin-wall hair, roughness, dents, jiggles, arms).

use glam::{Mat4, Vec3, Vec4};

use crate::character::format::MAT_EYE;

use crate::character::flesh_sim::{FleshSim, FleshSpot, MAX_SPOTS};
use crate::character::format::VChar;

use super::{
    FLESH_AT, ARMS, CamU, CharacterGpu, Dent, Lighting, LightsU, MatU, PointLight, SceneU, CAM_STRIDE, DENTS, JIGGLES, LUT_SIZE, MAX_LIGHTS, MAX_VIEWS,
};

impl CharacterGpu {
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
            look: [if light.display_lut { 1.0 } else { 0.0 }, light.cutout_soft.clamp(0.0, 1.0), light.env_spec.max(0.0), self.debug_view as f32],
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
    /// display colour for the inputs [`super::LUT_LO`]/[`super::LUT_HI`] describe. Kept until set again.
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

    /// Her arms as world-space capsules (each end and the radius, metres), the first [`ARMS`]:
    /// her breasts' flesh under one moves in toward `chest` (world) until the arm lies on it, an
    /// arm across her chest pressing them flat. Only near `breasts` (each middle and reach,
    /// world; reach 0 for none), and never her arms' own flesh (`limbs`: the bones of each arm,
    /// a run of indices). Kept until set again; no capsules to stop.
    pub fn set_arms(&self, queue: &wgpu::Queue, caps: &[(Vec3, Vec3, f32)], limbs: [std::ops::RangeInclusive<usize>; 2], chest: Vec3, breasts: [(Vec3, f32); 2]) {
        let mut d = [[0.0f32; 4]; ARMS * 2 + 4];
        for (o, (a, b, r)) in d.chunks_mut(2).zip(caps.iter().take(ARMS)) {
            o[0] = a.extend(r.max(0.0)).to_array();
            o[1] = b.extend(0.0).to_array();
        }
        let [l, r] = limbs;
        d[ARMS * 2] = [*l.start() as f32, *l.end() as f32, *r.start() as f32, *r.end() as f32];
        d[ARMS * 2 + 1] = chest.extend(0.0).to_array();
        for (o, (c, reach)) in d[ARMS * 2 + 2..].iter_mut().zip(breasts) { *o = c.extend(reach.max(0.0)).to_array(); }
        queue.write_buffer(&self.scene, (std::mem::size_of::<SceneU>() + DENTS * 48 + JIGGLES * 32) as u64, bytemuck::cast_slice(&d));
    }

    /// Give her soft flesh (docs/specs/04-flesh.md): `spots` (the first
    /// [`MAX_SPOTS`]: her breasts, her bottom) swing as elastic blocks and give
    /// way to [`FleshSim::set_colliders`]'s, every layer on them moved alike,
    /// stepped in [`CharacterGpu::encode_morphs`]. `false` (and no flesh) if a
    /// spot's bone isn't in `c` or `c` has no skin; replaces any flesh before.
    pub fn add_flesh(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, c: &VChar, spots: &[FleshSpot]) -> bool {
        let Some(b) = crate::character::flesh_sim::build(c, spots) else { self.flesh = None; return false };
        let mut boxes = [[0.0f32; 4]; MAX_SPOTS];
        for (o, bx) in boxes.iter_mut().zip(&b.boxes) { *o = *bx; }
        let mut limbs = [[0u32; 8]; MAX_SPOTS];
        for (o, l) in limbs.iter_mut().zip(&b.limbs) { *o = *l; }
        let at = (std::mem::size_of::<SceneU>() + FLESH_AT) as u64;
        queue.write_buffer(&self.scene, at, bytemuck::cast_slice(&boxes));
        queue.write_buffer(&self.scene, at + (MAX_SPOTS * 16) as u64, bytemuck::cast_slice(&limbs));
        let sim = FleshSim::new(device, b, spots, &self.scene, &self.bones);
        self.gpu_bytes += sim.bytes;
        self.flesh = Some(sim);
        true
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
}
