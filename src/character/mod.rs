//! One VR character, built for a small VRAM budget: a single skinned mesh
//! with BC7/BC5 textures, GPU morphs (visemes, expressions), baked clips,
//! and spring bones. See `docs/character-spec.md`.

pub mod format;
pub mod gpu;
#[cfg(feature = "character-pack")]
pub mod pack;
pub mod skeleton;

use glam::{Mat4, Vec3};

use format::VChar;
use skeleton::{Anim, Pose, Skeleton, Spring, Xf};

/// Viseme morphs are named `v` + a phoneme class: `vAA`, `vM`, `vTH`…
pub fn is_viseme(name: &str) -> bool {
    name.len() >= 2 && name.starts_with('v') && name[1..].chars().all(|c| c.is_ascii_uppercase())
}

/// CPU state for one character: what to pose and which morphs are on.
pub struct Character {
    pub skel: Skeleton,
    pub pose: Pose,
    pub springs: Vec<Spring>,
    pub morph_names: Vec<String>,
    pub morph_weights: Vec<f32>,
    /// World transform (grab moves this).
    pub model: Mat4,
    /// Squat depth 0 (standing) ..1 (bottom). Set directly, or let
    /// `squat_cycle` drive it.
    pub squat: f32,
    /// Seconds per down-and-up cycle while cycling; `None` holds `squat`.
    pub squat_cycle: Option<f32>,
    idle: Option<Anim>,
    squat_anim: Option<Anim>,
    /// Every clip, for [`Character::play`].
    clips: Vec<Anim>,
    looping: Option<usize>,
    fading: Option<usize>,
    loop_w: f32,
    loop_t: f32,
    /// Spring bones on (the jiggle); off holds them at the animated pose.
    pub jiggle: bool,
    time: f32,
    phase: f32,
    hip: Option<usize>,
    hip_rest_y: f32,
    skin: Vec<Mat4>,
}

impl Character {
    pub fn new(c: &VChar) -> Self {
        let skel = Skeleton::from_vchar(c);
        let anim = |n: &str| c.clips.iter().find(|k| k.name == n).map(|k| Anim::from_clip(k, skel.len()));
        let springs = ["pectoral.L", "pectoral.R"].iter().filter_map(|n| skel.find(n)).map(|b| Spring::new(b, 0.08)).collect();
        let hip = skel.find("hip").or_else(|| skel.find("pelvis"));
        let hip_rest_y = hip.map(|h| skel.rest[h].w_axis.y).unwrap_or(1.0);
        let mut ch = Character {
            pose: Pose::rest(&skel),
            springs,
            morph_names: c.morphs.iter().map(|m| m.name.clone()).collect(),
            morph_weights: vec![0.0; c.morphs.len()],
            model: Mat4::IDENTITY,
            squat: 0.0,
            squat_cycle: None,
            idle: anim("idle"),
            squat_anim: anim("squat"),
            clips: c.clips.iter().map(|k| Anim::from_clip(k, skel.len())).collect(),
            looping: None,
            fading: None,
            loop_w: 0.0,
            loop_t: 0.0,
            jiggle: true,
            time: 0.0,
            phase: 0.0,
            hip,
            hip_rest_y,
            skin: Vec::new(),
            skel,
        };
        ch.update(0.0);
        ch
    }

    pub fn morph(&self, name: &str) -> Option<usize> { self.morph_names.iter().position(|n| n == name) }

    pub fn set_morph(&mut self, name: &str, w: f32) {
        if let Some(i) = self.morph(name) { self.morph_weights[i] = w; }
    }

    /// Lip sync: one viseme (`"vAA"`, `"vM"`… or `""` for rest) at `w`,
    /// the others eased out so mouth shapes cross-fade.
    pub fn set_viseme(&mut self, viseme: &str, w: f32, dt: f32) {
        let k = (dt * 18.0).min(1.0);
        for (n, wt) in self.morph_names.iter().zip(self.morph_weights.iter_mut()) {
            if !is_viseme(n) { continue; }
            let goal = if n == viseme { w } else { 0.0 };
            *wt += (goal - *wt) * k;
        }
    }

    /// Loop a named clip over everything else (cross-fades in and out over
    /// ~0.8 s); `None` fades back to idle/squat. False if there is no clip
    /// by that name.
    pub fn play(&mut self, name: Option<&str>) -> bool {
        let next = match name {
            Some(n) => match self.clips.iter().position(|a| a.name == n) { Some(i) => Some(i), None => return false },
            None => None,
        };
        if next == self.looping { return true; }
        if next.is_some() && self.looping.is_none() { self.loop_t = 0.0; }
        if self.looping.is_some() { self.fading = self.looping; }
        self.looping = next;
        true
    }

    /// The looping clip's name, if one is playing.
    pub fn playing(&self) -> Option<&str> { self.looping.map(|i| self.clips[i].name.as_str()) }

    /// A hand at world point `p` moving at `vel`: spring tips within reach
    /// are pushed out of it and kicked along. True if anything was touched.
    pub fn poke(&mut self, p: Vec3, vel: Vec3) -> bool {
        if !self.jiggle { return false; }
        let mut hit = false;
        for sp in &mut self.springs { hit |= sp.poke(p, vel, 0.07); }
        hit
    }

    pub fn update(&mut self, dt: f32) {
        self.time += dt;
        if let Some(period) = self.squat_cycle {
            self.phase = (self.phase + dt / period.max(0.5)).fract();
            self.squat = 0.5 - 0.5 * (self.phase * std::f32::consts::TAU).cos();
        }
        let s = &self.skel;
        self.pose.local.clone_from(&s.rest_local);
        if let Some(a) = &self.idle { a.sample(self.time, 1.0, &mut self.pose.local); }
        // The squat clip goes down and back up; its first half is 0..1 depth.
        if let (Some(a), true) = (&self.squat_anim, self.squat > 1e-3) {
            a.sample(self.squat.clamp(0.0, 1.0) * a.duration() * 0.5, 1.0, &mut self.pose.local);
        }
        let goal = if self.looping.is_some() { 1.0 } else { 0.0 };
        self.loop_w += (goal - self.loop_w).clamp(-dt / 0.8, dt / 0.8);
        self.loop_t += dt;
        if let Some(i) = self.looping.or(if self.loop_w > 0.0 { self.fading } else { None }) {
            let w = self.loop_w * self.loop_w * (3.0 - 2.0 * self.loop_w);
            self.clips[i].sample(self.loop_t, w, &mut self.pose.local);
        }
        self.pose.solve(s);
        if self.jiggle {
            Spring::step(&mut self.springs, s, &mut self.pose, self.model, dt);
        } else {
            for sp in &mut self.springs { sp.reset(); }
        }
    }

    /// Skin matrices for [`gpu::CharacterGpu::upload`].
    pub fn skin(&mut self) -> &[Mat4] {
        self.pose.skin(&self.skel, &mut self.skin);
        &self.skin
    }

    /// Hips in world space (for grab targets and toy sync).
    pub fn hip_world(&self) -> Vec3 {
        let p = self.hip.map(|h| self.pose.world[h].w_axis.truncate()).unwrap_or(Vec3::ZERO);
        self.model.transform_point3(p)
    }

    /// Hip height relative to standing: 1 standing, lower as she squats.
    pub fn hip_height01(&self) -> f32 {
        self.hip.map(|h| self.pose.world[h].w_axis.y / self.hip_rest_y).unwrap_or(1.0)
    }

    /// Named bone position in world space.
    pub fn bone_world(&self, name: &str) -> Option<Vec3> {
        self.skel.find(name).map(|b| self.model.transform_point3(self.pose.world[b].w_axis.truncate()))
    }

    #[doc(hidden)]
    pub fn local_mut(&mut self) -> &mut [Xf] { &mut self.pose.local }
}
