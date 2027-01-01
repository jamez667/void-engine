//! One VR character, built for a small VRAM budget: a single skinned mesh
//! with BC7/BC5 textures, GPU morphs (visemes, expressions), baked clips,
//! and spring bones. See `docs/character-spec.md`.

#[cfg(feature = "character-pack")]
pub mod build;
pub mod cloth_sim;
pub mod flesh_sim;
pub mod clip;
mod clips;
pub mod format;
pub mod gpu;
pub mod hair_sim;
pub mod masks;
#[cfg(feature = "character-pack")]
pub mod pack;
mod pose;
pub mod skeleton;
pub mod swing;
pub mod tex;
mod types;

use glam::{Mat4, Quat, Vec2, Vec3};

use format::VChar;
use skeleton::{Anim, Pose, Skeleton, Spring, Xf};

pub use types::{Hips, Limp, Pull};

/// Viseme morphs are named `v` + a phoneme class: `vAA`, `vM`, `vTH`…
pub fn is_viseme(name: &str) -> bool {
    name.len() >= 2 && name.starts_with('v') && name[1..].chars().all(|c| c.is_ascii_uppercase())
}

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
    /// Hold the playing clip at a point, 0 (first frame) ..1 (last), instead
    /// of letting it run: a scrub track the app drives (e.g. a ride, low to high).
    pub scrub: Option<f32>,
    /// Look at this world point (his eyes) with neck, head and eyes on top
    /// of the animation, within what a neck can do; None eases back to the clip.
    pub look_at: Option<Vec3>,
    /// A limb pulled toward a world point (a hand holding it), on top of the
    /// clips and the look.
    pub pull: Option<Pull>,
    /// A limb pushed off its pose (a hand pressing on it), after `pull`:
    /// here `target` is how far (world metres) the spot is moved from where
    /// the pose puts it, not a point.
    pub push: Option<Pull>,
    /// Hold the clips still at the current frame (a paused dance).
    pub frozen: bool,
    /// Her hips moved on their own: her feet stay where the pose has them and
    /// her chest stays put level-wise (up and down it goes with the hips).
    pub hips: Option<Hips>,
    /// Small bones nudged off the pose, model-space metres (soft parts of her
    /// face giving under a finger), applied last.
    pub nudge: Vec<(usize, Vec3)>,
    /// Small bones turned off the pose (fingers and toes curling under a
    /// finger), each a rotation in the bone's own frame, before `nudge`.
    pub turn: Vec<(usize, Quat)>,
    /// Limbs gone limp, after `push` (each falls from where it was last frame).
    pub limp: Vec<Limp>,
    /// Bones turned in model space before the look and the holds (a lean
    /// of the spine, a crossed leg, a tilted head), in order: `(bone, turn,
    /// pivot)` turns the bone (and what hangs off it) by `turn` about the
    /// pivot bone's head (the bone itself, or e.g. the spine for a shoulder
    /// that hangs off the hips but should lean with the chest).
    pub tilt: Vec<(usize, Quat, usize)>,
    /// Extra held limbs (a hand on a printer, on a doorframe), bent after the
    /// look and before `pull`, so a grab on the same arm still wins.
    pub reach: Vec<Pull>,
    /// The eyes alone turned off where the look (or the clip) has them,
    /// radians relative to her head: x yaw (+ to her left), y pitch (+ up).
    /// Darts, a glance away, an eye roll; clamped to 0.45.
    pub eye_turn: Vec2,
    look_w: f32,
    /// Smoothed look direction, model space (the head turns, it doesn't snap).
    look_dir: Option<Vec3>,
    look_bones: [Option<usize>; 4], // neck, head, eye.L, eye.R
    /// The upper neck bone (Genesis 9's `neck-1`), which shares the look's bend with `neck`.
    look_neck2: Option<usize>,
    idle: Option<Anim>,
    squat_anim: Option<Anim>,
    /// Every clip, for [`Character::play`].
    clips: Vec<Anim>,
    looping: Option<usize>,
    fading: Option<usize>,
    loop_w: f32,
    loop_t: f32,
    /// One looping clip giving way to another: the new one's weight over the
    /// old (0..1), and the old one's time.
    swap_w: f32,
    swap_t: f32,
    /// Spring bones on (the jiggle); off holds them at the animated pose.
    pub jiggle: bool,
    time: f32,
    phase: f32,
    hip: Option<usize>,
    hip_rest_y: f32,
    feet: Vec<usize>,
    skin: Vec<Mat4>,
}

impl Character {
    pub fn new(c: &VChar) -> Self {
        let skel = Skeleton::from_vchar(c);
        let anim = |n: &str| c.clips.iter().find(|k| k.name == n).map(|k| Anim::from_clip(k, skel.len()));
        let springs = ["pectoral.L", "pectoral.R"].iter().filter_map(|n| skel.find(n)).map(|b| Spring::new(b, 0.08)).collect();
        let hip = skel.find("hip").or_else(|| skel.find("pelvis"));
        let hip_rest_y = hip.map(|h| skel.rest[h].w_axis.y).unwrap_or(1.0);
        let feet = ["foot.L", "foot.R"].iter().filter_map(|n| skel.find(n)).collect();
        let mut ch = Character {
            pose: Pose::rest(&skel),
            springs,
            morph_names: c.morphs.iter().map(|m| m.name.clone()).collect(),
            morph_weights: vec![0.0; c.morphs.len()],
            model: Mat4::IDENTITY,
            squat: 0.0,
            squat_cycle: None,
            scrub: None,
            look_at: None,
            pull: None,
            push: None,
            frozen: false,
            hips: None,
            nudge: Vec::new(),
            turn: Vec::new(),
            limp: Vec::new(),
            tilt: Vec::new(),
            reach: Vec::new(),
            eye_turn: Vec2::ZERO,
            look_w: 0.0,
            look_dir: None,
            look_bones: [skel.find("neck"), skel.find("head"), skel.find("eye.L"), skel.find("eye.R")],
            look_neck2: skel.find("neck-1"),
            idle: anim("idle"),
            squat_anim: anim("squat"),
            clips: c.clips.iter().map(|k| Anim::from_clip(k, skel.len())).collect(),
            looping: None,
            fading: None,
            loop_w: 0.0,
            loop_t: 0.0,
            swap_w: 1.0,
            swap_t: 0.0,
            jiggle: true,
            time: 0.0,
            phase: 0.0,
            hip,
            hip_rest_y,
            feet,
            skin: Vec::new(),
            skel,
        };
        ch.update(0.0);
        ch
    }

    /// Extra per-bone scale for body sliders (height, hand size…); see
    /// [`Pose::scale`]. All-`Vec3::ONE` clears it, so `solve` keeps using
    /// its unscaled fast path. Re-solves and re-grounds immediately (over
    /// whatever `pose.local` already holds), so a caller that renders right
    /// after this — a headless shot, not just the next `update()` frame —
    /// still sees the scale take effect.
    pub fn set_bone_scale(&mut self, s: Vec<Vec3>) {
        self.pose.scale = if s.iter().all(|&v| v == Vec3::ONE) { Vec::new() } else { s };
        self.pose.solve(&self.skel);
        self.ground();
    }

    /// Keep her feet on the floor under a bone scale (height, leg length):
    /// compare the lowest foot's solved height against an unscaled
    /// baseline, and push the hip up or down by the difference. Two extra
    /// full solves, only while a scale is actually set.
    fn ground(&mut self) {
        if self.pose.scale.is_empty() || self.feet.is_empty() { return; }
        let Some(hip) = self.hip else { return };
        let s = &self.skel;
        let lowest = |pose: &Pose| self.feet.iter().map(|&b| pose.world[b].w_axis.y).fold(f32::INFINITY, f32::min);
        let scaled_y = lowest(&self.pose);
        let saved = std::mem::take(&mut self.pose.scale);
        self.pose.solve(s);
        let base_y = lowest(&self.pose);
        self.pose.scale = saved;
        let delta = base_y - scaled_y;
        if delta.abs() > 1e-6 { self.pose.local[hip].t.y += delta; }
        self.pose.solve(s);
    }

    /// A hand at world point `p` moving at `vel`: spring tips within reach
    /// are pushed out of it and kicked along. True if anything was touched.
    pub fn poke(&mut self, p: Vec3, vel: Vec3) -> bool {
        if !self.jiggle { return false; }
        let mut hit = false;
        for sp in &mut self.springs { hit |= sp.poke(p, vel, 0.07); }
        hit
    }

    pub fn update(&mut self, dt: f32) {
        let clip_dt = if self.frozen { 0.0 } else { dt };
        self.time += clip_dt;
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
        self.loop_t += clip_dt;
        if let Some(i) = self.looping.or(if self.loop_w > 0.0 { self.fading } else { None }) {
            if let (Some(s), true) = (self.scrub, self.looping == Some(i)) {
                let a = &self.clips[i];
                self.loop_t = s.clamp(0.0, 1.0) * (a.frames.max(1) - 1) as f32 / a.fps;
            }
            let mut w = self.loop_w * self.loop_w * (3.0 - 2.0 * self.loop_w);
            self.swap_w = (self.swap_w + dt / 0.8).min(1.0);
            self.swap_t += clip_dt;
            if let (Some(f), true) = (self.fading.filter(|_| self.looping == Some(i)), self.swap_w < 1.0) {
                self.clips[f].sample(self.swap_t, w, &mut self.pose.local);
                w *= self.swap_w * self.swap_w * (3.0 - 2.0 * self.swap_w);
            }
            self.clips[i].sample(self.loop_t, w, &mut self.pose.local);
        }
        self.pose.solve(s);
        self.ground();
        self.shift_hips();
        self.tilt_bones();
        self.aim(dt);
        self.glance();
        self.reach_limbs();
        self.pull_limb();
        self.push_limb();
        self.go_limp(dt);
        self.turn_bones();
        self.nudge_bones();
        let s = &self.skel;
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

    /// Hip bone position in her model space (metres); None without a hip bone.
    pub fn hip_local(&self) -> Option<Vec3> {
        self.hip.map(|h| self.pose.world[h].w_axis.truncate())
    }

    /// Named bone position in world space.
    pub fn bone_world(&self, name: &str) -> Option<Vec3> {
        self.skel.find(name).map(|b| self.model.transform_point3(self.pose.world[b].w_axis.truncate()))
    }

    /// Named bone's world transform (position and orientation), e.g. a
    /// camera riding her head.
    pub fn bone_world_matrix(&self, name: &str) -> Option<Mat4> {
        self.skel.find(name).map(|b| self.model * self.pose.world[b])
    }

    #[doc(hidden)]
    pub fn local_mut(&mut self) -> &mut [Xf] { &mut self.pose.local }
}

/// Shared by this module's and [`clips`]'s tests.
#[cfg(test)]
pub(crate) mod test_support {
    use super::VChar;
    use super::format::Bone;
    use glam::{Mat4, Vec3};

    /// hip -> {thigh.L -> shin.L -> foot.L, thigh.R -> shin.R -> foot.R}: a
    /// minimal two-legged rig, enough to exercise grounding.
    pub(crate) fn legs() -> VChar {
        let m = |x: f32, y: f32| Mat4::from_translation(Vec3::new(x, y, 0.0)).to_cols_array();
        // index: 0 hip, {1 thigh, 2 shin, 3 foot} per side, L then R.
        let mut bones = vec![Bone { name: "hip".into(), parent: -1, rest: m(0.0, 1.0) }];
        for (side, x, base) in [("L", -0.1, 1), ("R", 0.1, 4)] {
            bones.push(Bone { name: format!("thigh.{side}"), parent: 0, rest: m(x, 0.5) });
            bones.push(Bone { name: format!("shin.{side}"), parent: base, rest: m(x, 0.0) });
            bones.push(Bone { name: format!("foot.{side}"), parent: base + 1, rest: m(x, -0.1) });
        }
        VChar { bones, ..Default::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_support::legs;

    /// Scaling the whole hip subtree (height) drops the feet if left alone;
    /// grounding pushes the hip back up so the lowest foot lands exactly
    /// where it was before the scale.
    #[test]
    fn grounding_keeps_the_lowest_foot_in_place() {
        let c = legs();
        let mut ch = Character::new(&c);
        let base_foot_y = ch.pose.world[ch.skel.find("foot.L").unwrap()].w_axis.y;

        let k = 1.2;
        let mut scale = vec![Vec3::ONE; ch.skel.len()];
        for name in ["hip", "thigh.L", "shin.L", "foot.L", "thigh.R", "shin.R", "foot.R"] {
            scale[ch.skel.find(name).unwrap()] = Vec3::splat(k);
        }
        ch.set_bone_scale(scale);
        ch.update(0.0);

        for side in ["L", "R"] {
            let y = ch.pose.world[ch.skel.find(&format!("foot.{side}")).unwrap()].w_axis.y;
            assert!((y - base_foot_y).abs() < 1e-4, "foot.{side} at {y}, expected {base_foot_y}");
        }
        // She actually did get taller: the hip moved up to compensate.
        let hip_y = ch.pose.world[ch.hip.unwrap()].w_axis.y;
        assert!(hip_y > 1.0 + 1e-3, "hip_y {hip_y}");
    }
}
