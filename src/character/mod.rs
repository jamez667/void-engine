//! One VR character, built for a small VRAM budget: a single skinned mesh
//! with BC7/BC5 textures, GPU morphs (visemes, expressions), baked clips,
//! and spring bones. See `docs/character-spec.md`.

pub mod format;
pub mod gpu;
pub mod hair_sim;
#[cfg(feature = "character-pack")]
pub mod pack;
pub mod skeleton;

use glam::{Mat4, Quat, Vec2, Vec3};

use format::VChar;
use skeleton::{Anim, Pose, Skeleton, Spring, Xf};

/// Viseme morphs are named `v` + a phoneme class: `vAA`, `vM`, `vTH`…
pub fn is_viseme(name: &str) -> bool {
    name.len() >= 2 && name.starts_with('v') && name[1..].chars().all(|c| c.is_ascii_uppercase())
}

/// CPU state for one character: what to pose and which morphs are on.
/// A held limb: see [`Character::pull`].
#[derive(Clone)]
pub struct Pull {
    /// Joints root to tip; each joint is the bones sharing one pivot, turned
    /// together (a rig's control and deform bones), pivot bone first.
    pub chain: Vec<Vec<usize>>,
    /// The held spot: a bone and an offset in its frame.
    pub bone: usize,
    pub offset: Vec3,
    /// Where the held spot should be (world).
    pub target: Vec3,
}

/// A limb gone limp (a forearm and hand resting in her lap): it hangs from
/// its first joint, where the pose puts it, and falls under gravity onto its
/// `rests` instead of following the clips. See [`Character::limp`].
#[derive(Clone)]
pub struct Limp {
    /// Joints root to tip, as in [`Pull::chain`]; the first pivot is pinned.
    pub chain: Vec<Vec<usize>>,
    /// The far end of the last segment: this bone's head (e.g. a finger).
    pub tip: usize,
    /// What it lies on: capsules from one bone's head to another's, radius in metres.
    pub rests: Vec<(usize, usize, f32)>,
    /// How far (radians) the last segment may bend off the one before (a wrist).
    pub bend: f32,
    pts: Vec<Vec3>,
    prev: Vec<Vec3>,
}

impl Limp {
    pub fn new(chain: Vec<Vec<usize>>, tip: usize, rests: Vec<(usize, usize, f32)>, bend: f32) -> Self {
        Limp { chain, tip, rests, bend, pts: Vec::new(), prev: Vec::new() }
    }
}

/// Her hips moved off the pose (hands holding them): see [`Character::hips`].
#[derive(Clone)]
pub struct Hips {
    /// How far (model-space metres) the hips move from where the pose has them.
    pub offset: Vec3,
    /// Leg chains whose spot (a foot) stays planted where the pose has it.
    pub legs: Vec<Pull>,
    /// Pelvis roll (radians, about her facing axis; + lifts her left hip),
    /// with the spine turned back so only the pelvis tips: weight on one leg,
    /// the free knee unlocking (feet stay planted).
    pub roll: f32,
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
        // Clip to clip: the new one starts from its top, blended in over the old.
        if next.is_some() && self.looping.is_some() { self.swap_t = self.loop_t; self.loop_t = 0.0; self.swap_w = 0.0; }
        if self.looping.is_some() { self.fading = self.looping; }
        self.looping = next;
        true
    }

    /// Like `play`, but switches at once with no cross-fade (for clips that
    /// meet the next pose exactly, e.g. a sit-down track handing over to the
    /// seated loop, where a fade would skate her feet).
    pub fn cut(&mut self, name: Option<&str>) -> bool {
        if !self.play(name) { return false; }
        self.loop_w = if self.looping.is_some() { 1.0 } else { 0.0 };
        self.fading = None;
        self.loop_t = 0.0;
        true
    }

    /// Add a clip baked elsewhere (one retargeted from Mixamo, say) for
    /// [`Character::play`]. `bones` names its tracks and `data` holds
    /// frames x tracks x 10 floats: each bone local to its parent, translation
    /// xyz, rotation quaternion xyzw, scale xyz. Her bones it has no track for
    /// hold her idle pose; tracks for bones she lacks are dropped. It replaces a
    /// clip of the same name. False if no track matches one of her bones.
    pub fn add_clip(&mut self, name: &str, fps: f32, bones: &[String], data: &[f32]) -> bool {
        let n = bones.len();
        if n == 0 || fps <= 0.0 { return false; }
        let frames = data.len() / (n * 10);
        let to: Vec<Option<usize>> = bones.iter().map(|b| self.skel.find(b)).collect();
        if frames == 0 || to.iter().all(Option::is_none) { return false; }
        let mut base = self.skel.rest_local.clone();
        if let Some(a) = &self.idle { a.sample(0.0, 1.0, &mut base); }
        let nb = self.skel.len();
        let mut frame = Vec::with_capacity(nb * 10);
        for x in &base { frame.extend_from_slice(&[x.t.x, x.t.y, x.t.z, x.r.x, x.r.y, x.r.z, x.r.w, x.s.x, x.s.y, x.s.z]); }
        let mut out = Vec::with_capacity(frames * nb * 10);
        for f in 0..frames {
            let at = out.len();
            out.extend_from_slice(&frame);
            for (k, b) in to.iter().enumerate() {
                if let Some(b) = b { out[at + b * 10..][..10].copy_from_slice(&data[(f * n + k) * 10..][..10]); }
            }
        }
        let anim = Anim::from_clip(&format::Clip { name: name.into(), fps, frames: frames as u32, data: out }, nb);
        match self.clips.iter().position(|a| a.name == name) {
            Some(i) => self.clips[i] = anim,
            None => self.clips.push(anim),
        }
        true
    }

    /// The looping clip's name, if one is playing.
    pub fn playing(&self) -> Option<&str> { self.looping.map(|i| self.clips[i].name.as_str()) }

    /// Every clip's name, for a pose picker.
    pub fn clip_names(&self) -> impl Iterator<Item = &str> { self.clips.iter().map(|a| a.name.as_str()) }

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

    /// Turn neck, head and eyes toward `look_at` (after the clips, before springs).
    fn aim(&mut self, dt: f32) {
        let [neck, Some(head), eye_l, eye_r] = self.look_bones else { return };
        let target = self.look_at.map(|p| self.model.inverse().transform_point3(p));
        let goal = if target.is_some() { 1.0 } else { 0.0 };
        self.look_w += (goal - self.look_w).clamp(-dt / 0.6, dt / 0.6);
        if self.look_w <= 0.0 { self.look_dir = None; return; }
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        // Which way the face points: the rest pose faces +Z, carried by the bone.
        let face = |pose: &Pose, b: usize| (rot(&pose.world[b]) * (rot(&s.rest[b]).inverse() * Vec3::Z)).normalize_or_zero();
        let eyes = match (eye_l, eye_r) {
            (Some(l), Some(r)) => (self.pose.world[l].w_axis + self.pose.world[r].w_axis).truncate() * 0.5,
            _ => self.pose.world[head].w_axis.truncate(),
        };
        if let Some(t) = target {
            let want = (t - eyes).normalize_or_zero();
            let k = 1.0 - (-dt * 8.0).exp();
            self.look_dir = Some(self.look_dir.map_or(want, |d| d.lerp(want, k).normalize_or(want)));
        }
        let Some(want) = self.look_dir else { return };
        // He's behind her: don't wring her neck, let the look fade.
        let behind = face(&self.pose, head).angle_between(want);
        let reach = self.look_w * (1.0 - ((behind - 1.4) / 0.6).clamp(0.0, 1.0));
        if reach <= 0.0 { return; }
        // Rotate bone `b` by `d` in model space: L' = P^-1 * d * P * L.
        let turn = |pose: &mut Pose, b: usize, d: Quat| {
            let p = match s.parents[b] { i if i >= 0 => rot(&pose.world[i as usize]), _ => Quat::IDENTITY };
            let l = &mut pose.local[b];
            l.r = (p.inverse() * d * p * l.r).normalize();
            pose.solve(s);
        };
        // Toward `want` from `cur`, by `frac` of the way, never more than `max` radians.
        let toward = |cur: Vec3, want: Vec3, frac: f32, max: f32| {
            let a = cur.angle_between(want);
            let axis = cur.cross(want);
            if a < 1e-4 || axis.length_squared() < 1e-10 { return Quat::IDENTITY; }
            Quat::from_axis_angle(axis.normalize(), (a * frac).min(max))
        };
        // A person bends the neck to look, not just the skull: each neck bone takes about a third
        // of the turn (the upper one half of what's left) and the head finishes it.
        for (n, frac) in [(neck, 0.35), (self.look_neck2, 0.5)] {
            let Some(n) = n else { continue };
            let d = toward(face(&self.pose, head), want, frac * reach, 0.45);
            turn(&mut self.pose, n, d);
        }
        let d = toward(face(&self.pose, head), want, reach, 0.8);
        turn(&mut self.pose, head, d);
        for e in [eye_l, eye_r].into_iter().flatten() {
            let to = self.look_at.map(|p| self.model.inverse().transform_point3(p)).map_or(want, |t| (t - self.pose.world[e].w_axis.truncate()).normalize_or(want));
            let d = toward(face(&self.pose, e), to, reach, 0.35);
            turn(&mut self.pose, e, d);
        }
    }

    /// Turn the eyes by `eye_turn`, in the head's frame, on top of the look.
    fn glance(&mut self) {
        let [_, Some(head), eye_l, eye_r] = self.look_bones else { return };
        let (yaw, pitch) = (self.eye_turn.x.clamp(-0.45, 0.45), self.eye_turn.y.clamp(-0.45, 0.45));
        if yaw.abs() + pitch.abs() < 1e-5 { return; }
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        // The head's turn off its rest (which faces +Z), so yaw/pitch follow the face.
        let h = rot(&self.pose.world[head]) * rot(&s.rest[head]).inverse();
        let d = (h * Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch) * h.inverse()).normalize();
        for e in [eye_l, eye_r].into_iter().flatten() {
            let p = match s.parents[e] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
            let l = &mut self.pose.local[e];
            l.r = (p.inverse() * d * p * l.r).normalize();
        }
        self.pose.solve(s);
    }

    /// Turn each `tilt` bone by its model-space rotation about its pivot.
    fn tilt_bones(&mut self) {
        if self.tilt.is_empty() { return; }
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        for &(b, d, pivot) in &self.tilt {
            if b >= s.len() || pivot >= s.len() { continue; }
            let head = self.pose.world[b].w_axis.truncate();
            let pv = self.pose.world[pivot].w_axis.truncate();
            let shift = pv + d * (head - pv) - head;
            let (p, pm) = match s.parents[b] { i if i >= 0 => (rot(&self.pose.world[i as usize]), self.pose.world[i as usize]), _ => (Quat::IDENTITY, Mat4::IDENTITY) };
            let l = &mut self.pose.local[b];
            l.r = (p.inverse() * d * p * l.r).normalize();
            if shift.length_squared() > 1e-12 { l.t += pm.inverse().transform_vector3(shift); }
            self.pose.solve(s);
        }
    }

    /// Bend each `reach` chain so its spot reaches its target (CCD).
    fn reach_limbs(&mut self) {
        if self.reach.is_empty() { return; }
        let reach = std::mem::take(&mut self.reach);
        for p in &reach {
            let target = self.model.inverse().transform_point3(p.target);
            self.bend(p, target);
        }
        self.reach = reach;
    }

    /// Bend the `pull` chain so the held spot reaches its target (CCD).
    fn pull_limb(&mut self) {
        let Some(p) = self.pull.take() else { return };
        let target = self.model.inverse().transform_point3(p.target);
        self.bend(&p, target);
        self.pull = Some(p);
    }

    /// Move the hips by `hips.offset`; the spine above takes the opposite
    /// level shift so her chest stays put (but rises and sinks with them), and
    /// the legs bend to keep her feet planted.
    fn shift_hips(&mut self) {
        let (Some(h), Some(hb)) = (self.hips.take(), self.hip) else { return };
        let s = &self.skel;
        let feet: Vec<Vec3> = h.legs.iter().map(|l| self.pose.world[l.bone].transform_point3(l.offset)).collect();
        // The hip's child on the way up to her head.
        let up = self.look_bones[1].and_then(|mut b| {
            while s.parents[b] >= 0 {
                if s.parents[b] as usize == hb { return Some(b); }
                b = s.parents[b] as usize;
            }
            None
        });
        let into = |pose: &Pose, b: usize, v: Vec3| match s.parents[b] {
            i if i >= 0 => pose.world[i as usize].inverse().transform_vector3(v),
            _ => v,
        };
        let d = into(&self.pose, hb, h.offset);
        self.pose.local[hb].t += d;
        // Side to side and forward and back her chest stays put; up and down
        // it rides with her hips (they're one body).
        if let Some(u) = up {
            let d = into(&self.pose, u, Vec3::new(h.offset.x, 0.0, h.offset.z));
            self.pose.local[u].t -= d;
        }
        self.pose.solve(s);
        // Tip the pelvis about her facing axis, and the spine back the other
        // way so her chest doesn't follow.
        if h.roll.abs() > 1e-5 {
            let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
            let q = Quat::from_rotation_z(h.roll);
            let p = match s.parents[hb] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
            let l = &mut self.pose.local[hb];
            l.r = (p.inverse() * q * p * l.r).normalize();
            self.pose.solve(s);
            if let Some(u) = up {
                let p = rot(&self.pose.world[hb]);
                let l = &mut self.pose.local[u];
                l.r = (p.inverse() * q.inverse() * p * l.r).normalize();
                self.pose.solve(s);
            }
        }
        // A straight knee gives the bend nothing to fold about: start each
        // knee (the chain's second joint) a touch forward, so hips lowered
        // onto straight legs bend them instead of pushing the feet through.
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        for l in &h.legs {
            let Some(knee) = l.chain.get(1) else { continue };
            let q = Quat::from_rotation_x(0.06);
            for &b in knee {
                let p = match s.parents[b] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
                let lr = &mut self.pose.local[b];
                lr.r = (p.inverse() * q * p * lr.r).normalize();
            }
            self.pose.solve(s);
        }
        for (l, f) in h.legs.iter().zip(feet) {
            if !self.two_joint(l, f) { self.bend(l, f); }
        }
        self.hips = Some(h);
    }

    /// Two-joint chain (a leg) onto `target` (model space) exactly: fold or
    /// open the middle joint (a knee) to the right reach, then swing it from
    /// the root (CCD alone is slow to shorten a near-straight limb). False if
    /// the chain isn't two joints or is dead straight (no fold to work with).
    fn two_joint(&mut self, p: &Pull, target: Vec3) -> bool {
        let [root, mid] = &p.chain[..] else { return false };
        let (Some(&r), Some(&m)) = (root.first(), mid.first()) else { return false };
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        let at = |pose: &Pose, b: usize| pose.world[b].w_axis.truncate();
        let (hj, kj, tip) = (at(&self.pose, r), at(&self.pose, m), self.pose.world[p.bone].transform_point3(p.offset));
        let (u, v) = (kj - hj, tip - kj);
        let (a, b) = (u.length(), v.length());
        let n = u.cross(v);
        if a < 1e-4 || b < 1e-4 || n.length_squared() < 1e-12 { return false; }
        let inner = |d: f32| ((a * a + b * b - d * d) / (2.0 * a * b)).clamp(-1.0, 1.0).acos();
        let want = (target - hj).length().clamp((a - b).abs() + 1e-3, a + b - 1e-4);
        let turn = inner((tip - hj).length()) - inner(want);
        let q = Quat::from_axis_angle(n.normalize(), turn);
        for &bone in mid {
            let parent = match s.parents[bone] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
            let l = &mut self.pose.local[bone];
            l.r = (parent.inverse() * q * parent * l.r).normalize();
        }
        self.pose.solve(s);
        // Then swing the whole limb from its root onto the target.
        let tip = self.pose.world[p.bone].transform_point3(p.offset);
        let (from, to) = ((tip - hj).normalize_or_zero(), (target - hj).normalize_or_zero());
        if from == Vec3::ZERO || to == Vec3::ZERO { return true; }
        let q = Quat::from_rotation_arc(from, to);
        for &bone in root {
            let parent = match s.parents[bone] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
            let l = &mut self.pose.local[bone];
            l.r = (parent.inverse() * q * parent * l.r).normalize();
        }
        self.pose.solve(s);
        true
    }

    /// Turn each `turn` bone by its rotation, in its own frame.
    fn turn_bones(&mut self) {
        if self.turn.is_empty() { return; }
        let s = &self.skel;
        for &(b, q) in &self.turn {
            if b < s.len() { self.pose.local[b].r = (self.pose.local[b].r * q).normalize(); }
        }
        self.pose.solve(s);
    }

    /// Move each `nudge` bone by its offset (after everything else).
    fn nudge_bones(&mut self) {
        if self.nudge.is_empty() { return; }
        let s = &self.skel;
        for &(b, off) in &self.nudge {
            if b >= s.len() || off == Vec3::ZERO { continue; }
            let d = match s.parents[b] {
                i if i >= 0 => self.pose.world[i as usize].inverse().transform_vector3(off),
                _ => off,
            };
            self.pose.local[b].t += d;
        }
        self.pose.solve(s);
    }

    /// Move the `push` spot by its offset from where the pose has it.
    fn push_limb(&mut self) {
        let Some(p) = self.push.take() else { return };
        let spot = self.pose.world[p.bone].transform_point3(p.offset);
        let target = spot + self.model.inverse().transform_vector3(p.target);
        self.bend(&p, target);
        self.push = Some(p);
    }

    /// Verlet: each `limp` limb's joints fall (gravity, a little damping) and
    /// keep their lengths, the first pinned to the pose, the last bent no more
    /// than `bend`; on a rest they're pushed out to its surface and stick
    /// (friction). Then the bones turn to lie along the points.
    fn go_limp(&mut self, dt: f32) {
        if self.limp.is_empty() { return; }
        let mut limp = std::mem::take(&mut self.limp);
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        let g = self.model.inverse().transform_vector3(Vec3::NEG_Y).normalize_or_zero() * 9.81;
        const SUB: usize = 4;
        let h = dt.clamp(0.0, 1.0 / 30.0) / SUB as f32;
        for l in &mut limp {
            let head = |pose: &Pose, b: usize| pose.world[b].w_axis.truncate();
            let ends: Vec<usize> = l.chain.iter().skip(1).filter_map(|j| j.first().copied()).chain([l.tip]).collect();
            let Some(&root) = l.chain.first().and_then(|j| j.first()) else { continue };
            let posed: Vec<Vec3> = [root].iter().chain(&ends).map(|&b| head(&self.pose, b)).collect();
            let lens: Vec<f32> = posed.windows(2).map(|w| w[0].distance(w[1])).collect();
            if l.pts.len() != posed.len() { l.pts = posed.clone(); l.prev = posed.clone(); }
            let rests: Vec<(Vec3, Vec3, f32)> = l.rests.iter().map(|&(a, b, r)| (head(&self.pose, a), head(&self.pose, b), r)).collect();
            let (pts, prev) = (&mut l.pts, &mut l.prev);
            for _ in 0..SUB {
                for i in 1..pts.len() {
                    let v = (pts[i] - prev[i]) * 0.96;
                    prev[i] = pts[i];
                    pts[i] += v + g * h * h;
                }
                for _ in 0..4 {
                    pts[0] = posed[0];
                    for (i, &len) in lens.iter().enumerate() {
                        let d = pts[i + 1] - pts[i];
                        let fix = d.normalize_or(Vec3::NEG_Y) * len - d;
                        if i == 0 { pts[1] += fix; } else { pts[i] -= fix * 0.5; pts[i + 1] += fix * 0.5; }
                    }
                    let n = pts.len();
                    if n >= 3 {
                        let (a, b) = ((pts[n - 2] - pts[n - 3]).normalize_or_zero(), pts[n - 1] - pts[n - 2]);
                        let ang = a.angle_between(b.normalize_or(a));
                        if ang > l.bend && a != Vec3::ZERO {
                            let axis = a.cross(b).normalize_or(a.any_orthonormal_vector());
                            pts[n - 1] = pts[n - 2] + Quat::from_axis_angle(axis, l.bend) * a * b.length();
                        }
                    }
                    for i in 1..pts.len() {
                        for &(a, b, r) in &rests {
                            let ab = b - a;
                            let t = ((pts[i] - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                            let c = a + ab * t;
                            let off = pts[i] - c;
                            if off.length_squared() < r * r {
                                let n = off.normalize_or(-g.normalize_or_zero());
                                pts[i] = c + n * r;
                                // Static friction: a slow slide along the surface stops dead.
                                let mv = pts[i] - prev[i];
                                let along = mv - n * n.dot(mv);
                                if along.length() < 0.004 { pts[i] -= along; }
                                prev[i] = prev[i].lerp(pts[i], 0.9);
                            }
                        }
                    }
                }
            }
            for (k, joint) in l.chain.iter().enumerate() {
                let Some(&pivot) = joint.first() else { continue };
                let (cur, want) = (head(&self.pose, ends[k]) - head(&self.pose, pivot), pts[k + 1] - pts[k]);
                if cur.length_squared() < 1e-8 || want.length_squared() < 1e-8 { continue; }
                let d = Quat::from_rotation_arc(cur.normalize(), want.normalize());
                for &bone in joint {
                    let parent = match s.parents[bone] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
                    let lr = &mut self.pose.local[bone];
                    lr.r = (parent.inverse() * d * parent * lr.r).normalize();
                }
                self.pose.solve(s);
            }
        }
        self.limp = limp;
    }

    /// CCD: turn `p`'s chain so its spot reaches `target` (model space).
    fn bend(&mut self, p: &Pull, target: Vec3) {
        let s = &self.skel;
        let rot = |m: &Mat4| m.to_scale_rotation_translation().1;
        for _ in 0..4 {
            for joint in p.chain.iter().rev() {
                let Some(&pivot) = joint.first() else { continue };
                let j = self.pose.world[pivot].w_axis.truncate();
                let (a, b) = (self.pose.world[p.bone].transform_point3(p.offset) - j, target - j);
                if a.length_squared() < 1e-6 || b.length_squared() < 1e-6 { continue; }
                let d = Quat::from_rotation_arc(a.normalize(), b.normalize());
                for &bone in joint {
                    let parent = match s.parents[bone] { i if i >= 0 => rot(&self.pose.world[i as usize]), _ => Quat::IDENTITY };
                    let l = &mut self.pose.local[bone];
                    l.r = (parent.inverse() * d * parent * l.r).normalize();
                }
                self.pose.solve(s);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use format::Bone;

    /// hip -> {thigh.L -> shin.L -> foot.L, thigh.R -> shin.R -> foot.R}: a
    /// minimal two-legged rig, enough to exercise grounding.
    fn legs() -> VChar {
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
