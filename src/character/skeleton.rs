//! Bones, clips, poses and spring (jiggle) bones — all CPU, all glam.
//!
//! A pose is a list of parent-relative transforms; solving it gives
//! character-space bone matrices, and `world * inverse_bind` is what the
//! vertex shader skins with. A few hundred bones, so none of this is hot.

use glam::{Mat4, Quat, Vec3};

use super::format::{Clip, VChar};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xf {
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
}

impl Xf {
    pub const IDENTITY: Xf = Xf { t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE };
    pub fn mat(&self) -> Mat4 { Mat4::from_scale_rotation_translation(self.s, self.r, self.t) }
    pub fn from_mat(m: Mat4) -> Self { let (s, r, t) = m.to_scale_rotation_translation(); Xf { t, r, s } }
    pub fn lerp(&self, o: &Xf, a: f32) -> Xf {
        Xf { t: self.t.lerp(o.t, a), r: self.r.slerp(o.r, a).normalize(), s: self.s.lerp(o.s, a) }
    }
}

pub struct Skeleton {
    pub names: Vec<String>,
    pub parents: Vec<i32>,
    pub rest: Vec<Mat4>,
    pub inv_bind: Vec<Mat4>,
    pub rest_local: Vec<Xf>,
}

impl Skeleton {
    pub fn from_vchar(c: &VChar) -> Self {
        let rest: Vec<Mat4> = c.bones.iter().map(|b| Mat4::from_cols_array(&b.rest)).collect();
        let rest_local = c.bones.iter().enumerate().map(|(i, b)| {
            let m = if b.parent >= 0 { rest[b.parent as usize].inverse() * rest[i] } else { rest[i] };
            Xf::from_mat(m)
        }).collect();
        Skeleton {
            names: c.bones.iter().map(|b| b.name.clone()).collect(),
            parents: c.bones.iter().map(|b| b.parent).collect(),
            inv_bind: rest.iter().map(|m| m.inverse()).collect(),
            rest,
            rest_local,
        }
    }
    pub fn find(&self, name: &str) -> Option<usize> { self.names.iter().position(|n| n == name) }
    pub fn len(&self) -> usize { self.names.len() }
    pub fn is_empty(&self) -> bool { self.names.is_empty() }
}

/// A baked clip: every bone's local transform at every frame.
pub struct Anim {
    pub name: String,
    pub fps: f32,
    pub frames: usize,
    bones: usize,
    data: Vec<f32>,
}

impl Anim {
    pub fn from_clip(c: &Clip, bones: usize) -> Self {
        Anim { name: c.name.clone(), fps: c.fps, frames: c.frames as usize, bones, data: c.data.clone() }
    }
    pub fn duration(&self) -> f32 { self.frames as f32 / self.fps }
    fn at(&self, f: usize, b: usize) -> Xf {
        let d = &self.data[(f * self.bones + b) * 10..][..10];
        Xf { t: Vec3::new(d[0], d[1], d[2]), r: Quat::from_xyzw(d[3], d[4], d[5], d[6]), s: Vec3::new(d[7], d[8], d[9]) }
    }
    /// Sample at `time` seconds (looping) into `out`, blended over what is
    /// already there by `weight` (1 = replace).
    pub fn sample(&self, time: f32, weight: f32, out: &mut [Xf]) {
        if weight <= 0.0 { return; }
        let ft = (time * self.fps).rem_euclid(self.frames as f32);
        let f0 = ft.floor() as usize % self.frames;
        let f1 = (f0 + 1) % self.frames;
        let a = ft.fract();
        for (b, o) in out.iter_mut().enumerate().take(self.bones) {
            let x = self.at(f0, b).lerp(&self.at(f1, b), a);
            *o = if weight >= 1.0 { x } else { o.lerp(&x, weight) };
        }
    }
}

#[derive(Clone)]
pub struct Pose {
    pub local: Vec<Xf>,
    /// Character-space bone matrices after [`Pose::solve`].
    pub world: Vec<Mat4>,
}

impl Pose {
    pub fn rest(s: &Skeleton) -> Self { Pose { local: s.rest_local.clone(), world: s.rest.clone() } }
    pub fn solve(&mut self, s: &Skeleton) {
        for i in 0..self.local.len() {
            let l = self.local[i].mat();
            self.world[i] = match s.parents[i] { p if p >= 0 => self.world[p as usize] * l, _ => l };
        }
    }
    pub fn skin(&self, s: &Skeleton, out: &mut Vec<Mat4>) {
        out.clear();
        out.extend(self.world.iter().zip(&s.inv_bind).map(|(w, ib)| *w * *ib));
    }
}

/// One spring bone: a point mass trailing the bone's tip, the bone rotated
/// to point at it. Simulated in world space, so moving the whole character
/// (a grab, a squat) makes it swing.
#[derive(Clone, Debug)]
pub struct Spring {
    pub bone: usize,
    /// Tip distance along the bone's local +Y, metres.
    pub len: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: f32,
    pub max_angle: f32,
    pos: Vec3,
    vel: Vec3,
    live: bool,
}

impl Spring {
    pub fn new(bone: usize, len: f32) -> Self {
        Spring { bone, len, stiffness: 180.0, damping: 9.0, gravity: 0.6, max_angle: 0.35, pos: Vec3::ZERO, vel: Vec3::ZERO, live: false }
    }

    /// Let the next step start from rest (e.g. after jiggle was off).
    pub fn reset(&mut self) { self.live = false; }

    /// Push the tip out of a sphere of `radius` around `p` (a fingertip)
    /// and add some of its velocity. True if it was inside.
    pub fn poke(&mut self, p: Vec3, vel: Vec3, radius: f32) -> bool {
        if !self.live { return false; }
        let d = self.pos - p;
        let dist = d.length();
        if dist >= radius { return false; }
        let n = if dist > 1e-5 { d / dist } else { Vec3::Y };
        self.pos = p + n * radius;
        self.vel += vel * 0.8 + n * (radius - dist) * 40.0;
        true
    }

    /// Advance and bend the bone. `model` is the character's world
    /// transform; `pose` must be solved, and is re-solved afterwards.
    pub fn step(springs: &mut [Spring], s: &Skeleton, pose: &mut Pose, model: Mat4, dt: f32) {
        if springs.is_empty() { return; }
        let dt = dt.clamp(0.0, 0.05);
        for sp in springs.iter_mut() {
            let bw = model * pose.world[sp.bone];
            let head = bw.transform_point3(Vec3::ZERO);
            let target = bw.transform_point3(Vec3::new(0.0, sp.len, 0.0));
            if !sp.live { sp.pos = target; sp.vel = Vec3::ZERO; sp.live = true; }
            let n = 4;
            let h = dt / n as f32;
            for _ in 0..n {
                let acc = (target - sp.pos) * sp.stiffness - sp.vel * sp.damping + Vec3::new(0.0, -9.81 * sp.gravity, 0.0);
                sp.vel += acc * h;
                sp.pos += sp.vel * h;
            }
            let want = (target - head).normalize_or_zero();
            let mut got = (sp.pos - head).normalize_or_zero();
            let ang = want.angle_between(got);
            if ang > sp.max_angle {
                got = Quat::from_rotation_arc(want, got).slerp(Quat::IDENTITY, 1.0 - sp.max_angle / ang) * want;
                sp.pos = head + got * sp.len;
            }
            let q = Quat::from_rotation_arc(want, got);        // world-space bend
            let parent = match s.parents[sp.bone] { p if p >= 0 => model * pose.world[p as usize], _ => model };
            let pr = parent.to_scale_rotation_translation().1;
            let l = &mut pose.local[sp.bone];
            l.r = (pr.inverse() * q * pr * l.r).normalize();
        }
        pose.solve(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::character::format::Bone;

    fn chain() -> VChar {
        let m = |t: Vec3| Mat4::from_translation(t).to_cols_array();
        VChar {
            bones: vec![
                Bone { name: "root".into(), parent: -1, rest: m(Vec3::new(0.0, 1.0, 0.0)) },
                Bone { name: "tip".into(), parent: 0, rest: m(Vec3::new(0.0, 1.5, 0.0)) },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn rest_pose_skins_to_identity() {
        let c = chain();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);
        p.solve(&s);
        let mut sk = Vec::new();
        p.skin(&s, &mut sk);
        for m in sk { assert!(m.abs_diff_eq(Mat4::IDENTITY, 1e-5)); }
    }

    #[test]
    fn spring_lags_then_settles() {
        let c = chain();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);
        p.solve(&s);
        let mut sp = vec![Spring::new(1, 0.1)];
        sp[0].gravity = 0.0;
        // The animation resets the pose every frame; the spring bends on top.
        let mut step = |p: &mut Pose, m: Mat4| { p.local = s.rest_local.clone(); p.solve(&s); Spring::step(&mut sp, &s, p, m, 0.011); };
        step(&mut p, Mat4::IDENTITY);
        // Jerk the character sideways: the tip should swing, then settle.
        let moved = Mat4::from_translation(Vec3::new(0.2, 0.0, 0.0));
        step(&mut p, moved);
        assert!(p.local[1].r.angle_between(Quat::IDENTITY) > 0.01);
        for _ in 0..400 { step(&mut p, moved); }
        assert!(p.local[1].r.angle_between(Quat::IDENTITY) < 0.01);
    }
}
