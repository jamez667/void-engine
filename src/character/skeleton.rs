//! Bones, clips, poses and spring (jiggle) bones — all CPU, all glam.
//!
//! A pose is a list of parent-relative transforms; solving it gives
//! character-space bone matrices, and `world * inverse_bind` is what the
//! vertex shader skins with. A few hundred bones, so none of this is hot.

use glam::{Mat4, Quat, Vec3};

use super::format::{Clip, VChar};

/// Genesis 9's (Daz's) name for a bone the engine looks up by its MHX
/// (MakeHuman) name: `spine` → `spine1`, `foot.L` → `l_foot`,
/// `thigh.bend.R` → `r_thigh`. `None` where Genesis 9 calls it the same.
pub fn g9_name(mhx: &str) -> Option<String> {
    let (base, side) = match mhx.strip_suffix(".L").or_else(|| mhx.strip_suffix(".R")) {
        Some(b) => (b, if mhx.ends_with(".L") { "l_" } else { "r_" }),
        None => (mhx, ""),
    };
    let base = base.strip_suffix(".bend").unwrap_or(base);
    let g9 = match base {
        "spine" => "spine1", "spine-1" => "spine2", "chest" => "spine3", "chest-1" => "spine4",
        "neck" => "neck1", "neck-1" => "neck2", "clavicle" => "shoulder", "upper_arm" => "upperarm",
        _ if side.is_empty() => return None,
        b => b,
    };
    Some(format!("{side}{g9}"))
}

/// `name`'s index in `names`, or its [`g9_name`]'s: one lookup for either rig.
pub fn find_bone<S: AsRef<str>>(names: &[S], name: &str) -> Option<usize> {
    let at = |n: &str| names.iter().position(|b| b.as_ref() == n);
    at(name).or_else(|| at(&g9_name(name)?))
}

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
    /// A bone by name, or by its Genesis 9 name ([`find_bone`]).
    pub fn find(&self, name: &str) -> Option<usize> { find_bone(&self.names, name) }
    pub fn len(&self) -> usize { self.names.len() }
    pub fn is_empty(&self) -> bool { self.names.is_empty() }
    /// `root` and every bone descended from it (any depth), root first —
    /// for a whole-subtree body slider (hand, foot, head…).
    pub fn subtree(&self, root: usize) -> Vec<usize> {
        let mut out = vec![root];
        let mut i = 0;
        while i < out.len() {
            let b = out[i] as i32;
            out.extend((0..self.parents.len()).filter(|&j| self.parents[j] == b));
            i += 1;
        }
        out
    }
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
    /// Extra per-bone scale on top of `local[i].s` (body sliders: height,
    /// hand size…), indexed by bone; empty (the default) turns this off
    /// entirely, giving byte-for-byte the same `world` as before. A bone
    /// past the end of this list is `Vec3::ONE`.
    ///
    /// Applied in `solve` with segment-scale-compensation, so a bone's own
    /// scale never shears its children: each bone grows by its own factor,
    /// and its children move with it (their translation scales with the
    /// parent) but keep their own shape — a parent's rotation stays a pure
    /// rotation at every level, so IK's `to_scale_rotation_translation().1`
    /// keeps working. Scaling a whole subtree uniformly (hand, foot, head)
    /// means giving every bone in it the same factor; scaling along one
    /// bone's own +Y (leg length) means giving only that axis a factor.
    pub scale: Vec<Vec3>,
}

impl Pose {
    pub fn rest(s: &Skeleton) -> Self { Pose { local: s.rest_local.clone(), world: s.rest.clone(), scale: Vec::new() } }
    pub fn solve(&mut self, s: &Skeleton) {
        if self.scale.is_empty() {
            for i in 0..self.local.len() {
                let l = self.local[i].mat();
                self.world[i] = match s.parents[i] { p if p >= 0 => self.world[p as usize] * l, _ => l };
            }
            return;
        }
        let sc = |i: usize| self.scale.get(i).copied().unwrap_or(Vec3::ONE);
        for i in 0..self.local.len() {
            let xf = self.local[i];
            let si = sc(i);
            self.world[i] = match s.parents[i] {
                p if p >= 0 => {
                    let sp = sc(p as usize);
                    let local = Mat4::from_scale_rotation_translation(xf.s * si, xf.r, xf.t * sp);
                    self.world[p as usize] * Mat4::from_scale(Vec3::ONE / sp) * local
                }
                _ => Mat4::from_scale_rotation_translation(xf.s * si, xf.r, xf.t),
            };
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

    #[test]
    fn finds_genesis9_names() {
        assert_eq!(g9_name("thigh.bend.R").as_deref(), Some("r_thigh"));
        assert_eq!(g9_name("chest-1").as_deref(), Some("spine4"));
        assert_eq!(g9_name("head"), None);
        let g9 = ["hip", "spine1", "l_foot", "l_upperarm"];
        assert_eq!(find_bone(&g9, "foot.L"), Some(2));
        assert_eq!(find_bone(&g9, "upper_arm.bend.L"), Some(3));
        assert_eq!(find_bone(&["spine", "spine1"], "spine"), Some(0));
    }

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

    /// root -> mid -> tip, each 0.5 further along +Y, mid turned 90° about X
    /// (so a child's rest frame isn't aligned with its parent's — the case
    /// that would reveal shear).
    fn chain3() -> VChar {
        let t = |t: Vec3| Mat4::from_translation(t);
        let r = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        VChar {
            bones: vec![
                Bone { name: "root".into(), parent: -1, rest: t(Vec3::new(0.0, 1.0, 0.0)).to_cols_array() },
                Bone { name: "mid".into(), parent: 0, rest: (t(Vec3::new(0.0, 1.5, 0.0)) * Mat4::from_quat(r)).to_cols_array() },
                Bone { name: "tip".into(), parent: 1, rest: (t(Vec3::new(0.0, 1.5, 0.0)) * Mat4::from_quat(r) * t(Vec3::new(0.0, 0.5, 0.0))).to_cols_array() },
            ],
            ..Default::default()
        }
    }

    /// No `scale` set (the default): `solve` is exactly today's code path.
    #[test]
    fn empty_scale_matches_unscaled_solve() {
        let c = chain3();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);
        assert!(p.scale.is_empty());
        p.solve(&s);
        for (w, r) in p.world.iter().zip(&s.rest) { assert!(w.abs_diff_eq(*r, 1e-5)); }
    }

    /// Scaling one bone (not its child) grows that bone in place and pushes
    /// the child further out, without growing or shearing the child.
    #[test]
    fn scaling_a_bone_pushes_its_child_out_without_shear() {
        let c = chain3();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);
        p.solve(&s); // baseline, unscaled
        let base_mid = p.world[1];
        let base_dist = (p.world[2].w_axis - p.world[1].w_axis).truncate().length();

        p.scale = vec![Vec3::ONE, Vec3::splat(2.0), Vec3::ONE];
        p.solve(&s);
        // mid itself didn't move or turn (only its own displayed size changed).
        assert!(p.world[1].w_axis.abs_diff_eq(base_mid.w_axis, 1e-5));
        // tip moved twice as far from mid...
        let dist = (p.world[2].w_axis - p.world[1].w_axis).truncate().length();
        assert!((dist - base_dist * 2.0).abs() < 1e-4, "dist {dist} vs {}", base_dist * 2.0);
        // ...but isn't itself scaled or sheared: its matrix decomposes back
        // to a clean (uniform) scale * rotation * translation.
        let (sc, r, t) = p.world[2].to_scale_rotation_translation();
        assert!(Mat4::from_scale_rotation_translation(sc, r, t).abs_diff_eq(p.world[2], 1e-4));
        assert!((sc.x - 1.0).abs() < 1e-4 && (sc.y - 1.0).abs() < 1e-4 && (sc.z - 1.0).abs() < 1e-4);
    }

    /// A non-uniform (along-bone) scale on one segment still leaves the next
    /// bone's frame shear-free.
    #[test]
    fn along_bone_scale_does_not_shear_the_next_bone() {
        let c = chain3();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);
        p.scale = vec![Vec3::ONE, Vec3::new(1.0, 2.0, 1.0), Vec3::ONE];
        p.solve(&s);
        let (sc, r, t) = p.world[2].to_scale_rotation_translation();
        assert!(Mat4::from_scale_rotation_translation(sc, r, t).abs_diff_eq(p.world[2], 1e-4));
    }

    /// Giving a bone's descendant the *same* factor (a whole subtree scaled
    /// uniformly — hand, foot, head) doesn't compound: `tip` sits exactly as
    /// far from `mid` as when only `mid` was scaled, and `tip`'s own
    /// displayed size is now also the subtree's factor (rather than 1, as
    /// in `scaling_a_bone_pushes_its_child_out_without_shear`).
    #[test]
    fn whole_subtree_scaled_uniformly_does_not_compound() {
        let c = chain3();
        let s = Skeleton::from_vchar(&c);
        let mut p = Pose::rest(&s);

        p.scale = vec![Vec3::ONE, Vec3::splat(1.5), Vec3::ONE]; // only mid grown
        p.solve(&s);
        let dist_mid_only = (p.world[2].w_axis - p.world[1].w_axis).truncate().length();

        p.scale = vec![Vec3::ONE, Vec3::splat(1.5), Vec3::splat(1.5)]; // mid and tip, same factor
        p.solve(&s);
        let dist_both = (p.world[2].w_axis - p.world[1].w_axis).truncate().length();
        assert!((dist_both - dist_mid_only).abs() < 1e-4, "{dist_both} vs {dist_mid_only}");

        let (sc, _, _) = p.world[2].to_scale_rotation_translation();
        assert!((sc.x - 1.5).abs() < 1e-4 && (sc.y - 1.5).abs() < 1e-4 && (sc.z - 1.5).abs() < 1e-4);
    }

    /// root -> {a, b -> c}: a branch, so `subtree` has to walk down both
    /// sides and stop at leaves, not just follow one chain.
    fn branch() -> VChar {
        let m = |t: Vec3| Mat4::from_translation(t).to_cols_array();
        VChar {
            bones: vec![
                Bone { name: "root".into(), parent: -1, rest: m(Vec3::new(0.0, 0.0, 0.0)) },
                Bone { name: "a".into(), parent: 0, rest: m(Vec3::new(1.0, 0.0, 0.0)) },
                Bone { name: "b".into(), parent: 0, rest: m(Vec3::new(-1.0, 0.0, 0.0)) },
                Bone { name: "c".into(), parent: 2, rest: m(Vec3::new(-2.0, 0.0, 0.0)) },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn subtree_is_root_and_its_descendants_only() {
        let s = Skeleton::from_vchar(&branch());
        let mut whole = s.subtree(0);
        whole.sort_unstable();
        assert_eq!(whole, vec![0, 1, 2, 3]);
        let mut from_b = s.subtree(2);
        from_b.sort_unstable();
        assert_eq!(from_b, vec![2, 3]); // not `a` (a sibling, not a descendant)
        assert_eq!(s.subtree(3), vec![3]); // a leaf is just itself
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
