//! Per-frame pose solving run from `update()`: look-at aiming, bone tilts,
//! IK-style bends toward held/reached targets, hip shifting and limp limbs.

use glam::{Mat4, Quat, Vec3};

use super::skeleton::Pose;
use super::types::Pull;
use super::Character;

impl Character {
    /// Turn neck, head and eyes toward `look_at` (after the clips, before springs).
    pub(super) fn aim(&mut self, dt: f32) {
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
    pub(super) fn glance(&mut self) {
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
    pub(super) fn tilt_bones(&mut self) {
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
    pub(super) fn reach_limbs(&mut self) {
        if self.reach.is_empty() { return; }
        let reach = std::mem::take(&mut self.reach);
        for p in &reach {
            let target = self.model.inverse().transform_point3(p.target);
            self.bend(p, target);
        }
        self.reach = reach;
    }

    /// Bend the `pull` chain so the held spot reaches its target (CCD).
    pub(super) fn pull_limb(&mut self) {
        let Some(p) = self.pull.take() else { return };
        let target = self.model.inverse().transform_point3(p.target);
        self.bend(&p, target);
        self.pull = Some(p);
    }

    /// Move the hips by `hips.offset`; the spine above takes the opposite
    /// level shift so her chest stays put (but rises and sinks with them), and
    /// the legs bend to keep her feet planted.
    pub(super) fn shift_hips(&mut self) {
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
    pub(super) fn turn_bones(&mut self) {
        if self.turn.is_empty() { return; }
        let s = &self.skel;
        for &(b, q) in &self.turn {
            if b < s.len() { self.pose.local[b].r = (self.pose.local[b].r * q).normalize(); }
        }
        self.pose.solve(s);
    }

    /// Move each `nudge` bone by its offset (after everything else).
    pub(super) fn nudge_bones(&mut self) {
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
    pub(super) fn push_limb(&mut self) {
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
    pub(super) fn go_limp(&mut self, dt: f32) {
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
}
