//! Morphs and clip playback: visemes, named clips (including ones loaded
//! from `.vclip` files), and the play/cut cross-fade state machine.

use super::{clip, format, is_viseme};
use super::skeleton::Anim;
use super::Character;

impl Character {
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
    ///
    /// `idle` and `squat` also become her idle loop and squat track, so a
    /// character can take every clip from `.vclip` files. Add `idle` first:
    /// the others fill missing tracks from its first frame.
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
        let clip = format::Clip { name: name.into(), fps, frames: frames as u32, data: out };
        match name {
            "idle" => self.idle = Some(Anim::from_clip(&clip, nb)),
            "squat" => self.squat_anim = Some(Anim::from_clip(&clip, nb)),
            _ => {}
        }
        let anim = Anim::from_clip(&clip, nb);
        match self.clips.iter().position(|a| a.name == name) {
            Some(i) => self.clips[i] = anim,
            None => self.clips.push(anim),
        }
        true
    }

    /// [`Character::add_clip`] from a `.vclip` file, under its own name.
    pub fn add_clip_file(&mut self, path: &std::path::Path) -> std::io::Result<bool> {
        let c = clip::VClip::load(path)?;
        Ok(self.add_clip(&c.name, c.fps, &c.bones, &c.data))
    }

    /// The looping clip's name, if one is playing.
    pub fn playing(&self) -> Option<&str> { self.looping.map(|i| self.clips[i].name.as_str()) }

    /// Every clip's name, for a pose picker.
    pub fn clip_names(&self) -> impl Iterator<Item = &str> { self.clips.iter().map(|a| a.name.as_str()) }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::legs;
    use super::*;
    use glam::Vec3;

    /// An idle from a `.vclip` poses her exactly as the same clip inside the `.vchar` does.
    #[test]
    fn vclip_idle_matches_embedded() {
        let mut c = legs();
        let n = c.bones.len();
        let mut data = Vec::new();
        for f in 0..2 {
            for b in 0..n {
                let rest = glam::Mat4::from_cols_array(&c.bones[b].rest);
                let parent = c.bones[b].parent;
                let local = if parent < 0 { rest } else { glam::Mat4::from_cols_array(&c.bones[parent as usize].rest).inverse() * rest };
                let t = local.w_axis.truncate() + Vec3::new(0.0, 0.05 * f as f32 * (b == 0) as i32 as f32, 0.0);
                data.extend_from_slice(&[t.x, t.y, t.z, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
            }
        }
        let bones: Vec<String> = c.bones.iter().map(|b| b.name.clone()).collect();
        let dir = std::env::temp_dir().join(format!("vclip-idle-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("idle.vclip");
        clip::VClip { name: "idle".into(), fps: 2.0, bones: bones.clone(), data: data.clone(), speed: None }.save(&path).unwrap();

        let mut from_file = Character::new(&c);
        assert!(from_file.add_clip_file(&path).unwrap());
        c.clips.push(format::Clip { name: "idle".into(), fps: 2.0, frames: 2, data });
        let mut embedded = Character::new(&c);
        for ch in [&mut from_file, &mut embedded] { ch.update(0.25); }
        let hip = |ch: &Character| ch.pose.world[ch.hip.unwrap()].w_axis;
        assert!(hip(&embedded).y > 1.0, "idle didn't move the hip");
        assert!((hip(&from_file) - hip(&embedded)).length() < 1e-5, "{:?} vs {:?}", hip(&from_file), hip(&embedded));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
