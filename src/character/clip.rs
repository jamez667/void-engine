//! The `.vclip` file: one clip kept beside a `.vchar` instead of in it, so it
//! can be baked, swapped or added without touching the character.
//!
//! A u32 (LE) header length, a JSON header `{name, fps, frames, bones[, speed]}`,
//! then `frames * bones * 10` LE f32: each bone local to its parent, translation
//! xyz, rotation quaternion xyzw, scale xyz. Tracks are matched to a character's
//! bones by name ([`super::Character::add_clip`]), so a clip needn't cover every bone.

use std::io;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct VClip {
    pub name: String,
    pub fps: f32,
    /// One track per name, in the order `data` holds them.
    pub bones: Vec<String>,
    pub data: Vec<f32>,
    /// A walk's pace (units a second) once its travel is taken out so it loops on the spot.
    pub speed: Option<f32>,
}

fn bad(m: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, m.to_string()) }

impl VClip {
    pub fn frames(&self) -> usize { self.data.len() / (self.bones.len().max(1) * 10) }

    pub fn from_bytes(b: &[u8]) -> io::Result<Self> {
        let n = u32::from_le_bytes(b.get(..4).ok_or_else(|| bad("short .vclip"))?.try_into().unwrap()) as usize;
        let head: serde_json::Value = serde_json::from_slice(b.get(4..4 + n).ok_or_else(|| bad("short .vclip header"))?)
            .map_err(|e| bad(&e.to_string()))?;
        let name = head["name"].as_str().ok_or_else(|| bad(".vclip has no name"))?.to_string();
        let fps = head["fps"].as_f64().ok_or_else(|| bad(".vclip has no fps"))? as f32;
        let bones = head["bones"].as_array().ok_or_else(|| bad(".vclip has no bones"))?
            .iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
        let data = b[4 + n..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(VClip { name, fps, bones, data, speed: head["speed"].as_f64().map(|v| v as f32) })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut head = serde_json::json!({ "name": self.name, "fps": self.fps, "frames": self.frames(), "bones": self.bones });
        if let Some(s) = self.speed { head["speed"] = s.into(); }
        let head = head.to_string();
        let mut b = Vec::with_capacity(4 + head.len() + self.data.len() * 4);
        b.extend_from_slice(&(head.len() as u32).to_le_bytes());
        b.extend_from_slice(head.as_bytes());
        for v in &self.data { b.extend_from_slice(&v.to_le_bytes()); }
        b
    }

    pub fn load(path: &Path) -> io::Result<Self> { Self::from_bytes(&std::fs::read(path)?) }

    pub fn save(&self, path: &Path) -> io::Result<()> { std::fs::write(path, self.to_bytes()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let c = VClip { name: "idle".into(), fps: 30.0, bones: vec!["hip".into(), "spine".into()], data: (0..40).map(|i| i as f32 * 0.5).collect(), speed: Some(1.25) };
        let d = VClip::from_bytes(&c.to_bytes()).unwrap();
        assert_eq!(d, c);
        assert_eq!(d.frames(), 2);
        assert_eq!(VClip::from_bytes(&VClip { speed: None, ..c }.to_bytes()).unwrap().speed, None);
    }
}
