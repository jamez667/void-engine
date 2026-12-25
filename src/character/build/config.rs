//! The parts of `<char>.void.toml` the Rust side reads ([blend], [pack], [masks], [clips]);
//! the Blender extension reads the rest. Paths are relative to the config file.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::character::masks::Masks;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub blend: Blend,
    #[serde(default)]
    pub pack: Pack,
    #[serde(default)]
    pub masks: Masks,
    pub clips: Option<toml::Table>,
    /// The config file's directory, which every path is relative to.
    #[serde(skip)]
    pub dir: PathBuf,
    #[serde(skip)]
    pub file: PathBuf,
}

#[derive(Debug, Deserialize)]
pub struct Blend {
    pub file: String,
    #[serde(default = "default_work")]
    pub work: String,
    /// Blender's roughness sources (rough.json + img/); none: no roughness stage, the
    /// masked (or packed) file is the output.
    pub rough: Option<String>,
    pub pack: String,
    /// Where the masked file goes when there's a rough stage after it; with no [masks], the
    /// packed file goes straight on.
    pub masks: Option<String>,
    pub out: String,
    /// The Blender to run; `BLENDER` overrides it, and "blender" on PATH is the default.
    pub blender: Option<String>,
}

/// Where each stage writes (see [`Config::paths`]).
#[derive(Debug, PartialEq)]
pub struct Paths {
    pub packed: PathBuf,
    pub masked: PathBuf,
    /// Blender's roughness sources, when there's a rough stage.
    pub rough: Option<PathBuf>,
    pub out: PathBuf,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pack {
    #[serde(default = "one")]
    pub scale: f32,
}

impl Default for Pack {
    fn default() -> Self { Self { scale: 1.0 } }
}

fn default_work() -> String { "export".into() }
fn one() -> f32 { 1.0 }

impl Config {
    pub fn load(file: &Path) -> std::io::Result<Self> {
        Self::parse(&std::fs::read_to_string(file)?, file)
    }

    pub fn parse(text: &str, file: &Path) -> std::io::Result<Self> {
        let mut c: Config = toml::from_str(text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {e}", file.display())))?;
        c.file = std::path::absolute(file)?;
        c.dir = c.file.parent().unwrap_or(Path::new(".")).to_path_buf();
        Ok(c)
    }

    pub fn path(&self, rel: &str) -> PathBuf { self.dir.join(rel) }

    /// Each stage's output. With neither [masks] nor a rough stage the packed file is the
    /// output; with no rough stage the masked one is.
    pub fn paths(&self) -> std::io::Result<Paths> {
        let rough = self.blend.rough.as_ref().map(|r| self.path(r));
        let out = std::path::absolute(self.path(&self.blend.out))?;
        let has_masks = !self.masks.is_empty();
        let packed = if has_masks || rough.is_some() { self.path(&self.blend.pack) } else { out.clone() };
        let masked = match (&self.blend.masks, &rough) {
            _ if !has_masks => packed.clone(),
            (_, None) => out.clone(),
            (Some(m), Some(_)) => self.path(m),
            (None, Some(_)) => return Err(std::io::Error::other("[masks] with a rough stage needs [blend] masks")),
        };
        Ok(Paths { packed, masked, rough, out })
    }

    pub fn blender(&self) -> PathBuf {
        std::env::var_os("BLENDER").map(PathBuf::from)
            .or_else(|| self.blend.blender.as_ref().map(|b| self.path(b)))
            .unwrap_or_else(|| "blender".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_character_config_ignoring_the_blender_sections() {
        let text = r#"
            [blend]
            file = "a.blend"
            pack = "a.pack.vchar"
            masks = "a.masks.vchar"
            out = "a.vchar"
            [prep]
            exclude = ["Hidden"]
            [[masks.split]]
            material = "Shirt"
            bones = ["neck", "head"]
            min_weight = 0.05
            suffix = " collar"
            [masks.cover]
            skin = ["Body"]
            garment_tags = { prefix = "Outfit ", words = ["jean"] }
            reach = 0.3
            open_min = 10
        "#;
        let c = Config::parse(text, Path::new("chars/a.void.toml")).unwrap();
        assert_eq!(c.blend.work, "export");
        assert_eq!(c.pack.scale, 1.0);
        assert_eq!(c.masks.split[0].suffix, " collar");
        let cover = c.masks.cover.as_ref().unwrap();
        assert_eq!(cover.opening, 0.08);
        assert_eq!(cover.garment_tags.as_ref().unwrap().words.as_deref(), Some(&["jean".to_string()][..]));
        assert!(c.path("a.vchar").ends_with("chars/a.vchar"));
    }

    #[test]
    fn stage_outputs_follow_the_stages_present() {
        let base = "[blend]
file='a.blend'
pack='a.pack.vchar'
masks='a.masks.vchar'
out='a.vchar'
";
        let cover = "[masks.cover]
skin=['Body']
garments=['Shirt']
reach=0.3
open_min=10
";
        let p = |t: &str| Config::parse(t, Path::new("c/a.void.toml")).unwrap().paths().unwrap();
        let name = |b: &Path| b.file_name().unwrap().to_str().unwrap().to_string();
        let all = p(&format!("{base}rough='rough'
{cover}"));
        assert_eq!([name(&all.packed), name(&all.masked), name(&all.out)], ["a.pack.vchar", "a.masks.vchar", "a.vchar"]);
        let no_rough = p(&format!("{base}{cover}"));
        assert_eq!([name(&no_rough.packed), name(&no_rough.masked)], ["a.pack.vchar", "a.vchar"]);
        assert!(no_rough.rough.is_none());
        let bare = p(base);
        assert_eq!([name(&bare.packed), name(&bare.masked)], ["a.vchar", "a.vchar"]);
    }

    #[test]
    fn rejects_a_misspelt_mask_field() {
        let text = "[blend]\nfile='a'\npack='b'\nout='c'\n[masks.cover]\nskin=[]\nreach=1\nopen_min=1\nopenning=2\n";
        assert!(Config::parse(text, Path::new("a.toml")).is_err());
    }
}
