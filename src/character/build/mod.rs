//! The character pipeline, from a `<char>.void.toml` (docs/character-pipeline.md):
//!
//! - **export**: Blender with the void_engine extension: scene prep, bakes, export ->
//!   [blend] work (manifest.json + data.bin). The bakes reuse their PNGs when nothing they
//!   read changed.
//! - **pack**: [`pack_cached`] -> [blend] pack + `tex/*.vtex`, re-encoding only textures
//!   whose sources changed.
//! - **masks**: [`Masks::apply`] -> [blend] masks, skipped when neither the packed file nor
//!   the [masks] section changed (`<masks>.key`).
//! - **rough**: Blender's `rough` command (run in the background from the start: it only
//!   reads the blend) + [`add_roughness`] -> [blend] out. With no [blend] rough, the stage
//!   before it writes [blend] out instead.
//!
//! `clips` also runs the [clips] script in the background alongside, when asked for.

pub mod config;
pub mod rough;
mod run;

use std::path::Path;
use std::time::Instant;

pub use config::{Config, Paths};
pub use rough::add_roughness;
pub use run::Blender;

use super::format::VChar;
use super::masks::Masks;
use super::pack::pack_cached;
use super::tex::fnv64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage { Export, Pack, Masks, Rough }

impl std::str::FromStr for Stage {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s {
            "export" => Stage::Export,
            "pack" => Stage::Pack,
            "masks" => Stage::Masks,
            "rough" => Stage::Rough,
            _ => return Err(format!("unknown stage {s:?} (export, pack, masks, rough)")),
        })
    }
}

/// Bumped whenever [`Masks::apply`] changes what it writes, so cached masked files redo.
const MASKS_REV: u32 = 2;

fn step<T>(name: &str, f: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
    let t = Instant::now();
    println!("== {name}");
    let r = f()?;
    println!("== {name}: {:.0} s", t.elapsed().as_secs_f64());
    Ok(r)
}

/// Runs the pipeline from `from` on; with `clips`, the clips bake alongside.
pub fn build(cfg: &Config, from: Stage, clips: bool) -> std::io::Result<()> {
    if clips && cfg.clips.is_none() { return Err(std::io::Error::other("--clips needs a [clips] section")); }
    let total = Instant::now();
    let blender = Blender::new(cfg);
    let work = cfg.path(&cfg.blend.work);
    let Paths { packed, masked, rough: rough_dir, out } = cfg.paths()?;

    let clip_job = if clips {
        Some(blender.spawn("clips", &[], &work.join("clips.log"))?)
    } else { None };
    let rough_job = match &rough_dir {
        Some(d) => Some(blender.spawn("rough", &[], &d.join("export.log"))?),
        None => None,
    };

    if from <= Stage::Export {
        step("export", || blender.run("export", &[]))?;
    }
    if from <= Stage::Pack {
        step("pack", || {
            let p = std::path::absolute(&packed)?;
            let c = pack_cached(&work, cfg.pack.scale, p.parent())?;
            c.save(&p)
        })?;
    }
    if from <= Stage::Masks && masked != packed {
        step("masks", || masks(&cfg.masks, &packed, &masked))?;
    }
    if let (Some(job), Some(dir)) = (rough_job, &rough_dir) {
        step("rough export (wait)", || job.wait())?;
        step("rough", || {
            let mut c = VChar::load(&masked)?;
            let text = std::fs::read(dir.join("rough.json"))?;
            let json = serde_json::from_slice(&text).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            add_roughness(&mut c, &json, out.parent())?;
            c.save(&out)
        })?;
    }
    if let Some(j) = clip_job {
        j.wait()?;
        println!("== clips: done");
    }
    println!("== rebuilt {} in {:.0} s", out.display(), total.elapsed().as_secs_f64());
    Ok(())
}

/// The masks stage: `packed` -> `masked`, skipped when its key (the packed file's hash and
/// the [masks] section) matches the one stored beside the output.
pub fn masks(m: &Masks, packed: &Path, masked: &Path) -> std::io::Result<()> {
    let key = format!("{:016x}{:016x}", fnv64(&std::fs::read(packed)?), fnv64(format!("{MASKS_REV} {m:?}").as_bytes()));
    let key_file = masked.with_extension("vchar.key");
    if masked.exists() && std::fs::read_to_string(&key_file).is_ok_and(|k| k.trim() == key) {
        println!("unchanged, reusing {}", masked.display());
        return Ok(());
    }
    let _ = std::fs::remove_file(&key_file);
    let mut c = VChar::load(packed)?;
    for line in m.apply(&mut c)? { println!("{line}"); }
    c.save(&std::path::absolute(masked)?)?;
    std::fs::write(&key_file, key)
}
