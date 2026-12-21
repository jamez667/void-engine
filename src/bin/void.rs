//! void_engine's command line tool.
//!
//! ```text
//! void char build <char.void.toml> [--from export|pack|masks|rough] [--clips]
//! void char masks <char.void.toml> [<in.vchar> <out.vchar>]
//! ```
//!
//! Builds a character from its blend to its `.vchar`, redoing only what changed
//! (docs/character-pipeline.md). Blender is `BLENDER`, else [blend] blender in the config,
//! else `blender` on PATH.

use std::path::Path;

use void_engine::character::build::{build, masks, Config, Stage};

const USAGE: &str = "usage: void char build <char.void.toml> [--from export|pack|masks|rough] [--clips]
       void char masks <char.void.toml> [<in.vchar> <out.vchar>]";

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("void: {e}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let [group, cmd, rest @ ..] = args else { return Err(USAGE.into()) };
    if group != "char" { return Err(USAGE.into()); }
    if cmd == "masks" {
        let cfg = Config::load(Path::new(rest.first().ok_or(USAGE)?)).map_err(|e| e.to_string())?;
        let (src, dst) = match &rest[1..] {
            [a, b] => (a.into(), b.into()),
            [] => {
                let p = cfg.paths().map_err(|e| e.to_string())?;
                (p.packed, p.masked)
            }
            _ => return Err(USAGE.into()),
        };
        return masks(&cfg.masks, &src, &dst).map_err(|e| e.to_string());
    }
    if cmd != "build" { return Err(USAGE.into()); }
    let (mut cfg, mut from, mut clips) = (None, Stage::Export, false);
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--from" => from = it.next().ok_or(USAGE)?.parse()?,
            "--clips" => clips = true,
            s if !s.starts_with('-') && cfg.is_none() => cfg = Some(s),
            _ => return Err(USAGE.into()),
        }
    }
    let cfg = Config::load(Path::new(cfg.ok_or(USAGE)?)).map_err(|e| e.to_string())?;
    build(&cfg, from, clips).map_err(|e| e.to_string())
}
