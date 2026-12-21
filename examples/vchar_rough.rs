//! Add per-texel roughness maps to a `.vchar` without re-exporting it. `rough.json` is the
//! side output of memosy.ai-vr `blender/rough_export.py` (material name -> where its roughness
//! comes from). Every material it names with an image source gets a BC4 roughness texture sized
//! to its base map (shared between materials with the same source); everything else in the
//! file (meshes, bones, morphs, clips, the existing textures) is written back byte for byte,
//! and the file is saved as version 3 (its textures in `tex/` beside it). Maps whose source
//! hasn't changed are reused from `tex/.cache` (as `vchar_pack`'s), the rest built in parallel.
//!
//! ```text
//! cargo run --release --example vchar_rough --features character-pack -- <in.vchar> <rough.json> <out.vchar>
//! ```

use std::path::PathBuf;

use void_engine::character::build::add_roughness;
use void_engine::character::format::VChar;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        eprintln!("usage: vchar_rough <in.vchar> <rough.json> <out.vchar>");
        std::process::exit(2);
    }
    let mut c = VChar::load(&PathBuf::from(&args[0]))?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[1])?).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let out = std::path::absolute(&args[2])?;
    add_roughness(&mut c, &json, out.parent())?;
    c.save(&out)
}
