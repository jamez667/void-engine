//! Pack a Blender character export into a `.vchar`.
//!
//! ```text
//! cargo run --release --example vchar_pack --features character-pack -- <export dir> <out.vchar> [budget scale]
//! ```

use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: vchar_pack <export dir> <out.vchar> [budget scale]");
        std::process::exit(2);
    }
    let scale: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    // Textures land in `tex/` beside the output, and unchanged ones are reused from there.
    let out = std::path::absolute(&args[1])?;
    let c = void_engine::character::pack::pack_cached(&PathBuf::from(&args[0]), scale, out.parent())?;
    c.save(&out)?;
    let tex: u64 = c.textures.iter().flat_map(|t| &t.mips).map(|m| m.len() as u64).sum();
    println!(
        "{} verts, {} tris, {} bones, {} morphs, {} clips, {} textures ({:.1} MB), GPU total {:.1} MB",
        c.positions.len(), c.indices.len() / 3, c.bones.len(), c.morphs.len(), c.clips.len(),
        c.textures.len(), tex as f64 / 1e6, c.gpu_bytes() as f64 / 1e6,
    );
    Ok(())
}
