//! Split a `.vchar` that holds everything: its clips out to `.vclip` files, its
//! textures out to `tex/*.vtex` beside the new file (version 3). Checks that the
//! split file and clips load back to exactly what went in.
//!
//! ```text
//! cargo run --release --example vchar_split --features character -- <in.vchar> <out.vchar> <clips dir>
//! ```

use std::path::PathBuf;

use void_engine::character::clip::VClip;
use void_engine::character::format::VChar;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: vchar_split <in.vchar> <out.vchar> <clips dir>");
        std::process::exit(2);
    }
    let (src, out, clips) = (PathBuf::from(&args[0]), std::path::absolute(&args[1])?, PathBuf::from(&args[2]));
    let mut c = VChar::load(&src)?;
    let bones: Vec<String> = c.bones.iter().map(|b| b.name.clone()).collect();
    std::fs::create_dir_all(&clips)?;
    for k in std::mem::take(&mut c.clips) {
        let v = VClip { name: k.name.clone(), fps: k.fps, bones: bones.clone(), data: k.data.clone(), speed: None };
        let path = clips.join(format!("{}.vclip", k.name));
        v.save(&path)?;
        let back = VClip::load(&path)?;
        assert!(back == v && back.frames() == k.frames as usize, "{} didn't round-trip", k.name);
        println!("clip {} ({} frames) -> {}", k.name, k.frames, path.display());
    }
    c.save(&out)?;

    let d = VChar::load(&out)?;
    assert_eq!(d.textures.len(), c.textures.len());
    for (a, b) in c.textures.iter().zip(&d.textures) {
        assert!(a.format == b.format && a.width == b.width && a.height == b.height && a.mips == b.mips, "a texture changed");
    }
    assert!(d.clips.is_empty());
    assert_eq!((d.positions, d.vertices, d.indices), (c.positions, c.vertices, c.indices));
    assert_eq!(d.materials.len(), c.materials.len());
    assert!(c.materials.iter().zip(&d.materials).all(|(a, b)| a.name == b.name && a.base_tex == b.base_tex && a.normal_tex == b.normal_tex && a.rough_tex == b.rough_tex && a.color == b.color && a.flags == b.flags));
    assert!(c.morphs.iter().zip(&d.morphs).all(|(a, b)| a.name == b.name && a.entries == b.entries));
    assert!(c.bones.iter().zip(&d.bones).all(|(a, b)| a.name == b.name && a.parent == b.parent && a.rest == b.rest));
    println!(
        "{} -> {} ({:.1} MB) + {} textures in {}",
        src.display(), out.display(), std::fs::metadata(&out)?.len() as f64 / 1e6, d.textures.len(),
        out.parent().unwrap().join(void_engine::character::tex::DIR).display(),
    );
    Ok(())
}
