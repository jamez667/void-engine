//! Pad a `.vchar` packed before `pack::pad_islands` existed, without re-exporting it: for every
//! opaque base map and every normal map, decode the top level, fill the gutter round its UV
//! islands and rebuild the smaller mips from that. The top level and everything else in the
//! file stay byte for byte, so nothing changes but the dark seam lines at a distance.
//!
//! ```text
//! cargo run --release --example vchar_repad --features character-pack -- <in.vchar> <out.vchar>
//! ```

use std::path::PathBuf;

use void_engine::character::format::{TexFormat, Texture, VChar, MAT_CUTOUT, MAT_EYE};
use void_engine::character::pack;

fn decode(t: &Texture) -> image::RgbaImage {
    let (w, h) = (t.width as usize, t.height as usize);
    let mut px = vec![255u8; w * h * 4];
    let (bw, bh) = (w.div_ceil(4), h.div_ceil(4));
    for by in 0..bh {
        for bx in 0..bw {
            let block = &t.mips[0][(by * bw + bx) * 16..][..16];
            let mut out = [255u8; 64];
            match t.format {
                TexFormat::Bc7Srgb => bcdec_rs::bc7(block, &mut out, 16),
                TexFormat::Bc4 => {
                    let mut r = [0u8; 16];
                    bcdec_rs::bc4(block, &mut r, 4, false);
                    for i in 0..16 { out[i * 4..i * 4 + 3].fill(r[i]); out[i * 4 + 3] = 255; }
                }
                TexFormat::Bc5 => {
                    let mut rg = [0u8; 32];
                    bcdec_rs::bc5(block, &mut rg, 8, false);
                    for i in 0..16 { out[i * 4] = rg[i * 2]; out[i * 4 + 1] = rg[i * 2 + 1]; out[i * 4 + 2] = 255; out[i * 4 + 3] = 255; }
                }
                // Mobile formats (ASTC/RGBA8) are never produced by this BC-only
                // pipeline, so a `.vchar` old enough to need repadding never has them.
                other => unimplemented!("vchar_repad only decodes BC textures, got {other:?}"),
            }
            for y in 0..4.min(h - by * 4) {
                for x in 0..4.min(w - bx * 4) {
                    let d = ((by * 4 + y) * w + bx * 4 + x) * 4;
                    px[d..d + 4].copy_from_slice(&out[(y * 4 + x) * 4..][..4]);
                }
            }
        }
    }
    image::RgbaImage::from_raw(t.width, t.height, px).unwrap()
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: vchar_repad <in.vchar> <out.vchar>");
        std::process::exit(2);
    }
    let mut c = VChar::load(&PathBuf::from(&args[0]))?;
    // A base map shared with any cutout or eye material keeps its alpha-shaped gutter.
    let mut skip = vec![false; c.textures.len()];
    for m in &c.materials {
        if m.base_tex >= 0 && m.flags & (MAT_CUTOUT | MAT_EYE) != 0 { skip[m.base_tex as usize] = true; }
    }
    for t in 0..c.textures.len() {
        if skip[t] { continue; }
        let tris = pack::islands(&c, t as i32);
        if tris.is_empty() { continue; }
        let names: Vec<&str> = c.materials.iter().filter(|m| m.base_tex == t as i32 || m.normal_tex == t as i32).map(|m| m.name.as_str()).collect();
        let top = decode(&c.textures[t]);
        println!("texture {t} {}x{} {:?}: {} tris ({})", c.textures[t].width, c.textures[t].height, c.textures[t].format, tris.len(), names.join(", "));
        pack::repad(&mut c.textures[t], top, &tris);
    }
    c.save(&PathBuf::from(&args[1]))
}
