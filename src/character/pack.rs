//! Blender export -> `.vchar`.
//!
//! The exporter (memosy.ai-vr `blender/vchar_export.py`) writes plain float
//! arrays and texture paths; everything that decides the GPU layout happens
//! here: normal/UV/weight quantisation, texture resizing to each material's
//! budget, mips, and BC7/BC5 encoding.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::format::*;

fn err(m: impl Into<String>) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::InvalidData, m.into()) }

fn slice<'a, T: bytemuck::Pod>(blob: &'a [u8], range: &Value) -> Vec<T> {
    let off = range[0].as_u64().unwrap() as usize;
    let len = range[1].as_u64().unwrap() as usize;
    bytemuck::pod_collect_to_vec(&blob[off..off + len])
}

/// Power-of-two size, at most `budget` on the long side, keeping the
/// aspect, so every mip is exactly `size >> level` as wgpu expects.
fn fit(w: u32, h: u32, budget: u32) -> (u32, u32) {
    let s = (budget as f32 / w.max(h) as f32).min(1.0);
    let r = |v: u32| (1u32 << ((v as f32 * s).max(4.0).log2().round() as u32)).min(budget.next_power_of_two()).max(4);
    (r(w), r(h))
}

/// The cutout shader's alpha test (character.wgsl: discard below 0.5).
const CUTOFF: u8 = 128;

/// Share of texels that pass the alpha test at `scale` x their alpha.
fn coverage(img: &image::RgbaImage, scale: f32) -> f32 {
    let n = img.pixels().filter(|p| p[3] as f32 * scale >= CUTOFF as f32).count();
    n as f32 / (img.width() * img.height()) as f32
}

/// Scale `img`'s alpha so as many texels pass the alpha test as `target`.
/// Averaging thin strands (hair, lashes) with the gaps between them drops
/// them under the cutoff, so plain mips thin out and go see-through.
fn keep_coverage(img: &mut image::RgbaImage, target: f32) {
    let (mut lo, mut hi) = (0.5f32, 8.0f32);
    for _ in 0..16 {
        let mid = (lo + hi) / 2.0;
        if coverage(img, mid) < target { lo = mid } else { hi = mid }
    }
    for p in img.pixels_mut() { p[3] = (p[3] as f32 * hi).min(255.0) as u8; }
}

/// `cutout`: alpha is alpha-tested, so each mip keeps the top level's coverage.
fn mip_chain(img: image::RgbaImage, cutout: bool) -> Vec<image::RgbaImage> {
    let target = coverage(&img, 1.0);
    let mut out = vec![img];
    loop {
        let l = out.last().unwrap();
        let (w, h) = (l.width() / 2, l.height() / 2);
        if w < 4 || h < 4 { break; }
        let mut m = image::imageops::resize(l, w, h, image::imageops::FilterType::Triangle);
        if cutout { keep_coverage(&mut m, target); }
        out.push(m);
    }
    out
}

fn encode(img: image::RgbaImage, format: TexFormat, alpha: bool, cutout: bool) -> Texture {
    let (width, height) = img.dimensions();
    let settings = if alpha { intel_tex_2::bc7::alpha_basic_settings() } else { intel_tex_2::bc7::opaque_basic_settings() };
    let mips = mip_chain(img, cutout)
        .into_iter()
        .map(|m| match format {
            TexFormat::Bc7Srgb => intel_tex_2::bc7::compress_blocks(
                &settings,
                &intel_tex_2::RgbaSurface { data: &m, width: m.width(), height: m.height(), stride: m.width() * 4 },
            ),
            TexFormat::Bc5 => {
                let rg: Vec<u8> = m.pixels().flat_map(|p| [p[0], p[1]]).collect();
                intel_tex_2::bc5::compress_blocks(&intel_tex_2::RgSurface { data: &rg, width: m.width(), height: m.height(), stride: m.width() * 2 })
            }
        })
        .collect();
    Texture { format, width, height, mips }
}

fn load_rgba(path: &str, budget: u32) -> std::io::Result<image::RgbaImage> {
    let img = image::open(path).map_err(|e| err(format!("{path}: {e}")))?.to_rgba8();
    let (w, h) = fit(img.width(), img.height(), budget);
    Ok(if (w, h) == img.dimensions() { img } else { image::imageops::resize(&img, w, h, image::imageops::FilterType::Lanczos3) })
}

/// Pack `dir/manifest.json` + `dir/data.bin`. `budget_scale` multiplies
/// every material's texture budget (0.5 = quarter the texture memory).
pub fn pack(dir: &Path, budget_scale: f32) -> std::io::Result<VChar> {
    let man: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?).map_err(|e| err(e.to_string()))?;
    let blob = std::fs::read(dir.join("data.bin"))?;
    let st = &man["streams"];
    let pos: Vec<f32> = slice(&blob, &st["pos"]);
    let nrm: Vec<f32> = slice(&blob, &st["nrm"]);
    let uv: Vec<f32> = slice(&blob, &st["uv"]);
    let joints: Vec<u16> = slice(&blob, &st["joints"]);
    let weights: Vec<f32> = slice(&blob, &st["weights"]);
    let n = pos.len() / 3;
    let mut c = VChar { positions: pos.chunks(3).map(|p| [p[0], p[1], p[2]]).collect(), ..Default::default() };

    // Indices, and each vertex's UDIM tile from the first triangle using it.
    let mut tile = vec![None::<(f32, f32)>; n];
    for s in man["submeshes"].as_array().unwrap() {
        let ix: Vec<u32> = slice(&blob, &s["indices"]);
        for t in ix.chunks(3) {
            let cu = t.iter().map(|&i| uv[i as usize * 2]).sum::<f32>() / 3.0;
            let cv = t.iter().map(|&i| uv[i as usize * 2 + 1]).sum::<f32>() / 3.0;
            for &i in t { tile[i as usize].get_or_insert((cu.floor(), cv.floor())); }
        }
        c.submeshes.push(Submesh { material: s["material"].as_u64().unwrap() as u32, first: c.indices.len() as u32, count: ix.len() as u32 });
        c.indices.extend(ix);
    }
    let q16 = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
    for i in 0..n {
        let (tu, tv) = tile[i].unwrap_or((0.0, 0.0));
        let mut w: [u8; 4] = [0; 4];
        let mut acc = 0i32;
        for k in 0..4 { w[k] = (weights[i * 4 + k].clamp(0.0, 1.0) * 255.0).round() as u8; acc += w[k] as i32; }
        w[0] = (w[0] as i32 + 255 - acc).clamp(0, 255) as u8;   // exact sum, slack on the heaviest
        c.vertices.push(PackedVertex {
            normal: oct_encode([nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]]),
            uv: [q16(uv[i * 2] - tu), q16(uv[i * 2 + 1] - tv)],
            joints: [joints[i * 4], joints[i * 4 + 1], joints[i * 4 + 2], joints[i * 4 + 3]],
            weights: w,
        });
    }

    // Materials + deduplicated textures.
    let mut tex_ids: HashMap<String, i32> = HashMap::new();
    let mut get_tex = |c: &mut VChar, key: String, make: &dyn Fn() -> std::io::Result<Texture>| -> std::io::Result<i32> {
        if let Some(&id) = tex_ids.get(&key) { return Ok(id); }
        let t = make()?;
        log::info!("texture {key} {}x{} {:?}", t.width, t.height, t.format);
        c.textures.push(t);
        let id = c.textures.len() as i32 - 1;
        tex_ids.insert(key, id);
        Ok(id)
    };
    for m in man["materials"].as_array().unwrap() {
        let name = m["name"].as_str().unwrap_or("").to_string();
        let budget = ((m["budget"].as_u64().unwrap_or(1024) as f32 * budget_scale) as u32).max(64);
        let cutout = m["mode"].as_str() == Some("cutout");
        let mut flags = if cutout { MAT_CUTOUT | MAT_DOUBLE_SIDED } else { 0 };
        if ["Head", "Body", "Arms", "Legs"].iter().any(|k| name.contains(k)) { flags |= MAT_SKIN; }
        if name.starts_with("Eye ") { flags |= MAT_EYE; }
        let base = m["base"].as_str().map(str::to_string);
        let alpha = m["alpha"].as_str().map(str::to_string);
        // Gain on the opacity map (Blender's BrowAlphaBoost x4), clamped to 1.
        let alpha_scale = m["alpha_scale"].as_f64().unwrap_or(1.0) as f32;
        // Packed metal/rough/AO maps reach the exporter's normal rule too.
        let normal = m["normal"].as_str().filter(|p| !p.contains("_MRO")).map(str::to_string);
        let col: Vec<f32> = m["color"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut color = [col[0], col[1], col[2], 1.0];
        let base_tex = if base.is_some() || alpha.is_some() {
            if base.is_some() { color = [1.0; 4]; }
            let key = format!("{:?}|{:?}x{alpha_scale}|{budget}", base, alpha);
            let (b, a) = (base.clone(), alpha.clone());
            get_tex(&mut c, key, &|| {
                let mut img = match &b {
                    Some(p) => load_rgba(p, budget)?,
                    None => image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])),
                };
                if let Some(ap) = &a {
                    let am = load_rgba(ap, budget)?;
                    if b.is_none() { img = image::RgbaImage::from_pixel(am.width(), am.height(), image::Rgba([255, 255, 255, 255])); }
                    let am = image::imageops::resize(&am, img.width(), img.height(), image::imageops::FilterType::Triangle);
                    for (p, q) in img.pixels_mut().zip(am.pixels()) { p[3] = (q[0] as f32 * alpha_scale).round().min(255.0) as u8; }
                }
                // An eye's own alpha is its iris mask (CharacterGpu::set_iris).
                Ok(encode(img, TexFormat::Bc7Srgb, a.is_some() || cutout || flags & MAT_EYE != 0, cutout))
            })?
        } else { -1 };
        let normal_tex = match &normal {
            Some(p) => {
                let p = p.clone();
                let nb = (budget / 2).max(256);
                get_tex(&mut c, format!("n|{p}|{nb}"), &|| Ok(encode(load_rgba(&p, nb)?, TexFormat::Bc5, false, false)))?
            }
            None => -1,
        };
        c.materials.push(Material { name, base_tex, normal_tex, color, flags });
    }

    for b in man["bones"].as_array().unwrap() {
        let r: Vec<f32> = b["rest"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let mut rest = [0.0; 16];
        rest.copy_from_slice(&r);
        c.bones.push(Bone { name: b["name"].as_str().unwrap().into(), parent: b["parent"].as_i64().unwrap() as i32, rest });
    }
    for m in man["morphs"].as_array().unwrap() {
        let idx: Vec<u32> = slice(&blob, &m["index"]);
        let d: Vec<f32> = slice(&blob, &m["delta"]);
        let entries = idx.iter().enumerate().map(|(k, &v)| [v, pack2x16float(d[k * 3], d[k * 3 + 1]), pack2x16float(d[k * 3 + 2], 0.0)]).collect();
        c.morphs.push(Morph { name: m["name"].as_str().unwrap().into(), entries });
    }
    for cl in man["clips"].as_array().unwrap() {
        c.clips.push(Clip {
            name: cl["name"].as_str().unwrap().into(),
            fps: cl["fps"].as_f64().unwrap() as f32,
            frames: cl["frames"].as_u64().unwrap() as u32,
            data: slice(&blob, &cl["data"]),
        });
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One-texel strands every 4 texels: plain mips average them under the cutoff and lose them.
    #[test]
    fn cutout_mips_keep_coverage() {
        let img = image::RgbaImage::from_fn(64, 64, |x, _| image::Rgba([0, 0, 0, if x % 4 == 0 { 255 } else { 0 }]));
        let target = coverage(&img, 1.0);
        let plain = mip_chain(img.clone(), false);
        let kept = mip_chain(img, true);
        assert!(coverage(&plain[2], 1.0) < target / 2.0);
        for m in &kept[1..] {
            assert!(coverage(m, 1.0) >= target - 0.02, "{} vs {target}", coverage(m, 1.0));
        }
    }
}
