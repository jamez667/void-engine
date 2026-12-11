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

/// One triangle's UVs, tile-local, v down (texel space once scaled by the image size).
pub type UvTri = [[f32; 2]; 3];

/// Fills every texel outside `tris`' UV islands with the colour of the island nearest it
/// (pull-push), so mips never average an island's edge with the gutter around it. Left to
/// itself a dark gutter shows as a thin dark line along every UV seam (a skin's neck, shoulders
/// and hips) as soon as she's drawn small enough to sample a lower mip.
fn pad_islands(img: &mut image::RgbaImage, tris: &[UvTri]) {
    let (w, h) = img.dimensions();
    let (wf, hf) = (w as f32, h as f32);
    let mut inside = vec![false; (w * h) as usize];
    for t in tris {
        let p = t.map(|[u, v]| [u * wf, v * hf]);
        let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if area.abs() < 1e-12 { continue; }
        let x0 = p.iter().map(|q| q[0]).fold(f32::MAX, f32::min).floor().max(0.0) as u32;
        let x1 = (p.iter().map(|q| q[0]).fold(f32::MIN, f32::max).ceil().max(0.0) as u32).min(w);
        let y0 = p.iter().map(|q| q[1]).fold(f32::MAX, f32::min).floor().max(0.0) as u32;
        let y1 = (p.iter().map(|q| q[1]).fold(f32::MIN, f32::max).ceil().max(0.0) as u32).min(h);
        // Conservative: a texel the triangle overlaps at all, not just one whose centre it covers,
        // since an island's edge texels hold its colour too. Each edge's value at the texel's
        // centre, plus the most it rises across the texel's square, must be positive.
        let edge = |a: [f32; 2], b: [f32; 2], x: f32, y: f32| {
            ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) * area.signum() + 0.5 * ((b[0] - a[0]).abs() + (b[1] - a[1]).abs())
        };
        for y in y0..y1 {
            for x in x0..x1 {
                let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                if edge(p[0], p[1], cx, cy) > 0.0 && edge(p[1], p[2], cx, cy) > 0.0 && edge(p[2], p[0], cx, cy) > 0.0 {
                    inside[(y * w + x) as usize] = true;
                }
            }
        }
    }
    let keep = inside;
    if !keep.contains(&false) || !keep.contains(&true) { return; }

    // Pull: a pyramid of (weighted colour sum, weight), the kept texels at weight 1.
    let mut levels: Vec<(u32, u32, Vec<[f32; 4]>, Vec<f32>)> = Vec::new();
    let mut col = Vec::with_capacity((w * h) as usize);
    for (p, &k) in img.pixels().zip(&keep) {
        let s = if k { 1.0 } else { 0.0 };
        col.push([p[0] as f32 * s, p[1] as f32 * s, p[2] as f32 * s, p[3] as f32 * s]);
    }
    levels.push((w, h, col, keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect()));
    while { let l = levels.last().unwrap(); l.0 > 1 || l.1 > 1 } {
        let (lw, lh, lc, lwt) = levels.last().unwrap();
        let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
        let (mut nc, mut nwt) = (vec![[0.0f32; 4]; (nw * nh) as usize], vec![0.0f32; (nw * nh) as usize]);
        for y in 0..*lh {
            for x in 0..*lw {
                let (i, j) = ((y * lw + x) as usize, ((y / 2).min(nh - 1) * nw + (x / 2).min(nw - 1)) as usize);
                for c in 0..4 { nc[j][c] += lc[i][c]; }
                nwt[j] += lwt[i];
            }
        }
        levels.push((nw, nh, nc, nwt));
    }
    // Push: each empty texel takes its parent's average, coarse to fine.
    for l in (0..levels.len() - 1).rev() {
        let (upper, lower) = levels.split_at_mut(l + 1);
        let (lw, lh, lc, lwt) = &mut upper[l];
        let (pw, ph, pc, pwt) = &lower[0];
        for y in 0..*lh {
            for x in 0..*lw {
                let i = (y * *lw + x) as usize;
                if lwt[i] > 0.0 { continue; }
                let j = ((y / 2).min(ph - 1) * pw + (x / 2).min(pw - 1)) as usize;
                for c in 0..4 { lc[i][c] = pc[j][c] / pwt[j]; }
                lwt[i] = 1.0;
            }
        }
    }
    let (_, _, c0, _) = &levels[0];
    for ((p, &k), c) in img.pixels_mut().zip(&keep).zip(c0) {
        if !k { *p = image::Rgba(c.map(|v| v.round().clamp(0.0, 255.0) as u8)); }
    }
}

fn compress(m: &image::RgbaImage, format: TexFormat, alpha: bool) -> Vec<u8> {
    match format {
        TexFormat::Bc7Srgb => {
            let settings = if alpha { intel_tex_2::bc7::alpha_basic_settings() } else { intel_tex_2::bc7::opaque_basic_settings() };
            intel_tex_2::bc7::compress_blocks(&settings, &intel_tex_2::RgbaSurface { data: m, width: m.width(), height: m.height(), stride: m.width() * 4 })
        }
        TexFormat::Bc4 => {
            let r: Vec<u8> = m.pixels().map(|p| p[0]).collect();
            intel_tex_2::bc4::compress_blocks(&intel_tex_2::RSurface { data: &r, width: m.width(), height: m.height(), stride: m.width() })
        }
        TexFormat::Bc5 => {
            let rg: Vec<u8> = m.pixels().flat_map(|p| [p[0], p[1]]).collect();
            intel_tex_2::bc5::compress_blocks(&intel_tex_2::RgSurface { data: &rg, width: m.width(), height: m.height(), stride: m.width() * 2 })
        }
    }
}

fn encode(img: image::RgbaImage, format: TexFormat, alpha: bool, cutout: bool) -> Texture {
    let (width, height) = img.dimensions();
    let mips = mip_chain(img, cutout).iter().map(|m| compress(m, format, alpha)).collect();
    Texture { format, width, height, mips }
}

/// Where a material's roughness comes from: texel `t` (`channel` of `image`) gives
/// `clamp(a * t + b)`. As the exporter's `rough.json` (memosy.ai-vr `blender/rough_export.py`)
/// writes it: `{"image": path, "channel": "r|g|b|a|lum", "srgb": bool, "a": A, "b": B}`.
pub struct RoughSpec { pub image: String, pub channel: String, pub srgb: bool, pub a: f32, pub b: f32 }

impl RoughSpec {
    /// None when `v` is no image source (a scalar, or nothing).
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            image: v["image"].as_str()?.to_string(),
            channel: v["channel"].as_str().unwrap_or("lum").to_string(),
            srgb: v["srgb"].as_bool().unwrap_or(false),
            a: v["a"].as_f64().unwrap_or(1.0) as f32,
            b: v["b"].as_f64().unwrap_or(0.0) as f32,
        })
    }

    /// A key for sharing: materials with the same source and size share one texture.
    pub fn key(&self) -> String { format!("{}|{}|{}|{}|{}", self.image, self.channel, self.srgb, self.a, self.b) }
}

fn srgb_to_linear(v: f32) -> f32 { if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) } }

/// The roughness (R) map for `spec`: the channel, linearised when sRGB, through `a * t + b`,
/// then shrunk to at most `budget` on the long side (as `fit`), as a roughness BC4 texture
/// with every mip.
pub fn roughness_texture(spec: &RoughSpec, budget: u32) -> std::io::Result<Texture> {
    let src = image::open(&spec.image).map_err(|e| err(format!("{}: {e}", spec.image)))?.to_rgba8();
    let pick = |p: &image::Rgba<u8>| -> f32 {
        let c = |i: usize| p[i] as f32 / 255.0;
        match spec.channel.as_str() { "r" => c(0), "g" => c(1), "b" => c(2), "a" => c(3), _ => 0.2126 * c(0) + 0.7152 * c(1) + 0.0722 * c(2) }
    };
    let mut lut = [0u8; 256];
    for (i, o) in lut.iter_mut().enumerate() {
        let t = i as f32 / 255.0;
        let t = if spec.srgb { srgb_to_linear(t) } else { t };
        *o = ((spec.a * t + spec.b).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    let gray = image::RgbaImage::from_fn(src.width(), src.height(), |x, y| {
        let v = lut[(pick(src.get_pixel(x, y)) * 255.0).round() as usize];
        image::Rgba([v, v, v, 255])
    });
    let (w, h) = fit(gray.width(), gray.height(), budget);
    let gray = if (w, h) == gray.dimensions() { gray } else { image::imageops::resize(&gray, w, h, image::imageops::FilterType::Triangle) };
    Ok(encode(gray, TexFormat::Bc4, false, false))
}

/// The UV triangles of every submesh whose material samples texture `tex` (as its base or
/// normal map), from an already packed character.
pub fn islands(c: &VChar, tex: i32) -> Vec<UvTri> {
    let uv = |i: u32| { let v = c.vertices[i as usize].uv; [v[0] as f32 / 65535.0, v[1] as f32 / 65535.0] };
    c.submeshes.iter()
        .filter(|s| { let m = &c.materials[s.material as usize]; m.base_tex == tex || m.normal_tex == tex })
        .flat_map(|s| c.indices[s.first as usize..(s.first + s.count) as usize].chunks(3).map(|t| [uv(t[0]), uv(t[1]), uv(t[2])]))
        .collect()
}

/// For a character packed before `pad_islands`: rebuilds `tex`'s mips below the top level from
/// `top` (that level, decoded) padded round `tris`' islands. The top level itself stays as it
/// was, so the only change is to what a smaller drawing of her samples.
pub fn repad(tex: &mut Texture, mut top: image::RgbaImage, tris: &[UvTri]) {
    // BC7's opaque mode decodes to alpha 254, not 255: only a real alpha channel counts.
    let alpha = top.pixels().any(|p| p[3] < 250);
    pad_islands(&mut top, tris);
    let chain = mip_chain(top, false);
    for (l, m) in chain.iter().enumerate().skip(1).take(tex.mips.len().saturating_sub(1)) {
        tex.mips[l] = compress(m, tex.format, alpha);
    }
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

    // Each material's UV triangles, tile-local like the packed UVs, for `pad_islands`.
    let mut mat_tris: HashMap<u32, Vec<UvTri>> = HashMap::new();
    for s in &c.submeshes {
        let tris = mat_tris.entry(s.material).or_default();
        for t in c.indices[s.first as usize..(s.first + s.count) as usize].chunks(3) {
            tris.push([0, 1, 2].map(|k| {
                let i = t[k] as usize;
                let (tu, tv) = tile[i].unwrap_or((0.0, 0.0));
                [uv[i * 2] - tu, uv[i * 2 + 1] - tv]
            }));
        }
    }
    let mats = man["materials"].as_array().unwrap();
    // Every triangle of every material whose `field` map is `path`: one texture's islands.
    let islands = |field: &str, path: &str| -> Vec<UvTri> {
        mats.iter().enumerate()
            .filter(|(_, m)| m[field].as_str() == Some(path))
            .flat_map(|(i, _)| mat_tris.get(&(i as u32)).into_iter().flatten().copied())
            .collect()
    };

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
    for m in mats {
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
                // Opaque maps only: a cutout's or eye's alpha is its shape, which padding would fill in.
                if let (Some(p), None, false, 0) = (&b, &a, cutout, flags & MAT_EYE) { pad_islands(&mut img, &islands("base", p)); }
                // An eye's own alpha is its iris mask (CharacterGpu::set_iris).
                Ok(encode(img, TexFormat::Bc7Srgb, a.is_some() || cutout || flags & MAT_EYE != 0, cutout))
            })?
        } else { -1 };
        let normal_tex = match &normal {
            Some(p) => {
                let p = p.clone();
                let nb = (budget / 2).max(256);
                get_tex(&mut c, format!("n|{p}|{nb}"), &|| {
                    let mut img = load_rgba(&p, nb)?;
                    pad_islands(&mut img, &islands("normal", &p));
                    Ok(encode(img, TexFormat::Bc5, false, false))
                })?
            }
            None => -1,
        };
        // A roughness map, when the manifest has one (`rough`: a [`RoughSpec`]), sized like the base map.
        let rough_tex = match RoughSpec::from_json(&m["rough"]) {
            Some(spec) => get_tex(&mut c, format!("r|{}|{budget}", spec.key()), &|| roughness_texture(&spec, budget))?,
            None => -1,
        };
        c.materials.push(Material { name, base_tex, normal_tex, rough_tex, color, flags });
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

    /// A red island on a black gutter: the gutter takes the island's colour, so no mip darkens its edge.
    #[test]
    fn pad_islands_fills_gutter() {
        let mut img = image::RgbaImage::from_fn(64, 64, |x, y| image::Rgba(if (16..32).contains(&x) && (16..32).contains(&y) { [200, 0, 0, 255] } else { [0, 0, 0, 255] }));
        let (a, b) = (16.0 / 64.0, 32.0 / 64.0);
        pad_islands(&mut img, &[[[a, a], [b, a], [b, b]], [[a, a], [b, b], [a, b]]]);
        assert!(img.pixels().all(|p| p[0] == 200 && p[1] == 0), "gutter left unfilled");
        for m in mip_chain(img, false) { assert!(m.pixels().all(|p| p[0] == 200), "mip {}x{} darkened", m.width(), m.height()); }
    }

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
