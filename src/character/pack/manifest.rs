//! Reading `manifest.json` + `data.bin` (the Blender exporter's output) into
//! a [`VChar`]: streams, materials (as texture [`Job`]s), bones, morphs and clips.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::character::format::*;

use super::cache::{encode_all, Job};
use super::err;
use super::texture::{RoughSpec, UvTri};

fn slice<'a, T: bytemuck::Pod>(blob: &'a [u8], range: &Value) -> Vec<T> {
    let off = range[0].as_u64().unwrap() as usize;
    let len = range[1].as_u64().unwrap() as usize;
    bytemuck::pod_collect_to_vec(&blob[off..off + len])
}

/// Pack `dir/manifest.json` + `dir/data.bin`. `budget_scale` multiplies
/// every material's texture budget (0.5 = quarter the texture memory).
pub fn pack(dir: &Path, budget_scale: f32) -> std::io::Result<VChar> { pack_cached(dir, budget_scale, None) }

/// [`pack`], reusing textures already encoded under `cache` (the folder the
/// `.vchar` is saved in): a texture whose sources, islands and settings are
/// unchanged loads its `.vtex` instead of encoding again.
pub fn pack_cached(dir: &Path, budget_scale: f32, cache: Option<&Path>) -> std::io::Result<VChar> {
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
    // Painted cloth (docs/specs/02-cloth.md), when any mesh has some.
    if !st["cloth"].is_null() { c.cloth = slice(&blob, &st["cloth"]); }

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

    // Materials, each map a job deduplicated by key in first-use order (the file's texture order).
    let mut jobs: Vec<(String, Job)> = Vec::new();
    let mut tex_ids: HashMap<String, i32> = HashMap::new();
    let mut job = |key: String, make: &dyn Fn() -> Job| -> i32 {
        *tex_ids.entry(key.clone()).or_insert_with(|| { jobs.push((key, make())); jobs.len() as i32 - 1 })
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
            let eye = flags & MAT_EYE != 0;
            job(format!("{:?}|{:?}x{alpha_scale}|{budget}", base, alpha), &|| Job::Base {
                base: base.clone(), alpha: alpha.clone(), alpha_scale, budget, cutout, eye,
                // Opaque maps only: a cutout's or eye's alpha is its shape, which padding would fill in.
                pad: match (&base, &alpha, cutout, eye) { (Some(p), None, false, false) => islands("base", p), _ => Vec::new() },
            })
        } else { -1 };
        let normal_tex = match &normal {
            Some(p) => {
                let nb = (budget / 2).max(256);
                job(format!("n|{p}|{nb}"), &|| Job::Normal { path: p.clone(), budget: nb, pad: islands("normal", p) })
            }
            None => -1,
        };
        // A roughness map, when the manifest has one (`rough`: a [`RoughSpec`]), sized like the base map.
        let rough_tex = match RoughSpec::from_json(&m["rough"]) {
            Some(spec) => job(format!("r|{}|{budget}", spec.key()), &|| Job::Rough { spec: RoughSpec::from_json(&m["rough"]).unwrap(), budget }),
            None => -1,
        };
        c.materials.push(Material { name, base_tex, normal_tex, rough_tex, color, flags });
    }
    c.textures = encode_all(jobs, cache)?;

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
    // Clips may live in `.vclip` files instead (`super::clip`).
    for cl in man["clips"].as_array().into_iter().flatten() {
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

    /// A second pack reads the first's textures back instead of encoding, byte for byte;
    /// changing the source image encodes it again.
    #[test]
    fn cache_reuses_unchanged_textures() {
        let dir = std::env::temp_dir().join(format!("pack-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("base.png");
        image::RgbaImage::from_fn(32, 32, |x, y| image::Rgba([x as u8 * 8, y as u8 * 8, 90, 255])).save(&png).unwrap();
        let mut blob = Vec::new();
        let mut put = |b: &[u8]| { let at = blob.len(); blob.extend_from_slice(b); serde_json::json!([at, b.len()]) };
        let st = serde_json::json!({
            "pos": put(bytemuck::cast_slice(&[0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])),
            "nrm": put(bytemuck::cast_slice(&[0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])),
            "uv": put(bytemuck::cast_slice(&[0.1f32, 0.1, 0.6, 0.1, 0.1, 0.6])),
            "joints": put(bytemuck::cast_slice(&[0u16; 12])),
            "weights": put(bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])),
        });
        let ix = put(bytemuck::cast_slice(&[0u32, 1, 2]));
        let man = serde_json::json!({
            "streams": st,
            "submeshes": [{"material": 0, "indices": ix}],
            "materials": [{"name": "Body", "budget": 32, "base": png.to_str().unwrap(), "color": [1, 1, 1]}],
            "bones": [{"name": "hip", "parent": -1, "rest": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}],
            "morphs": [],
        });
        std::fs::write(dir.join("data.bin"), &blob).unwrap();
        std::fs::write(dir.join("manifest.json"), man.to_string()).unwrap();
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();

        let fresh = pack(&dir, 1.0).unwrap();
        let first = pack_cached(&dir, 1.0, Some(&out)).unwrap();
        assert_eq!(first.textures[0].mips, fresh.textures[0].mips);
        let entries = || std::fs::read_dir(out.join("tex/.cache")).unwrap().count();
        assert_eq!(entries(), 1);
        // A hit: poison the cached .vtex's last byte and see it come back as is.
        let vtex = std::fs::read_dir(out.join("tex")).unwrap().map(|e| e.unwrap().path()).find(|p| p.is_file()).unwrap();
        let mut b = std::fs::read(&vtex).unwrap();
        *b.last_mut().unwrap() ^= 0xff;
        std::fs::write(&vtex, &b).unwrap();
        let hit = pack_cached(&dir, 1.0, Some(&out)).unwrap();
        assert_ne!(hit.textures[0].mips, fresh.textures[0].mips, "didn't read the cache");
        // A new source image is a miss.
        std::thread::sleep(std::time::Duration::from_millis(20));
        image::RgbaImage::from_fn(32, 32, |x, _| image::Rgba([x as u8 * 8, 0, 0, 255])).save(&png).unwrap();
        let _ = pack_cached(&dir, 1.0, Some(&out)).unwrap();
        assert_eq!(entries(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
