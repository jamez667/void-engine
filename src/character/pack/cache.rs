//! Texture jobs: what to build ([`Job`]), and building a batch of them in
//! parallel, reusing whichever ones are already cached on disk
//! ([`encode_all`]).

use std::path::Path;

use crate::character::format::{TexFormat, Texture};
use crate::character::tex;

use super::texture::{encode, load_rgba, pad_islands, roughness_texture, RoughSpec, UvTri};

/// Bump when encoding changes, so cached textures encoded the old way aren't reused.
const PACK_TEX_VERSION: u32 = 1;
/// Encoders at once: each holds a full-size image and `pad_islands`' pyramid (~300 MB at 4K).
const ENCODERS: usize = 12;

/// One texture to build: a material's base (+ opacity), normal or roughness map.
pub(super) enum Job {
    Base { base: Option<String>, alpha: Option<String>, alpha_scale: f32, budget: u32, cutout: bool, eye: bool, pad: Vec<UvTri> },
    Normal { path: String, budget: u32, pad: Vec<UvTri> },
    Rough { spec: RoughSpec, budget: u32 },
}

impl Job {
    fn run(&self) -> std::io::Result<Texture> {
        match self {
            Job::Base { base, alpha, alpha_scale, budget, cutout, eye, pad } => {
                let mut img = match base {
                    Some(p) => load_rgba(p, *budget)?,
                    None => image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 255, 255, 255])),
                };
                if let Some(ap) = alpha {
                    let am = load_rgba(ap, *budget)?;
                    if base.is_none() { img = image::RgbaImage::from_pixel(am.width(), am.height(), image::Rgba([255, 255, 255, 255])); }
                    let am = image::imageops::resize(&am, img.width(), img.height(), image::imageops::FilterType::Triangle);
                    for (p, q) in img.pixels_mut().zip(am.pixels()) { p[3] = (q[0] as f32 * alpha_scale).round().min(255.0) as u8; }
                }
                if !pad.is_empty() { pad_islands(&mut img, pad); }
                // An eye's own alpha is its iris mask (CharacterGpu::set_iris).
                Ok(encode(img, TexFormat::Bc7Srgb, alpha.is_some() || *cutout || *eye, *cutout))
            }
            Job::Normal { path, budget, pad } => {
                let mut img = load_rgba(path, *budget)?;
                pad_islands(&mut img, pad);
                Ok(encode(img, TexFormat::Bc5, false, false))
            }
            Job::Rough { spec, budget } => roughness_texture(spec, *budget),
        }
    }

    /// Everything the texture depends on: its dedupe key, each source file's
    /// size and mtime, the islands it's padded round, and the flags that pick
    /// its encoding. None when a source can't be read (so it's never cached).
    fn cache_key(&self, key: &str) -> Option<u64> {
        let flags = match self { Job::Base { cutout, eye, .. } => format!("{cutout}|{eye}"), _ => String::new() };
        let mut b = format!("{PACK_TEX_VERSION}|{key}|{flags}").into_bytes();
        let mut stamp = |p: &str| -> Option<()> {
            let m = std::fs::metadata(p).ok()?;
            let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
            b.extend_from_slice(format!("|{p}:{}:{}", m.len(), t.as_nanos()).as_bytes());
            Some(())
        };
        let pad: &[UvTri] = match self {
            Job::Base { base, alpha, pad, .. } => {
                for p in base.iter().chain(alpha) { stamp(p)?; }
                pad
            }
            Job::Normal { path, pad, .. } => { stamp(path)?; pad }
            Job::Rough { spec, .. } => { stamp(&spec.image)?; &[] }
        };
        b.extend_from_slice(bytemuck::cast_slice(pad));
        Some(tex::fnv64(&b))
    }
}

/// Builds every job's texture, in order: from `cache` when it holds one with
/// the same [`Job::cache_key`], the rest encoded in parallel and then cached.
pub(super) fn encode_all(jobs: Vec<(String, Job)>, cache: Option<&Path>) -> std::io::Result<Vec<Texture>> {
    let entry = |k: u64| cache.map(|root| root.join(tex::DIR).join(".cache").join(format!("{k:016x}")));
    let keys: Vec<Option<u64>> = jobs.iter().map(|(key, j)| if cache.is_some() { j.cache_key(key) } else { None }).collect();
    let mut out: Vec<Option<Texture>> = keys.iter().map(|k| {
        let rel = std::fs::read_to_string(entry((*k)?)?).ok()?;
        tex::load(&cache?.join(rel.trim())).ok()
    }).collect();
    let todo: Vec<usize> = (0..jobs.len()).filter(|&i| out[i].is_none()).collect();
    log::info!("textures: {} cached, {} to encode", jobs.len() - todo.len(), todo.len());

    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..ENCODERS.min(todo.len()) {
            s.spawn(|| loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&i) = todo.get(n) else { break };
                let (key, job) = &jobs[i];
                let r = job.run();
                if let Ok(t) = &r { log::info!("texture {key} {}x{} {:?}", t.width, t.height, t.format); }
                done.lock().unwrap().push((i, r));
            });
        }
    });
    for (i, r) in done.into_inner().unwrap() {
        let t = r?;
        if let (Some(root), Some(path)) = (cache, keys[i].and_then(entry)) {
            let rel = tex::store(root, &t)?;
            std::fs::create_dir_all(path.parent().unwrap())?;
            std::fs::write(path, rel)?;
        }
        out[i] = Some(t);
    }
    Ok(out.into_iter().map(Option::unwrap).collect())
}

/// [`roughness_texture`] for each (spec, budget), in order: unchanged ones from `cache` (the
/// folder whose `tex/` they live in, as [`super::manifest::pack_cached`]'s), the rest encoded
/// in parallel.
pub fn roughness_textures(specs: Vec<(RoughSpec, u32)>, cache: Option<&Path>) -> std::io::Result<Vec<Texture>> {
    encode_all(specs.into_iter().map(|(spec, budget)| (format!("r|{}|{budget}", spec.key()), Job::Rough { spec, budget })).collect(), cache)
}
