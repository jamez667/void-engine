//! Body masks: split off the skin a garment fully covers, so an app can hide it while the
//! garment is worn. Skin under cloth is never seen, but in bent poses (seated, legs crossed)
//! the two deform differently and a knee pokes through; with the covered skin not drawn there
//! is nothing to poke through, in any pose. Also splits a material by bone weight (a collar
//! riding on the neck, hidden with the head in first person) and drops stray triangles.
//!
//! All three work on a packed [`VChar`] and only regroup triangles: they reorder the indices
//! inside a submesh, shorten it, and append submeshes (and materials, copies of the source's
//! with a new name). Vertices, bones, textures and clips are untouched. Configured by a
//! character's `[masks]` (docs/character-pipeline.md); applied in the order split, stray,
//! cover.
//!
//! Cover: a skin triangle is covered when all three corners are. A corner is covered when
//! level rays across the body ([`DIRS`] ways) all hit the garment within `reach`, and it is
//! at least `opening` from the garment's openings (open-edge loops of `open_min` corners or
//! more: cuffs, a waist, a rolled-up leg), so hidden skin stops short of where cloth can lift
//! off in a pose. Covered triangles move to "<skin> under <garment>[,<garment>...]".
//! Cut-out materials (lace, mesh: holes in the texture) and `except` ones (flowing cloth,
//! anything seen through or up) never count as covering: skin hidden under them shows as a
//! hole.

use serde::Deserialize;

use super::format::{Material, Submesh, VChar, MAT_CUTOUT};

mod geom;
pub use geom::{openings, ray_hits};

/// Ray directions per corner, evenly round the vertical axis.
pub const DIRS: usize = 16;
pub const UNDER: &str = " under ";

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Masks {
    #[serde(default)]
    pub split: Vec<Split>,
    #[serde(default)]
    pub stray: Vec<Stray>,
    pub cover: Option<Cover>,
}

/// Triangles of `material` with any corner carrying at least `min_weight` on `bones` move to
/// "<material><suffix>".
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub material: String,
    pub bones: Vec<String>,
    pub min_weight: f32,
    pub suffix: String,
}

/// Triangles of `material` with every corner carrying at least `min_weight` on `bones` are
/// dropped (moved past the end of their submesh).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stray {
    pub material: String,
    pub bones: Vec<String>,
    pub min_weight: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cover {
    /// Skin materials checked.
    pub skin: Vec<String>,
    /// Garment materials masked under. A garment also takes every material named
    /// "<garment> ..." (its split-off pieces, or a tagged outfit piece's materials).
    #[serde(default)]
    pub garments: Vec<String>,
    /// Or garments found by tag: "<prefix><item> | <piece> | <material>" where the piece's
    /// name contains one of `words` (case-insensitive) gives the garment "<prefix><item> | <piece>".
    pub garment_tags: Option<GarmentTags>,
    /// Garment materials whose name contains one of these never cover (flowing cloth, sheer or
    /// open pieces, a skirt she can be seen up); a garment left with none is dropped.
    #[serde(default)]
    pub except: Vec<String>,
    /// How close (m) the garment must be all round.
    pub reach: f64,
    /// The fewest corners an open-edge loop needs to be an opening (smaller ones are slivers).
    pub open_min: usize,
    /// Kept clear (m) of the openings.
    #[serde(default = "default_opening")]
    pub opening: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GarmentTags {
    pub prefix: String,
    /// None: every piece.
    #[serde(default)]
    pub words: Option<Vec<String>>,
}

fn default_opening() -> f64 { 0.08 }

fn invalid(m: String) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::InvalidData, m) }

impl Masks {
    pub fn is_empty(&self) -> bool { self.split.is_empty() && self.stray.is_empty() && self.cover.is_none() }

    /// Applies every mask to `c`; one line per change in the returned log.
    pub fn apply(&self, c: &mut VChar) -> std::io::Result<Vec<String>> {
        let mut log = Vec::new();
        for s in &self.split { split(c, s, &mut log)?; }
        for s in &self.stray { stray(c, s, &mut log)?; }
        if let Some(cv) = &self.cover { cover(c, cv, &mut log)?; }
        Ok(log)
    }
}

fn material(c: &VChar, name: &str) -> std::io::Result<usize> {
    c.materials.iter().position(|m| m.name == name).ok_or_else(|| invalid(format!("no material {name:?}")))
}

/// Per vertex: its total weight on the named bones (the packed unorm8 weights, summed in order).
pub fn bone_weight(c: &VChar, bones: &[String]) -> Vec<f32> {
    let on: Vec<bool> = c.bones.iter().map(|b| bones.contains(&b.name)).collect();
    c.vertices.iter().map(|v| {
        let mut w = 0.0f32;
        for k in 0..4 {
            w += v.weights[k] as f32 / 255.0 * if on.get(v.joints[k] as usize).copied().unwrap_or(false) { 1.0 } else { 0.0 };
        }
        w
    }).collect()
}

/// Stable-sorts the submesh's triangles by `key`, returning the sorted keys.
fn sort_tris<K: Ord + Copy>(idx: &mut [u32], key: impl Fn([u32; 3]) -> K) -> Vec<K> {
    let tris: Vec<[u32; 3]> = idx.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let mut order: Vec<(K, usize)> = tris.iter().enumerate().map(|(i, t)| (key(*t), i)).collect();
    order.sort_by_key(|&(k, i)| (k, i));
    for (j, &(_, i)) in order.iter().enumerate() { idx[j * 3..j * 3 + 3].copy_from_slice(&tris[i]); }
    order.into_iter().map(|(k, _)| k).collect()
}

fn add_material(c: &mut VChar, from: usize, name: String) -> u32 {
    if let Some(i) = c.materials.iter().position(|m| m.name == name) { return i as u32; }
    c.materials.push(Material { name, ..c.materials[from].clone() });
    (c.materials.len() - 1) as u32
}

pub fn split(c: &mut VChar, s: &Split, log: &mut Vec<String>) -> std::io::Result<()> {
    let name = format!("{}{}", s.material, s.suffix);
    if c.materials.iter().any(|m| m.name == name) { return Err(invalid(format!("{name:?} is already split off"))); }
    let src = material(c, &s.material)?;
    let wn = bone_weight(c, &s.bones);
    let mut new = Vec::new();
    for k in 0..c.submeshes.len() {
        let sm = c.submeshes[k];
        if sm.material as usize != src { continue; }
        let r = sm.first as usize..(sm.first + sm.count) as usize;
        let keys = sort_tris(&mut c.indices[r], |t| t.iter().any(|&v| wn[v as usize] >= s.min_weight));
        let moved = keys.iter().filter(|&&on| on).count() as u32;
        let kept = keys.len() as u32 - moved;
        c.submeshes[k].count = kept * 3;
        if moved > 0 {
            let mi = add_material(c, src, name.clone());
            new.push(Submesh { material: mi, first: sm.first + kept * 3, count: moved * 3 });
            log.push(format!("{name}: {moved} of {} triangles", keys.len()));
        }
    }
    c.submeshes.extend(new);
    Ok(())
}

pub fn stray(c: &mut VChar, s: &Stray, log: &mut Vec<String>) -> std::io::Result<()> {
    let src = material(c, &s.material)?;
    let wn = bone_weight(c, &s.bones);
    for k in 0..c.submeshes.len() {
        let sm = c.submeshes[k];
        if sm.material as usize != src { continue; }
        let r = sm.first as usize..(sm.first + sm.count) as usize;
        let keys = sort_tris(&mut c.indices[r], |t| t.iter().all(|&v| wn[v as usize] >= s.min_weight));
        let gone = keys.iter().filter(|&&g| g).count();
        c.submeshes[k].count = ((keys.len() - gone) * 3) as u32;
        log.push(format!("{}: dropped {gone} stray triangles", s.material));
    }
    Ok(())
}

/// Garments from tags (see [`GarmentTags`]), in material order.
pub fn tagged_garments(names: &[&str], t: &GarmentTags) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in names {
        let parts: Vec<&str> = n.split(" | ").collect();
        if !n.starts_with(t.prefix.as_str()) || parts.len() < 3 { continue; }
        let g = parts[..2].join(" | ");
        let piece = parts[1].to_lowercase();
        let tagged = t.words.as_ref().is_none_or(|ws| ws.iter().any(|w| piece.contains(&w.to_lowercase())));
        if !out.contains(&g) && tagged { out.push(g); }
    }
    out
}

fn tris_of(c: &VChar, mats: &[usize]) -> Vec<[u32; 3]> {
    let mut out = Vec::new();
    for &m in mats {
        for s in c.submeshes.iter().filter(|s| s.material as usize == m) {
            out.extend(c.indices[s.first as usize..(s.first + s.count) as usize].chunks_exact(3).map(|t| [t[0], t[1], t[2]]));
        }
    }
    out
}

pub fn cover(c: &mut VChar, cv: &Cover, log: &mut Vec<String>) -> std::io::Result<()> {
    let names: Vec<String> = c.materials.iter().map(|m| m.name.clone()).collect();
    if let Some(n) = names.iter().find(|n| n.contains(UNDER)) { return Err(invalid(format!("already masked ({n:?}); run on an unmasked file"))); }
    let mut garments = cv.garments.clone();
    if let Some(t) = &cv.garment_tags {
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        garments.extend(tagged_garments(&refs, t));
    }
    // Each garment's covering materials: none if any is cut out (it has holes), less `except`.
    let parts_of = |g: &str| -> Vec<usize> {
        let prefix = format!("{g} ");
        let all: Vec<usize> = (0..names.len()).filter(|&k| names[k] == g || names[k].starts_with(&prefix)).collect();
        if all.iter().any(|&k| c.materials[k].flags & MAT_CUTOUT != 0) { return Vec::new(); }
        all.into_iter().filter(|&k| !cv.except.iter().any(|e| names[k].contains(e.as_str()))).collect()
    };
    let (garments, dropped): (Vec<String>, Vec<String>) = garments.into_iter().partition(|g| !parts_of(g).is_empty());
    if garments.len() > 64 { return Err(invalid("more than 64 garments".into())); }
    log.push(format!("garments {garments:?}"));
    log.push(format!("not covering (cut out, excepted or missing) {dropped:?}"));
    let dirs: Vec<[f64; 3]> = (0..DIRS).map(|i| {
        let a = i as f64 * (std::f64::consts::TAU / DIRS as f64);
        [a.cos(), 0.0, a.sin()]
    }).collect();
    let skin_mats: Vec<usize> = cv.skin.iter().filter_map(|n| names.iter().position(|m| m == n)).collect();
    let mut skin_v: Vec<u32> = tris_of(c, &skin_mats).into_iter().flatten().collect();
    skin_v.sort_unstable();
    skin_v.dedup();
    let mut bits = vec![0u64; c.positions.len()];
    for (g, gname) in garments.iter().enumerate() {
        let parts = parts_of(gname);
        let gi = tris_of(c, &parts);
        let tri: Vec<[[f64; 3]; 3]> = gi.iter().map(|t| t.map(|v| c.positions[v as usize].map(|x| x as f64))).collect();
        let holes = openings(&c.positions, &gi, cv.open_min);
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in tri.iter().flatten() {
            for a in 0..3 { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]); }
        }
        for a in 0..3 { lo[a] -= cv.reach; hi[a] += cv.reach; }
        let mut cand: Vec<u32> = skin_v.iter().copied().filter(|&v| {
            let p = c.positions[v as usize];
            (0..3).all(|a| (p[a] as f64) > lo[a] && (p[a] as f64) < hi[a])
        }).collect();
        if !holes.is_empty() {
            cand.retain(|&v| {
                let p = c.positions[v as usize].map(|x| x as f64);
                let d2 = holes.iter().map(|h| (0..3).map(|a| (p[a] - h[a] as f64).powi(2)).sum::<f64>()).fold(f64::INFINITY, f64::min);
                d2.sqrt() > cv.opening
            });
        }
        let origins: Vec<[f64; 3]> = cand.iter().map(|&v| c.positions[v as usize].map(|x| x as f64)).collect();
        let hit = ray_hits(&origins, &dirs, &tri, cv.reach);
        let n = hit.iter().filter(|&&h| h).count();
        for (k, &v) in cand.iter().enumerate() {
            if hit[k] { bits[v as usize] |= 1u64 << g; }
        }
        log.push(format!("{gname}: {} opening corners; {n} of {} skin vertices clear of them covered", holes.len(), cand.len()));
    }
    // Split each skin submesh: triangles covered (all corners share a garment) move out.
    let mut new = Vec::new();
    for &m in &skin_mats {
        for k in 0..c.submeshes.len() {
            let sm = c.submeshes[k];
            if sm.material as usize != m { continue; }
            let r = sm.first as usize..(sm.first + sm.count) as usize;
            let keys = sort_tris(&mut c.indices[r], |t| bits[t[0] as usize] & bits[t[1] as usize] & bits[t[2] as usize]);
            let kept = keys.iter().filter(|&&k| k == 0).count();
            c.submeshes[k].count = (kept * 3) as u32;
            let mut row = kept;
            while row < keys.len() {
                let kv = keys[row];
                let end = row + keys[row..].iter().take_while(|&&k| k == kv).count();
                let gs: Vec<&str> = (0..garments.len()).filter(|&g| kv >> g & 1 == 1).map(|g| garments[g].as_str()).collect();
                let mname = format!("{}{UNDER}{}", names[m], gs.join(","));
                let mi = add_material(c, m, mname.clone());
                new.push(Submesh { material: mi, first: sm.first + (row * 3) as u32, count: ((end - row) * 3) as u32 });
                log.push(format!("{mname}: {} triangles", end - row));
                row = end;
            }
        }
    }
    c.submeshes.extend(new);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::character::format::{Bone, PackedVertex};

    fn vchar(weights: &[u8]) -> VChar {
        // Four triangles over 12 vertices of one material; vertex weights on bone 1 ("neck").
        let n = weights.len();
        VChar {
            positions: vec![[0.0; 3]; n],
            vertices: weights.iter().map(|&w| PackedVertex { normal: [0, 0], uv: [0, 0], joints: [1, 0, 0, 0], weights: [w, 255 - w, 0, 0] }).collect(),
            indices: (0..n as u32).collect(),
            submeshes: vec![Submesh { material: 0, first: 0, count: n as u32 }],
            materials: vec![Material { name: "shirt".into(), base_tex: 3, normal_tex: -1, rough_tex: -1, color: [1.0; 4], flags: 0 }],
            bones: vec![Bone { name: "hip".into(), parent: -1, rest: [0.0; 16] }, Bone { name: "neck".into(), parent: 0, rest: [0.0; 16] }],
            ..Default::default()
        }
    }

    #[test]
    fn split_moves_triangles_with_any_heavy_corner_stably() {
        let mut c = vchar(&[0, 0, 0, 0, 0, 200, 0, 0, 0, 255, 255, 255]);
        let s = Split { material: "shirt".into(), bones: vec!["neck".into()], min_weight: 0.05, suffix: " collar".into() };
        let mut log = Vec::new();
        split(&mut c, &s, &mut log).unwrap();
        assert_eq!(c.indices, vec![0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]);
        assert_eq!(c.submeshes.len(), 2);
        assert_eq!((c.submeshes[0].count, c.submeshes[1].first, c.submeshes[1].count), (6, 6, 6));
        assert_eq!(c.materials[1].name, "shirt collar");
        assert_eq!(c.materials[1].base_tex, 3);
        assert!(split(&mut c, &s, &mut log).is_err());
    }

    #[test]
    fn stray_drops_triangles_with_every_corner_heavy() {
        let mut c = vchar(&[0, 0, 0, 255, 255, 0, 0, 0, 0, 255, 255, 255]);
        let s = Stray { material: "shirt".into(), bones: vec!["neck".into()], min_weight: 0.5 };
        stray(&mut c, &s, &mut Vec::new()).unwrap();
        assert_eq!(c.submeshes[0].count, 9);
        assert_eq!(&c.indices[9..], &[9, 10, 11]);
    }

    #[test]
    fn tagged_garments_picks_legwear_pieces_once() {
        let t = GarmentTags { prefix: "Outfit ".into(), words: Some(vec!["jean".into(), "pant".into()]) };
        let names = ["Outfit A | Angie Jeans | denim", "Outfit A | Angie Jeans | rivet", "Outfit A | Shirt | silk", "Outfit B | Pants | x", "Memosy Legs"];
        assert_eq!(tagged_garments(&names, &t), vec!["Outfit A | Angie Jeans", "Outfit B | Pants"]);
        let every = GarmentTags { words: None, ..t };
        assert_eq!(tagged_garments(&names, &every), vec!["Outfit A | Angie Jeans", "Outfit A | Shirt", "Outfit B | Pants"]);
    }
}

