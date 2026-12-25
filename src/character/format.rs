//! The `.vchar` file: one character, ready to upload with no conversion.
//!
//! Little-endian, length-prefixed sections, no compression beyond the
//! textures' own block compression. Vertex streams are already in their GPU
//! layout ([`PackedVertex`]), textures already BC7/BC5 with every mip, so a
//! load is a read plus a handful of `write_buffer`/`write_texture` calls.
//!
//! Version 3 ([`VChar::save`]) keeps the textures out of the file: it lists
//! `.vtex` paths relative to itself ([`super::tex`]), so a re-pack rewrites
//! only the textures that changed. In memory nothing differs, and
//! [`VChar::write`] to a plain stream still holds them inline (version 2).

use std::io::{self, Read, Write};
use std::path::Path;

use super::tex;

pub const MAGIC: &[u8; 4] = b"VCHR";
/// 2 added each material's roughness map; version 1 files still load (no map).
pub const VERSION: u32 = 2;
/// Textures as `.vtex` paths beside the file instead of inline.
pub const VERSION_SPLIT: u32 = 3;

/// Everything but the position, 20 bytes. Positions live in their own
/// stream because morphs rewrite them every frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedVertex {
    /// Octahedral-encoded unit normal, snorm16.
    pub normal: [i16; 2],
    /// UV inside its UDIM tile, unorm16 (sampled with repeat, so the tile
    /// offset is not needed).
    pub uv: [u16; 2],
    pub joints: [u16; 4],
    /// Skin weights, unorm8, summing to 255.
    pub weights: [u8; 4],
}

pub const MAT_CUTOUT: u32 = 1;
pub const MAT_SKIN: u32 = 2;
pub const MAT_DOUBLE_SIDED: u32 = 4;
pub const MAT_EYE: u32 = 8;

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base_tex: i32,
    pub normal_tex: i32,
    /// Per-texel roughness (R of a [`TexFormat::Bc4`] texture), -1 for none.
    pub rough_tex: i32,
    pub color: [f32; 4],
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexFormat {
    /// RGBA, sRGB colour (alpha = cutout coverage).
    Bc7Srgb = 0,
    /// Two-channel tangent-space normal (XY), Z rebuilt in the shader.
    Bc5 = 1,
    /// One channel (per-texel roughness), 8 bytes a 4x4 block.
    Bc4 = 2,
    /// RGBA, sRGB colour — the mobile/PowerVR counterpart to [`Self::Bc7Srgb`]
    /// (no BC texture compression on Android; see `CharacterGpu::required_features`).
    Astc4x4Srgb = 3,
    /// Linear RGBA (normals/masks) — the mobile counterpart to [`Self::Bc5`]/[`Self::Bc4`].
    Astc4x4Unorm = 4,
    /// Uncompressed sRGB colour fallback, for a device with neither BC nor ASTC.
    Rgba8Srgb = 5,
    /// Uncompressed linear fallback (normals/masks), for a device with neither BC nor ASTC.
    Rgba8Unorm = 6,
    /// Coarser ASTC colour block for surfaces that don't need 4x4's detail (mobile.rs picks this
    /// for clothing/outfit textures, keeping [`Self::Astc4x4Srgb`] for her face/eyes/hair) — same
    /// bytes per block as 4x4, spread over a 6x6 texel footprint, so ~2.25x smaller on disk/VRAM.
    Astc6x6Srgb = 7,
    /// [`Self::Astc6x6Srgb`]'s linear (normal/mask) counterpart.
    Astc6x6Unorm = 8,
    /// Coarsest ASTC colour block tried for non-detail surfaces: 8x8 texels a block, ~4x smaller
    /// than 4x4. Tried before falling back to [`Self::Astc6x6Srgb`] if it looks worse up close.
    Astc8x8Srgb = 9,
    /// [`Self::Astc8x8Srgb`]'s linear (normal/mask) counterpart.
    Astc8x8Unorm = 10,
}

impl TexFormat {
    /// Bytes of one block: 8 for a BC4 4x4 block, 16 for every other block
    /// format here (BC5, BC7, every ASTC footprint — a block is always 16
    /// bytes in ASTC regardless of how many texels it covers), 4 for one
    /// RGBA8 texel (its "block" is a single texel).
    pub fn block_bytes(self) -> u32 {
        match self {
            TexFormat::Bc4 => 8,
            TexFormat::Rgba8Srgb | TexFormat::Rgba8Unorm => 4,
            TexFormat::Bc7Srgb | TexFormat::Bc5
            | TexFormat::Astc4x4Srgb | TexFormat::Astc4x4Unorm
            | TexFormat::Astc6x6Srgb | TexFormat::Astc6x6Unorm
            | TexFormat::Astc8x8Srgb | TexFormat::Astc8x8Unorm => 16,
        }
    }

    /// Texels along one side of a block: 4 for BC and ASTC 4x4, 6 or 8 for
    /// the coarser ASTC footprints, 1 for the uncompressed RGBA8 fallbacks.
    /// Mip sizes and `write_texture`'s row/image strides are computed in
    /// units of this, rounded up (a block may hang over the texture's
    /// right/bottom edge when its dimensions aren't a multiple of this) —
    /// not a hardcoded 4, so every block footprint shares the same math.
    pub fn block_dim(self) -> u32 {
        match self {
            TexFormat::Rgba8Srgb | TexFormat::Rgba8Unorm => 1,
            TexFormat::Astc6x6Srgb | TexFormat::Astc6x6Unorm => 6,
            TexFormat::Astc8x8Srgb | TexFormat::Astc8x8Unorm => 8,
            _ => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Texture {
    pub format: TexFormat,
    pub width: u32,
    pub height: u32,
    /// Block-compressed mips, largest first, down to 4x4.
    pub mips: Vec<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: i32,
    /// Rest (bind) transform in character space, column-major.
    pub rest: [f32; 16],
}

#[derive(Clone, Debug)]
pub struct Morph {
    pub name: String,
    /// Sparse `[vertex, pack2x16float(dx, dy), pack2x16float(dz, 0)]`.
    pub entries: Vec<[u32; 3]>,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub fps: f32,
    pub frames: u32,
    /// `frames * bones * 10` floats: local translation xyz, rotation
    /// quaternion xyzw, scale xyz, per bone per frame.
    pub data: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Submesh {
    pub material: u32,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct VChar {
    pub positions: Vec<[f32; 3]>,
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<Submesh>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub bones: Vec<Bone>,
    pub morphs: Vec<Morph>,
    pub clips: Vec<Clip>,
    /// Each vertex's cloth tag (0 none, 255 fully loose), painted on a
    /// garment where it should hang free (docs/specs/02-cloth.md); empty for
    /// a file with none. After the clips, so any version reads without it.
    pub cloth: Vec<u8>,
}

fn w32(w: &mut impl Write, v: u32) -> io::Result<()> { w.write_all(&v.to_le_bytes()) }
fn wstr(w: &mut impl Write, s: &str) -> io::Result<()> { w32(w, s.len() as u32)?; w.write_all(s.as_bytes()) }
fn wpod<T: bytemuck::Pod>(w: &mut impl Write, v: &[T]) -> io::Result<()> {
    w32(w, v.len() as u32)?;
    w.write_all(bytemuck::cast_slice(v))
}
fn r32(r: &mut impl Read) -> io::Result<u32> { let mut b = [0; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
fn rstr(r: &mut impl Read) -> io::Result<String> {
    let n = r32(r)? as usize;
    let mut b = vec![0; n];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn rpod<T: bytemuck::Pod + bytemuck::Zeroable + Clone>(r: &mut impl Read) -> io::Result<Vec<T>> {
    let n = r32(r)? as usize;
    let mut v = vec![T::zeroed(); n];
    r.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

impl VChar {
    /// Version 2, textures inline.
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> { self.write_with(w, None) }

    /// With `tex`, version 3: those paths in place of the textures.
    fn write_with(&self, w: &mut impl Write, tex: Option<&[String]>) -> io::Result<()> {
        w.write_all(MAGIC)?;
        w32(w, if tex.is_some() { VERSION_SPLIT } else { VERSION })?;
        wpod(w, &self.positions)?;
        wpod(w, &self.vertices)?;
        wpod(w, &self.indices)?;
        w32(w, self.submeshes.len() as u32)?;
        for s in &self.submeshes { wpod(w, &[s.material, s.first, s.count])?; }
        w32(w, self.materials.len() as u32)?;
        for m in &self.materials {
            wstr(w, &m.name)?;
            wpod(w, &[m.base_tex, m.normal_tex, m.rough_tex])?;
            wpod(w, &m.color)?;
            w32(w, m.flags)?;
        }
        w32(w, self.textures.len() as u32)?;
        match tex {
            Some(paths) => for p in paths { wstr(w, p)?; },
            None => for t in &self.textures { tex::write_record(w, t)?; },
        }
        w32(w, self.bones.len() as u32)?;
        for b in &self.bones {
            wstr(w, &b.name)?;
            wpod(w, &[b.parent])?;
            wpod(w, &b.rest)?;
        }
        w32(w, self.morphs.len() as u32)?;
        for m in &self.morphs { wstr(w, &m.name)?; wpod(w, &m.entries)?; }
        w32(w, self.clips.len() as u32)?;
        for c in &self.clips {
            wstr(w, &c.name)?;
            wpod(w, &[c.fps])?;
            w32(w, c.frames)?;
            wpod(w, &c.data)?;
        }
        if !self.cloth.is_empty() { wpod(w, &self.cloth)?; }
        Ok(())
    }

    /// A version 1 or 2 file (textures inline); [`VChar::load`] reads version 3 too.
    pub fn read(r: &mut impl Read) -> io::Result<Self> { Self::read_in(r, None) }

    /// `root`: the folder a version 3 file's texture paths are relative to.
    fn read_in(r: &mut impl Read, root: Option<&Path>) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC { return Err(bad("not a .vchar")); }
        let version = r32(r)?;
        if !(1..=VERSION_SPLIT).contains(&version) { return Err(bad("unsupported .vchar version")); }
        let mut c = VChar { positions: rpod(r)?, vertices: rpod(r)?, indices: rpod(r)?, ..Default::default() };
        for _ in 0..r32(r)? {
            let s: Vec<u32> = rpod(r)?;
            c.submeshes.push(Submesh { material: s[0], first: s[1], count: s[2] });
        }
        for _ in 0..r32(r)? {
            let name = rstr(r)?;
            let t: Vec<i32> = rpod(r)?;
            let col: Vec<f32> = rpod(r)?;
            let flags = r32(r)?;
            c.materials.push(Material { name, base_tex: t[0], normal_tex: t[1], rough_tex: if version >= 2 { t[2] } else { -1 }, color: [col[0], col[1], col[2], col[3]], flags });
        }
        for _ in 0..r32(r)? {
            c.textures.push(if version == VERSION_SPLIT {
                let rel = rstr(r)?;
                let root = root.ok_or_else(|| bad("a version 3 .vchar loads from a path (its textures are beside it)"))?;
                tex::load(&root.join(rel))?
            } else {
                tex::read_record(r)?
            });
        }
        for _ in 0..r32(r)? {
            let name = rstr(r)?;
            let p: Vec<i32> = rpod(r)?;
            let m: Vec<f32> = rpod(r)?;
            let mut rest = [0.0; 16];
            rest.copy_from_slice(&m);
            c.bones.push(Bone { name, parent: p[0], rest });
        }
        for _ in 0..r32(r)? { c.morphs.push(Morph { name: rstr(r)?, entries: rpod(r)? }); }
        for _ in 0..r32(r)? {
            let name = rstr(r)?;
            let fps: Vec<f32> = rpod(r)?;
            let frames = r32(r)?;
            c.clips.push(Clip { name, fps: fps[0], frames, data: rpod(r)? });
        }
        c.cloth = match rpod(r) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Vec::new(),
            v => v?,
        };
        Ok(c)
    }

    /// Any version; a version 3 file's textures are read from beside it.
    pub fn load(path: &Path) -> io::Result<Self> {
        let root = path.parent().unwrap_or(Path::new("."));
        Self::read_in(&mut io::BufReader::new(std::fs::File::open(path)?), Some(root))
    }

    /// Version 3: each texture to `tex/<hash>.vtex` beside `path` (skipped when
    /// that file is already there), then the file listing them, swapped in
    /// whole. Old `.vtex` files stay for whatever else still lists them.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let root = path.parent().unwrap_or(Path::new("."));
        let paths = self.textures.iter().map(|t| tex::store(root, t)).collect::<io::Result<Vec<_>>>()?;
        let tmp = path.with_extension("vchar.tmp");
        let mut w = io::BufWriter::new(std::fs::File::create(&tmp)?);
        self.write_with(&mut w, Some(&paths))?;
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)
    }

    /// Bytes the GPU copy will take: vertex streams (positions twice: rest
    /// and morphed), indices, morph entries and every texture mip.
    pub fn gpu_bytes(&self) -> u64 {
        let v = self.positions.len() as u64 * (12 * 2 + 20);
        let i = self.indices.len() as u64 * 4;
        let m: u64 = self.morphs.iter().map(|m| m.entries.len() as u64 * 12).sum();
        let t: u64 = self.textures.iter().flat_map(|t| t.mips.iter()).map(|m| m.len() as u64).sum();
        v + i + m + t
    }
}

/// IEEE half from f32 (round to nearest, no NaN payloads — morph deltas only).
pub fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let man = x & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 { return sign; }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 { return sign | 0x7c00; }
    let h = ((exp as u32) << 10) | (man >> 13);
    sign | (h + ((man >> 12) & 1)) as u16
}

pub fn pack2x16float(a: f32, b: f32) -> u32 { f16_bits(a) as u32 | ((f16_bits(b) as u32) << 16) }

/// Octahedral encoding of a unit vector to two snorm16s.
pub fn oct_encode(n: [f32; 3]) -> [i16; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut x, mut y) = (n[0] / l1, n[1] / l1);
    if n[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * ox.signum();
        y = (1.0 - ox.abs()) * oy.signum();
    }
    let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [q(x), q(y)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_trips_common_values() {
        assert_eq!(f16_bits(0.0), 0);
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(0.5), 0x3800);
    }

    #[test]
    fn file_round_trips() {
        let c = VChar {
            positions: vec![[1.0, 2.0, 3.0]],
            vertices: vec![PackedVertex { normal: [1, 2], uv: [3, 4], joints: [5, 6, 7, 8], weights: [255, 0, 0, 0] }],
            indices: vec![0, 0, 0],
            submeshes: vec![Submesh { material: 0, first: 0, count: 3 }],
            materials: vec![Material { name: "m".into(), base_tex: 0, normal_tex: -1, rough_tex: 1, color: [1.0; 4], flags: MAT_SKIN }],
            textures: vec![Texture { format: TexFormat::Bc5, width: 4, height: 4, mips: vec![vec![9; 16]] }, Texture { format: TexFormat::Bc4, width: 4, height: 4, mips: vec![vec![7; 8]] }],
            bones: vec![Bone { name: "hip".into(), parent: -1, rest: [0.5; 16] }],
            morphs: vec![Morph { name: "AA".into(), entries: vec![[0, 1, 2]] }],
            clips: vec![Clip { name: "idle".into(), fps: 30.0, frames: 1, data: vec![0.0; 10] }],
            cloth: vec![200],
        };
        let mut buf = Vec::new();
        c.write(&mut buf).unwrap();
        let d = VChar::read(&mut buf.as_slice()).unwrap();
        assert_eq!(d.vertices, c.vertices);
        assert_eq!(d.textures[0].format, TexFormat::Bc5);
        assert_eq!(d.textures[1].format, TexFormat::Bc4);
        assert_eq!(d.materials[0].rough_tex, 1);
        assert_eq!(d.morphs[0].entries, c.morphs[0].entries);
        assert_eq!(d.clips[0].data.len(), 10);
        assert_eq!(d.bones[0].rest, c.bones[0].rest);
    }

    #[test]
    fn new_tex_formats_have_correct_block_sizes() {
        // Block-compressed (4x4): 16 bytes/block except BC4's 8.
        assert_eq!(TexFormat::Astc4x4Srgb.block_bytes(), 16);
        assert_eq!(TexFormat::Astc4x4Srgb.block_dim(), 4);
        assert_eq!(TexFormat::Astc4x4Unorm.block_bytes(), 16);
        assert_eq!(TexFormat::Astc4x4Unorm.block_dim(), 4);
        // Uncompressed: one texel is one "block", 4 bytes (RGBA8).
        assert_eq!(TexFormat::Rgba8Srgb.block_bytes(), 4);
        assert_eq!(TexFormat::Rgba8Srgb.block_dim(), 1);
        assert_eq!(TexFormat::Rgba8Unorm.block_bytes(), 4);
        assert_eq!(TexFormat::Rgba8Unorm.block_dim(), 1);
        // Existing formats unchanged.
        assert_eq!(TexFormat::Bc7Srgb.block_dim(), 4);
        assert_eq!(TexFormat::Bc5.block_dim(), 4);
        assert_eq!(TexFormat::Bc4.block_dim(), 4);
        // Coarser ASTC footprints: still 16 bytes/block, but 6x6 or 8x8 texels.
        for f in [TexFormat::Astc6x6Srgb, TexFormat::Astc6x6Unorm] {
            assert_eq!(f.block_bytes(), 16);
            assert_eq!(f.block_dim(), 6);
        }
        for f in [TexFormat::Astc8x8Srgb, TexFormat::Astc8x8Unorm] {
            assert_eq!(f.block_bytes(), 16);
            assert_eq!(f.block_dim(), 8);
        }
    }

    #[test]
    fn new_tex_formats_round_trip_through_vchar() {
        let c = VChar {
            textures: vec![
                Texture { format: TexFormat::Astc4x4Srgb, width: 4, height: 4, mips: vec![vec![1; 16]] },
                Texture { format: TexFormat::Astc4x4Unorm, width: 4, height: 4, mips: vec![vec![2; 16]] },
                Texture { format: TexFormat::Rgba8Srgb, width: 4, height: 4, mips: vec![vec![3; 64]] },
                Texture { format: TexFormat::Rgba8Unorm, width: 4, height: 4, mips: vec![vec![4; 64]] },
                Texture { format: TexFormat::Astc6x6Srgb, width: 6, height: 6, mips: vec![vec![5; 16]] },
                Texture { format: TexFormat::Astc6x6Unorm, width: 6, height: 6, mips: vec![vec![6; 16]] },
                Texture { format: TexFormat::Astc8x8Srgb, width: 8, height: 8, mips: vec![vec![7; 16]] },
                Texture { format: TexFormat::Astc8x8Unorm, width: 8, height: 8, mips: vec![vec![8; 16]] },
            ],
            ..Default::default()
        };
        let mut buf = Vec::new();
        c.write(&mut buf).unwrap();
        let d = VChar::read(&mut buf.as_slice()).unwrap();
        assert_eq!(d.textures[0].format, TexFormat::Astc4x4Srgb);
        assert_eq!(d.textures[1].format, TexFormat::Astc4x4Unorm);
        assert_eq!(d.textures[4].format, TexFormat::Astc6x6Srgb);
        assert_eq!(d.textures[5].format, TexFormat::Astc6x6Unorm);
        assert_eq!(d.textures[6].format, TexFormat::Astc8x8Srgb);
        assert_eq!(d.textures[7].format, TexFormat::Astc8x8Unorm);
        assert_eq!(d.textures[2].format, TexFormat::Rgba8Srgb);
        assert_eq!(d.textures[3].format, TexFormat::Rgba8Unorm);
        for (a, b) in c.textures.iter().zip(&d.textures) { assert_eq!(a.mips, b.mips); }
    }

    #[test]
    fn saves_textures_beside_it() {
        let dir = std::env::temp_dir().join(format!("vchar-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = Texture { format: TexFormat::Bc7Srgb, width: 4, height: 4, mips: vec![vec![3; 16]] };
        let c = VChar { textures: vec![t.clone(), t.clone()], clips: vec![Clip { name: "idle".into(), fps: 30.0, frames: 1, data: vec![1.0; 10] }], ..Default::default() };
        let path = dir.join("a.vchar");
        c.save(&path).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), VERSION_SPLIT);
        assert!(b.len() < 200, "textures went inline");
        assert_eq!(std::fs::read_dir(dir.join(tex::DIR)).unwrap().count(), 1, "identical textures share a file");
        let d = VChar::load(&path).unwrap();
        assert_eq!(d.textures.len(), 2);
        assert_eq!(d.textures[1].mips, t.mips);
        assert_eq!(d.clips[0].data, c.clips[0].data);
        assert!(VChar::read(&mut b.as_slice()).is_err(), "a stream can't find the textures");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cloth_tags_round_trip_and_files_without_them_read() {
        let c = VChar { positions: vec![[0.0; 3]; 3], cloth: vec![0, 128, 255], ..Default::default() };
        let mut buf = Vec::new();
        c.write(&mut buf).unwrap();
        assert_eq!(VChar::read(&mut buf.as_slice()).unwrap().cloth, c.cloth);
        let bare = VChar { cloth: Vec::new(), ..c };
        buf.clear();
        bare.write(&mut buf).unwrap();
        assert!(VChar::read(&mut buf.as_slice()).unwrap().cloth.is_empty());
    }

    #[test]
    fn reads_version_1() {
        let c = VChar { materials: vec![Material { name: "m".into(), base_tex: 3, normal_tex: 4, rough_tex: 5, color: [1.0; 4], flags: 0 }], ..Default::default() };
        let mut buf = Vec::new();
        c.write(&mut buf).unwrap();
        // header 8, three empty arrays 12, submesh count 4, material count 4, name 5, then the texture ids' length
        let at = 8 + 12 + 4 + 4 + 5;
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        buf[at..at + 4].copy_from_slice(&2u32.to_le_bytes());
        buf.drain(at + 12..at + 16);
        let d = VChar::read(&mut buf.as_slice()).unwrap();
        assert_eq!((d.materials[0].base_tex, d.materials[0].normal_tex, d.materials[0].rough_tex), (3, 4, -1));
    }
}
