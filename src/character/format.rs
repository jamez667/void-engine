//! The `.vchar` file: one character, ready to upload with no conversion.
//!
//! Little-endian, length-prefixed sections, no compression beyond the
//! textures' own block compression. Vertex streams are already in their GPU
//! layout ([`PackedVertex`]), textures already BC7/BC5 with every mip, so a
//! load is a read plus a handful of `write_buffer`/`write_texture` calls.

use std::io::{self, Read, Write};

pub const MAGIC: &[u8; 4] = b"VCHR";
/// 2 added each material's roughness map; version 1 files still load (no map).
pub const VERSION: u32 = 2;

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
}

impl TexFormat {
    /// Bytes of one 4x4 block.
    pub fn block_bytes(self) -> u32 { if self == TexFormat::Bc4 { 8 } else { 16 } }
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
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(MAGIC)?;
        w32(w, VERSION)?;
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
        for t in &self.textures {
            wpod(w, &[t.format as u32, t.width, t.height])?;
            w32(w, t.mips.len() as u32)?;
            for m in &t.mips { wpod(w, m)?; }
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
        Ok(())
    }

    pub fn read(r: &mut impl Read) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC { return Err(bad("not a .vchar")); }
        let version = r32(r)?;
        if version != 1 && version != VERSION { return Err(bad("unsupported .vchar version")); }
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
            let h: Vec<u32> = rpod(r)?;
            let format = match h[0] { 1 => TexFormat::Bc5, 2 => TexFormat::Bc4, _ => TexFormat::Bc7Srgb };
            let n = r32(r)?;
            let mut mips = Vec::with_capacity(n as usize);
            for _ in 0..n { mips.push(rpod::<u8>(r)?); }
            c.textures.push(Texture { format, width: h[1], height: h[2], mips });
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
        Ok(c)
    }

    pub fn load(path: &std::path::Path) -> io::Result<Self> {
        Self::read(&mut io::BufReader::new(std::fs::File::open(path)?))
    }

    pub fn save(&self, path: &std::path::Path) -> io::Result<()> {
        let mut w = io::BufWriter::new(std::fs::File::create(path)?);
        self.write(&mut w)?;
        w.flush()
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
