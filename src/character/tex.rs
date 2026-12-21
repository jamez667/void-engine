//! The `.vtex` file: one block-compressed texture with every mip, kept beside
//! a `.vchar` (version 3 lists them by path) so a character's textures are
//! encoded once and re-encoded only when their source changes.
//!
//! `"VTEX"`, u32 version, then the same record a version 2 `.vchar` holds
//! inline: `[format, width, height]`, mip count, each mip length-prefixed.
//! Files are named by a hash of their bytes ([`file_name`]), so identical
//! textures share one file and a changed one never overwrites another's.

use std::io::{self, Read, Write};
use std::path::Path;

use super::format::{TexFormat, Texture};

pub const MAGIC: &[u8; 4] = b"VTEX";
pub const VERSION: u32 = 1;
/// Where a `.vchar`'s textures live, relative to it.
pub const DIR: &str = "tex";

fn w32(w: &mut impl Write, v: u32) -> io::Result<()> { w.write_all(&v.to_le_bytes()) }
fn r32(r: &mut impl Read) -> io::Result<u32> { let mut b = [0; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
fn bad(m: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, m.to_string()) }

/// The texture record without a file header (a version 2 `.vchar`'s texture entry).
pub fn write_record(w: &mut impl Write, t: &Texture) -> io::Result<()> {
    for v in [3, t.format as u32, t.width, t.height] { w32(w, v)?; }
    w32(w, t.mips.len() as u32)?;
    for m in &t.mips { w32(w, m.len() as u32)?; w.write_all(m)?; }
    Ok(())
}

pub fn read_record(r: &mut impl Read) -> io::Result<Texture> {
    if r32(r)? != 3 { return Err(bad("texture header isn't 3 words")); }
    let format = match r32(r)? {
        1 => TexFormat::Bc5,
        2 => TexFormat::Bc4,
        3 => TexFormat::Astc4x4Srgb,
        4 => TexFormat::Astc4x4Unorm,
        5 => TexFormat::Rgba8Srgb,
        6 => TexFormat::Rgba8Unorm,
        7 => TexFormat::Astc6x6Srgb,
        8 => TexFormat::Astc6x6Unorm,
        9 => TexFormat::Astc8x8Srgb,
        10 => TexFormat::Astc8x8Unorm,
        _ => TexFormat::Bc7Srgb,
    };
    let (width, height) = (r32(r)?, r32(r)?);
    let n = r32(r)?;
    let mut mips = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let mut m = vec![0; r32(r)? as usize];
        r.read_exact(&mut m)?;
        mips.push(m);
    }
    Ok(Texture { format, width, height, mips })
}

pub fn to_bytes(t: &Texture) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + 20 + t.mips.iter().map(|m| m.len() + 4).sum::<usize>());
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    write_record(&mut b, t).unwrap();
    b
}

pub fn from_bytes(b: &[u8]) -> io::Result<Texture> {
    if b.get(..4) != Some(MAGIC) { return Err(bad("not a .vtex")); }
    let mut r = &b[4..];
    if r32(&mut r)? != VERSION { return Err(bad("unsupported .vtex version")); }
    read_record(&mut r)
}

pub fn load(path: &Path) -> io::Result<Texture> {
    from_bytes(&std::fs::read(path)?).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

/// 64-bit FNV-1a: stable across builds and platforms (unlike `DefaultHasher`), for file names and cache keys.
pub fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// `tex/<hash of the file's bytes>.vtex`, relative to the `.vchar`.
pub fn file_name(bytes: &[u8]) -> String { format!("{DIR}/{:016x}.vtex", fnv64(bytes)) }

/// Writes `t` under `root` (the `.vchar`'s folder) unless an identical file is
/// already there, and returns its path relative to `root`. Written to a temp
/// name first, so a crash never leaves a half file under a real name.
pub fn store(root: &Path, t: &Texture) -> io::Result<String> {
    let b = to_bytes(t);
    let rel = file_name(&b);
    let path = root.join(&rel);
    if !path.exists() {
        std::fs::create_dir_all(path.parent().unwrap())?;
        let tmp = path.with_extension("vtex.tmp");
        std::fs::write(&tmp, &b)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_names_by_content() {
        let t = Texture { format: TexFormat::Bc4, width: 8, height: 4, mips: vec![vec![1; 16], vec![2; 8]] };
        let b = to_bytes(&t);
        let d = from_bytes(&b).unwrap();
        assert_eq!((d.format, d.width, d.height, &d.mips), (t.format, t.width, t.height, &t.mips));
        let other = Texture { mips: vec![vec![1; 16], vec![3; 8]], ..t.clone() };
        assert_ne!(file_name(&b), file_name(&to_bytes(&other)));
        assert_eq!(fnv64(b"a"), 0xaf63dc4c8601ec8c);
    }

    #[test]
    fn new_formats_round_trip_by_code() {
        for format in [
            TexFormat::Astc4x4Srgb, TexFormat::Astc4x4Unorm, TexFormat::Rgba8Srgb, TexFormat::Rgba8Unorm,
            TexFormat::Astc6x6Srgb, TexFormat::Astc6x6Unorm, TexFormat::Astc8x8Srgb, TexFormat::Astc8x8Unorm,
        ] {
            let t = Texture { format, width: 4, height: 4, mips: vec![vec![42; 16]] };
            let b = to_bytes(&t);
            let d = from_bytes(&b).unwrap();
            assert_eq!(d.format, format, "format code round-trips for {format:?}");
        }
    }

    #[test]
    fn store_writes_once() {
        let dir = std::env::temp_dir().join(format!("vtex-test-{}", std::process::id()));
        let t = Texture { format: TexFormat::Bc5, width: 4, height: 4, mips: vec![vec![5; 16]] };
        let a = store(&dir, &t).unwrap();
        let mtime = std::fs::metadata(dir.join(&a)).unwrap().modified().unwrap();
        assert_eq!(store(&dir, &t).unwrap(), a);
        assert_eq!(std::fs::metadata(dir.join(&a)).unwrap().modified().unwrap(), mtime);
        assert_eq!(load(&dir.join(&a)).unwrap().mips, t.mips);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
