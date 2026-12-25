//! What her sims hand the vertex shader (docs/specs/02-cloth.md, "Shared
//! swing"): one particle index space, hair's first, then cloth's; a world
//! offset per particle (`disp`), written by whichever sim owns it (w 1 where
//! it has turned: cloth, its quaternion in `disp`'s second half); and per
//! vertex three u32, its four particles (u16 pairs) and their weights
//! (unorm8x4, all zero for a vertex no sim moves). `character.wgsl`'s
//! `swung()` adds the blend after skinning, in every pass that draws her, and
//! `swung_normal()` turns her normals by it.

use wgpu::util::DeviceExt;

/// Particles at most, across every sim: the bind words hold u16 indices.
pub const MAX_PARTICLES: usize = 65535;

/// The vertex bind and particle offset buffers (bindings 8 and 9).
pub struct Swing {
    pub bind: wgpu::Buffer,
    pub disp: wgpu::Buffer,
    pub bytes: u64,
}

/// One bind list from each sim's: `(bind, particles)` in index order, each
/// with its own indices from 0. A vertex both bind (none should) keeps the
/// first's.
pub fn merge(sims: &[(&[u32], u32)]) -> Vec<u32> {
    let len = sims.iter().map(|(b, _)| b.len()).max().unwrap_or(0);
    let mut out = vec![0u32; len];
    let mut base = 0u32;
    for (bind, count) in sims {
        for (v, w) in bind.chunks(3).enumerate() {
            if w[2] == 0 || out[v * 3 + 2] != 0 { continue; }
            let up = |p: u32| ((p & 0xffff) + base) | (((p >> 16) + base) << 16);
            out[v * 3] = up(w[0]);
            out[v * 3 + 1] = up(w[1]);
            out[v * 3 + 2] = w[2];
        }
        base += count;
    }
    out
}

/// A vertex's bind words from its nearest particles, `(distance, index)`
/// nearest first (`f32::MAX` for none): weighted by inverse distance to the
/// power `pow` (2 hugs the nearest; 1 blends smoother, for a surface: cloth
/// shows its particles as bumps otherwise), quantized to sum to 255.
pub fn bind_four(best: &[(f32, u32); 4], pow: i32) -> [u32; 3] {
    let w: Vec<f32> = best.iter().map(|(d, _)| if *d < f32::MAX { 1.0 / (d + 0.003).powi(pow) } else { 0.0 }).collect();
    let sum: f32 = w.iter().sum();
    let mut q: [u8; 4] = std::array::from_fn(|i| (w[i] / sum * 255.0).round() as u8);
    q[0] = q[0].wrapping_add(255u8.wrapping_sub(q.iter().fold(0u8, |a, b| a.wrapping_add(*b))));
    [best[0].1 | best[1].1 << 16, best[2].1 | best[3].1 << 16, u32::from_le_bytes(q)]
}

impl Swing {
    /// Buffers for `bind` ([`merge`]'s) and `particles` offsets; at least
    /// one entry each (a vertex weighted zero), so binding them is valid with
    /// no sim at all.
    pub fn new(device: &wgpu::Device, bind: &[u32], particles: u32) -> Self {
        let st = wgpu::BufferUsages::STORAGE;
        let bind: &[u32] = if bind.is_empty() { &[0; 3] } else { bind };
        // Each particle's offset, then (the second half) its turn since rest.
        let zeros = vec![0u8; particles.max(1) as usize * 32];
        let mk = |label, contents| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: st });
        let bytes = (bind.len() * 4 + zeros.len()) as u64;
        Swing { bind: mk("swing bind", bytemuck::cast_slice(bind)), disp: mk("swing disp", &zeros), bytes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(a: u32, b: u32, c: u32, d: u32, wt: [u8; 4]) -> [u32; 3] { [a | b << 16, c | d << 16, u32::from_le_bytes(wt)] }

    #[test]
    fn merge_offsets_later_sims_and_keeps_unbound_vertices_zero() {
        let hair: Vec<u32> = [w(0, 1, 2, 3, [255, 0, 0, 0]), [0; 3]].concat();
        let cloth: Vec<u32> = [[0; 3], w(0, 1, 0, 0, [128, 127, 0, 0]), w(2, 2, 2, 2, [255, 0, 0, 0])].concat();
        let m = merge(&[(&hair, 10), (&cloth, 3)]);
        assert_eq!(m.len(), 9);
        assert_eq!(m[0..3], w(0, 1, 2, 3, [255, 0, 0, 0]));
        assert_eq!(m[3..6], w(10, 11, 10, 10, [128, 127, 0, 0]));
        assert_eq!(m[6..9], w(12, 12, 12, 12, [255, 0, 0, 0]));
    }
}
