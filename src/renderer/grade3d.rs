//! The 3D scene's colour grade (feature `render3d`): a look, as a few
//! numbers, baked into a 32³ lookup table the resolve reads after the tone
//! map. Two are held, and blended, so one look eases into another (dawn into
//! day, one region into the next).

/// A look. The default leaves colour as it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grade {
    /// Contrast round the middle grey: 1 as is.
    pub contrast: f32,
    /// Lift raises the shadows, gain scales the whole, gamma bends the
    /// middle, each per channel: 0, 1 and 1 as is.
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    /// 1 as is, 0 grey.
    pub saturation: f32,
    /// A colour the shadows lean to, and how far; the same for the
    /// highlights.
    pub shadows: [f32; 3],
    pub shadows_amount: f32,
    pub highlights: [f32; 3],
    pub highlights_amount: f32,
}

impl Default for Grade {
    fn default() -> Self {
        Self { contrast: 1.0, lift: [0.0; 3], gamma: [1.0; 3], gain: [1.0; 3], saturation: 1.0, shadows: [0.5; 3], shadows_amount: 0.0, highlights: [0.5; 3], highlights_amount: 0.0 }
    }
}

/// The table's size a side.
pub const LUT: u32 = 32;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Grade {
    /// `c` (0 to 1 a channel) through the look.
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let mut c = c.map(|v| (v - 0.5) * self.contrast + 0.5);
        for (i, ch) in c.iter_mut().enumerate() {
            let v = self.gain[i] * (*ch + self.lift[i] * (1.0 - *ch));
            *ch = v.max(0.0).powf(1.0 / self.gamma[i].max(0.01));
        }
        let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for v in c.iter_mut() {
            *v = luma + (*v - luma) * self.saturation;
        }
        // Split toning: the shadows towards one colour, the highlights
        // another, by how dark or bright.
        let (ws, wh) = (1.0 - smoothstep(0.0, 0.55, luma), smoothstep(0.45, 1.0, luma));
        for (i, v) in c.iter_mut().enumerate() {
            *v += (self.shadows[i] - 0.5) * ws * self.shadows_amount;
            *v += (self.highlights[i] - 0.5) * wh * self.highlights_amount;
        }
        c.map(|v| v.clamp(0.0, 1.0))
    }

    /// The look baked into a `LUT`³ RGBA8 table, red fastest.
    pub fn bake(&self) -> Vec<u8> {
        let n = LUT as usize;
        let mut out = Vec::with_capacity(n * n * n * 4);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let s = (n - 1) as f32;
                    let c = self.apply([r as f32 / s, g as f32 / s, b as f32 / s]);
                    out.extend(c.map(|v| (v * 255.0).round() as u8));
                    out.push(255);
                }
            }
        }
        out
    }
}

/// A table on the GPU.
pub struct LutTexture {
    tex: wgpu::Texture,
    pub view: wgpu::TextureView,
    baked: Option<Grade>,
}

impl LutTexture {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grade_lut"),
            size: wgpu::Extent3d { width: LUT, height: LUT, depth_or_array_layers: LUT },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut me = Self { tex, view, baked: None };
        me.set(queue, &Grade::default());
        me
    }

    /// The table baked for `grade`, if it isn't already.
    pub fn set(&mut self, queue: &wgpu::Queue, grade: &Grade) {
        if self.baked.as_ref() == Some(grade) {
            return;
        }
        queue.write_texture(
            wgpu::ImageCopyTexture { texture: &self.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &grade.bake(),
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(LUT * 4), rows_per_image: Some(LUT) },
            wgpu::Extent3d { width: LUT, height: LUT, depth_or_array_layers: LUT },
        );
        self.baked = Some(*grade);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default look changes nothing.
    #[test]
    fn the_default_grade_is_the_identity() {
        let g = Grade::default();
        for c in [[0.0, 0.0, 0.0], [0.25, 0.5, 0.75], [1.0, 1.0, 1.0], [0.9, 0.1, 0.3]] {
            let out = g.apply(c);
            for i in 0..3 {
                assert!((out[i] - c[i]).abs() < 1e-5, "{c:?} -> {out:?}");
            }
        }
    }
}
