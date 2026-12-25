//! TrueType text through a glyph atlas (`fontdue` rasterises, this module
//! packs and caches). A glyph is rasterised once per (font, size-bucket,
//! character) and reused every frame after — the per-frame cost is just
//! the textured-quad instances [`TextSystem::layout`] pushes.

use std::collections::HashMap;
use glam::Vec2;
use super::atlas::ShelfPacker;
use super::canvas::{Canvas, Color};

/// A loaded font, indexed into [`TextSystem`]'s internal font table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FontId(pub u16);

#[derive(Clone, Copy, Debug)]
struct GlyphInfo {
    uv_rect: [f32; 4],
    size: Vec2,
    bearing: Vec2,
    advance: f32,
}

/// Font loading, glyph rasterisation/caching, measuring and laying out
/// text into a [`Canvas`]. Owns no GPU resources itself — the atlas
/// texture and its packer live on
/// `ui2d::renderer::Renderer` (behind `window`), which hands them in by
/// reference so this module stays testable without a GPU device.
pub struct TextSystem {
    fonts: Vec<fontdue::Font>,
    cache: HashMap<(u16, u32, char), GlyphInfo>,
}

impl Default for TextSystem {
    fn default() -> Self { Self::new() }
}

impl TextSystem {
    pub fn new() -> Self {
        TextSystem { fonts: Vec::new(), cache: HashMap::new() }
    }

    /// Load a TrueType/OpenType font from bytes (e.g. a bundled Barlow
    /// `.ttf` the app embeds with `include_bytes!`). Panics on malformed
    /// font data — a bundled asset failing to parse is a build problem,
    /// not a runtime one to recover from.
    pub fn load_font(&mut self, bytes: &[u8]) -> FontId {
        let font = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default())
            .unwrap_or_else(|e| panic!("ui2d: malformed font data: {e}"));
        self.fonts.push(font);
        FontId((self.fonts.len() - 1) as u16)
    }

    /// Bucket sizes to the nearest half pixel so e.g. 24.0 and 24.04 share
    /// one cache entry and one atlas slot instead of silently multiplying.
    fn size_key(size: f32) -> u32 { (size * 2.0).round().max(0.0) as u32 }

    fn glyph(
        &mut self,
        font: FontId,
        size: f32,
        ch: char,
        packer: &mut ShelfPacker,
        queue: &wgpu::Queue,
        atlas: &wgpu::Texture,
    ) -> GlyphInfo {
        let key = (font.0, Self::size_key(size), ch);
        if let Some(g) = self.cache.get(&key) { return *g; }

        let (metrics, coverage) = self.fonts[font.0 as usize].rasterize(ch, size);
        let (w, h) = (metrics.width as u32, metrics.height as u32);

        let info = if w == 0 || h == 0 {
            // Whitespace and other zero-area glyphs: no atlas slot, no
            // draw, just an advance.
            GlyphInfo { uv_rect: [0.0; 4], size: Vec2::ZERO, bearing: Vec2::ZERO, advance: metrics.advance_width }
        } else {
            let (ax, ay) = packer.alloc(w + 2, h + 2)
                .unwrap_or_else(|| panic!("ui2d: glyph atlas exhausted packing '{ch}' at {size}px"));
            let (ax, ay) = (ax + 1, ay + 1); // 1px transparent border, avoids bilinear bleed into neighbours
            let mut rgba = Vec::with_capacity(coverage.len() * 4);
            for c in &coverage { rgba.extend_from_slice(&[255, 255, 255, *c]); }
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: atlas,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: ax, y: ay, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
                wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            let (pw, ph) = (packer.width() as f32, packer.height() as f32);
            GlyphInfo {
                uv_rect: [ax as f32 / pw, ay as f32 / ph, (ax + w) as f32 / pw, (ay + h) as f32 / ph],
                size: Vec2::new(w as f32, h as f32),
                bearing: Vec2::new(metrics.xmin as f32, metrics.ymin as f32),
                advance: metrics.advance_width,
            }
        };
        self.cache.insert(key, info);
        info
    }

    /// The width and line height `text` would occupy at `size`, without
    /// drawing it. Single-line only — the app wraps/truncates itself.
    pub fn measure(&mut self, font: FontId, size: f32, text: &str) -> Vec2 {
        let f = &self.fonts[font.0 as usize];
        let width: f32 = text.chars().map(|ch| f.metrics(ch, size).advance_width).sum();
        Vec2::new(width, size)
    }

    /// Draw `text` left-aligned with its baseline at `pos.y + size` (i.e.
    /// `pos` is the top-left of the line box), rasterising/caching any
    /// glyph not already in the atlas. Returns the advance (width drawn).
    #[allow(clippy::too_many_arguments)]
    pub fn layout(
        &mut self,
        font: FontId,
        size: f32,
        text: &str,
        pos: Vec2,
        color: Color,
        packer: &mut ShelfPacker,
        queue: &wgpu::Queue,
        atlas: &wgpu::Texture,
        canvas: &mut Canvas,
    ) -> f32 {
        let baseline_y = pos.y + size;
        let mut pen_x = pos.x;
        for ch in text.chars() {
            let g = self.glyph(font, size, ch, packer, queue, atlas);
            if g.size.x > 0.0 && g.size.y > 0.0 {
                let top_left = Vec2::new(pen_x + g.bearing.x, baseline_y - g.bearing.y - g.size.y);
                canvas.textured_atlas(top_left, g.size, g.uv_rect, color);
            }
            pen_x += g.advance;
        }
        pen_x - pos.x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_bucketing_merges_near_identical_sizes() {
        assert_eq!(TextSystem::size_key(24.0), TextSystem::size_key(24.04));
        assert_ne!(TextSystem::size_key(24.0), TextSystem::size_key(25.0));
    }
}
