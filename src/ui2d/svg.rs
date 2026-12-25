//! SVG rasterisation via `resvg`, for icons and camera-feed art loaded at
//! startup. Two shapes of consumer: [`IconSystem`] packs small, white-mask
//! icons into the shared glyph/icon atlas (tinted like text); plain
//! full-colour art (the camera feeds) is rasterised with
//! [`rasterize_rgba`] directly by [`super::texture::FeedArray`], which owns
//! its own texture rather than sharing the atlas.

use std::collections::HashMap;
use super::atlas::ShelfPacker;

/// Render `svg_xml` to a `width`×`height` straight-alpha RGBA buffer
/// (row-major, top-to-bottom). Assumes the source art is fully opaque —
/// true for the camera-feed backgrounds this exists for — so no
/// premultiplied-alpha conversion is done; a translucent SVG would need
/// one.
pub fn rasterize_rgba(svg_xml: &str, width: u32, height: u32) -> Vec<u8> {
    // `resvg` re-exports the exact `usvg`/`tiny_skia` versions it was
    // built against, so this takes resvg as the only new dependency
    // rather than risking a second, independently-versioned copy of
    // either crate.
    use resvg::tiny_skia;
    use resvg::usvg;
    let opt = usvg::Options::default();
    let resolvers = usvg::Resolvers::default();
    let tree = usvg::Tree::from_str(svg_xml, &opt, &resolvers).unwrap_or_else(|e| panic!("ui2d: bad SVG: {e}"));
    let mut pixmap = tiny_skia::Pixmap::new(width, height).expect("non-zero atlas dimensions");
    let size = tree.size();
    let sx = width as f32 / size.width();
    let sy = height as f32 / size.height();
    resvg::render(&tree, tiny_skia::Transform::from_scale(sx, sy), &mut pixmap.as_mut());
    pixmap.data().to_vec()
}

/// Render a single icon path (the simulator's `P.<name>` data, a `<path
/// d="...">` within a `view_box`×`view_box` square) as a white coverage
/// mask `px`×`px` pixels, for atlas packing. Fill colour is forced to
/// white and only the alpha channel is trusted — [`super::canvas::Canvas`]
/// tints masks like this via the instance colour, same as a text glyph.
fn rasterize_icon_mask(path_d: &str, view_box: f32, px: u32) -> Vec<u8> {
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb} {vb}"><path d="{d}" fill="#ffffff"/></svg>"##,
        vb = view_box, d = path_d,
    );
    let rgba = rasterize_rgba(&svg, px, px);
    let mut mask = Vec::with_capacity(rgba.len());
    for px4 in rgba.as_chunks::<4>().0 {
        mask.extend_from_slice(&[255, 255, 255, px4[3]]);
    }
    mask
}

/// Same as [`rasterize_icon_mask`], but strokes `path_d` instead of filling
/// it (`fill="none" stroke="#ffffff"`, round caps/joins) — the Feather-style
/// icon set this module's doc comment refers to (the simulator's `P` table)
/// is drawn with `stroke`, not `fill`, including open subpaths (no `z`) that
/// have zero area and would rasterise as near-invisible slivers if filled
/// instead. `stroke_width` is in the same `view_box`-relative units as
/// `path_d`'s coordinates (the simulator uses 1.8–3.2 in a 24-unit box).
fn rasterize_icon_mask_stroked(path_d: &str, view_box: f32, px: u32, stroke_width: f32) -> Vec<u8> {
    let svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb} {vb}"><path d="{d}" fill="none" stroke="#ffffff" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/></svg>"##,
        vb = view_box, d = path_d, sw = stroke_width,
    );
    let rgba = rasterize_rgba(&svg, px, px);
    let mut mask = Vec::with_capacity(rgba.len());
    for px4 in rgba.as_chunks::<4>().0 {
        mask.extend_from_slice(&[255, 255, 255, px4[3]]);
    }
    mask
}

#[derive(Clone, Copy, Debug)]
struct IconInfo { uv_rect: [f32; 4], size: glam::Vec2 }

/// Rasterises and atlas-packs SVG icon paths on demand, caching by
/// (name, pixel-size bucket, stroke-width bucket) the same way
/// [`super::text::TextSystem`] caches glyphs. `0` in the stroke-width slot
/// means filled rather than stroked.
#[derive(Default)]
pub struct IconSystem {
    cache: HashMap<(&'static str, u32, u32), IconInfo>,
}

impl IconSystem {
    pub fn new() -> Self { Self::default() }

    fn size_key(px: f32) -> u32 { px.round().max(1.0) as u32 }
    fn stroke_key(sw: f32) -> u32 { (sw * 10.0).round().max(0.0) as u32 }

    /// Ensure `name`'s icon is rasterised filled, at `px` pixels, and
    /// packed into the atlas, returning its UV rect and pixel size.
    /// `path_d`/`view_box` are only used the first time this (name, size)
    /// pair is requested — pass the simulator's `P.<name>` path data and
    /// its icon view-box (the simulator's icons are square).
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_rasterize(
        &mut self,
        name: &'static str,
        path_d: &str,
        view_box: f32,
        px: f32,
        packer: &mut ShelfPacker,
        queue: &wgpu::Queue,
        atlas: &wgpu::Texture,
    ) -> ([f32; 4], glam::Vec2) {
        self.get_or_rasterize_impl(name, path_d, view_box, px, None, packer, queue, atlas)
    }

    /// Same as [`IconSystem::get_or_rasterize`], but strokes the path
    /// instead of filling it (`fill="none" stroke="#ffffff"`, round
    /// caps/joins) rather than filling it solid.
    /// `stroke_width` is in `view_box`-relative units (the simulator's
    /// `icon(name, size, sw)` helper passes 1.8–3.2 for a 24-unit box).
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_rasterize_stroked(
        &mut self,
        name: &'static str,
        path_d: &str,
        view_box: f32,
        px: f32,
        stroke_width: f32,
        packer: &mut ShelfPacker,
        queue: &wgpu::Queue,
        atlas: &wgpu::Texture,
    ) -> ([f32; 4], glam::Vec2) {
        self.get_or_rasterize_impl(name, path_d, view_box, px, Some(stroke_width), packer, queue, atlas)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_rasterize_impl(
        &mut self,
        name: &'static str,
        path_d: &str,
        view_box: f32,
        px: f32,
        stroke_width: Option<f32>,
        packer: &mut ShelfPacker,
        queue: &wgpu::Queue,
        atlas: &wgpu::Texture,
    ) -> ([f32; 4], glam::Vec2) {
        let sw_key = stroke_width.map(Self::stroke_key).unwrap_or(0);
        let key = (name, Self::size_key(px), sw_key);
        if let Some(info) = self.cache.get(&key) { return (info.uv_rect, info.size); }

        let side = Self::size_key(px);
        let mask = match stroke_width {
            // `stroke_width` is in `view_box`-relative user units; resvg's
            // render transform (uniform scale to `side`×`side`) scales
            // stroke geometry the same way it scales the path itself, so
            // this is passed through unscaled.
            Some(sw) => rasterize_icon_mask_stroked(path_d, view_box, side, sw),
            None => rasterize_icon_mask(path_d, view_box, side),
        };
        let (ax, ay) = packer.alloc(side + 2, side + 2)
            .unwrap_or_else(|| panic!("ui2d: icon atlas exhausted packing '{name}' at {px}px"));
        let (ax, ay) = (ax + 1, ay + 1);
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: atlas,
                mip_level: 0,
                origin: wgpu::Origin3d { x: ax, y: ay, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &mask,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(side * 4), rows_per_image: Some(side) },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
        let (pw, ph) = (packer.width() as f32, packer.height() as f32);
        let info = IconInfo {
            uv_rect: [ax as f32 / pw, ay as f32 / ph, (ax + side) as f32 / pw, (ay + side) as f32 / ph],
            size: glam::Vec2::splat(side as f32),
        };
        self.cache.insert(key, info);
        (info.uv_rect, info.size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rasterizes_a_trivial_shape_to_the_requested_size() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="#ff0000"/></svg>"##;
        let rgba = rasterize_rgba(svg, 16, 16);
        assert_eq!(rgba.len(), 16 * 16 * 4);
        // Fully covered by the red rect -> opaque red in the middle.
        let mid = (8 * 16 + 8) * 4;
        assert_eq!(rgba[mid], 255);
        assert_eq!(rgba[mid + 3], 255);
    }

    #[test]
    fn icon_mask_keeps_only_alpha() {
        let mask = rasterize_icon_mask("M0 0 L24 0 L24 24 L0 24 Z", 24.0, 8);
        for px4 in mask.as_chunks::<4>().0 {
            assert_eq!(&px4[0..3], &[255, 255, 255]);
        }
    }

    #[test]
    fn stroked_mask_keeps_only_alpha() {
        let mask = rasterize_icon_mask_stroked("M4 12h16", 24.0, 16, 2.0);
        for px4 in mask.as_chunks::<4>().0 {
            assert_eq!(&px4[0..3], &[255, 255, 255]);
        }
    }

    #[test]
    fn an_open_subpath_rasterises_visible_coverage_when_stroked() {
        // Filling an open path with no area yields effectively nothing;
        // stroking it must still draw the line.
        let mask = rasterize_icon_mask_stroked("M4 12h16", 24.0, 24, 3.0);
        let any_coverage = mask.as_chunks::<4>().0.iter().any(|px4| px4[3] > 0);
        assert!(any_coverage, "stroked open path should still rasterise some coverage");
    }
}
