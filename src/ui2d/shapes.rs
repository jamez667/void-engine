//! The one GPU-side vertex: a single instanced "shape" record, expanded
//! into a quad by `shader.wgsl` and resolved to a shape-specific SDF (or a
//! texture sample) in the fragment stage. Every primitive `Canvas` can draw
//! — rounded rects, the clipped-corner tile, circles/rings/arcs, line
//! segments, and textured quads (glyphs, icons, camera feeds) — is this one
//! struct with a different `shape` tag, so the renderer needs exactly one
//! pipeline and one draw call per frame.

use bytemuck::{Pod, Zeroable};

/// Shape tags for [`Instance::shape_tex`]`[0]`. Must match the `switch` in
/// `shader.wgsl`'s fragment entry point.
pub mod shape {
    /// Axis-aligned rounded rect, independent radius per corner
    /// (`radii` = top-left, top-right, bottom-right, bottom-left).
    pub const ROUND_RECT: u32 = 0;
    /// The head-unit tile shape: a rounded rect with the top-right corner
    /// cut by a 45-degree diagonal instead of rounded. `radii` holds the
    /// other three corners' radii (top-right is ignored); the cut length in
    /// pixels rides in `uv_rect.x` (that field is otherwise unused for this
    /// shape — see [`crate::ui2d::canvas::Canvas::tile`]).
    pub const TILE: u32 = 1;
    /// Filled circle, ring (annulus) or arc. `rect` = (center.x, center.y,
    /// outer_radius, _). `radii.x` = inner radius (0 = filled disc).
    /// `radii.y`/`radii.z` = start/end angle in radians, measured from +X,
    /// clockwise in screen space (0 and `TAU` together mean "full circle").
    pub const CIRCLE: u32 = 2;
    /// A capsule (round-capped line segment). `rect` = (p0.x, p0.y, p1.x,
    /// p1.y). `radii.x` = half width.
    pub const LINE: u32 = 3;
    /// A plain textured quad: a glyph, a rasterised SVG icon, or a camera
    /// feed frame. No SDF — the quad is the shape, and the texture (atlas
    /// or feed array, chosen by `shape_tex[1]`) supplies its own
    /// anti-aliased coverage. Instance `color` tints/multiplies the sample,
    /// so a glyph atlas can stay a white-on-alpha mask and still draw any
    /// text colour.
    pub const TEXTURED: u32 = 4;
}

/// Which texture a [`shape::TEXTURED`] instance samples.
///
/// `0` means the shared atlas (glyphs and rasterised icons, one big 2D
/// texture); `1..=6` means layer `n - 1` of the camera-feed texture array.
/// Kept as a plain `u32` rather than an enum so the struct stays
/// [`bytemuck::Pod`] and uploads straight into a storage buffer.
pub mod tex_select {
    pub const ATLAS: u32 = 0;
    pub fn feed_layer(layer: u32) -> u32 { layer + 1 }
}

/// One primitive, as the GPU sees it. 96 bytes, a multiple of the 16-byte
/// alignment WGSL requires for a `vec4<f32>`-bearing struct in a storage
/// buffer array, so no manual padding is needed between fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Instance {
    /// Shape-dependent: (x, y, w, h) for rects/tiles/textured quads;
    /// (center.x, center.y, outer_radius, _) for circles; (p0.x, p0.y,
    /// p1.x, p1.y) for lines. Always in pixels, origin top-left.
    pub rect: [f32; 4],
    /// Shape-dependent: per-corner radii for rects/tiles; (inner_radius,
    /// start_angle, end_angle, _) for circles; (half_width, _, _, _) for
    /// lines. Unused for textured quads.
    pub radii: [f32; 4],
    /// Straight-alpha RGBA. Fill colour for SDF shapes; multiplies the
    /// texture sample for textured quads (so an atlas glyph/icon mask can
    /// be tinted any colour, and a camera-feed frame can be dimmed).
    pub color: [f32; 4],
    /// Source rect in the sampled texture, normalised 0..1
    /// (u0, v0, u1, v1). Unused except for [`shape::TEXTURED`] — except
    /// [`shape::TILE`], which repurposes `.x` for the cut length in pixels.
    pub uv_rect: [f32; 4],
    /// Pixel-space scissor rect (x, y, w, h) this instance is clipped to.
    /// [`super::canvas::Canvas`] always fills this from its scissor stack,
    /// defaulting to the full viewport, so "no clipping" and "clipped to
    /// the viewport" are the same state.
    pub scissor: [f32; 4],
    /// `[0]` = a [`shape`] tag, `[1]` = a [`tex_select`] value, `[2]`/`[3]`
    /// unused (padding to keep the struct a round 96 bytes).
    pub shape_tex: [u32; 4],
}

impl Instance {
    pub const SIZE: u64 = std::mem::size_of::<Instance>() as u64;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_is_96_bytes_and_16_byte_aligned() {
        assert_eq!(Instance::SIZE, 96);
        assert_eq!(Instance::SIZE % 16, 0);
    }
}
