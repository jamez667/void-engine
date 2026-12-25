//! The immediate-mode draw list. A frame builds one `Canvas`, calls its
//! primitive methods in paint order (later calls draw on top of earlier
//! ones — there is no depth buffer, this is a 2D overlay the way a
//! retained canvas API is), and hands it to
//! `Renderer::render`.

use glam::Vec2;
use super::shapes::{Instance, shape, tex_select};

/// Full circle angle range, for [`Canvas::ring`] and the default arc.
pub const TAU: f32 = std::f32::consts::TAU;

/// A rounded rect's four corner radii, in reading order (top-left,
/// top-right, bottom-right, bottom-left). `Radii::all(r)` is the common
/// uniform-radius case.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Radii { pub tl: f32, pub tr: f32, pub br: f32, pub bl: f32 }

impl Radii {
    pub const ZERO: Radii = Radii { tl: 0.0, tr: 0.0, br: 0.0, bl: 0.0 };
    pub fn all(r: f32) -> Self { Radii { tl: r, tr: r, br: r, bl: r } }
    fn to_array(self) -> [f32; 4] { [self.tl, self.tr, self.br, self.bl] }
}

/// Straight-alpha RGBA, 0..1 per channel. A plain tuple-free struct rather
/// than reusing `glam::Vec4` — colour math (premultiply, etc.) never
/// happens on these, so a dedicated type stops them being added/scaled by
/// accident the way a `Vec4` invites.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color { pub r: f32, pub g: f32, pub b: f32, pub a: f32 }

impl Color {
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self { Color { r, g, b, a } }
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self { Color { r, g, b, a: 1.0 } }
    /// Parse a `#rrggbb` or `#rrggbbaa` literal (the simulator's palette is
    /// written this way, so tokens can be copied in verbatim).
    pub fn hex(s: &str) -> Self {
        let s = s.trim_start_matches('#');
        let byte = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(0) as f32 / 255.0;
        let a = if s.len() >= 8 { byte(6) } else { 1.0 };
        Color { r: byte(0), g: byte(2), b: byte(4), a }
    }
    fn to_array(self) -> [f32; 4] { [self.r, self.g, self.b, self.a] }
    pub fn with_alpha(self, a: f32) -> Self { Color { a, ..self } }
}

/// Builds one frame's worth of [`Instance`]s. Reset with [`Canvas::clear`]
/// at the start of a frame rather than recreated, so its `Vec` keeps its
/// capacity across frames (no per-frame allocation once warmed up).
pub struct Canvas {
    pub(crate) instances: Vec<Instance>,
    viewport: Vec2,
    scissor_stack: Vec<[f32; 4]>,
}

impl Canvas {
    pub fn new(viewport: Vec2) -> Self {
        let mut c = Canvas { instances: Vec::with_capacity(1024), viewport, scissor_stack: Vec::new() };
        c.scissor_stack.push([0.0, 0.0, viewport.x, viewport.y]);
        c
    }

    /// Start a new frame: drop last frame's instances (keeping the `Vec`'s
    /// allocation) and reset the scissor stack to the full viewport.
    pub fn clear(&mut self, viewport: Vec2) {
        self.instances.clear();
        self.viewport = viewport;
        self.scissor_stack.clear();
        self.scissor_stack.push([0.0, 0.0, viewport.x, viewport.y]);
    }

    pub fn viewport(&self) -> Vec2 { self.viewport }

    fn cur_scissor(&self) -> [f32; 4] {
        *self.scissor_stack.last().expect("scissor stack is never empty")
    }

    /// Clip everything drawn until the matching [`Canvas::pop_scissor`] to
    /// `pos`/`size`, intersected with whatever scissor is already active —
    /// nesting narrows, it never widens back out.
    pub fn push_scissor(&mut self, pos: Vec2, size: Vec2) {
        let cur = self.cur_scissor();
        let x0 = pos.x.max(cur[0]);
        let y0 = pos.y.max(cur[1]);
        let x1 = (pos.x + size.x).min(cur[0] + cur[2]);
        let y1 = (pos.y + size.y).min(cur[1] + cur[3]);
        self.scissor_stack.push([x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]);
    }

    pub fn pop_scissor(&mut self) {
        if self.scissor_stack.len() > 1 { self.scissor_stack.pop(); }
    }

    fn push(&mut self, rect: [f32; 4], radii: [f32; 4], color: [f32; 4], uv_rect: [f32; 4], shape_tex: [u32; 4]) {
        self.instances.push(Instance { rect, radii, color, uv_rect, scissor: self.cur_scissor(), shape_tex });
    }

    /// A plain, unrounded rect. Shorthand for `rounded_rect` with
    /// [`Radii::ZERO`].
    pub fn rect(&mut self, pos: Vec2, size: Vec2, color: Color) {
        self.rounded_rect(pos, size, Radii::ZERO, color);
    }

    /// An anti-aliased rounded rect with an independent radius per corner.
    pub fn rounded_rect(&mut self, pos: Vec2, size: Vec2, radii: Radii, color: Color) {
        self.push(
            [pos.x, pos.y, size.x, size.y],
            radii.to_array(),
            color.to_array(),
            [0.0; 4],
            [shape::ROUND_RECT, tex_select::ATLAS, 0, 0],
        );
    }

    /// The head-unit tile shape: `radii` rounds the top-left, bottom-right
    /// and bottom-left corners; the top-right is cut by a 45-degree
    /// diagonal `cut` pixels long on each edge (the simulator's
    /// `clip-path: polygon(0 0, calc(100% - cut) 0, 100% cut, 100% 100%, 0 100%)`).
    pub fn tile(&mut self, pos: Vec2, size: Vec2, cut: f32, radii: Radii, color: Color) {
        self.push(
            [pos.x, pos.y, size.x, size.y],
            radii.to_array(),
            color.to_array(),
            [cut, 0.0, 0.0, 0.0],
            [shape::TILE, tex_select::ATLAS, 0, 0],
        );
    }

    pub fn circle(&mut self, center: Vec2, radius: f32, color: Color) {
        self.arc(center, radius, 0.0, 0.0, TAU, color);
    }

    /// A filled annulus: `inner_radius` 0 gives a filled disc (same as
    /// [`Canvas::circle`]).
    pub fn ring(&mut self, center: Vec2, radius: f32, inner_radius: f32, color: Color) {
        self.arc(center, radius, inner_radius, 0.0, TAU, color);
    }

    /// A ring or disc wedge from `start` to `end` radians, measured
    /// clockwise from +X (screen space, Y down).
    pub fn arc(&mut self, center: Vec2, radius: f32, inner_radius: f32, start: f32, end: f32, color: Color) {
        self.push(
            [center.x, center.y, radius, 0.0],
            [inner_radius, start, end, 0.0],
            color.to_array(),
            [0.0; 4],
            [shape::CIRCLE, tex_select::ATLAS, 0, 0],
        );
    }

    /// A round-capped line segment, `width` pixels wide.
    pub fn line(&mut self, p0: Vec2, p1: Vec2, width: f32, color: Color) {
        self.push(
            [p0.x, p0.y, p1.x, p1.y],
            [width * 0.5, 0.0, 0.0, 0.0],
            color.to_array(),
            [0.0; 4],
            [shape::LINE, tex_select::ATLAS, 0, 0],
        );
    }

    /// A chain of [`Canvas::line`] segments through `points`, each capped
    /// so the joints don't show gaps.
    pub fn polyline(&mut self, points: &[Vec2], width: f32, color: Color) {
        for w in points.windows(2) {
            self.line(w[0], w[1], width, color);
        }
    }

    /// A textured quad sampling the shared atlas (glyphs, rasterised SVG
    /// icons) — used by [`super::text::TextSystem`] and
    /// [`super::svg::IconSystem`]; not usually called directly by app code.
    pub fn textured_atlas(&mut self, pos: Vec2, size: Vec2, uv_rect: [f32; 4], tint: Color) {
        self.push([pos.x, pos.y, size.x, size.y], [0.0; 4], tint.to_array(), uv_rect, [shape::TEXTURED, tex_select::ATLAS, 0, 0]);
    }

    /// A textured quad sampling layer `layer` of the camera-feed texture
    /// array (see [`super::texture::FeedArray`]). `tint` of
    /// `Color::rgb(1,1,1)` draws the frame unmodified.
    pub fn image(&mut self, pos: Vec2, size: Vec2, layer: u32, tint: Color) {
        self.push([pos.x, pos.y, size.x, size.y], [0.0; 4], tint.to_array(), [0.0, 0.0, 1.0, 1.0], [shape::TEXTURED, tex_select::feed_layer(layer), 0, 0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_parses_rgb_and_rgba() {
        let c = Color::hex("#F26B1D");
        assert!((c.r - 0xF2 as f32 / 255.0).abs() < 1e-6);
        assert!((c.g - 0x6B as f32 / 255.0).abs() < 1e-6);
        assert!((c.b - 0x1D as f32 / 255.0).abs() < 1e-6);
        assert_eq!(c.a, 1.0);
    }

    #[test]
    fn nested_scissor_intersects_rather_than_replaces() {
        let mut cv = Canvas::new(Vec2::new(1000.0, 1000.0));
        cv.push_scissor(Vec2::new(100.0, 100.0), Vec2::new(200.0, 200.0));
        cv.push_scissor(Vec2::new(150.0, 0.0), Vec2::new(500.0, 500.0));
        cv.rect(Vec2::ZERO, Vec2::new(10.0, 10.0), Color::rgb(1.0, 1.0, 1.0));
        let s = cv.instances[0].scissor;
        // x intersects to [150, 300); y intersects to [100, 300).
        assert_eq!(s, [150.0, 100.0, 150.0, 200.0]);
    }

    #[test]
    fn pop_scissor_never_empties_the_stack() {
        let mut cv = Canvas::new(Vec2::new(500.0, 500.0));
        cv.pop_scissor();
        cv.pop_scissor();
        cv.rect(Vec2::ZERO, Vec2::new(1.0, 1.0), Color::rgb(0.0, 0.0, 0.0));
        assert_eq!(cv.instances[0].scissor, [0.0, 0.0, 500.0, 500.0]);
    }

    #[test]
    fn clear_drops_instances_but_keeps_capacity() {
        let mut cv = Canvas::new(Vec2::new(100.0, 100.0));
        for _ in 0..50 { cv.rect(Vec2::ZERO, Vec2::ONE, Color::rgb(1.0, 1.0, 1.0)); }
        let cap = cv.instances.capacity();
        cv.clear(Vec2::new(100.0, 100.0));
        assert_eq!(cv.instances.len(), 0);
        assert_eq!(cv.instances.capacity(), cap);
    }
}
