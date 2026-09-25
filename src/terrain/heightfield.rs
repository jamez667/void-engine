//! A sampled, editable heightfield: the ground as the simulation sees it.
//!
//! The rest of `terrain` is pure functions from a point to a height, which is
//! the right shape for *generating* a world but the wrong one for *living in*
//! it. Physics needs the same surface every tick, the walking agent needs it
//! cheaply and often, and a game that digs needs to change it — none of which
//! a closure over noise can do. So a generator's output is sampled once into a
//! [`Heightfield`], and that grid is what everything else reads and edits.
//!
//! # The surface is triangles, not bilinear patches
//!
//! Each cell is split into two triangles along its `(0,0)–(1,1)` diagonal, and
//! [`Heightfield::height`] interpolates within the triangle. That is what a
//! renderer draws from the same samples, so what you see is exactly what a
//! crate rests on: a bilinear surface would sag or bulge a few millimetres off
//! the drawn one in every non-planar cell, and crates would visibly hover or
//! sink by that much.
//!
//! The cost is that the exact [`Heightfield::normal`] steps at every triangle
//! edge. That is right for contacts, and wrong for anything steering on it —
//! see [`Heightfield::smooth_normal`].
//!
//! # Edits and the dirty rectangle
//!
//! Every edit bumps [`Heightfield::revision`] and grows a dirty rectangle of
//! samples. A consumer that caches anything derived from the heights — a
//! render mesh, a sleeping body resting on them — drains it with
//! [`Heightfield::take_dirty`] and refreshes only what overlaps.

use glam::{DVec2, DVec3};

/// An inclusive rectangle of sample indices, `min..=max` on both axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleRect {
    pub min: (u32, u32),
    pub max: (u32, u32),
}

impl SampleRect {
    /// The smallest rectangle covering both.
    pub fn union(self, o: SampleRect) -> SampleRect {
        SampleRect {
            min: (self.min.0.min(o.min.0), self.min.1.min(o.min.1)),
            max: (self.max.0.max(o.max.0), self.max.1.max(o.max.1)),
        }
    }

    /// Whether the two share at least one sample.
    pub fn overlaps(self, o: SampleRect) -> bool {
        self.min.0 <= o.max.0 && o.min.0 <= self.max.0 && self.min.1 <= o.max.1 && o.min.1 <= self.max.1
    }
}

/// A regular grid of ground heights over the XY plane, `+Z` up.
#[derive(Clone, Debug, PartialEq)]
pub struct Heightfield {
    /// World position of sample `(0, 0)`, the minimum corner.
    origin: DVec2,
    /// Distance between neighbouring samples, in metres.
    spacing: f64,
    /// Sample counts along x and y. At least 2 each, so there is a cell.
    dims: (u32, u32),
    /// Row-major heights, `x + y * dims.0`.
    h: Vec<f64>,
    revision: u64,
    dirty: Option<SampleRect>,
}

impl Heightfield {
    /// Sample `height` at every grid point.
    ///
    /// # Panics
    /// If either dimension is below 2 or `spacing` is not positive — there
    /// would be no cell to interpolate across.
    pub fn from_fn(origin: DVec2, spacing: f64, dims: (u32, u32), height: impl Fn(DVec2) -> f64) -> Self {
        assert!(dims.0 >= 2 && dims.1 >= 2, "a heightfield needs at least 2x2 samples, got {dims:?}");
        assert!(spacing > 0.0, "sample spacing must be positive, got {spacing}");
        let mut h = Vec::with_capacity(dims.0 as usize * dims.1 as usize);
        for j in 0..dims.1 {
            for i in 0..dims.0 {
                h.push(height(origin + DVec2::new(i as f64, j as f64) * spacing));
            }
        }
        Self { origin, spacing, dims, h, revision: 0, dirty: None }
    }

    /// Level ground at height `z` covering at least `min..=max`.
    ///
    /// The flat floor every pre-terrain scene stood on, as a heightfield: a
    /// single cell is enough, since interpolation across it is constant.
    pub fn flat(min: DVec2, max: DVec2, z: f64) -> Self {
        let size = (max - min).max(DVec2::splat(1e-3));
        Self::from_fn(min, size.x.max(size.y), (2, 2), |_| z)
    }

    pub fn origin(&self) -> DVec2 {
        self.origin
    }
    pub fn spacing(&self) -> f64 {
        self.spacing
    }
    pub fn dims(&self) -> (u32, u32) {
        self.dims
    }
    /// World position of the maximum corner sample.
    pub fn max_corner(&self) -> DVec2 {
        self.sample_pos(self.dims.0 - 1, self.dims.1 - 1)
    }
    /// Bumped by every edit.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Height of sample `(i, j)`. Indices are clamped to the grid.
    pub fn sample(&self, i: u32, j: u32) -> f64 {
        let i = i.min(self.dims.0 - 1);
        let j = j.min(self.dims.1 - 1);
        self.h[(i + j * self.dims.0) as usize]
    }

    /// World XY of sample `(i, j)`.
    pub fn sample_pos(&self, i: u32, j: u32) -> DVec2 {
        self.origin + DVec2::new(i as f64, j as f64) * self.spacing
    }

    /// Whether `p` lies over the grid (edges included).
    pub fn contains(&self, p: DVec2) -> bool {
        let max = self.max_corner();
        p.x >= self.origin.x && p.y >= self.origin.y && p.x <= max.x && p.y <= max.y
    }

    /// The cell under `p` and the position within it, both clamped to the
    /// grid: outside it the ground carries on at the edge height.
    fn locate(&self, p: DVec2) -> ((u32, u32), DVec2) {
        let f = ((p - self.origin) / self.spacing)
            .clamp(DVec2::ZERO, DVec2::new((self.dims.0 - 1) as f64, (self.dims.1 - 1) as f64));
        let i = (f.x.floor() as u32).min(self.dims.0 - 2);
        let j = (f.y.floor() as u32).min(self.dims.1 - 2);
        ((i, j), f - DVec2::new(i as f64, j as f64))
    }

    /// Height at `p`, interpolated across the triangle it falls in.
    pub fn height(&self, p: DVec2) -> f64 {
        let ((i, j), uv) = self.locate(p);
        let h00 = self.sample(i, j);
        let (gx, gy) = self.cell_gradient(i, j, uv);
        h00 + (gx * uv.x + gy * uv.y) * self.spacing
    }

    /// Slope of the triangle under `(i, j)` + `uv`, as rise per metre in x
    /// and y.
    fn cell_gradient(&self, i: u32, j: u32, uv: DVec2) -> (f64, f64) {
        let h00 = self.sample(i, j);
        let h10 = self.sample(i + 1, j);
        let h01 = self.sample(i, j + 1);
        let h11 = self.sample(i + 1, j + 1);
        let s = self.spacing;
        if uv.x >= uv.y {
            // Lower-right triangle: (0,0) (1,0) (1,1).
            ((h10 - h00) / s, (h11 - h10) / s)
        } else {
            // Upper-left triangle: (0,0) (1,1) (0,1).
            ((h11 - h01) / s, (h01 - h00) / s)
        }
    }

    /// Unit surface normal of the triangle under `p`.
    ///
    /// Exact, so it steps at triangle edges. Use it for contacts, which must
    /// agree with the surface they touch.
    pub fn normal(&self, p: DVec2) -> DVec3 {
        let ((i, j), uv) = self.locate(p);
        let (gx, gy) = self.cell_gradient(i, j, uv);
        DVec3::new(-gx, -gy, 1.0).normalize()
    }

    /// Unit normal of the ground averaged over roughly `radius` around `p`.
    ///
    /// Central differences across the footprint rather than the triangle
    /// under one point, so it turns smoothly as something drives over cell
    /// edges. This is the "which way is up here" an agent steers and judges
    /// its tilt by: the exact normal would jerk its heading at every edge.
    pub fn smooth_normal(&self, p: DVec2, radius: f64) -> DVec3 {
        let r = radius.max(self.spacing * 0.5);
        let gx = (self.height(p + DVec2::X * r) - self.height(p - DVec2::X * r)) / (2.0 * r);
        let gy = (self.height(p + DVec2::Y * r) - self.height(p - DVec2::Y * r)) / (2.0 * r);
        DVec3::new(-gx, -gy, 1.0).normalize()
    }

    /// Slope at `p` in degrees, from [`Heightfield::smooth_normal`].
    pub fn slope_deg(&self, p: DVec2, radius: f64) -> f64 {
        self.smooth_normal(p, radius).z.clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// The samples whose cells cover `min..=max`, clamped to the grid.
    pub fn samples_covering(&self, min: DVec2, max: DVec2) -> SampleRect {
        let last = DVec2::new((self.dims.0 - 1) as f64, (self.dims.1 - 1) as f64);
        let lo = ((min - self.origin) / self.spacing).floor().clamp(DVec2::ZERO, last);
        let hi = ((max - self.origin) / self.spacing).ceil().clamp(DVec2::ZERO, last);
        SampleRect { min: (lo.x as u32, lo.y as u32), max: (hi.x as u32, hi.y as u32) }
    }

    /// The highest ground anywhere over `min..=max`.
    ///
    /// The surface is linear across each triangle, so its maximum is at a
    /// sample: this is exact, not an estimate. A body whose lowest point is
    /// above it cannot be touching the ground, which is the cheap test that
    /// lets collision skip everything in the air.
    pub fn max_in_rect(&self, min: DVec2, max: DVec2) -> f64 {
        let r = self.samples_covering(min, max);
        let mut top = f64::NEG_INFINITY;
        for j in r.min.1..=r.max.1 {
            for i in r.min.0..=r.max.0 {
                top = top.max(self.sample(i, j));
            }
        }
        top
    }

    /// Mean sample height within `radius` of `centre` — the level a pad dug
    /// there would settle at. Falls back to the height at `centre` when no
    /// sample is inside the disc.
    pub fn mean_in_disc(&self, centre: DVec2, radius: f64) -> f64 {
        let (mut sum, mut n) = (0.0, 0u32);
        self.for_each_in_disc(centre, radius, |_, _, _, h| {
            sum += h;
            n += 1;
        });
        if n == 0 {
            self.height(centre)
        } else {
            sum / n as f64
        }
    }

    /// Visit every sample within `reach` of `centre` with its index, its
    /// distance and its height.
    fn for_each_in_disc(&self, centre: DVec2, reach: f64, mut f: impl FnMut(u32, u32, f64, f64)) {
        let r = self.samples_covering(centre - DVec2::splat(reach), centre + DVec2::splat(reach));
        for j in r.min.1..=r.max.1 {
            for i in r.min.0..=r.max.0 {
                let d = self.sample_pos(i, j).distance(centre);
                if d <= reach {
                    f(i, j, d, self.sample(i, j));
                }
            }
        }
    }

    // ---- edits ------------------------------------------------------------

    fn mark(&mut self, rect: SampleRect) {
        self.revision += 1;
        self.dirty = Some(self.dirty.map_or(rect, |d| d.union(rect)));
    }

    /// Set sample `(i, j)`. Out-of-range indices are ignored.
    pub fn set(&mut self, i: u32, j: u32, height: f64) {
        if i >= self.dims.0 || j >= self.dims.1 {
            return;
        }
        self.h[(i + j * self.dims.0) as usize] = height;
        self.mark(SampleRect { min: (i, j), max: (i, j) });
    }

    /// Change every sample within `reach` of `centre` to `f(distance, old)`.
    fn reshape(&mut self, centre: DVec2, reach: f64, f: impl Fn(f64, f64) -> f64) {
        let r = self.samples_covering(centre - DVec2::splat(reach), centre + DVec2::splat(reach));
        let mut touched = false;
        for j in r.min.1..=r.max.1 {
            for i in r.min.0..=r.max.0 {
                let d = self.sample_pos(i, j).distance(centre);
                if d <= reach {
                    let k = (i + j * self.dims.0) as usize;
                    self.h[k] = f(d, self.h[k]);
                    touched = true;
                }
            }
        }
        if touched {
            self.mark(r);
        }
    }

    /// Flatten a round pad at height `target`.
    ///
    /// Everything within `radius` is set to `target` exactly; over the next
    /// `falloff` metres the ground eases back to what it was, so the pad
    /// meets the land around it without a cliff.
    pub fn level_disc(&mut self, centre: DVec2, radius: f64, target: f64, falloff: f64) {
        let falloff = falloff.max(0.0);
        self.reshape(centre, radius + falloff, |d, old| {
            if d <= radius || falloff == 0.0 {
                target
            } else {
                old + (target - old) * (1.0 - ease((d - radius) / falloff))
            }
        });
    }

    /// Raise (or, with a negative `delta`, dig) the ground by up to `delta`
    /// at `centre`, easing to nothing at `radius`.
    pub fn apply_brush(&mut self, centre: DVec2, radius: f64, delta: f64) {
        if radius <= 0.0 {
            return;
        }
        self.reshape(centre, radius, |d, old| old + delta * (1.0 - ease(d / radius)));
    }

    /// The grid cut into chunks of at most `cells` cells a side, as sample
    /// rectangles.
    ///
    /// Neighbouring chunks share their edge samples, so meshes built from
    /// them meet without a crack; a chunk whose rectangle overlaps
    /// [`Heightfield::take_dirty`]'s is the one to rebuild after an edit.
    pub fn chunks(&self, cells: u32) -> Vec<SampleRect> {
        let cells = cells.max(1);
        let (nx, ny) = self.dims;
        let mut out = Vec::new();
        let mut j = 0;
        while j < ny - 1 {
            let mut i = 0;
            while i < nx - 1 {
                out.push(SampleRect { min: (i, j), max: ((i + cells).min(nx - 1), (j + cells).min(ny - 1)) });
                i += cells;
            }
            j += cells;
        }
        out
    }

    /// The samples edited since the last call, if any, and clear the record.
    pub fn take_dirty(&mut self) -> Option<SampleRect> {
        self.dirty.take()
    }
}

/// Smoothstep on `0..=1`.
fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tilted plane, `z = ax + by + c`, sampled on a 1 m grid.
    fn plane(a: f64, b: f64, c: f64) -> Heightfield {
        Heightfield::from_fn(DVec2::new(-5.0, -5.0), 1.0, (11, 11), |p| a * p.x + b * p.y + c)
    }

    #[test]
    fn heights_are_exact_at_the_samples() {
        let f = Heightfield::from_fn(DVec2::ZERO, 0.5, (5, 4), |p| (p.x * 3.0).sin() + p.y * p.y);
        for j in 0..4 {
            for i in 0..5 {
                let p = f.sample_pos(i, j);
                let want = (p.x * 3.0).sin() + p.y * p.y;
                assert!((f.height(p) - want).abs() < 1e-12, "({i},{j})");
            }
        }
    }

    #[test]
    fn a_plane_is_reproduced_everywhere_and_its_normal_is_exact() {
        // A plane is linear, so triangle interpolation must reproduce it at
        // every point, not only at the samples — and every triangle must
        // report the same normal.
        let f = plane(0.2, -0.1, 3.0);
        let want_n = DVec3::new(-0.2, 0.1, 1.0).normalize();
        for &(x, y) in &[(0.3, 0.7), (-2.25, 1.9), (4.99, -4.99), (0.5, 0.5)] {
            let p = DVec2::new(x, y);
            assert!((f.height(p) - (0.2 * x - 0.1 * y + 3.0)).abs() < 1e-12);
            assert!((f.normal(p) - want_n).length() < 1e-12);
        }
        // Smoothing samples a footprint, so keep it clear of the edges, where
        // the clamped ground goes level.
        for &(x, y) in &[(0.3, 0.7), (-2.25, 1.9), (3.5, -3.5)] {
            assert!((f.smooth_normal(DVec2::new(x, y), 0.8) - want_n).length() < 1e-9);
        }
    }

    #[test]
    fn the_surface_is_the_two_triangles_a_renderer_would_draw() {
        // One cell with a single raised corner at (1,1). Along the (0,0)–(1,1)
        // diagonal the surface is the shared triangle edge, so its midpoint
        // sits at half the raised height — bilinear would say a quarter.
        let mut f = Heightfield::from_fn(DVec2::ZERO, 1.0, (2, 2), |_| 0.0);
        f.set(1, 1, 1.0);
        assert!((f.height(DVec2::new(0.5, 0.5)) - 0.5).abs() < 1e-12);
        // The far corners of each triangle are at zero, and both triangles
        // lean toward the raised corner.
        assert_eq!(f.height(DVec2::new(1.0, 0.0)), 0.0);
        assert_eq!(f.height(DVec2::new(0.0, 1.0)), 0.0);
        assert!(f.normal(DVec2::new(0.8, 0.2)).y < 0.0);
        assert!(f.normal(DVec2::new(0.2, 0.8)).x < 0.0);
    }

    #[test]
    fn outside_the_grid_the_edge_carries_on() {
        let f = plane(0.5, 0.0, 0.0);
        assert_eq!(f.height(DVec2::new(100.0, 0.0)), f.height(DVec2::new(5.0, 0.0)));
        assert_eq!(f.height(DVec2::new(-100.0, 0.0)), f.height(DVec2::new(-5.0, 0.0)));
        assert!(!f.contains(DVec2::new(5.01, 0.0)));
        assert!(f.contains(DVec2::new(5.0, -5.0)));
    }

    #[test]
    fn flat_is_level_at_its_height_over_the_whole_requested_area() {
        let f = Heightfield::flat(DVec2::new(-12.0, -12.0), DVec2::new(12.0, 12.0), 0.25);
        for &(x, y) in &[(-12.0, -12.0), (0.0, 0.0), (12.0, 12.0), (11.0, -7.0)] {
            let p = DVec2::new(x, y);
            assert!(f.contains(p));
            assert_eq!(f.height(p), 0.25);
            assert_eq!(f.normal(p), DVec3::Z);
        }
    }

    #[test]
    fn slope_degrees_match_the_plane() {
        let f = plane(10f64.to_radians().tan(), 0.0, 0.0);
        assert!((f.slope_deg(DVec2::ZERO, 1.0) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn max_in_rect_is_the_highest_sample_under_it() {
        let mut f = Heightfield::from_fn(DVec2::ZERO, 1.0, (10, 10), |_| 0.0);
        f.set(4, 4, 2.0);
        assert_eq!(f.max_in_rect(DVec2::new(3.5, 3.5), DVec2::new(4.5, 4.5)), 2.0);
        // A rect whose cells do not reach the peak does not see it.
        assert_eq!(f.max_in_rect(DVec2::new(6.2, 6.2), DVec2::new(7.8, 7.8)), 0.0);
        // A rect inside a cell touching the peak does: the triangle rises to it.
        assert_eq!(f.max_in_rect(DVec2::new(4.2, 4.2), DVec2::new(4.3, 4.3)), 2.0);
    }

    #[test]
    fn a_levelled_pad_is_flat_inside_and_eases_out() {
        let mut f = plane(0.1, 0.0, 0.0);
        let centre = DVec2::new(1.0, 1.0);
        let level = f.mean_in_disc(centre, 1.5);
        f.level_disc(centre, 1.5, level, 2.0);
        for &(dx, dy) in &[(0.0, 0.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 1.0)] {
            let p = centre + DVec2::new(dx, dy);
            assert!((f.height(p) - level).abs() < 1e-12, "pad not flat at {p}");
        }
        // Past radius + falloff the plane is untouched.
        assert_eq!(f.height(DVec2::new(5.0, 1.0)), 0.5);
        // In the falloff it is between the pad and the original ground.
        let mid = f.height(DVec2::new(3.0, 1.0));
        assert!(mid > level && mid < 0.3, "falloff at {mid}");
    }

    #[test]
    fn a_brush_raises_or_digs_most_at_its_centre() {
        let mut f = Heightfield::from_fn(DVec2::ZERO, 0.5, (21, 21), |_| 1.0);
        let c = DVec2::new(5.0, 5.0);
        f.apply_brush(c, 2.0, -0.5);
        assert!((f.height(c) - 0.5).abs() < 1e-12, "dug a full delta at the centre");
        let near = f.height(c + DVec2::new(1.0, 0.0));
        assert!(near > 0.5 && near < 1.0);
        assert_eq!(f.height(c + DVec2::new(2.5, 0.0)), 1.0, "outside the radius untouched");
    }

    #[test]
    fn edits_bump_the_revision_and_report_what_they_touched() {
        let mut f = Heightfield::from_fn(DVec2::ZERO, 1.0, (10, 10), |_| 0.0);
        assert_eq!(f.take_dirty(), None);
        f.set(2, 3, 1.0);
        f.set(7, 1, 1.0);
        assert_eq!(f.revision(), 2);
        assert_eq!(f.take_dirty(), Some(SampleRect { min: (2, 1), max: (7, 3) }));
        assert_eq!(f.take_dirty(), None, "draining clears the record");
        // An edit that misses the grid touches nothing.
        f.set(99, 0, 1.0);
        f.apply_brush(DVec2::new(-50.0, -50.0), 1.0, 1.0);
        assert_eq!(f.take_dirty(), None);
        assert_eq!(f.revision(), 2);
    }

    #[test]
    fn sample_rects_overlap_only_when_they_share_a_sample() {
        let a = SampleRect { min: (0, 0), max: (3, 3) };
        assert!(a.overlaps(SampleRect { min: (3, 3), max: (5, 5) }));
        assert!(!a.overlaps(SampleRect { min: (4, 0), max: (5, 3) }));
    }

    #[test]
    fn chunks_cover_every_cell_once_and_share_their_edges() {
        let f = Heightfield::from_fn(DVec2::ZERO, 1.0, (10, 7), |_| 0.0);
        let chunks = f.chunks(4);
        assert_eq!(chunks.len(), 3 * 2);
        let mut cells = vec![0u32; 9 * 6];
        for c in &chunks {
            for j in c.min.1..c.max.1 {
                for i in c.min.0..c.max.0 {
                    cells[(i + j * 9) as usize] += 1;
                }
            }
        }
        assert!(cells.iter().all(|&n| n == 1), "{cells:?}");
        assert_eq!(chunks[0].max, (4, 4));
        assert_eq!(chunks[1].min, (4, 0), "neighbours share the edge column");
    }
}
