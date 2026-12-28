//! Bounding-sphere culling against a view volume (feature `render3d`).
//!
//! Every queued mesh used to be drawn by both the shadow pass and the main
//! pass, wherever it was. A city of a few hundred tiles paid for all of
//! them twice a frame, though the camera saw a fraction and the shadow map
//! covers a few tens of metres. Each mesh now carries a sphere round its
//! vertices, and a draw is skipped in a pass whose volume misses it.
//!
//! Both tests are exact about what they drop: a sphere wholly outside one
//! plane of the volume can put nothing on screen (or in the shadow map),
//! since the GPU would clip every triangle of it anyway.

use glam::{Mat4, Vec3, Vec4};

/// The sphere round a mesh's vertices, in its own space.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bounds {
    pub centre: Vec3,
    pub radius: f32,
}

impl Bounds {
    /// Round `points`: centred on their box, out to the furthest.
    pub fn of(points: impl Iterator<Item = Vec3> + Clone) -> Self {
        let (lo, hi) = points.clone().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), p| (lo.min(p), hi.max(p)));
        let centre = (lo + hi) * 0.5;
        let radius = points.map(|p| p.distance(centre)).fold(0.0, f32::max);
        Bounds { centre, radius }
    }

    /// The same sphere after `model`: moved, and grown by its largest
    /// scale so a stretched mesh stays inside.
    pub fn transformed(&self, model: &Mat4) -> Self {
        let scale = model.x_axis.truncate().length().max(model.y_axis.truncate().length()).max(model.z_axis.truncate().length());
        Bounds { centre: model.transform_point3(self.centre), radius: self.radius * scale }
    }
}

/// The six planes of a `view_proj`'s volume, facing in, for WebGPU's 0..1
/// depth.
pub struct Frustum([Vec4; 6]);

impl Frustum {
    pub fn new(view_proj: &Mat4) -> Self {
        let (r0, r1, r2, r3) = (view_proj.row(0), view_proj.row(1), view_proj.row(2), view_proj.row(3));
        let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2].map(|p| p / p.truncate().length().max(f32::MIN_POSITIVE));
        Frustum(planes)
    }

    /// Whether any of the sphere may be inside.
    pub fn sees(&self, b: &Bounds) -> bool {
        self.0.iter().all(|p| p.truncate().dot(b.centre) + p.w > -b.radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(x: f32, y: f32, z: f32, radius: f32) -> Bounds {
        Bounds { centre: Vec3::new(x, y, z), radius }
    }

    /// A camera at the origin looking along +Y, Z up, 1..100 deep.
    fn camera() -> Frustum {
        let view = Mat4::look_at_rh(Vec3::ZERO, Vec3::Y, Vec3::Z);
        Frustum::new(&(Mat4::perspective_rh(1.0, 1.0, 1.0, 100.0) * view))
    }

    #[test]
    fn sees_what_is_ahead_and_not_behind_beside_or_past_far() {
        let f = camera();
        assert!(f.sees(&ball(0.0, 10.0, 0.0, 1.0)));
        assert!(!f.sees(&ball(0.0, -10.0, 0.0, 1.0)), "behind");
        assert!(!f.sees(&ball(50.0, 10.0, 0.0, 1.0)), "off to the side");
        assert!(!f.sees(&ball(0.0, 150.0, 0.0, 1.0)), "past the far plane");
    }

    #[test]
    fn a_sphere_poking_in_counts() {
        // Its centre is behind, but it reaches past the eye into view.
        assert!(camera().sees(&ball(0.0, -5.0, 0.0, 20.0)));
        // Off the side by its centre, but wide enough to reach in.
        assert!(camera().sees(&ball(50.0, 10.0, 0.0, 50.0)));
    }

    #[test]
    fn an_orthographic_box_bounds_both_ways() {
        let f = Frustum::new(&crate::renderer::shadow3d::light_view_proj(Vec3::new(0.3, 0.2, 1.0), Vec3::ZERO, 30.0));
        assert!(f.sees(&ball(10.0, 10.0, 0.0, 1.0)));
        assert!(!f.sees(&ball(200.0, 0.0, 0.0, 10.0)));
        assert!(!f.sees(&ball(0.0, -200.0, 0.0, 10.0)));
    }

    #[test]
    fn bounds_follow_the_model() {
        let b = Bounds::of([Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)].into_iter());
        assert_eq!(b, ball(1.0, 0.0, 0.0, 1.0));
        let moved = b.transformed(&(Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)) * Mat4::from_scale(Vec3::new(1.0, 3.0, 1.0))));
        assert_eq!(moved, ball(1.0, 5.0, 0.0, 3.0));
    }
}
