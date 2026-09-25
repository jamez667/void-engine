//! A box on a heightfield, through the whole physics loop.
//!
//! The narrowphase tests beside `obb_vs_heightfield` check the contact
//! points it hands back; none of them runs the solver. What a game needs is
//! the loop's answer: a crate set down on a hill it can grip must stop and
//! *sleep* there, and one on a hill it cannot grip must slide. Both
//! depend on the per-point normals, the tolerance that keeps the point set
//! steady, and the solver's friction cone all agreeing, which only the
//! loop shows.

use glam::{DVec2, DVec3, Quat};
use void_engine::collision::narrow3d::obb_vs_heightfield;
use void_engine::components::{Transform3D, Velocity3D};
use void_engine::physics3d::{self, BodyRef, Contact, ContactCache, Material3D, RigidBody};
use void_engine::terrain::Heightfield;

const DT: f32 = 1.0 / 60.0;
const HALF: [f32; 3] = [0.5, 0.5, 0.5];

/// A plane rising along +x at `deg`, and the crate seated on it.
struct Scene {
    ground: Heightfield,
    bodies: Vec<RigidBody>,
    transforms: Vec<Transform3D>,
    velocities: Vec<Velocity3D>,
    cache: ContactCache,
}

impl Scene {
    fn slope(deg: f64, crate_friction: f32) -> Self {
        let t = deg.to_radians().tan();
        let ground = Heightfield::from_fn(DVec2::splat(-10.0), 0.5, (41, 41), |p| p.x * t);
        let n = DVec3::new(-t, 0.0, 1.0).normalize();
        let terrain = RigidBody::static_body().with_material(Material3D { restitution: 0.1, friction: 0.7 });
        let crate_ = RigidBody::box3d(1.0, HALF)
            .with_material(Material3D { restitution: 0.15, friction: crate_friction });
        Self {
            ground,
            bodies: vec![terrain, crate_],
            transforms: vec![
                Transform3D::at(DVec3::ZERO),
                Transform3D {
                    // Resting on the slope, a hair clear of it.
                    pos: n * 0.502,
                    rot: Quat::from_rotation_y(-(deg as f32).to_radians()),
                },
            ],
            velocities: vec![Velocity3D::default(); 2],
            cache: ContactCache::default(),
        }
    }

    fn tick(&mut self) {
        let mut refs: Vec<BodyRef<'_>> = self
            .bodies
            .iter_mut()
            .zip(self.transforms.iter_mut())
            .zip(self.velocities.iter_mut())
            .map(|((body, transform), velocity)| BodyRef { body, transform, velocity })
            .collect();
        physics3d::step(&mut refs, physics3d::GRAVITY, DT);

        // The crate is A, the ground B: normals point up out of the ground.
        let t = &refs[1].transform;
        let half = HALF.map(|h| h as f64);
        let contacts: Vec<Contact> = obb_vs_heightfield(t.pos, half, t.rot, &self.ground)
            .into_iter()
            .map(|c| Contact { a: 1, b: 0, normal: c.normal, penetration: c.depth, point: c.point })
            .collect();

        physics3d::solver::solve_warm(&mut refs, &contacts, DT as f64, &mut self.cache);
        physics3d::update_sleep_all(&mut refs, DT);
    }

    fn crate_pos(&self) -> DVec3 {
        self.transforms[1].pos
    }
}

/// Cardboard on a gentle hill: friction far exceeds the 0.18 the slope
/// asks for, so the crate must stay put and go to sleep.
#[test]
fn a_crate_on_a_gentle_slope_settles_and_sleeps() {
    let mut s = Scene::slope(10.0, 0.8);
    let start = s.crate_pos();
    let mut slept_at = None;
    for tick in 0..600 {
        s.tick();
        if s.bodies[1].sleeping && slept_at.is_none() {
            slept_at = Some(tick);
        }
    }
    let end = s.crate_pos();
    let drift = DVec2::new(end.x - start.x, end.y - start.y).length();
    assert!(slept_at.is_some(), "the crate never slept; drifted {drift:.4} m, still at {end:?}");
    assert!(drift < 0.02, "the crate crept {drift:.4} m down a slope it can grip");
    // Seated on the surface, not sunk into it.
    let gap = end.z - s.ground.height(DVec2::new(end.x, end.y));
    let seated = 0.5 / 10f64.to_radians().cos();
    assert!((gap - seated).abs() < 0.02, "centre sits {gap:.4} m above the ground, want ~{seated:.4}");
}

/// Ice on a steep hill: the slope asks for friction of 1.0 and the pair
/// has 0.17, so the crate must slide downhill (toward -x) and keep going.
#[test]
fn a_crate_on_a_steep_slippery_slope_slides_down_it() {
    let mut s = Scene::slope(45.0, 0.04);
    let start = s.crate_pos();
    for _ in 0..60 {
        s.tick();
    }
    let end = s.crate_pos();
    assert!(!s.bodies[1].sleeping, "a sliding crate cannot be asleep");
    assert!(end.x < start.x - 0.5, "the crate did not slide downhill: {start:?} -> {end:?}");
    // Down the slope, not through it.
    let gap = end.z - s.ground.height(DVec2::new(end.x, end.y));
    assert!(gap > 0.3, "the crate sank into the slope: centre {gap:.4} m above it");
}
