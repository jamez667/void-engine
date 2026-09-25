//! Turning "the waypoint is over there" into a force, and nothing else.
//!
//! Every function here is pure: it takes numbers and returns a force.
//! Nothing borrows a body, nothing mutates, nothing knows what a tick is.
//! That is deliberate — steering is the half of an agent that is worth
//! testing exhaustively, and a pure function is testable without building
//! a world.

use glam::DVec3;

use crate::avoid::{AvoidTuning, Obstacle};

/// Tuning for one agent's gait.
///
/// # The invariant between the radii
///
/// `goal_radius > arrive_radius`, and **both** must be comfortably larger
/// than the distance the agent covers in one tick (`speed * dt`). An
/// acceptance radius smaller than a single step lets the agent jump clean
/// over it, miss the test on both sides, and orbit the point forever.
/// At the 30 Hz headless rate a 3 m/s agent moves 0.1 m per tick, so the
/// defaults leave roughly a 3x margin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkTuning3D {
    /// Cruising speed, m/s.
    ///
    /// Bounded above by tunnelling, not by taste: `physics3d` has no
    /// continuous collision detection, so an agent that moves further in
    /// one tick than its own half-extent can step straight through a thin
    /// wall the narrowphase never sees. At 30 Hz, 3 m/s is 0.1 m/tick
    /// against a half-metre agent — a 5x margin.
    pub speed: f64,
    /// Largest force the agent may apply, in newtons.
    ///
    /// Caps acceleration, so a heavy agent starts heavily instead of
    /// teleporting to speed. It must also be large enough to **break
    /// static friction**, which is easy to get wrong by an order of
    /// magnitude.
    ///
    /// It is also bounded *above* by tipping. Both bounds, and what a
    /// value outside either one looks like, are set out on
    /// [`WalkTuning3D::for_body`] — which is how a caller should pick
    /// this number rather than choosing one by eye.
    pub max_force: f64,
    /// How hard the agent corrects toward [`WalkTuning3D::speed`], in
    /// 1/s. Effectively a proportional gain on velocity error.
    pub responsiveness: f64,
    /// Planar distance at which a waypoint counts as reached, in metres.
    pub arrive_radius: f64,
    /// Distance from the *goal* at which the agent starts slowing down.
    pub brake_radius: f64,
    /// Distance from the goal at which the agent is done and stops
    /// steering entirely.
    pub goal_radius: f64,
    /// How far above the ground under it the agent may be and still walk.
    ///
    /// An airborne agent has no traction, and a horizontal force on one
    /// is pure fantasy — it would let an agent steer itself mid-fall.
    pub ground_tolerance: f64,
    /// The steepest ground the agent is expected to climb, in degrees.
    ///
    /// Not enforced here — the caller's `TileSource` is what keeps a route
    /// off ground steeper than this. It is what [`WalkTuning3D::for_body`]
    /// sizes `max_force` for: enough to haul the agent's own weight up a
    /// slope this steep, and not so much it tips over going down one.
    pub max_slope_deg: f64,
}

/// How much of the tipping limit an agent is allowed to use.
///
/// Not 1.0: the limit is where toppling torque *equals* righting torque,
/// and a body sitting exactly there tips over on the first bump. Nine
/// tenths leaves a margin without making the agent sluggish.
pub const TIP_MARGIN: f64 = 0.9;

impl WalkTuning3D {
    /// Tuning for an agent of a given mass and shape on a floor of a
    /// given friction.
    ///
    /// Use this rather than setting `max_force` by eye. It is squeezed
    /// between two constraints that a guessed number lands outside of,
    /// and both failures look like bugs elsewhere.
    ///
    /// # The lower bound: friction
    ///
    /// An agent presses down with `m*g` and friction opposes it with up
    /// to `mu*m*g`. Below that the agent does not move **at all**.
    /// Measured with a hand-picked 60 N: an 80 kg agent on a mu = 0.6
    /// floor needed 471 N, crawled 0.2 m in fifteen seconds, and looked
    /// exactly like a broken path — while `steering_force` returned its
    /// full maximum every single tick.
    ///
    /// # The upper bound: tipping
    ///
    /// The walk force acts at the centre of mass but friction reacts at
    /// the *feet*, a half-height below, so the pair is a couple that
    /// pitches the agent forward. Gravity rights it with a lever of a
    /// half-width. So the agent stays upright only while
    /// `F * half_height < m*g * half_width`. Measured with three times
    /// the friction force — 1413 N against a 785 N limit — the agent
    /// face-planted to 26° off vertical within a second of setting off.
    ///
    /// # The window
    ///
    /// For a cube the two bounds are `mu*m*g` and `m*g`, so the whole
    /// window is a factor of `1/mu` wide and a *short, wide* agent has
    /// much more room than a tall thin one. This returns the largest
    /// force that respects the upper bound, and **clamps up** to clear
    /// the lower one if the shape leaves no room — a tall agent on a
    /// grippy floor has no feasible force, and being unable to walk is a
    /// worse failure than leaning.
    ///
    /// # On a slope
    ///
    /// Both bounds are taken at [`WalkTuning3D::max_slope_deg`], because a
    /// hill narrows the window from both sides. Going up, the agent lifts
    /// its own weight as well as beating friction, `m*g*(mu*cos + sin)`;
    /// going down, gravity already pitches it forward and the walk force
    /// adds to that, so the tipping limit falls to
    /// `m*g*(cos * half_width/half_height - sin)`. On level ground these
    /// are the two bounds above.
    pub fn for_body(mass_kg: f64, half_extents: [f64; 3], floor_friction: f64) -> Self {
        let base = Self::default();
        let weight = mass_kg * crate::physics3d::GRAVITY.z.abs();
        // The narrower horizontal axis is the one it tips over.
        let half_width = half_extents[0].abs().min(half_extents[1].abs()).max(1e-6);
        let half_height = half_extents[2].abs().max(1e-6);
        let (sin, cos) = base.max_slope_deg.to_radians().sin_cos();

        let tip_limit = weight * (cos * half_width / half_height - sin) * TIP_MARGIN;
        let to_move = weight * (floor_friction.max(0.0) * cos + sin);

        Self {
            // `max` rather than `min`: if the shape cannot support enough
            // force to move, an agent that leans is still better than one
            // that is glued down.
            max_force: tip_limit.max(to_move * 1.05),
            ..base
        }
    }
}

impl Default for WalkTuning3D {
    /// Human-scale numbers for a roughly 1 m, roughly 1 tile-per-second
    /// walker on a 2 m grid.
    ///
    /// `max_force` assumes an 80 kg cube-shaped agent on a mu = 0.6
    /// floor — see [`WalkTuning3D::for_body`], which is what a caller of
    /// any other weight or shape should use.
    fn default() -> Self {
        Self {
            speed: 3.0,
            max_force: 80.0 * 9.81 * TIP_MARGIN,
            responsiveness: 8.0,
            arrive_radius: 0.45,
            brake_radius: 1.5,
            goal_radius: 0.30,
            ground_tolerance: 1.2,
            max_slope_deg: 12.0,
        }
    }
}

/// The speed the agent wants right now.
///
/// Full cruising speed everywhere except the final approach, where it
/// tapers linearly to zero across `brake_radius`. Intermediate waypoints
/// deliberately do *not* brake: an agent that slows into every tile
/// corner shuffles rather than walks, and the corner is not a place it
/// needs to stop.
pub fn desired_speed(distance: f64, is_final: bool, tuning: WalkTuning3D) -> f64 {
    if !is_final || distance >= tuning.brake_radius || tuning.brake_radius <= 0.0 {
        return tuning.speed;
    }
    tuning.speed * (distance / tuning.brake_radius)
}

/// The horizontal force that moves an agent toward `target` this tick.
///
/// Returns exactly [`DVec3::ZERO`] when the agent is within
/// `goal_radius` of a final target. **Exactly** zero, not a small force:
/// a controller that keeps nudging near its setpoint oscillates around
/// it at the amplitude of one tick's overshoot and never settles. That
/// limit cycle is visually indistinguishable from solver jitter, and it
/// also keeps the body above the sleep threshold forever.
///
/// # Why this matches velocity rather than chasing position
///
/// The force is proportional to `desired_velocity - current_velocity`,
/// not to the offset to the target. An agent already at cruising speed
/// therefore applies almost no force, and one being shoved sideways by a
/// crate applies a *corrective* one. Pushing along the offset instead
/// accelerates without bound and overshoots every waypoint.
///
/// It is also why no friction-compensation term is needed: friction
/// shows up as velocity error like anything else, so the agent
/// automatically pushes harder on a grippy floor. A feed-forward term
/// would have to know the floor's material, which this function has no
/// business knowing.
pub fn steering_force(
    pos: DVec3,
    velocity: DVec3,
    target: DVec3,
    mass: f64,
    is_final: bool,
    tuning: WalkTuning3D,
) -> DVec3 {
    steering_force_avoiding(
        pos,
        velocity,
        target,
        mass,
        is_final,
        tuning,
        &[],
        AvoidTuning::default(),
    )
}

/// [`steering_force`], bending around what is in the way.
///
/// The same controller, with the desired velocity steered around
/// `obstacles` by [`crate::avoid::steer_around`] before the force is
/// computed. An empty slice is exactly [`steering_force`].
///
/// # Why the obstacles enter *here*
///
/// The obvious placement — steer the force this function returns — does
/// not work, and fails quietly. See the comment at the bend below: the
/// returned force is a velocity *error*, and rotating an error term
/// steers nothing once the agent is up to speed.
///
/// The obstacle positions are used in the plane only; a walker cannot act
/// on an obstacle's height, and treating the problem as 3D makes the bend
/// point at the sky whenever an obstacle's centre is slightly above the
/// agent's.
#[allow(clippy::too_many_arguments)]
pub fn steering_force_avoiding(
    pos: DVec3,
    velocity: DVec3,
    target: DVec3,
    mass: f64,
    is_final: bool,
    tuning: WalkTuning3D,
    obstacles: &[Obstacle],
    avoid: AvoidTuning,
) -> DVec3 {
    steering_force_on(pos, velocity, target, mass, is_final, tuning, obstacles, avoid, None, DVec3::Z)
}

/// [`steering_force_avoiding`], for an agent standing on ground whose up
/// is `ground_n`.
///
/// Level ground (`ground_n` = +Z) gives exactly the horizontal force the
/// other two return. On a slope three things change, and each one is the
/// ground holding the agent up at an angle:
///
/// * **The push runs along the ground.** A horizontal push on a hillside
///   partly shoves the agent into the slope, where the contact cancels
///   it, or lifts it off. The desired velocity is laid along the ground
///   with its horizontal part unchanged — the route is planned across the
///   ground, and that is the speed it was planned at.
/// * **Only the along-ground part of the velocity is an error.** The
///   agent's climb rate is the ground's doing, not the controller's.
/// * **Gravity's pull down the slope is cancelled up front.** A
///   proportional controller only pushes back once it has fallen behind,
///   so it would crawl uphill and run away downhill by `g*sin/k` — 0.2 m/s
///   on a 10° slope at the default gain. Unlike friction, this term is
///   known exactly from the ground alone, so it is fed forward rather than
///   left to the error.
#[allow(clippy::too_many_arguments)]
pub fn steering_force_on(
    pos: DVec3,
    velocity: DVec3,
    target: DVec3,
    mass: f64,
    is_final: bool,
    tuning: WalkTuning3D,
    obstacles: &[Obstacle],
    avoid: AvoidTuning,
    load: Option<Obstacle>,
    ground_n: DVec3,
) -> DVec3 {
    // Flatten first: routes are planned across the ground, so heading and
    // distance are planar, and an agent whose target is below it must not
    // try to fly down to it. The ground puts the height back below.
    let to_target = DVec3::new(target.x - pos.x, target.y - pos.y, 0.0);
    let distance = to_target.length();

    // The dead zone. Only final targets have one — stopping short of an
    // intermediate waypoint would strand the agent between tiles.
    if is_final && distance <= tuning.goal_radius {
        return DVec3::ZERO;
    }
    if distance <= 0.0 {
        return DVec3::ZERO;
    }

    let mut heading = to_target / distance;

    // Bend the **desired velocity**, not the force.
    //
    // This is the whole reason avoidance lives inside this function
    // rather than wrapping its result. The force below is
    // `(desired - actual) * k * m`, so an agent already at cruising
    // speed applies almost nothing — and the direction of that small
    // residual is dominated by whatever velocity error it happens to
    // have, not by where it wants to go. Rotating it steers nothing.
    // Measured, bending the output instead: an agent walking at a crate
    // dead ahead deviated by 13 mm over a 12 m walk and drove straight
    // through it.
    //
    // Bending the setpoint works because everything downstream is a
    // controller chasing it: the agent now *wants* to be moving past the
    // obstacle, and the existing velocity-matching term does the work.
    if !obstacles.is_empty() {
        if let Some(dir) = crate::avoid::steer_around(
            DVec3::new(pos.x, pos.y, 0.0),
            heading,
            obstacles,
            avoid,
        ) {
            heading = DVec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
            if heading == DVec3::ZERO {
                heading = to_target / distance;
            }
        }
        // Then again from the load, if one is held out ahead. The body's
        // bend already avoids what the body would hit; this bends it
        // further for what the *load* would hit, which the body passes
        // wide of — a crate a metre ahead of the machine and off to one
        // side is invisible to a disc round the machine.
        if let Some(load) = load {
            let from_load = AvoidTuning { self_radius: load.radius, ..avoid };
            if let Some(dir) = crate::avoid::steer_around(
                DVec3::new(load.pos.x, load.pos.y, 0.0),
                heading,
                obstacles,
                from_load,
            ) {
                let bent = DVec3::new(dir.x, dir.y, 0.0).normalize_or_zero();
                if bent != DVec3::ZERO {
                    heading = bent;
                }
            }
        }
    }

    let n = ground_n.try_normalize().filter(|n| n.z > 1e-6).unwrap_or(DVec3::Z);
    let desired = along_ground(heading * desired_speed(distance, is_final, tuning), n);
    let along_velocity = velocity - n * n.dot(velocity);

    // F = m*a, with a = k * (v_wanted - v_actual). Scaling by mass is
    // what makes `responsiveness` mean the same thing for a 10 kg agent
    // and a 100 kg one.
    let mut force = (desired - along_velocity) * tuning.responsiveness * mass;

    // Hold the agent against the slope's pull. Zero on level ground,
    // where gravity is all normal to the ground.
    let g = crate::physics3d::GRAVITY;
    force -= (g - n * n.dot(g)) * mass;

    // Clamp the *vector*, never per-axis: clamping each axis separately
    // lets a diagonal push exceed a cardinal one by root two, which is
    // the same bug `walk.rs` normalises away for its input directions.
    clamp_length(force, tuning.max_force)
}

/// A horizontal velocity, tilted onto ground whose up is `n` so that
/// moving along it neither digs in nor lifts off. The horizontal part is
/// kept exactly.
pub fn along_ground(v: DVec3, n: DVec3) -> DVec3 {
    if n.z <= 1e-6 {
        return DVec3::new(v.x, v.y, 0.0);
    }
    DVec3::new(v.x, v.y, -(n.x * v.x + n.y * v.y) / n.z)
}

/// Shorten `v` to at most `max`, leaving its direction alone.
fn clamp_length(v: DVec3, max: f64) -> DVec3 {
    let len = v.length();
    if len > max && len > 0.0 {
        v / len * max
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tuning() -> WalkTuning3D {
        WalkTuning3D::default()
    }

    /// The basic job.
    #[test]
    fn an_agent_at_rest_is_pushed_toward_its_target() {
        let f = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(10.0, 0.0, 0.0),
            1.0,
            false,
            tuning(),
        );
        assert!(f.x > 0.0, "should push toward +X, got {f:?}");
        assert_eq!(f.y, 0.0);
    }

    /// An agent already travelling at cruising speed has nothing to
    /// correct. Without the velocity term the force stays at maximum
    /// forever and the agent accelerates without bound.
    #[test]
    fn an_agent_at_cruising_speed_applies_almost_no_force() {
        let t = tuning();
        let cruising = DVec3::new(t.speed, 0.0, 0.0);
        let f = steering_force(
            DVec3::ZERO,
            cruising,
            DVec3::new(100.0, 0.0, 0.0),
            1.0,
            false,
            t,
        );
        assert!(
            f.length() < 1e-9,
            "a correctly-moving agent should coast, got {f:?}",
        );
    }

    /// An agent shoved sideways corrects back, which is what makes it
    /// robust to being hit by a crate.
    #[test]
    fn a_sideways_shove_produces_a_corrective_force() {
        let f = steering_force(
            DVec3::ZERO,
            DVec3::new(0.0, 2.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
            1.0,
            false,
            tuning(),
        );
        assert!(f.y < 0.0, "should push back against the sideways drift, got {f:?}");
    }

    /// However far the target, the force is bounded — otherwise a distant
    /// goal launches the agent.
    #[test]
    fn the_force_is_capped_however_far_away_the_target_is() {
        let t = tuning();
        for distance in [10.0, 1_000.0, 10_000.0] {
            let f = steering_force(
                DVec3::ZERO,
                DVec3::ZERO,
                DVec3::new(distance, 0.0, 0.0),
                80.0,
                false,
                t,
            );
            assert!(
                f.length() <= t.max_force + 1e-9,
                "force {} exceeded the cap at distance {distance}",
                f.length(),
            );
        }
    }

    /// The clamp must shorten the vector, not each axis. Per-axis
    /// clamping would let a diagonal push be root-two faster than a
    /// cardinal one.
    #[test]
    fn a_diagonal_push_is_no_stronger_than_a_cardinal_one() {
        let t = tuning();
        let cardinal = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(500.0, 0.0, 0.0),
            80.0,
            false,
            t,
        );
        let diagonal = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(500.0, 500.0, 0.0),
            80.0,
            false,
            t,
        );
        assert!(
            (diagonal.length() - cardinal.length()).abs() < 1e-9,
            "diagonal {} vs cardinal {}",
            diagonal.length(),
            cardinal.length(),
        );
    }

    /// A walk force is never vertical. Without flattening, an agent whose
    /// goal is below it tries to fly.
    #[test]
    fn the_force_is_purely_horizontal() {
        let f = steering_force(
            DVec3::ZERO,
            DVec3::new(0.0, 0.0, -9.0),
            DVec3::new(10.0, 0.0, -50.0),
            1.0,
            false,
            tuning(),
        );
        assert_eq!(f.z, 0.0, "a walk force must have no vertical part, got {f:?}");
    }

    /// Exactly zero inside the goal radius. A scaled-down force here
    /// would oscillate around the goal forever and keep the body awake.
    #[test]
    fn an_agent_inside_the_goal_radius_applies_exactly_zero_force() {
        let t = tuning();
        let f = steering_force(
            DVec3::ZERO,
            DVec3::new(0.2, 0.0, 0.0),
            DVec3::new(t.goal_radius * 0.5, 0.0, 0.0),
            80.0,
            true,
            t,
        );
        assert_eq!(f, DVec3::ZERO, "the dead zone must be exactly zero");
    }

    /// The dead zone is for goals only. Stopping short of an intermediate
    /// waypoint would strand the agent between tiles.
    #[test]
    fn there_is_no_dead_zone_at_an_intermediate_waypoint() {
        let t = tuning();
        let f = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(t.goal_radius * 0.5, 0.0, 0.0),
            80.0,
            false,
            t,
        );
        assert!(f.length() > 0.0, "an intermediate waypoint should still pull");
    }

    /// Braking applies to the final approach only.
    #[test]
    fn the_agent_slows_only_on_the_final_leg() {
        let t = tuning();
        let near = t.brake_radius * 0.25;
        assert_eq!(
            desired_speed(near, false, t),
            t.speed,
            "an intermediate waypoint should not slow the agent",
        );
        assert!(
            desired_speed(near, true, t) < t.speed,
            "the final approach should slow down",
        );
    }

    /// Braking tapers to zero at the goal rather than stopping dead.
    #[test]
    fn the_braking_taper_reaches_zero_at_the_goal() {
        let t = tuning();
        assert_eq!(desired_speed(0.0, true, t), 0.0);
        assert!(desired_speed(t.brake_radius, true, t) >= t.speed - 1e-9);
    }

    /// `responsiveness` must mean the same thing whatever the agent
    /// weighs, which is what scaling by mass buys.
    #[test]
    fn the_force_scales_with_mass_so_acceleration_does_not() {
        let t = WalkTuning3D { max_force: f64::MAX, ..tuning() };
        let light = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(10.0, 0.0, 0.0),
            10.0,
            false,
            t,
        );
        let heavy = steering_force(
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(10.0, 0.0, 0.0),
            100.0,
            false,
            t,
        );
        // Ten times the mass, ten times the force: the same acceleration.
        assert!(
            (heavy.length() / light.length() - 10.0).abs() < 1e-9,
            "force should scale linearly with mass",
        );
    }

    /// Up a 10 degree slope, as the ground's unit normal.
    fn slope_n() -> DVec3 {
        DVec3::new(-10f64.to_radians().tan(), 0.0, 1.0).normalize()
    }

    fn on(n: DVec3, target: DVec3, velocity: DVec3) -> DVec3 {
        let t = WalkTuning3D { max_force: f64::MAX, ..tuning() };
        steering_force_on(DVec3::ZERO, velocity, target, 80.0, false, t, &[], AvoidTuning::default(), None, n)
    }

    /// Level ground is the old answer exactly, not approximately: every
    /// existing agent behaves as it did before slopes existed.
    #[test]
    fn level_ground_steers_exactly_as_before() {
        let t = tuning();
        for (target, vel) in [
            (DVec3::new(10.0, 3.0, -2.0), DVec3::new(0.5, -0.2, 0.3)),
            (DVec3::new(-4.0, 0.0, 5.0), DVec3::ZERO),
        ] {
            let old = steering_force(DVec3::ZERO, vel, target, 80.0, false, t);
            let new = steering_force_on(DVec3::ZERO, vel, target, 80.0, false, t, &[], AvoidTuning::default(), None, DVec3::Z);
            assert_eq!(old, new);
        }
    }

    /// On a slope the push runs along the ground, never into or out of it.
    #[test]
    fn on_a_slope_the_force_runs_along_the_ground() {
        let n = slope_n();
        for target in [DVec3::new(10.0, 0.0, 0.0), DVec3::new(-10.0, 0.0, 0.0), DVec3::new(3.0, 8.0, 0.0)] {
            for vel in [DVec3::ZERO, DVec3::new(1.0, 0.0, 0.18), DVec3::new(0.0, -2.0, 0.0)] {
                let f = on(n, target, vel);
                assert!(f.dot(n).abs() < 1e-9 * f.length().max(1.0), "{f:?} pushes into the ground");
            }
        }
    }

    /// An agent already at speed up a hill still pushes: it has to hold
    /// its own weight against the slope. The same agent at speed on the
    /// flat coasts.
    #[test]
    fn at_speed_uphill_the_agent_holds_itself_against_the_slope() {
        let n = slope_n();
        let t = tuning();
        let cruising_up = along_ground(DVec3::new(t.speed, 0.0, 0.0), n);
        let f = on(n, DVec3::new(50.0, 0.0, 0.0), cruising_up);
        let pull = 80.0 * 9.81 * 10f64.to_radians().sin();
        assert!((f.length() - pull).abs() < 1e-6, "pushing {:.1} N against a {pull:.1} N pull", f.length());
        assert!(f.x > 0.0 && f.z > 0.0, "should push up the hill, got {f:?}");
        let flat = on(DVec3::Z, DVec3::new(50.0, 0.0, 0.0), DVec3::new(t.speed, 0.0, 0.0));
        assert!(flat.length() < 1e-9);
    }

    /// The force window is sized for the steepest slope expected: enough
    /// to haul the agent up it, not so much it tips going down.
    #[test]
    fn for_body_can_climb_its_max_slope() {
        let (m, mu) = (80.0, 0.7);
        let t = WalkTuning3D::for_body(m, [0.5, 0.5, 0.35], mu);
        let (sin, cos) = t.max_slope_deg.to_radians().sin_cos();
        let needed = m * 9.81 * (mu * cos + sin);
        let tip = m * 9.81 * (cos * 0.5 / 0.35 - sin);
        assert!(t.max_force > needed, "{} N cannot climb, needs {needed:.0}", t.max_force);
        assert!(t.max_force < tip, "{} N tips going downhill at {tip:.0}", t.max_force);
    }

    /// A crate the body would pass but its load would hit must still bend
    /// the walk: the load is held a metre out ahead, off the body's disc.
    #[test]
    fn a_held_load_is_steered_clear_as_well_as_the_body() {
        let t = WalkTuning3D { max_force: f64::MAX, ..tuning() };
        let avoid = AvoidTuning::for_speed(0.7, 0.7, 0.8);
        // Walking along +x. An obstacle 2.2 m ahead and 1.6 m to the left:
        // clear of the body's path, but square in the path of a load held
        // 1.3 m out to the front-left.
        let obstacles = [Obstacle::new(DVec3::new(2.2, 1.6, 0.0), 0.7)];
        let target = DVec3::new(20.0, 0.0, 0.0);
        let v = DVec3::new(3.0, 0.0, 0.0);
        let bare = steering_force_on(DVec3::ZERO, v, target, 80.0, false, t, &obstacles, avoid, None, DVec3::Z);
        let load = Obstacle::new(DVec3::new(1.0, 0.9, 0.0), 0.7);
        let laden = steering_force_on(DVec3::ZERO, v, target, 80.0, false, t, &obstacles, avoid, Some(load), DVec3::Z);
        assert!(
            laden.y < bare.y - 1e-6,
            "the load was not steered away from the crate: bare {bare:?}, laden {laden:?}",
        );
    }
}
