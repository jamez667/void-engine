//! Stacking crates: the layer that decides *where* a walking agent
//! should be, and what to do when it gets there.
//!
//! [`super::drive_agent`] answers "walk to that point". This answers
//! "which point, and why" — fetch a crate, carry it, put it on the pile.
//! The task executes one [`super::jobs::Job`] at a time, handed out by a
//! [`super::jobs::JobBoard`], and never finishes: when the board has
//! nothing for it the task idles on [`StackAction::NoJob`] and re-polls
//! next tick, so a crate that appears later or a spot that empties out
//! is picked up without anyone restarting it.
//!
//! # The carry is not simulated, and that is deliberate
//!
//! A carried crate becomes [`crate::physics3d::BodyKind::Kinematic`] and
//! is written to a pose in front of the agent every tick. It therefore
//! exerts **no weight on the agent at all**: a kinematic body has zero
//! inverse mass, contributes nothing to the agent's inertia tensor, and
//! the solver treats it as immovable.
//!
//! That is worth saying plainly, because it is why an agent half a metre
//! tall can carry a crate two metres over its head without toppling. The
//! physical alternative — a real constraint between the two bodies —
//! would need a joint solver this engine does not have, and would put the
//! carried mass on the far side of the tipping limit
//! [`super::WalkTuning3D::for_body`] derives. Carrying is a game
//! mechanic here, not a physics one.
//!
//! What is *still* simulated: the agent walking, every crate it bumps on
//! the way, and the crate it releases from the moment it lets go.
//!
//! # This module does not touch the world
//!
//! [`drive_stacker`] returns a [`StackAction`] describing what it wants
//! done rather than doing it, and takes `&Transform3D` rather than
//! `&mut`. Same reason [`super::drive_agent`] does: an AI that can place
//! bodies teleports them through walls. The one transform that must move
//! — the carried crate's — is handed back as a [`CarryPose`] so applying
//! it is an explicit, greppable act in the caller rather than a hidden
//! side effect here.
//!
//! # The clamp
//!
//! The machine carries with a **side clamp**: two arms reaching forward
//! from a carriage on the mast, which open wider than a crate, close on
//! its two side faces at mid-height, and lift it. It used to be a
//! forklift, and forks fit uneven ground badly — a tine has to get
//! *under* the box, so its height is tied to the ground, and an uphill
//! approach drives the tips into the hill. A clamp grips the box where
//! the box is.
//!
//! One cycle: stop by the crate, square up with the arms open
//! ([`StackState::Engaging`]), drive the arms either side of it
//! ([`StackState::Inserting`]), close them ([`StackState::Gripping`]),
//! lift a little, haul, stop short of the stack, raise, line the load up
//! over it, lower it until it is resting on the stack
//! ([`StackState::Placing`]), open ([`StackState::Releasing`]) and back
//! straight out ([`StackState::Withdrawing`]).
//!
//! # Known gaps in the cycle
//!
//! The mast works: a crate is driven to, lifted, hauled and set down,
//! and the worst single-tick movement of a crate fell from 3.63 m to
//! 0.26 m when the teleporting pickup was replaced by it. One thing is
//! still wrong:
//!
//! * **The agent barges its own pile.** Driving up to a tower means the
//!   site tile cannot stay blocked during the final approach, and nothing
//!   yet keeps the chassis off the stack it is placing onto — so the
//!   tower gets nudged. The likely fix is to keep the ring blocked for
//!   the *body* and let only the arms overhang, which means deriving the
//!   approach goal from the chassis footprint rather than from the load.

use std::collections::{HashMap, HashSet};

use glam::{DVec2, DVec3, Quat};

use crate::avoid::Obstacle;
use crate::components::Transform3D;
use crate::pathfind::TileSource;
use crate::terrain::Heightfield;

use super::agent::{Agent3D, AgentState};
use super::jobs::{Job, JobBoard, SpotId};
use super::nav::NavPlane;
use super::steer::{along_ground, WalkTuning3D};

/// A handle to one crate in the caller's world.
///
/// **Not an index.** The task holds a reference to a crate across
/// hundreds of ticks, which is exactly the span over which a caller might
/// despawn something and reindex its storage. `examples/crates3d` gets
/// away with slot index == body index only because it never removes a
/// body, and says so in its own comment; the contract here is that ids
/// are stable and indices are not.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CrateId(pub u32);

/// One candidate crate, as the caller sees it this tick.
///
/// A snapshot by value, so the task never borrows the caller's world and
/// stays testable without one.
#[derive(Clone, Copy, Debug)]
pub struct CrateInfo {
    pub id: CrateId,
    pub pos: DVec3,
    /// Which way the crate is facing.
    ///
    /// Without this the task cannot know which way the box points,
    /// so it squares up to the **world** axes instead — and the crate
    /// then snapped to the mast the instant it became cargo, which is
    /// a box magically straightening itself as it is picked up. A
    /// machine lines up with the load, not with north.
    pub rot: Quat,
    pub half_extents: [f64; 3],
    /// Something else owns this crate — a player is holding it, another
    /// agent is carrying it. The task must not steal it.
    pub carried_by_other: bool,
    /// Asleep, per [`crate::physics3d::RigidBody::sleeping`].
    pub sleeping: bool,
}

impl CrateInfo {
    /// Full height of this crate, which is what one stack layer adds.
    pub fn layer_height(&self) -> f64 {
        self.half_extents[2].abs() * 2.0
    }
}

/// What the stacker is doing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum StackState {
    /// Nothing chosen, nothing held.
    #[default]
    Idle,
    /// Walking to a crate.
    Fetching,
    /// Stopped at the crate, bringing the clamp to its mid-height with
    /// the arms open, and turning square to it.
    ///
    /// This is where the *stop* happens, and the stop is most of what
    /// makes a pickup read as a pickup rather than as a cut. The machine
    /// is a standoff back from the crate here, arm tips clear of it —
    /// step 1 of the pickup, "line up but not touching".
    Engaging,
    /// Driving straight in, the open arms passing either side of the
    /// crate.
    ///
    /// Step 2. The crate does not move: the machine does. This is a creep
    /// along the facing rather than a walk, because the walker stops
    /// within `goal_radius` of a goal on whichever side it approached
    /// from, and putting a crate between two arms needs a tolerance an
    /// order of magnitude tighter than that.
    Inserting,
    /// Standing still, closing the arms on the crate's sides.
    ///
    /// The crate is cargo from the moment the arms start closing, and the
    /// pads push it centred and square between them as they close.
    Gripping,
    /// Setting the load down on the stack.
    ///
    /// Steps 6 and 7: the mast goes to the layer height plus a clearance,
    /// then lowers until the crate is resting on the stack — its bottom
    /// face a hair above the measured top — and lets go there, so it is
    /// *placed* rather than dropped.
    Placing,
    /// Standing still, opening the arms off a crate just set down.
    Releasing,
    /// Stopped short of the stack, creeping square onto the column.
    ///
    /// Step 5. The haul stops a standoff back — far enough that neither
    /// the arms nor the load are over the pile — and this lines the
    /// cargo up with the column before any of it is lifted. Raising while
    /// already on top of the stack is how a machine knocks it over.
    Lining,
    /// Backing straight out until the arm tips are clear of what was just
    /// set down.
    ///
    /// Step 8, and it is not cosmetic: turning away with the arms still
    /// either side of the stack sweeps them through it. The reverse is
    /// along the facing for the same reason the insertion is.
    Withdrawing,
    /// Crate gripped, raising it a little off the ground to travel.
    Lifting,
    /// Walking to the stack with a crate.
    Hauling,
    /// Stopped at the stack, raising the load above the layer's height.
    ///
    /// The descent onto the stack is [`StackState::Placing`]'s, once the
    /// load is lined up over it.
    Raising,
    /// Waiting for the crate just released to come to rest.
    ///
    /// Returns to [`StackState::Idle`] once it has, or on timeout — never
    /// terminal, so the task is ready to poll the board for the next job.
    Settling,
    /// Supervised, and something went wrong: holding still, and holding
    /// the load if it has one, until the supervisor has dealt with it and
    /// calls [`resume_stacker`]. See [`StackTask::supervised`].
    Stalled,
}

/// What went wrong, reported for a supervisor to act on. See
/// [`StackTask::trouble`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// A turn would swing the arms or the load into this crate, so the
    /// facing is being held where it is.
    TurnBlocked(CrateId),
    /// The walker has stopped getting anywhere, or a close manoeuvre ran
    /// out of time.
    Stuck,
    /// It would have let its load go where it stands.
    WouldDrop,
    /// Crates are waiting to be stacked, but none can be picked up: every
    /// side of each is crowded by something else. The nearest.
    NoPickable(CrateId),
}

/// What the task wants the caller to do to the world this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StackAction {
    /// Nothing.
    None,
    /// Make this crate kinematic **where it lies** — do not move it. Zero
    /// its velocity, wake it; see [`StackTuning`] for why both.
    ///
    /// No pose: the crate goes kinematic exactly where the solver last
    /// left it, and nothing moves it this tick. The carry offset recorded
    /// in `task.carry` is relative to wherever that is, so it is honest
    /// by construction rather than by writing a pose that happens to
    /// match. The caller also stops the machine dead — the pickup is the
    /// moment the load's actual position becomes load-bearing, and a
    /// machine still coasting on leftover creep velocity would carry the
    /// crate out from under itself before the next tick's carried pose is
    /// even written.
    Pickup { id: CrateId },
    /// Make it dynamic again at `pose` with this velocity and no spin,
    /// and **wake it**.
    Release { id: CrateId, pose: CarryPose, velocity: DVec3 },
    /// Drive the machine **along its own facing** at `speed`, this tick.
    ///
    /// Negative is reverse. The velocity is a world-space vector — these
    /// machines have omni wheels, so translation and heading are
    /// independent and a "speed along the facing" is really just
    /// `facing * speed` computed by the caller before this is built.
    ///
    /// A *velocity* request, not a force: the creep's whole point is a
    /// bounded, predictable approach, and a force would have the mass and
    /// the floor friction between the request and the result. The caller
    /// sets the body's planar velocity and leaves `z` to gravity.
    ///
    /// This is deliberately not routed through [`super::drive_agent`].
    /// That walks tiles and stops within `goal_radius`, which is 0.30 m
    /// and on whichever side it approached from — an order of magnitude
    /// coarser than putting a crate between two arms needs.
    Creep { velocity: DVec3 },
    /// Nothing to do this tick: no spot with room has a loose crate to
    /// fill it. Not an error — ask again next tick; a crate may appear or
    /// a stack may fall.
    NoJob,
}

/// Where a carried crate goes this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarryPose {
    pub pos: DVec3,
    pub rot: Quat,
}

/// The numbers, all derived from the bodies involved rather than chosen.
#[derive(Clone, Copy, Debug)]
pub struct StackTuning {
    /// The tallest any spot may be stacked. Sets the haul height
    /// (`carry_up`) and the lift timeout; the board's capacities must not
    /// exceed it.
    pub max_layers: u32,
    /// Planar distance at which a crate can be picked up.
    pub pickup_reach: f64,
    /// Planar distance from the stack column at which a crate is placed.
    pub place_reach: f64,
    /// How far in front of the agent's centre the crate rides.
    pub carry_forward: f64,
    /// How far above the mast base the grip — the load's centre —
    /// travels while hauling.
    ///
    /// A height in the world, not an offset from the agent. An offset
    /// makes the cargo's height depend on where the solver happens to
    /// have left the body this tick, so a crate two metres overhead
    /// jitters with every contact under the wheels.
    pub carry_up: f64,
    /// How fast the mast travels, in metres per second.
    ///
    /// One crate height per second. Expressed against the crate rather
    /// than as a bare number because what matters is how long the cargo
    /// takes to cross its own size: faster than that and consecutive
    /// frames show it in places that do not overlap, which is what a
    /// teleport looks like even when the motion is continuous.
    ///
    /// Twice a real forklift's ~0.5 m/s, and that is deliberate. At
    /// 0.5 m/s the three-layer build spends 6.2 seconds with the agent
    /// standing still watching its own mast, which is most of the
    /// `--verify` budget and most of a viewer's patience.
    ///
    /// Tried at 2.0 (twice), both failed: `[1, 2, 1, 0]` against
    /// `[2, 2, 1, 0]` both times, one run stuck in `Engaging` and one in
    /// `Fetching` when the frame budget ran out. Retried again after the
    /// live-block retargeting landed (a layer-1 Raising dropped from
    /// ~62 ticks to ~31, confirming the rate change itself works) and it
    /// still failed the same way both times, so the bottleneck is
    /// elsewhere in the cycle, not the mast. Reverted to the original
    /// rate.
    pub lift_rate: f64,
    /// Height of the grip when parked, above the mast base: a crate's
    /// own mid-height, so parked arms are already at the height they
    /// meet a crate on the ground at, and clear of the ground.
    pub clamp_rest_height: f64,
    /// Gap between the pads when closed on a crate: its width.
    pub grip_width: f64,
    /// Gap between the pads when open: the crate's width plus
    /// [`ARM_CLEARANCE`] each side, so the arms pass either side of it
    /// with room for the few centimetres the lateral correction leaves.
    pub open_width: f64,
    /// How fast the arms open and close, in metres of gap per second.
    pub clamp_rate: f64,
    /// How long one mast move may take before the crate is given up on.
    ///
    /// Three times the longest legitimate move, so a mast merely slowed
    /// is not mistaken for one that has hung. It exists to catch a NaN
    /// target or a zero rate, not to police pace.
    pub lift_timeout: f32,
    /// How far above the measured top of what is below a crate's bottom
    /// face is when the clamp lets go.
    ///
    /// A hair: the clamp lowers the load until it is resting on the stack
    /// and only then opens, so the crate is *set down*, not dropped. Not
    /// zero, because a crate released overlapping what it lands on gets
    /// shoved out by the solver; half its penetration slop, so the fall
    /// is a couple of millimetres and far under
    /// [`crate::physics3d::solver::RESTITUTION_THRESHOLD`].
    pub set_down_gap: f64,
    /// How far off the column a crate may settle and still count.
    pub settle_xy_tolerance: f64,
    /// How far off nominal height a settled layer may be.
    pub settle_z_tolerance: f64,
    /// How long to wait for a released crate before giving up on it.
    pub settle_timeout: f32,
    /// How far the agent may lean before a carried crate is dropped.
    pub max_carry_tilt_deg: f64,
    /// How long an abandoned crate is ignored for.
    pub blacklist_time: f32,
    /// How long a spot the machine could not get to is passed over.
    ///
    /// Something is in the way — a crate dropped on it, or across the
    /// only approach — and loads go to the next spot meanwhile. Long
    /// enough that the machine is not back at the same blocked spot with
    /// the very next load; short enough that it tries again once the way
    /// may have cleared.
    pub spot_skip_time: f32,
    /// How far back from a crate's centre the machine lines up before
    /// driving its arms in either side of it.
    ///
    /// Far enough that the arm tips are clear of the crate at the moment
    /// the machine squares up — otherwise "line up" and "already inside
    /// it" are the same position, and turning to face the crate sweeps the
    /// arms through it.
    pub clamp_standoff: f64,
    /// How fast the machine manoeuvres at close quarters, m/s.
    ///
    /// This is the *positioning* speed: shuffling onto the standoff,
    /// and backing out once the load is down. Neither is delicate —
    /// nothing is between the arms and the crate during either — so
    /// it is brisk. Only the insertion itself is slow; see
    /// [`StackTuning::insert_speed`].
    ///
    /// Raised from 2.2 to 3.0 — the walker's own [`WalkTuning3D::speed`],
    /// and the ceiling for that reason: jockeying faster than the
    /// machine can otherwise drive would read as the manoeuvre
    /// cheating past the walk.
    ///
    /// Much slower than [`WalkTuning3D::speed`]. This is the jockeying
    /// speed, and it is slow for the same reason a real one is: the
    /// tolerance is centimetres and the thing being approached falls over
    /// if it is nudged.
    pub creep_speed: f64,
    /// How fast the arms go in either side of a crate, m/s.
    ///
    /// The one genuinely delicate move in the cycle: the arms are
    /// passing a loose box that will skid if it is nudged, and
    /// the machine stops on a `creep_tolerance` of two centimetres.
    /// Everything else the machine does at close quarters runs at
    /// [`StackTuning::creep_speed`], which is several times this.
    ///
    /// Tried at 0.8: failed twice, both times with a spot short by the
    /// end of the scene's frame budget (`[2, 1, 1, 0]` against
    /// `[2, 2, 1, 0]`) rather than an overlap or an emergency drop — the
    /// faster insert was not the free win it looked like. Reverted to
    /// the original.
    pub insert_speed: f64,
    /// How close, along the facing, counts as arrived when creeping.
    ///
    /// An order of magnitude tighter than the walker's `goal_radius`,
    /// which is why creeping exists at all.
    pub creep_tolerance: f64,
    /// How long a creep may take before the crate is given up on.
    pub creep_timeout: f32,
    /// How far above the target layer the mast rises before lowering onto
    /// it — step 6's "plus a little bit".
    ///
    /// The load clears the layer below on the way in and is then set down
    /// on it, rather than being slid across its top face.
    pub place_clearance: f64,
    /// How far back from the stack column a **loaded** machine stops
    /// after the haul, before raising.
    ///
    /// Not `clamp_standoff`. That is sized for an empty machine — the
    /// arm tips, a metre out, clear of a crate on the ground. A loaded
    /// machine is sized by its load instead: the load's far face is at
    /// `carry_forward + crate_half`.
    /// Stopping at the empty standoff put the load's face 5 cm from the
    /// stacked crate, and the walker stops within `goal_radius` of its
    /// goal on either side — so it could arrive a quarter of a metre
    /// *inside* the stack. That is the collision while lining up before
    /// the raise.
    ///
    /// The walker's own slop is folded in here rather than tolerated,
    /// because this is the one approach made by the walker and not by
    /// a creep: the precise move to the pile is `Lining`'s, made at
    /// height once the load is clear of it.
    pub haul_standoff: f64,
    /// The machine's own radius for avoidance: the half-diagonal of its
    /// footprint, so a corner never clips what the centre steers past.
    pub body_radius: f64,
    /// The chassis' half-extents, for [`super::footprint`].
    pub body_half: [f64; 3],
}

/// How thick each clamp pad is, in metres — the part that presses on the
/// crate's side face.
///
/// Shared with the caller's mesh: a pad drawn thinner than this leaves a
/// visible gap between the arm and the crate it is holding.
pub const CLAMP_PAD: f64 = 0.06;

/// How far the arms reach out in front of the chassis, in metres.
///
/// Shared with the caller's mesh for the same reason [`CLAMP_PAD`] is: a
/// mesh that disagrees draws arms that stop short of the load, or that
/// stick out past it.
///
/// **This must reach past the cargo's centre.** The cargo rides back
/// against the carriage — see `carry_gap` — and pads that close short of
/// its centre hold it by one end, which is wrong to look at and how a
/// real clamp drops its load. Reaching the crate's far face, a whole
/// crate's depth, grips it along its full side.
///
/// One metre suits the 1 m crates this engine's examples use. A game
/// with longer loads wants longer arms, and the assertion in
/// [`StackTuning::for_agent_and_crate`] says so rather than letting the
/// mismatch show up as a visual bug.
pub const CLAMP_REACH: f64 = 1.0;

/// Daylight left between the arm tips and a crate when the machine
/// squares up to it, in metres.
///
/// Small, but not zero: at exactly zero the tips are touching the crate
/// at the moment the machine turns to face it, and a turn pivots the
/// tips through an arc that clips the box. Ten centimetres is well past
/// the arc a `creep_tolerance` misalignment can produce.
pub const APPROACH_CLEARANCE: f64 = 0.10;

/// How far each open pad stands off a crate's side face, in metres.
///
/// The arms pass either side of the crate on the way in, and the lateral
/// correction only holds the machine to `creep_tolerance` of the crate's
/// centreline while it is still turning square — so a pad that opened to
/// just the crate's width would catch a corner. Ten centimetres a side is
/// five times that tolerance.
pub const ARM_CLEARANCE: f64 = 0.10;

/// How far the crate being fetched may move from where the route to it
/// was planned before the route is planned again, in metres.
const FETCH_REPLAN_SHIFT: f64 = 0.5;

/// Continuous lateral-correction gain and speed bounds, shared by
/// `Inserting` and `Lining` — both drive a load toward a target column
/// while only closing one axis explicitly, and both need the same
/// deadband/floor/cap on the other axis or the correction either stalls
/// against friction or limit-cycles across the tolerance forever.
const LATERAL_K: f64 = 2.0; // 1/s
const LATERAL_MIN: f64 = 0.15; // m/s — below what friction cancels, the machine does not move at all
const LATERAL_MAX: f64 = 0.30; // m/s

/// The clamp: how high it grips, how wide its arms are, and where both
/// are going.
///
/// Separate from [`StackTuning`] because these change every tick and the
/// tuning does not, and separate from [`StackState`] because the mast
/// keeps travelling across several states rather than restarting at each
/// transition.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Clamp {
    /// Height of the grip — the middle of the pads, where a held crate's
    /// centre is — above the mast base (the ground directly under the
    /// machine), in metres.
    ///
    /// A carried crate's centre sits at `mast_base + height +
    /// carry.offset.z` (see [`mast_base`]), and `offset.z` is only the
    /// few millimetres the grip closed off-centre.
    pub height: f64,
    /// Where the mast is driving to. Nothing writes [`Clamp::height`]
    /// directly; it slews toward this at [`StackTuning::lift_rate`].
    pub target: f64,
    /// Gap between the two pads, in metres.
    pub width: f64,
    /// Where the arms are driving to, at [`StackTuning::clamp_rate`].
    pub width_target: f64,
}

impl Clamp {
    /// Advance the mast and the arms one tick. Returns whether both have
    /// arrived.
    ///
    /// Rate-limited rather than eased. An ease looks smoother on a graph
    /// and is wrong here: the point of the mast is a *bounded* per-tick
    /// displacement, and an ease's peak rate is higher than its average,
    /// so the number a test can assert against stops being `lift_rate`.
    pub fn step(&mut self, tuning: &StackTuning, dt: f32) -> bool {
        let up = slew(&mut self.height, self.target, tuning.lift_rate, dt);
        let arms = slew(&mut self.width, self.width_target, tuning.clamp_rate, dt);
        up && arms
    }

    /// Whether the mast and arms are where they were asked to be.
    pub fn settled(&self) -> bool {
        let at = |v: f64, t: f64| !(t - v).is_finite() || (t - v).abs() <= 1e-9;
        at(self.height, self.target) && at(self.width, self.width_target)
    }
}

/// Move `value` toward `target` by at most `rate * dt`. Returns whether it
/// got there.
///
/// A NaN target would make `delta.signum()` NaN and poison the value
/// forever, so it is treated as "already arrived" and the caller's
/// timeout catches the stall.
fn slew(value: &mut f64, target: f64, rate: f64, dt: f32) -> bool {
    let delta = target - *value;
    if !delta.is_finite() {
        return true;
    }
    let step = (rate * dt as f64).abs();
    if delta.abs() <= step {
        *value = target;
        return true;
    }
    *value += step * delta.signum();
    false
}

/// The grip height that puts a crate's centre at layer `layer`'s set-down
/// height, for a machine standing on the same level as the stack's base.
///
/// No longer used by the task's placement (kept: re-exported and tested).
pub fn grip_height_for_layer(layer: u32, crate_half_z: f64, tuning: StackTuning) -> f64 {
    drop_height_for_layer(0.0, layer, crate_half_z, tuning)
}

/// Where the mast stands: the height of the ground directly under the
/// machine's centre.
///
/// Every grip height is measured from here, so the clamp — and the load in
/// it — ride up and down hills with the machine. It is the *ground* under
/// the machine and not the machine's own z for the reason [`carried_pose`]
/// gives: the body is shoved about by its contacts, and the load must not
/// be.
pub fn mast_base(ground: &Heightfield, agent_pos: DVec3) -> f64 {
    ground.height(DVec2::new(agent_pos.x, agent_pos.y))
}

/// How far a machine may sample the ground around its centre when judging
/// which way is up: roughly its own half-width, so one bump under a single
/// track does not read as the whole machine tipping.
pub const GROUND_FOOTPRINT: f64 = 0.5;

/// Whether the machine has tipped past what a carry can survive.
///
/// Measured against the **ground's** up, not the world's. A machine
/// standing square on a hillside is tilted relative to world up by the
/// slope and not tipped at all, and measuring against world up had it
/// dumping its load on every hill.
fn tipped(agent_transform: &Transform3D, ground: &Heightfield, tuning: StackTuning) -> bool {
    let pos = agent_transform.pos;
    let up = (agent_transform.rot * glam::Vec3::Z).as_dvec3();
    let ground_up = ground.smooth_normal(DVec2::new(pos.x, pos.y), GROUND_FOOTPRINT);
    let tilt = up.dot(ground_up).clamp(-1.0, 1.0).acos().to_degrees();
    tilt > tuning.max_carry_tilt_deg
}

/// How fast a crate is pushed down as it is released.
///
/// Only for an emergency release — tipped over, timed out, wedged — where
/// the crate is let go wherever it is, possibly in mid-air. Not zero: a
/// crate let go at rest drifts, and a drifting crate is one the agent can
/// walk back into before it lands. A normal set-down releases a resting
/// crate at zero speed instead; see [`StackTuning::set_down_gap`].
pub const RELEASE_SPEED: f64 = 0.3;

impl StackTuning {
    /// Derive the numbers from the agent, the crate and the gait.
    ///
    /// Almost nothing here is a free choice. `carry_up` has to clear the
    /// finished stack or the agent mows down its own tower with its
    /// cargo; the open arms have to clear the crate they pass; the settle
    /// tolerances have to admit the overlap the solver deliberately
    /// leaves.
    pub fn for_agent_and_crate(
        agent_half: [f64; 3],
        crate_half: [f64; 3],
        tile_size_m: f64,
        max_layers: u32,
        walk: WalkTuning3D,
    ) -> Self {
        let crate_height = crate_half[2].abs() * 2.0;

        // Far enough forward that the agent and its cargo never touch,
        // **and that the carriage between them has somewhere to be**.
        //
        // The minimum is the two half-extents, which puts the faces
        // exactly flush — and flush is not enough. `obb_contact_manifold`
        // accepts points up to its own contact tolerance *outside* a
        // boundary, so touching faces still generate manifold points and
        // the solver would resolve a contact between the agent and the
        // thing it is holding every tick.
        //
        // The load rides hard **against the carriage**, with only the
        // solver clearance between them, and the arms run the full depth
        // of the box along its sides. The arm *length* is what has to
        // fit the crate, and that is `CLAMP_REACH`, checked against the
        // cargo below.
        //
        // Sized for the chassis **corner**, not its face.
        //
        // The machine is a box and its yaw comes from contacts, so it
        // is never exactly square: at 15 degrees off, a 0.5 m
        // half-width chassis reaches 0.61 m along the drive axis
        // rather than 0.50 m. A gap sized to the face lets the corner
        // strike the crate first — measured (on the forklift this was, which drove in
        // the same way), the machine pushed the box across the floor
        // instead of getting it into place, with the insertion stalled
        // 4 cm short of its own tolerance.
        //
        // `sqrt(2) - 1` is the worst case: the extra reach of a
        // square rotated 45 degrees. Paying it always is cheaper than
        // tracking the yaw, and it costs a few centimetres of how
        // close the load rides.
        let corner_slack = agent_half[0].abs() * (std::f64::consts::SQRT_2 - 1.0);
        let carry_gap = 0.05 + corner_slack;
        let carry_forward = agent_half[0].abs() + crate_half[0].abs() + carry_gap;

        // High enough that the cargo clears the tallest the stack will
        // ever be. Without this the agent walks the crate it is carrying
        // straight through the layers already placed on the way to
        // putting it on top.
        //
        // This is a height above the **mast base**, which is what the
        // clamp tracks, rather than an offset from the agent's centre,
        // and it is the grip — the load's centre — so the load's bottom
        // face clears the stack by `carry_gap`.
        // Losing the `- agent_half` term is not a tweak: an offset from a
        // body the solver is free to shove up and down makes the cargo
        // height depend on contact noise, so a crate two metres overhead
        // twitches every time a wheel rides over something.
        let stack_top = (max_layers.saturating_sub(1)) as f64 * crate_height;
        let carry_up = stack_top + carry_gap + crate_half[2].abs();
        let crate_width = crate_half[1].abs() * 2.0;
        assert!(
            CLAMP_REACH >= crate_half[0].abs() * 2.0,
            "arms of {CLAMP_REACH} m cannot grip a {} m deep crate along its side",
            crate_half[0].abs() * 2.0,
        );

        Self {
            max_layers,
            // Reach is set by the **approach tile**, not by the radii.
            //
            // The agent is sent to a tile *beside* its target rather than
            // onto it, so it deliberately stops a tile away — and because
            // the goal snaps to a tile centre, the true standoff can be
            // half a tile more than that, plus the walker's own
            // `goal_radius` on top. Deriving this from `arrive_radius`
            // instead gave 1.30 m against a measured 2.49 m standoff, so
            // the agent walked to its goal and sat there reporting the
            // crate out of reach forever.
            pickup_reach: tile_size_m * 1.5 + walk.goal_radius + crate_half[0].abs(),
            // Placing has to reach wherever a loaded walker can be stopped
            // near the stack, or it arrives, sits outside this, and hauls
            // forever. Two things stop it: the tile-snapped goal beside the
            // spot (the fetch reach's reasoning), and avoidance, which holds
            // the load clear of a stack already standing there — a
            // standoff's worth out, plus the walker's acceptance radius,
            // plus the stack's own half-width that the load is kept off.
            //
            // The second is independent of tile size, and on small tiles it
            // is the larger. Measured with 1 m tiles, a 0.8 m machine and
            // 1 m crates: the loaded walker stopped 2.70 m from a one-high
            // stack against a tile-derived 2.29 m, and never placed the
            // second crate.
            place_reach: (tile_size_m * 1.5 + walk.goal_radius + crate_half[0].abs()).max(
                carry_forward + crate_half[0].abs() * 3.0 + APPROACH_CLEARANCE + walk.goal_radius * 2.0,
            ),
            carry_forward,
            carry_up,
            set_down_gap: crate::physics3d::solver::PENETRATION_SLOP * 0.5,
            // These say "is this still a tower", not "is it perfect".
            //
            // A box stays up while its centre of mass is over what holds
            // it, so three quarters of a half-extent still leaves the
            // crate genuinely supported, and a real stack drifts that far
            // as it settles.
            settle_xy_tolerance: crate_half[0].abs() * 0.75,
            // Deriving this from `PENETRATION_SLOP` was wrong, and
            // measurably so. The solver resolves only the *excess* beyond
            // the slop, at `BAUMGARTE` per tick, so a loaded contact
            // reaches an equilibrium overlap well above it — the crate on
            // top presses down continuously. Measured on a settled
            // three-high stack: 10 mm, 60 mm, 90 mm below nominal, so a
            // slop-derived 30 mm rejected two thirds of a stack that was
            // standing perfectly well.
            //
            // A quarter of a layer height is the honest question instead:
            // past that a crate is not resting on the one below, it is
            // somewhere else.
            settle_z_tolerance: crate_height * 0.25,
            // Dominated by `TIME_TO_SLEEP` (0.5 s), plus the fall, plus
            // however long the crate rocks before it settles.
            settle_timeout: crate::physics3d::TIME_TO_SLEEP * 6.0,
            // A healthy walk measures a tenth of a degree. This is 150
            // times that — far past anything walking produces, and well
            // short of horizontal, so a shoved agent drops its cargo
            // while the cargo is still roughly overhead.
            max_carry_tilt_deg: 15.0,
            // Longer than the walker's own stall timeout, so a crate
            // abandoned for stalling is not immediately re-picked.
            blacklist_time: super::STALL_TIMEOUT * 3.0,
            spot_skip_time: 30.0,
            // Far enough back that the **arm tips** are outside the
            // crate, not just the chassis.
            //
            // The tips sit `CLAMP_REACH` ahead of the machine's front
            // face, so the standoff has to clear the crate's near face by
            // that much again — otherwise the machine squares up with a
            // metre of arm already alongside the box and sweeps it round
            // as it turns. Driving `clamp_standoff - carry_forward`
            // forward from here is exactly the insertion.
            clamp_standoff: agent_half[0].abs()
                + CLAMP_REACH
                + crate_half[0].abs()
                + APPROACH_CLEARANCE,
            // A third of walking pace. Jockeying, not driving — but a
            // machine that takes five seconds to back out of a stack
            // spends most of a scene reversing.
            creep_speed: 3.0,
            insert_speed: 0.45,
            // 2 cm along the facing. An order of magnitude tighter
            // than the walker's 0.30 m `goal_radius`, which is the whole
            // reason the creep is not a walk.
            creep_tolerance: 0.02,
            // Generous: a creep is short but slow, and this exists to
            // catch a machine wedged against something, not to police
            // pace. `clamp_standoff` at `creep_speed` plus a wide margin.
            creep_timeout: 8.0,
            // Clear the layer below on the way in rather than sliding the
            // load across its top face.
            place_clearance: crate_half[2].abs() * 0.5,
            // The load's far face, not the arm tips, is what has to
            // clear the stack — and it is `carry_forward + crate_half`
            // from the machine's centre. Then the stacked crate's own
            // half-width, the same daylight the empty standoff keeps,
            // and the walker's acceptance radius, because the walker
            // stops anywhere inside that on whichever side it arrives.
            haul_standoff: carry_forward
                + crate_half[0].abs()
                + crate_half[0].abs()
                + APPROACH_CLEARANCE
                + walk.goal_radius,
            body_radius: agent_half[0].abs().hypot(agent_half[1].abs()),
            body_half: agent_half.map(f64::abs),
            // One crate height per second. See the field docs.
            lift_rate: crate_height,
            // Mid-crate: already the height a crate on the ground is
            // gripped at, and the arms clear of the ground under them.
            clamp_rest_height: crate_half[2].abs(),
            grip_width: crate_width,
            open_width: crate_width + ARM_CLEARANCE * 2.0,
            // Open or shut in a quarter of a second: quick enough not to
            // stand out in the cycle, slow enough to be seen closing.
            clamp_rate: ARM_CLEARANCE * 2.0 / 0.25,
            // Three times the longest move the machine ever makes, which
            // is from resting on the ground to over the top layer.
            lift_timeout: ((stack_top + carry_gap + crate_half[2].abs()) / crate_height * 3.0) as f32,
        }
    }
}

/// The crate currently being carried.
///
/// A rigid child of the machine for the duration of the carry: `offset`
/// and `rot_offset` are recorded once, at pickup, and never touched again
/// until release. Nothing about the carry is recomputed per tick except
/// where the *machine* is — see [`carried_pose`].
#[derive(Clone, Copy, Debug)]
pub struct Carry {
    pub id: CrateId,
    pub half_extents: [f64; 3],
    /// The crate's position relative to the machine, in the facing frame
    /// at the moment of pickup: `x` forward, `y` left, `z` the crate's
    /// centre above the grip (a few mm at most). Fixed for the life of the carry, so the
    /// crate cannot lag or slide relative to the machine — it can only
    /// move exactly as the machine moves.
    pub offset: DVec3,
    /// The crate's rotation relative to the machine's facing at pickup:
    /// `R_z(-psi) * crate_rot`, `psi` the facing yaw. Reapplied on top of
    /// the machine's current facing every tick, so the crate turns with
    /// the machine rather than snapping to it.
    pub rot_offset: Quat,
    /// Set while the arms are closing: where the crate really was when
    /// they started. `offset` and `rot_offset` are then where the pads
    /// put it — centred between them and square to them — and the crate
    /// moves from the one to the other as the arms close. `None` once it
    /// is held.
    pub squaring: Option<Squaring>,
}

/// A crate part-way to square in a closing clamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Squaring {
    /// Where the crate lay relative to the machine, as `Carry::offset`.
    pub offset: DVec3,
    /// How it lay, as `Carry::rot_offset`.
    pub rot_offset: Quat,
    /// How far closing has got, `0` open to `1` shut.
    pub done: f64,
}

impl Carry {
    /// The residual yaw the placement aim has to cancel for the load to
    /// land square on the box below.
    ///
    /// At pickup the machine squares up to the crate's **nearest** face
    /// (see [`approach_pose`]), so `rot_offset` is typically close to
    /// a multiple of a right angle — the raw offset is usually ~±90° and
    /// carries no useful aiming information. Because the footprint is
    /// square, only the offset's remainder modulo a right angle matters:
    /// reduced into `(-pi/4, pi/4]`, it is the small correction that
    /// squares the crate to whatever is already stacked.
    pub fn square_yaw(&self) -> f64 {
        let d = face_axis(self.rot_offset);
        let yaw = d.y.atan2(d.x);
        let a = yaw.rem_euclid(std::f64::consts::FRAC_PI_2);
        if a > std::f64::consts::FRAC_PI_4 {
            a - std::f64::consts::FRAC_PI_2
        } else {
            a
        }
    }
}

/// The stacker's memory between ticks.
#[derive(Clone, Debug)]
pub struct StackTask {
    pub state: StackState,
    pub tuning: StackTuning,
    pub carry: Option<Carry>,
    pub target: Option<CrateId>,
    /// The placement being executed. Set on Idle when the board hands one
    /// out, cleared when the crate has settled or the job is abandoned.
    /// The spot is fixed for the job's life; recomputing it per layer is
    /// how a stack wanders.
    pub job: Option<Job>,
    /// A supervisor is watching this task. Instead of dropping its load or
    /// giving up quietly when a step fails, it stops in
    /// [`StackState::Stalled`], says why in [`StackTask::trouble`], and
    /// waits to be resumed.
    pub supervised: bool,
    /// Crates it may nudge aside on its way in to pick another up: they
    /// don't count as being in the way (see [`side_blockers`]). Empty
    /// unless a supervisor says otherwise, since nudging a stack topples
    /// it. For a supervisor clearing out loose cubes packed too close for
    /// any of them to be picked up cleanly.
    pub may_nudge: HashSet<CrateId>,
    /// Crates a supervisor has said to leave alone for now: never chosen
    /// as cargo while listed. For putting first things first, such as
    /// tidying a storage area before bringing it anything new.
    pub hold_off: HashSet<CrateId>,
    /// What went wrong this tick, if anything. Cleared at the start of
    /// every [`drive_stacker`].
    trouble: Option<Trouble>,
    /// Which way to turn, +1 anticlockwise or −1 clockwise, when the short
    /// way round is blocked. Cleared once facing where it wants.
    turn_hint: Option<f64>,
    /// Crates recently given up on, and how long is left on each.
    blacklist: HashMap<CrateId, f32>,
    /// Spots recently found unreachable, and how long is left on each.
    skipped_spots: HashMap<SpotId, f32>,
    /// Where the crate being fetched was when the route to it was planned.
    ///
    /// A crate just dropped is still falling, bouncing and turning when it
    /// is chosen. The route is re-planned from where it really is once it
    /// has moved further than this, rather than walking to where it was.
    fetch_at: Option<DVec3>,
    /// Seconds spent at the crate waiting for it to come to rest.
    rest_clock: f32,
    /// Seconds spent in [`StackState::Settling`].
    settle_clock: f32,
    /// The direction the cargo is held in, slewed rather than snapped.
    facing: DVec3,
    /// Where the machine was last tick, and how fast it has been moving
    /// over the ground since: the task has no velocity of its own to read.
    last_pos: Option<DVec3>,
    speed: f64,
    /// The mast and arms. Public because the caller draws them.
    pub clamp: Clamp,
    /// Seconds spent on the current mast move.
    ///
    /// Its own clock rather than sharing `settle_clock`: a lift and a
    /// settle can never overlap, but sharing one would make a forgotten
    /// reset a silent hang instead of a visible failure.
    lift_clock: f32,
    /// Whether the haul has switched from "walk to the tile beside the
    /// stack" to "line the load up over it".
    ///
    /// One-shot, because the goal it sets clears the agent's path:
    /// setting it every tick re-plans from scratch every tick and the
    /// agent never takes a step.
    final_approach: bool,
    /// The free side of the spot the load is going in from, chosen when the
    /// final approach begins: a point out along it. The standoff, the
    /// line-up and the drive-in all come in from here. Taken instead from
    /// wherever the machine happened to be, in a packed stockpile that side
    /// could hold a stack, and the machine walked into it or drove the load
    /// through it.
    place_from: Option<DVec3>,
    /// The same for the crate being fetched: a point out along the side it
    /// is picked up from, chosen with the job as one the arms can get round
    /// without touching anything else.
    pick_from: Option<DVec3>,
    /// Seconds spent on the current creep, for the stall timeout.
    creep_clock: f32,
    /// Where the machine stood when it began backing out, so the
    /// reverse can be measured as a distance travelled rather than
    /// against the stack it is reversing away from.
    withdraw_from: Option<DVec3>,
    /// Where the machine wants to be pointing this tick, when it is
    /// manoeuvring rather than following a path.
    ///
    /// These machines have omni wheels, so closing a sideways error does
    /// not strictly require turning first — but [`drive_to_pose`] still
    /// turns toward the final heading while it drives, because arriving
    /// square to the crate matters and turning costs nothing extra with
    /// omni wheels. This is that turn request; the drive half is
    /// [`StackAction::Creep`]. Cleared every tick by whoever sets it.
    steer_to: Option<DVec3>,
    /// Whether the placement has reached its standoff pose and moved
    /// on to driving in.
    ///
    /// A latch, and it is load-bearing. `Lining` first drives to a
    /// standing spot and then drives *from* it toward the column, and
    /// both happen inside the one state. Without a record that the
    /// first part is done, it is re-evaluated every tick: the machine
    /// steps forward, is no longer on the spot, is sent back to it,
    /// steps forward again. Measured pinned 4 cm off the standoff for
    /// the whole timeout, heading already perfect, the offset cycling
    /// 0.035 / 0.044 / 0.039 around a 0.040 threshold — one tick
    /// forward, one tick back.
    ///
    /// `Engaging` has the same two halves and does not need this,
    /// because its second half is a different state (`Inserting`) and
    /// the state change is the latch.
    aligned: bool,
}

impl StackTask {
    pub fn new(tuning: StackTuning) -> Self {
        Self {
            state: StackState::Idle,
            tuning,
            carry: None,
            target: None,
            job: None,
            blacklist: HashMap::new(),
            skipped_spots: HashMap::new(),
            fetch_at: None,
            rest_clock: 0.0,
            settle_clock: 0.0,
            facing: DVec3::X,
            last_pos: None,
            speed: 0.0,
            // Parked: mid-crate height, arms open.
            clamp: Clamp {
                height: tuning.clamp_rest_height,
                target: tuning.clamp_rest_height,
                width: tuning.open_width,
                width_target: tuning.open_width,
            },
            lift_clock: 0.0,
            final_approach: false,
            place_from: None,
            pick_from: None,
            supervised: false,
            may_nudge: HashSet::new(),
            hold_off: HashSet::new(),
            trouble: None,
            turn_hint: None,
            creep_clock: 0.0,
            withdraw_from: None,
            steer_to: None,
            aligned: false,
        }
    }

    /// The horizontal direction the agent is heading, as a unit vector.
    ///
    /// Worth exposing because it is the only honest answer to "which way
    /// is this thing pointing". The body's own rotation is not: nothing
    /// ever yaws it deliberately — it is a box shoved along by a
    /// centre-of-mass force — so its orientation is whatever the contact
    /// solver last left it at, and a mesh oriented from it spins on the
    /// spot. This is slewed rather than snapped, so it turns corners
    /// smoothly instead of flicking between the grid's four directions.
    pub fn facing(&self) -> DVec3 {
        self.facing
    }

    /// What went wrong this tick, if anything.
    pub fn trouble(&self) -> Option<Trouble> {
        self.trouble
    }

    /// Forget what went wrong. A supervisor that has dealt with it, and is
    /// handing the machine back, clears it: the task isn't driven while
    /// supervised, so the report would otherwise still be there, stale, the
    /// moment it is handed back.
    pub fn clear_trouble(&mut self) {
        self.trouble = None;
    }

    /// Turn the long way round, `sign` +1 anticlockwise or −1 clockwise,
    /// until facing where it wants to.
    pub fn turn_hint(&mut self, sign: f64) {
        self.turn_hint = Some(sign.signum());
    }

    /// Hand the task the machine's heading, after something else has been
    /// driving it.
    ///
    /// The facing only moves while the task is in control, so a site that
    /// takes the machine over for a manoeuvre of its own leaves it wherever
    /// it was. Handed back without this, the machine turns to that stale
    /// heading, then has to turn square to its next crate again before it
    /// can grip: measured, a 90 degree swing and back, for nothing.
    pub fn set_facing(&mut self, facing: DVec3) {
        let flat = DVec3::new(facing.x, facing.y, 0.0);
        if flat.length_squared() > 1e-12 {
            self.facing = flat.normalize();
        }
    }

    /// Where the carried crate belongs this tick, if one is carried.
    ///
    /// For the caller: call this **after** the physics solve, built from
    /// the machine's final transform for the tick — the only place a
    /// carried crate's pose may be written. Building it from the
    /// pre-step position (as the old `hold_pose` write did, applied
    /// before `drive_stacker` even had a chance to move the agent) is
    /// exactly the one-tick lag that was measured at 5-10 cm/tick while
    /// hauling: the crate trailed the machine by one physics step because
    /// its pose was fixed before that step ran.
    pub fn carried_pose(&self, agent_pos: DVec3, ground: &Heightfield) -> Option<(CrateId, CarryPose)> {
        let carry = self.carry?;
        Some((
            carry.id,
            carried_pose(agent_pos, self.facing, self.clamp, carry, mast_base(ground, agent_pos)),
        ))
    }

    /// What the machine should steer and route around this tick: every
    /// crate, except the three it means to reach.
    ///
    /// * The one it is fetching. Its approach tile is right beside it, and
    ///   steering away from it pushes the machine off its own goal.
    /// * The one it is carrying, which moves with it.
    /// * The stack it is building — the crates it placed there, by id, not
    ///   whatever happens to be near the spot. The haul ends a standoff
    ///   from the pile, well inside any sensible avoidance range, so
    ///   avoiding it would keep the machine from ever arriving.
    ///
    /// Everything else — loose crates, a stray dropped on the spot, and
    /// finished stacks on other spots — is in the way and gets gone round.
    /// A stray the machine cannot get past is what makes it give up on
    /// that spot and take its load to the next (see `Hauling`).
    pub fn obstacles(&self, board: &JobBoard, crates: &[CrateInfo]) -> Vec<Obstacle> {
        let carried = self.carry.map(|c| c.id);
        let own_stack = self.job.map_or(&[][..], |j| board.placed(j.spot));
        crates
            .iter()
            .filter(|c| Some(c.id) != carried && Some(c.id) != self.target)
            .filter(|c| !own_stack.contains(&c.id))
            .map(|c| Obstacle::new(c.pos, c.half_extents[0].abs().hypot(c.half_extents[1].abs())))
            .collect()
    }

    /// Whether the machine is manoeuvring itself rather than walking.
    ///
    /// While this is true the caller must **not** run
    /// [`super::drive_agent`]: the task is driving the body with
    /// [`StackAction::Creep`], and the walker would be pushing at the
    /// same time. The two do not agree — the walker steers toward a goal
    /// in whatever direction that lies, while a creep is a specific,
    /// deliberate velocity chosen for centimetre-level positioning — so
    /// with both running the walker fights the creep, which is the
    /// "shifting sideways instead of driving" the creep was meant to fix.
    ///
    /// `agent.stop()` is not enough on its own. It clears the goal, but
    /// the states below are entered and left over many ticks and any one
    /// of them re-planning leaves a path the walker will happily follow.
    /// Gating the call is the version that cannot drift out of step.
    pub fn manoeuvring(&self) -> bool {
        matches!(
            self.state,
            StackState::Engaging
                | StackState::Inserting
                | StackState::Gripping
                | StackState::Lifting
                | StackState::Raising
                | StackState::Lining
                | StackState::Placing
                | StackState::Releasing
                | StackState::Withdrawing
        )
    }

    /// Put the task back to the start, keeping its tuning.
    pub fn restart(&mut self) {
        let tuning = self.tuning;
        *self = Self::new(tuning);
    }

    /// Send the clamp back to rest: mid-crate height, arms open.
    fn park_clamp(&mut self) {
        self.clamp.target = self.tuning.clamp_rest_height;
        self.clamp.width_target = self.tuning.open_width;
    }

    /// Whether it is leaving crate `id` alone for now, having failed at it.
    pub fn blacklisted(&self, id: CrateId) -> bool {
        self.blacklist.contains_key(&id)
    }

    fn blacklist_crate(&mut self, id: CrateId) {
        self.blacklist.insert(id, self.tuning.blacklist_time);
    }

    fn tick_blacklist(&mut self, dt: f32) {
        self.blacklist.retain(|_, t| {
            *t -= dt;
            *t > 0.0
        });
        self.skipped_spots.retain(|_, t| {
            *t -= dt;
            *t > 0.0
        });
    }

    /// Whether `id` is being passed over because it could not be reached.
    pub fn spot_skipped(&self, id: SpotId) -> bool {
        self.skipped_spots.contains_key(&id)
    }

    fn skip_spot(&mut self, id: SpotId) {
        self.skipped_spots.insert(id, self.tuning.spot_skip_time);
    }

    /// Pass over the spot the current job is taking its load to, for a
    /// while, so [`resume_stacker`] sends the load to another. For a
    /// supervisor that has failed to get it there more than once.
    pub fn skip_job_spot(&mut self) {
        if let Some(job) = self.job {
            self.skip_spot(job.spot);
        }
    }

    /// Give up on the crate it is going for, empty-handed, and leave it
    /// alone for a while: for a supervisor whose patience with the job has
    /// run out, so the machine moves on to the next. A load in hand is left
    /// to [`resume_stacker`] or [`release_on_ground`].
    pub fn drop_job(&mut self, agent: &mut Agent3D) {
        if self.carry.is_some() {
            return;
        }
        if let Some(id) = self.target.or(self.job.map(|j| j.cargo)) {
            self.blacklist_crate(id);
        }
        self.abandon(agent);
    }

    /// Leave crate `id` alone for a while, as if it had failed a job.
    pub fn leave_alone(&mut self, id: CrateId) {
        self.blacklist_crate(id);
    }

    /// Give up on whatever is being carried or fetched.
    ///
    /// Every failure path routes through here, because the invariant
    /// "at most one crate is kinematic because of this task" has to be
    /// restored from all of them, and a missed path leaks a permanently
    /// kinematic crate — an invisible, immovable obstacle that nothing
    /// in a scene check would attribute to the stacker.
    fn abandon(&mut self, agent: &mut Agent3D) {
        self.pick_from = None;
        self.target = None;
        self.job = None;
        self.state = StackState::Idle;
        agent.stop();
        // A failed engage (crate vanished, plan failed, blacklisted mid-
        // approach) can leave the mast partway to the crate's height with
        // the arms half shut. Parking it here means the next attempt, on
        // a different crate, starts from a known height with the arms
        // open, instead of wherever this one left off.
        self.park_clamp();
    }
}

/// Where the cargo rides, in world space, as a rigid child of the machine.
///
/// `facing` is the direction the carry frame is built from. It comes from
/// where the agent is *going*, never from its rotation: nothing ever yaws
/// the agent deliberately — it is a box pushed by a centre-of-mass force —
/// so its orientation is whatever the contact solver last left it at, and
/// deriving "forward" from it points the cargo in an arbitrary direction.
/// The height comes from the **mast and the ground under the machine**
/// (`mast_base`), never from the agent's own z. An agent bounced twenty
/// millimetres by a contact under its tracks must not bounce a crate two
/// metres overhead with it.
///
/// The load stays level on a slope. A real mast tilts back to hold its
/// load; this one holds it square to gravity outright, because a crate is
/// set down square or it lands on a corner (below).
///
/// # Why this squares up before the drop
///
/// A crate set down even slightly rotated lands on a corner, which falls
/// out of `obb_contact_manifold`'s face-clipping path into its
/// single-point fallback, and one contact point on a lever arm is what
/// makes a box spin instead of settle. That is real.
///
/// But there is no snap here to fix it. The crate is a rigid child of the
/// machine for the whole carry — `carry.rot_offset` is fixed at pickup and
/// reapplied on top of `facing` every tick, never recomputed toward some
/// other target — so it lands square only because the *machine* aimed the
/// load square before the release, not because the release itself
/// corrects it. See [`Carry::square_yaw`] and where it is used to twist
/// the approach heading during `Lining`.
pub fn carried_pose(agent_pos: DVec3, facing: DVec3, clamp: Clamp, carry: Carry, mast_base: f64) -> CarryPose {
    let f = if facing.length_squared() > 1e-12 {
        DVec3::new(facing.x, facing.y, 0.0).normalize_or_zero()
    } else {
        DVec3::X
    };
    let left = DVec3::new(-f.y, f.x, 0.0);
    // Part-way between where the crate lay and square in the clamp while
    // the arms close on it; exactly the held pose after.
    let (offset, rot_offset) = match carry.squaring {
        Some(s) => {
            let t = s.done.clamp(0.0, 1.0);
            (s.offset.lerp(carry.offset, t), s.rot_offset.slerp(carry.rot_offset, t as f32))
        }
        None => (carry.offset, carry.rot_offset),
    };
    let pos = agent_pos + f * offset.x + left * offset.y;
    let yaw = f.y.atan2(f.x);
    CarryPose {
        pos: DVec3::new(pos.x, pos.y, mast_base + clamp.height + offset.z),
        rot: Quat::from_rotation_z(yaw as f32) * rot_offset,
    }
}

/// The mast height that releases the carried crate `tuning.set_down_gap`
/// above the measured top face at `top_z`.
///
/// The carried crate's bottom sits at `mast_base + clamp.height +
/// carry.offset.z − half_z` (see [`carried_pose`]). `carry.offset.z` was
/// recorded at pickup with the crate a few millimetres *sunk* into the
/// ground — the solver's own penetration slop — so aiming the grip at
/// the top face directly would release the new crate about a centimetre
/// *inside* the one below it. Solving for the mast height that keeps
/// `set_down_gap` above the **measured** top face, rather than a
/// nominal one, cancels that sink out.
pub fn place_grip_height(top_z: f64, carry: Carry, mast_base: f64, tuning: StackTuning) -> f64 {
    (top_z - mast_base) - (carry.offset.z - carry.half_extents[2].abs()) + tuning.set_down_gap
}

/// The height a crate's centre must be released from to make layer `n` of
/// a stack whose base stands on ground at `base_z`.
///
/// Derived from the nominal crate height and the layer index, **not**
/// from the measured top of the pile. A crate that settled two
/// millimetres into its neighbour — which the solver leaves on purpose,
/// up to [`crate::physics3d::solver::PENETRATION_SLOP`] — would drag the
/// next drop two millimetres
/// low, and the error would compound up the stack. Measuring is used to
/// decide whether a layer has settled, and — via [`place_grip_height`] —
/// to place the next one.
///
/// No longer used by the task's placement (kept: re-exported and tested).
pub fn drop_height_for_layer(
    base_z: f64,
    layer: u32,
    crate_half_z: f64,
    tuning: StackTuning,
) -> f64 {
    let h = crate_half_z.abs() * 2.0;
    base_z + layer as f64 * h + crate_half_z.abs() + tuning.set_down_gap
}

/// Advance the stacking behaviour by one tick.
///
/// Runs **before** [`super::drive_agent`], and so before
/// [`crate::physics3d::step`]: this layer decides where the agent wants
/// to be, and the walker then decides how hard to push to get there.
/// Running it afterwards costs a tick of latency on every goal change and
/// picks goals from a pose the agent no longer has.
///
/// The returned [`StackAction`] must be applied by the caller *before*
/// [`crate::physics3d::step`] — `Creep`, `Release` and the pickup's stop
/// all feed the integrator, same as any other velocity command.
///
/// The carried crate's pose is a different matter: it is written
/// separately, by [`StackTask::carried_pose`], **after** the solve, from
/// the machine's final transform for the tick. Writing it here instead,
/// from the pre-step position, is exactly the one-tick lag this replaced
/// — see that method's docs. A carried crate is excluded from contacts,
/// so its slot in the broadphase lagging a tick behind is harmless; only
/// writing its *pose* early is not.
///
/// # Obstacles
///
/// Fills `agent.obstacles` from `crates` (see [`StackTask::obstacles`]),
/// and `agent.load` with the held crate's disc, so the walker steers both
/// the machine and its load round them; routes are planned around them
/// too. Callers
/// set the rest of `agent.avoid` once, for the machine's speed.
///
/// # On a slope
///
/// Every [`StackAction::Creep`] comes back already laid along the ground
/// under the machine: the horizontal velocity the manoeuvre asked for,
/// plus whatever vertical component keeps it on the surface. A caller
/// sets the **whole** vector. Setting only the horizontal part, as a
/// level floor allowed, drives a machine on a hillside into the slope or
/// off it every tick and leaves the contact solver to sort it out.
#[allow(clippy::too_many_arguments)] // one tick's whole world, passed in by the caller
pub fn drive_stacker<T: TileSource>(
    task: &mut StackTask,
    agent: &mut Agent3D,
    agent_transform: &Transform3D,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    board: &mut JobBoard,
    crates: &[CrateInfo],
    dt: f32,
) -> StackAction {
    task.trouble = None;
    let here = agent_transform.pos;
    task.speed = task.last_pos.map_or(0.0, |p| plane.flatten(here - p).length() / dt.max(1e-6) as f64);
    task.last_pos = Some(here);
    // What to go round, refreshed every tick: crates move, land and get
    // dropped, and a list from when the route was planned is stale by the
    // time the walker reaches them.
    agent.obstacles = task.obstacles(board, crates);
    agent.avoid.self_radius = task.tuning.body_radius;
    // The load, where it rides this tick, so the walker keeps it clear too.
    agent.load = task.carry.map(|carry| {
        let pos = agent_transform.pos;
        let at = carried_pose(pos, task.facing, task.clamp, carry, mast_base(ground, pos)).pos;
        Obstacle::new(at, carry.half_extents[0].abs().hypot(carry.half_extents[1].abs()))
    });
    let action = stack_tick(task, agent, agent_transform, plane, ground, src, board, crates, dt);
    match action {
        StackAction::Creep { velocity } => {
            let p = agent_transform.pos;
            let n = ground.smooth_normal(DVec2::new(p.x, p.y), GROUND_FOOTPRINT);
            StackAction::Creep { velocity: along_ground(velocity, n) }
        }
        other => other,
    }
}

#[allow(clippy::too_many_arguments)]
fn stack_tick<T: TileSource>(
    task: &mut StackTask,
    agent: &mut Agent3D,
    agent_transform: &Transform3D,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    board: &mut JobBoard,
    crates: &[CrateInfo],
    dt: f32,
) -> StackAction {
    task.tick_blacklist(dt);

    let pos = agent_transform.pos;
    // The ground under the machine, which every grip height is measured
    // from. Read once per tick: the machine does not move inside it.
    let base = mast_base(ground, pos);

    // The spot it is taking a load to has been closed under it: a
    // supervisor found the stack there knocked about. Nothing goes on a
    // stack like that; the load goes to another spot. Not once it is
    // setting the load down, which must go through.
    if task.carry.is_some()
        && matches!(task.state, StackState::Hauling | StackState::Raising | StackState::Lining)
        && task.job.is_some_and(|j| board.is_closed(j.spot))
    {
        if retarget(task, agent, board, plane, ground, src, crates, pos) {
            return StackAction::None;
        }
        if task.supervised {
            task.trouble = Some(Trouble::Stuck);
            task.state = StackState::Stalled;
            agent.stop();
            return StackAction::Creep { velocity: DVec3::ZERO };
        }
    }

    // Keep the facing filtered rather than snapped. A 4-connected route
    // turns square corners, and snapping the hold direction swings the
    // cargo through an arc of twice the carry offset in a single tick.
    //
    // While the arms are going in around a crate, face the **crate** rather
    // than the path. The path is finished by then — the agent has arrived
    // and stopped — so following it leaves the robot pointing whichever
    // way it happened to be walking, which is usually across the crate
    // rather than at it, and the arms reach out sideways past it.
    // Held through the **insertion** too, not just while squaring up.
    //
    // Gating this on `Engaging` alone meant the facing went back to
    // following the path the moment the machine started driving in, so it
    // squared up perfectly and then swung off line over the next metre —
    // measured at 9 and 24 degrees of skew at the moment of pickup, which
    // is the crate visibly snapping straight as the arms close on it.
    //
    // And it is the crate's own *face normal* that is held, not the
    // bearing to its centre: the bearing moves as the machine closes, so
    // aiming at it turns the machine as it drives and the arms arrive
    // crabbed.
    let engaging_target = matches!(
        task.state,
        StackState::Engaging | StackState::Inserting
    )
    .then(|| task.target)
    .flatten()
    .and_then(|id| crates.iter().find(|c| c.id == id))
    .map(|c| {
        let (_, into) = approach_pose(c.pos, c.rot, task.pick_from.unwrap_or(pos), task.tuning.clamp_standoff);
        into
    });

    // And once the haul is close to the stack, face the **column**. The
    // path leads to a tile beside the tower, not to the tower, so
    // following it leaves the arms pointing past it — and the cargo,
    // which rides out between the arms, lands anywhere but on the pile.
    // Squared to the **stack's own faces**, the same way the pickup is
    // squared to the crate's.
    //
    // Aiming at the bearing to the column has two faults. The bearing
    // moves as the machine closes, so it turns while it drives and
    // arrives crabbed; and it ignores which way the crate already on the
    // pile is lying, so the load is set down skew on top of a box that
    // is square. Taking the face normal of what is already there fixes
    // both, and falls back to the column's own bearing for the first
    // layer, when there is nothing up there to line up with.
    //
    // The heading itself is then twisted by `-aim`, the residual square-up
    // the carried crate still needs — see `Carry::square_yaw`. The
    // *machine's* facing and the *load's* facing are not the same thing
    // once a crate can be picked up at an arbitrary angle: aiming the
    // machine dead at the face normal aims the load `square_yaw` off it,
    // because the load is a rigid child of the machine, not reset to
    // square at pickup. Computed before the closure because `Carry` is
    // `Copy` and the closure would otherwise have to reach back into
    // `task` a second time.
    let aim = task.carry.map(|c| c.square_yaw()).unwrap_or(0.0);
    let approach_target = matches!(
        task.state,
        StackState::Hauling | StackState::Raising | StackState::Lining
    )
    .then(|| task.job.map(|j| j.spot))
    .flatten()
    .map(|spot| board.place_target(spot, plane, ground, crates, task.tuning))
    .filter(|(p, _)| plane.flatten(*p - pos).length() <= task.tuning.place_reach)
    // One path for both arms: `place_target` already falls back to the
    // column (at `Quat::IDENTITY`) when nothing is stacked yet, so bare
    // floor now aims at a cardinal face of the tile rather than the
    // bearing to its centre — tiles are axis-aligned, so this is the
    // honest target either way.
    .map(|(p, rot)| {
        let (_, into) = approach_pose(p, rot, task.place_from.unwrap_or(pos), task.tuning.clamp_standoff);
        yawed(into, -aim)
    });

    // A manoeuvring heading wins over everything.
    //
    // Set by the states that have to close a sideways error, which a
    // wheeled machine does by turning toward it rather than sliding
    // across. Taken rather than borrowed: it is a request for *this*
    // tick, and leaving it set would keep the machine pointing at a spot
    // it has already reached.
    let want = task
        .steer_to
        .take()
        .or(engaging_target)
        .or(approach_target)
        .or_else(|| {
            agent
                .path
                .as_ref()
                .and_then(|p| p.next_world(ground))
                .map(|w| plane.flatten(w - pos))
        })
        .filter(|v| v.length_squared() > 1e-6)
        .unwrap_or(task.facing);
    // Frozen while the load is being set down.
    //
    // The cargo hangs `carry_forward` out along the facing, so a facing
    // that is still being filtered swings the crate sideways as it is
    // placed: at a metre and a half of reach, one degree of slew is
    // 2.5 cm of lateral travel, and the load is being lowered onto a
    // tower while it happens. That is both the "shifting sideways while
    // placing" and the reason a finished three-high stack fell over.
    //
    // `Placing` is the whole of the set-down, from the mast starting
    // down to the release, so the heading the machine arrived on is the
    // heading it puts the load down on. `Lining` before it is where
    // aiming is allowed to happen.
    if !matches!(task.state, StackState::Placing) {
        let want = want.normalize_or_zero();
        let next = match task.turn_hint {
            // The long way round, at the rate the slew turns a right angle.
            Some(sign) => {
                let yaw = task.facing.y.atan2(task.facing.x);
                let to = want.y.atan2(want.x);
                let left = ((to - yaw) * sign).rem_euclid(std::f64::consts::TAU);
                let step = HINTED_TURN_RATE * dt as f64;
                if left <= step || want.length_squared() < 1e-12 {
                    task.turn_hint = None;
                    want
                } else {
                    let y = yaw + sign * step;
                    DVec3::new(y.cos(), y.sin(), 0.0)
                }
            }
            None => {
                let slew = (dt as f64 / 0.2).clamp(0.0, 1.0);
                (task.facing + (want - task.facing) * slew).normalize_or_zero()
            }
        };
        let next = if next.length_squared() < 1e-12 { DVec3::X } else { next };
        // Never swing the arms or the load into something. Only in the
        // states where the machine turns freely: gripping, lifting and
        // setting down are close work that must go through with it.
        let free = matches!(
            task.state,
            StackState::Idle
                | StackState::Fetching
                | StackState::Engaging
                | StackState::Hauling
                | StackState::Lining
                | StackState::Withdrawing
                | StackState::Settling
        );
        let blocked = free.then(|| turn_blocked(task, board, plane, ground, crates, pos, next)).flatten();
        match blocked {
            Some(id) => task.trouble = Some(Trouble::TurnBlocked(id)),
            None => task.facing = next,
        }
    }

    // Known gap: the mast only moves in the states that step it, so
    // between jobs the clamp stays wherever `Withdrawing` left it —
    // measured at 0.85 m when the next `Engaging` began — and the machine
    // walks to its next crate with the arms in the air. `Withdrawing`
    // sets the rest-height *target*; nothing gets there until `Engaging`.
    //
    // Stepping the mast here for Idle/Fetching/Settling/Hauling was tried
    // and cost a placed crate: `--verify` went from `[2, 2, 1, 0]` to
    // `[2, 1, 1, 0]`, deterministically, with the second crate on spot 1
    // coming off after the next haul (measured with forks; the arms have
    // no collider either). The tines had no collider, so the
    // mechanism is not obvious and has not been measured; until it is,
    // a clamp riding high between jobs is the lesser fault.

    match task.state {
        StackState::Idle => {
            board.prune(plane, ground, crates, task.tuning);
            let chosen = choose_job(task, board, plane, ground, src, crates, pos);
            if chosen.from_skipped {
                task.skipped_spots.clear();
            }
            let Some(job) = chosen.job else {
                if let Some(id) = chosen.unpickable {
                    task.trouble = Some(Trouble::NoPickable(id));
                }
                return StackAction::NoJob;
            };
            let Some(next) = crates.iter().find(|c| c.id == job.cargo) else {
                return StackAction::NoJob;
            };

            // Walk to the tile *next to* the crate, not onto it: a goal
            // inside a solid object is a goal the agent grinds against
            // forever, because the crate is 1 m across and the walker's
            // acceptance radius is under half that.
            //
            // Known gap, measured: this puts the machine up to ~1.9 m to one
            // SIDE of the face it must drive in along, which `Engaging`
            // closes with a long sideways crab. Walking instead to a point
            // out on the crate's face-normal line was tried and is worse —
            // the path's final leg then points anywhere (arrivals at 90°
            // off the normal) and a crate near the floor's edge gets a
            // goal off the grid, so the fetch never completes. The real fix
            // is an explicit approach leg after the walk, not a different
            // walk goal.
            let side = pick_side(task, next, crates, plane, ground, src, pos).unwrap_or(DVec3::X);
            task.pick_from = Some(next.pos + side * 2.0);
            let approach = plane.pos_to_tile(next.pos + side * plane.tile_size_m as f64);
            agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
            // **Fetching ignores the ring.** A loose crate can easily be
            // lying inside it — the agent drops them nearby as it works —
            // and routing around a blocked ring to reach a crate *inside*
            // that ring is impossible, so the agent reports Blocked and
            // gives up on a crate it is standing next to. Measured: the
            // task stalled at one layer with two crates a metre away.
            //
            // The ring exists to stop the agent clipping the tower while
            // *carrying*, which is when the collision actually matters.
            if !plan_around(agent, plane, src, pos, &Default::default()) {
                task.blacklist_crate(job.cargo);
                return StackAction::NoJob;
            }
            task.target = Some(job.cargo);
            task.job = Some(job);
            task.fetch_at = Some(next.pos);
            task.rest_clock = 0.0;
            task.state = StackState::Fetching;
            StackAction::None
        }

        StackState::Fetching => {
            let Some(id) = task.target else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            // Gone: despawned, launched, or fallen off the world.
            let Some(info) = crates.iter().find(|c| c.id == id).copied() else {
                task.abandon(agent);
                return StackAction::None;
            };
            if info.carried_by_other {
                task.blacklist_crate(id);
                task.abandon(agent);
                return StackAction::None;
            }

            // The crate has moved since the route to it was planned — it
            // was still falling or rolling when it was chosen, or something
            // shoved it. Re-plan to the tile beside where it *is*; the
            // approach face is re-chosen from the crate's actual pose when
            // lining up.
            if task.fetch_at.is_some_and(|at| plane.flatten(info.pos - at).length() > FETCH_REPLAN_SHIFT) {
                // From a side it can still get round, now it is here.
                let Some(side) = pick_side(task, &info, crates, plane, ground, src, pos) else {
                    task.trouble = Some(Trouble::NoPickable(id));
                    task.blacklist_crate(id);
                    task.abandon(agent);
                    return StackAction::None;
                };
                task.pick_from = Some(info.pos + side * 2.0);
                let approach = plane.pos_to_tile(info.pos + side * plane.tile_size_m as f64);
                agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
                plan_around(agent, plane, src, pos, &Default::default());
                task.fetch_at = Some(info.pos);
            }

            // Close enough, and on the ground rather than mid-air.
            let reach = plane.flatten(info.pos - pos).length();
            // A walker that has stopped short of it (arrived at a tile the
            // crate has since been shoved off, or knocked off its route)
            // plans again from where it is. Left alone it stood there
            // fetching forever: measured after a quake, 15 minutes.
            if reach > task.tuning.pickup_reach && matches!(agent.state, AgentState::Idle | AgentState::Arrived) {
                let Some(side) = pick_side(task, &info, crates, plane, ground, src, pos) else {
                    task.trouble = Some(Trouble::NoPickable(id));
                    task.blacklist_crate(id);
                    task.abandon(agent);
                    return StackAction::None;
                };
                task.pick_from = Some(info.pos + side * 2.0);
                let approach = plane.pos_to_tile(info.pos + side * plane.tile_size_m as f64);
                agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
                if !plan_around(agent, plane, src, pos, &Default::default()) {
                    task.trouble = Some(Trouble::Stuck);
                    task.blacklist_crate(id);
                    task.abandon(agent);
                    return StackAction::None;
                }
                task.fetch_at = Some(info.pos);
            }
            let grounded = super::grounded(agent, pos, ground);
            if reach <= task.tuning.pickup_reach && grounded {
                // Not while it is still moving. Squaring up to a crate
                // that is still settling picks the face it had a moment
                // ago, and the arms close on it crooked. Wait for it to
                // come to rest — up to `settle_timeout`, so a crate that
                // never sleeps is still fetched.
                if !info.sleeping && task.rest_clock < task.tuning.settle_timeout {
                    task.rest_clock += dt;
                    agent.stop();
                    return StackAction::None;
                }
                // Stop, bring the grip to the crate's mid-height and open
                // the arms. The crate stays dynamic and stays where it is:
                // it is not picked up until the arms are shut on it.
                agent.stop();
                task.clamp.target = grip_target_for(&info, base);
                task.clamp.width_target = task.tuning.open_width;
                task.lift_clock = 0.0;
                task.state = StackState::Engaging;
                return StackAction::None;
            }

            // Getting nowhere, or nowhere to get to.
            if agent.stuck() || agent.state == AgentState::Blocked {
                task.trouble = Some(Trouble::Stuck);
                task.blacklist_crate(id);
                task.abandon(agent);
            }
            StackAction::None
        }

        StackState::Engaging => {
            let Some(id) = task.target else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            let Some(info) = crates.iter().find(|c| c.id == id).copied() else {
                // Nothing is held yet — the crate was dynamic all the way
                // through — so there is nothing to put down.
                task.abandon(agent);
                return StackAction::None;
            };

            task.lift_clock += dt;
            // Re-targeted every tick — idempotent, and the Fetching-edge
            // set stays — so a crate that moves during the line-up, or a
            // machine that shuffles onto different ground, still meets the
            // crate at its own mid-height.
            task.clamp.target = grip_target_for(&info, base);
            task.clamp.width_target = task.tuning.open_width;
            let arrived = task.clamp.step(&task.tuning, dt);

            // Step 1: square on to one face, a standoff back, arms clear.
            //
            // The walker put the machine *near* the crate on whatever
            // bearing its last path leg ran — usually across the crate
            // rather than at it. `approach_pose` picks the nearest
            // cardinal face instead, so the drive-in runs square to a face
            // and the arms pass along two sides rather than into a corner.
            let (stand, into) =
                approach_pose(info.pos, info.rot, task.pick_from.unwrap_or(pos), task.tuning.clamp_standoff);
            let lined_up = plane.flatten(pos - stand).length() <= task.tuning.creep_tolerance * 4.0;

            // Turned to face it, as well as the clamp at height and open.
            // Arms that reach out sideways past the thing they are
            // supposed to close on look exactly as wrong as they are.
            let aimed = task.facing.normalize_or_zero().dot(into) > 0.985;

            // Get square on to a face of the crate, a standoff back.
            //
            // The same three-leg manoeuvre the placement uses: turn to
            // face the spot, drive to it, turn to point at the crate. A
            // wheeled machine cannot do those at once.
            if !lined_up && task.lift_clock < task.tuning.creep_timeout {
                if let Some(act) =
                    drive_to_pose(task, plane, pos, stand, into, task.tuning.creep_speed)
                {
                    return act;
                }
            }

            if (!arrived || !aimed) && task.lift_clock < task.tuning.lift_timeout {
                return StackAction::None;
            }
            if task.lift_clock >= task.tuning.lift_timeout {
                task.blacklist_crate(id);
                task.abandon(agent);
                return StackAction::None;
            }

            // Lined up, square on, clamp at height, arms open and clear of
            // the crate. Now drive *in* — the machine moves, not the crate.
            task.creep_clock = 0.0;
            task.state = StackState::Inserting;
            StackAction::None
        }

        StackState::Inserting => {
            let Some(id) = task.target else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            let Some(info) = crates.iter().find(|c| c.id == id).copied() else {
                task.abandon(agent);
                return StackAction::None;
            };

            task.creep_clock += dt;
            if task.creep_clock >= task.tuning.creep_timeout {
                // Wedged on the way in. Give this crate up rather than
                // grinding against whatever is in the way forever.
                task.blacklist_crate(id);
                task.abandon(agent);
                return StackAction::None;
            }

            // The job may have been abandoned from under us — e.g. its
            // spot filled by another route — between ticks. Nothing is
            // held yet, so there is nothing to put down.
            if task.job.is_none() {
                task.abandon(agent);
                return StackAction::None;
            }

            // Where the machine must stand for the crate to be between its
            // arms: exactly `carry_forward` back along the facing.
            let want = DVec3::new(
                info.pos.x - task.facing.x * task.tuning.carry_forward,
                info.pos.y - task.facing.y * task.tuning.carry_forward,
                pos.z,
            );
            let remaining = creep_remaining(pos, task.facing, want);

            // Hoisted: also used below for the lateral correction and the
            // pickup-edge `Carry::offset`.
            let f = task.facing.normalize_or_zero();
            let f = if f.length_squared() < 0.5 { DVec3::X } else { f };
            let left = DVec3::new(-f.y, f.x, 0.0);

            // The crate's lateral position is re-read and corrected every
            // tick, not just once at `Engaging`'s `lined_up` latch — omni,
            // so a sideways component is a legal command here. `lat > 0`
            // means the crate sits to the machine's left (matches
            // the pickup edge's `d.dot(left)` below), and commanding
            // `+left` moves the machine that way, toward the crate's
            // centreline.
            let lat = (info.pos - pos).dot(left);
            // Deadband + floor + cap, or the correction stalls against
            // friction exactly as the forward creep once did, or
            // limit-cycles across the tolerance forever.
            let lat_v = if lat.abs() > task.tuning.creep_tolerance {
                lat.signum() * (lat.abs() * LATERAL_K).clamp(LATERAL_MIN, LATERAL_MAX)
            } else {
                0.0
            };

            if remaining > task.tuning.creep_tolerance || lat.abs() > task.tuning.creep_tolerance {
                // Quick until the tips reach the crate, then slow for the
                // part that actually matters.
                //
                // The whole insertion is only `CLAMP_REACH` of travel, but
                // the machine starts a standoff back from that — and the
                // approach half has nothing between it and the crate, so
                // creeping it at the delicate speed is time spent moving
                // through empty air.
                let tips_at = CLAMP_REACH + task.tuning.creep_tolerance;
                let cruise = if remaining > tips_at {
                    task.tuning.creep_speed
                } else {
                    task.tuning.insert_speed
                };
                // Brake into the stop rather than driving at full
                // speed until the tolerance is met.
                //
                // `Creep` sets velocity outright, so a machine still
                // doing `insert_speed` on the tick before it arrives
                // travels another `speed * dt` past the mark — and
                // the thing just past the mark is the crate. Measured
                // without this: the machine drove into the box and
                // pushed it two metres across the floor, with
                // `remaining` stuck at 0.14 m because the target was
                // moving away as fast as the machine closed on it.
                //
                // Tapering over `BRAKE_ZONE` rather than to zero at
                // the tolerance: a speed that reaches zero exactly
                // where the test passes is a machine that creeps the
                // last centimetre for ever.
                const BRAKE_ZONE: f64 = 0.25;
                let fwd = if remaining > task.tuning.creep_tolerance {
                    let taper = (remaining / BRAKE_ZONE).clamp(0.15, 1.0);
                    cruise * taper
                } else {
                    // Forward leg is already done; only the lateral
                    // correction below still has work to do.
                    0.0
                };
                return StackAction::Creep {
                    velocity: f * fwd + left * lat_v,
                };
            }

            // In position: the crate is between the arms. It becomes cargo
            // now, and the arms close on it.
            //
            // Record its actual pose *relative to the machine*, in the
            // facing frame — this is the whole carry model. The crate goes
            // kinematic where it lies; nothing moves it this tick, and the
            // caller stops the machine dead. Every later tick reproduces
            // that rigid relationship from wherever the machine has moved
            // to since.
            //
            // Except for one move, and that is the clamp's: closing pads
            // centre the crate between them and turn it square to them. A
            // crate lying a few degrees off the machine's heading, or a
            // few centimetres off its centreline, is where it ends up in a
            // forklift's tines; in a clamp it is pushed straight. So the
            // held pose is centred and square, and `Gripping` moves the
            // crate there from where it lay, in step with the arms.
            let d = info.pos - pos;
            let yaw = f.y.atan2(f.x) as f32;
            let lay = DVec3::new(d.dot(f), d.dot(left), info.pos.z - (base + task.clamp.height));
            // Level, not as it lay. A crate on a hillside is tilted by the
            // slope, and the clamp is square to gravity. Keeping the tilt
            // would carry it all the way to the stack and set it down on a
            // corner.
            let lay_rot = Quat::from_rotation_z(-yaw) * level(info.rot);
            let mut carry = Carry {
                id,
                half_extents: info.half_extents,
                offset: DVec3::new(lay.x, 0.0, lay.z),
                rot_offset: lay_rot,
                squaring: None,
            };
            carry.rot_offset = Quat::from_rotation_z(-carry.square_yaw() as f32) * lay_rot;
            carry.squaring = Some(Squaring { offset: lay, rot_offset: lay_rot, done: 0.0 });
            task.carry = Some(carry);
            task.target = None;
            task.clamp.width_target = task.tuning.grip_width;
            task.lift_clock = 0.0;
            task.state = StackState::Gripping;
            StackAction::Pickup { id }
        }

        StackState::Gripping => {
            let Some(mut carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            if !crates.iter().any(|c| c.id == carry.id) {
                // Vanished mid-grip: nothing to hand back.
                task.carry = None;
                task.abandon(agent);
                return StackAction::None;
            }

            // Standing still while the arms close: a machine that drifts
            // while gripping shoves the crate with one pad before the
            // other arrives.
            task.lift_clock += dt;
            let shut = task.clamp.step(&task.tuning, dt);
            // Squared up in step with the pads: half closed, half square.
            let span = (task.tuning.open_width - task.tuning.grip_width).max(1e-9);
            if let Some(sq) = carry.squaring.as_mut() {
                sq.done = ((task.tuning.open_width - task.clamp.width) / span).clamp(0.0, 1.0);
            }
            task.carry = Some(carry);
            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);

            // The job may have gone from under us between ticks.
            let Some(job) = task.job else {
                return give_up(task, agent, pose);
            };
            if !shut {
                if task.lift_clock >= task.tuning.lift_timeout {
                    return give_up(task, agent, pose);
                }
                return StackAction::Creep { velocity: DVec3::ZERO };
            }

            // Shut: held, square and centred.
            carry.squaring = None;
            task.carry = Some(carry);
            task.final_approach = false;
            task.place_from = None;
            task.pick_from = None;
            task.lift_clock = 0.0;
            // Step 3: lift a little, not to full height. Travelling with
            // the load high is what makes a laden machine tip. Relative
            // to where the grip already is — the crate's own mid-height,
            // wherever that was.
            task.clamp.target = task.clamp.height + task.tuning.place_clearance;
            task.state = StackState::Lifting;

            // Plan the haul before lifting, and put the crate straight back
            // down if there is nowhere to take it — no spot reachable at
            // all.
            let blocked = board.blocked_tiles();
            let depth = (task.tuning.haul_standoff / plane.tile_size_m as f64).ceil() as i32;
            let approach = placing_tile_at(plane, src, &blocked, pos, board.column(job.spot, plane, ground), depth);
            agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
            if !plan_around(agent, plane, src, pos, &blocked)
                && !retarget(task, agent, board, plane, ground, src, crates, pos)
            {
                task.blacklist_crate(carry.id);
                return give_up(task, agent, pose);
            }
            // `retarget` leaves the task `Hauling`; this one lifts first.
            task.state = StackState::Lifting;
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Lifting => {
            let Some(carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            if !crates.iter().any(|c| c.id == carry.id) {
                // The crate vanished mid-lift. Deliberately *not* a
                // release: there is no body to hand back, and emitting
                // one for a despawned id leaves the caller's lookup
                // returning `None` — so the crate would come back still
                // kinematic if it ever reappeared.
                task.carry = None;
                task.blacklist_crate(carry.id);
                task.abandon(agent);
                return StackAction::None;
            }

            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);

            // Tipped over while lifting: put it down where it is rather
            // than swinging it around.
            if tipped(agent_transform, ground, task.tuning) {
                return give_up(task, agent, pose);
            }

            task.lift_clock += dt;
            if task.lift_clock >= task.tuning.lift_timeout {
                return give_up(task, agent, pose);
            }

            if task.clamp.step(&task.tuning, dt) {
                task.lift_clock = 0.0;
                task.state = StackState::Hauling;
            }
            // Stationary — "lift, THEN move". The machine was already
            // stopped dead by the `Pickup` edge; this just holds that
            // stop while the mast finishes travelling.
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Raising => {
            let Some(carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            if !crates.iter().any(|c| c.id == carry.id) {
                task.carry = None;
                task.abandon(agent);
                return StackAction::None;
            }

            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);
            // Cargo is in hand, so set it down rather than drop to Idle.
            let Some(job) = task.job else {
                return give_up(task, agent, pose);
            };
            if tipped(agent_transform, ground, task.tuning) {
                return give_up(task, agent, pose);
            }

            // Re-read the live top every tick rather than latching it on
            // entry. A tower knocked from two layers to none while the
            // mast is travelling would otherwise get its next crate
            // placed at 2.5 m and dropped two metres onto the floor — the
            // floor fallback in `place_target` lowers the target right
            // along with it.
            let (top, _) = board.place_target(job.spot, plane, ground, crates, task.tuning);
            // Step 6: the measured top face **plus a little bit**, so the
            // load clears the crate below on the way in rather than being
            // dragged across its top face.
            task.clamp.target =
                place_grip_height(top.z, carry, base, task.tuning)
                    + task.tuning.place_clearance;

            task.lift_clock += dt;
            let timed_out = task.lift_clock >= task.tuning.lift_timeout;
            if !task.clamp.step(&task.tuning, dt) && !timed_out {
                return StackAction::Creep { velocity: DVec3::ZERO };
            }
            if timed_out {
                return give_up(task, agent, pose);
            }

            // At height, still standing off the pile. Step 5: go in.
            task.lift_clock = 0.0;
            task.creep_clock = 0.0;
            // A fresh placement starts unaligned; the latch belongs to
            // this one manoeuvre and must not carry over from the last.
            task.aligned = false;
            task.state = StackState::Lining;
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Lining => {
            let Some(carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            if !crates.iter().any(|c| c.id == carry.id) {
                task.carry = None;
                task.abandon(agent);
                return StackAction::None;
            }

            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);
            // Cargo is in hand, so set it down rather than drop to Idle.
            let Some(job) = task.job else {
                return give_up(task, agent, pose);
            };
            let (column, rot) = board.place_target(job.spot, plane, ground, crates, task.tuning);

            task.creep_clock += dt;
            if task.creep_clock >= task.tuning.creep_timeout {
                // Could not get the load over the column — something is in
                // the way. Take it to the next spot, and only put it down
                // where it stands if there is none.
                if retarget(task, agent, board, plane, ground, src, crates, pos) {
                    return StackAction::None;
                }
                return give_up(task, agent, pose);
            }

            // Creep in until the **cargo** is over the column. The load is
            // already at height, so this passes over the pile rather than
            // through it — which is the whole reason the raise happens
            // before this and not after.
            // Drive **forward** until the cargo is over the column.
            //
            // The load rides at a fixed offset from the machine, in the
            // facing frame — `carry.offset` — so where the cargo ends up
            // is decided by how far the machine drives, not by steering
            // the cargo directly. Creeping along `column - pose.pos`
            // instead asks the machine to move in a direction that
            // does not close that gap, and it sat there until the
            // timeout. Built from the offset rather than the constant
            // `carry_forward`, because a crate can be picked up
            // off-centre from the nominal carry point, and it is the
            // *crate*, not that nominal point, that has to land on the
            // column.
            let f = task.facing.normalize_or_zero();
            let left = DVec3::new(-f.y, f.x, 0.0);
            let want = column - (f * carry.offset.x + left * carry.offset.y);
            let want = DVec3::new(want.x, want.y, pos.z);
            // Get to the pose the load needs, then drive in.
            //
            // `drive_to_pose` is the three-leg manoeuvre — turn, drive,
            // turn — and it is what a wheeled machine can actually do.
            // Correcting position and heading together does not converge;
            // see that function's docs for the measurement.
            //
            // The pose is out at the standoff, not up against the tower:
            // aligning at `carry_forward` puts the load over the stack
            // while the machine is still turning, and the crates touch.
            let (stand, into) =
                approach_pose(column, rot, task.place_from.unwrap_or(pos), task.tuning.clamp_standoff);
            // Twisted by the load's own residual square-up, so the
            // *cargo* — not just the machine — arrives square to the box
            // below. See `Carry::square_yaw`.
            let into = yawed(into, -carry.square_yaw());

            // Latched: once the standoff pose is reached this is never
            // re-evaluated, or the drive-in below moves the machine off
            // the spot and this sends it straight back. See `aligned`.
            if !task.aligned {
                // The standoff leg: nothing is near the standoff pose on
                // this approach, so it runs at jockeying speed rather than
                // the delicate insert speed — mirrors `Engaging`'s own
                // standoff leg, which uses `creep_speed` for the same
                // reason. `insert_speed` stays reserved for the drive-in
                // below, which is the leg that passes over the pile.
                if let Some(act) =
                    drive_to_pose(task, plane, pos, stand, into, task.tuning.creep_speed)
                {
                    return act;
                }
                task.aligned = true;
            }

            // In over the column, along the facing.
            //
            // The floor is a speed, not a fraction, for the reason
            // `drive_to_pose` documents: the solver still applies
            // friction, and a command below what friction cancels is
            // a machine that does not move at all.
            let remaining = creep_remaining(pos, task.facing, want);

            // The load's lateral position over the column is re-read and
            // corrected every tick, exactly as `Inserting` corrects it
            // against the crate being picked up — `drive_to_pose`'s
            // standoff-pose latch above only gets the machine within
            // `on_spot` (`creep_tolerance * 2`) laterally, and without this
            // the drive-in below closed only the forward axis, so a stack
            // that had crept landed centred on nothing: measured 2.4–4.8 cm
            // off before this. `column - pos` is the vector from the
            // machine to the target column; the crate itself sits
            // `carry.offset.y` further along `left` than the machine does
            // (see `carried_pose`), so that offset is subtracted back out
            // to get the crate's own lateral error.
            let lat = (column - pos).dot(left) - carry.offset.y;
            let lat_v = if lat.abs() > task.tuning.creep_tolerance {
                lat.signum() * (lat.abs() * LATERAL_K).clamp(LATERAL_MIN, LATERAL_MAX)
            } else {
                0.0
            };

            if remaining.abs() > task.tuning.creep_tolerance || lat.abs() > task.tuning.creep_tolerance {
                const BRAKE_ZONE: f64 = 0.25;
                const CRAWL: f64 = 0.35;
                let fwd = if remaining.abs() > task.tuning.creep_tolerance {
                    let taper = (remaining.abs() / BRAKE_ZONE).clamp(0.0, 1.0);
                    (task.tuning.insert_speed * taper).max(CRAWL) * remaining.signum()
                } else {
                    // Forward leg is already done; only the lateral
                    // correction below still has work to do.
                    0.0
                };
                return StackAction::Creep {
                    velocity: task.facing * fwd + left * lat_v,
                };
            }

            // Over the column and at height. Steps 6 and 7 are `Placing`.
            task.lift_clock = 0.0;
            task.state = StackState::Placing;
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Placing => {
            let Some(carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            if !crates.iter().any(|c| c.id == carry.id) {
                task.carry = None;
                task.abandon(agent);
                return StackAction::None;
            }

            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);
            // Cargo is in hand, so set it down rather than drop to Idle.
            let Some(job) = task.job else {
                return give_up(task, agent, pose);
            };
            if tipped(agent_transform, ground, task.tuning) {
                return give_up(task, agent, pose);
            }

            // Step 7: down until the load is resting on the measured top
            // face — its bottom `set_down_gap` above it — the same target
            // `Raising` overshot by `place_clearance`.
            let (top, _) = board.place_target(job.spot, plane, ground, crates, task.tuning);
            task.clamp.target = place_grip_height(top.z, carry, base, task.tuning);

            task.lift_clock += dt;
            let timed_out = task.lift_clock >= task.tuning.lift_timeout;
            if !task.clamp.step(&task.tuning, dt) && !timed_out {
                return StackAction::Creep { velocity: DVec3::ZERO };
            }

            // Resting on the stack. Let go **where the clamp holds it**,
            // not at the column.
            //
            // Releasing at the column is what made the crate jump at this
            // end of the haul: the agent stands off the stack, so the
            // cargo was teleported the remaining distance to the tower on
            // the frame it was let go. A machine sets its load down where
            // it is holding it; if that is not over the tower, the agent
            // has not driven close enough, and that is a placement problem
            // rather than something to paper over by flinging.
            //
            // The rotation is the carried `pose.rot`, not identity. The
            // load was already aimed square to the stack below during
            // `Lining` — see `Carry::square_yaw` and where it twists the
            // approach heading — so it lands square without a snap here.
            // Squaring at the release used to be load-bearing when the
            // carry followed the machine's raw facing outright; now the
            // carry is a rigid child of the machine and the squaring
            // already happened upstream.
            let drop = CarryPose { pos: pose.pos, rot: pose.rot };
            task.carry = None;
            board.record_placed(job.spot, carry.id);
            task.settle_clock = 0.0;
            task.lift_clock = 0.0;
            task.creep_clock = 0.0;
            // Step 8 comes next: open the arms off it, then back straight
            // out before turning away.
            task.withdraw_from = Some(pos);
            task.clamp.width_target = task.tuning.open_width;
            task.state = StackState::Releasing;
            let _ = timed_out;

            // The agent is deliberately *not* given a goal here. It backs
            // straight out under `Withdrawing` first; routing away while
            // the arms are still either side of the stack is what sweeps
            // them through it.
            agent.stop();

            // Released resting on the *measured* top face, `set_down_gap`
            // above it, at rest: set down, not dropped. The downward nudge
            // `RELEASE_SPEED` gives an emergency release is for a crate let
            // go in mid-air.
            StackAction::Release {
                id: carry.id,
                pose: drop,
                velocity: DVec3::ZERO,
            }
        }

        StackState::Releasing => {
            // Standing still while the arms open: backing off with one pad
            // still on the crate drags it off the stack.
            task.lift_clock += dt;
            if !task.clamp.step(&task.tuning, dt) && task.lift_clock < task.tuning.lift_timeout {
                return StackAction::Creep { velocity: DVec3::ZERO };
            }
            task.lift_clock = 0.0;
            task.creep_clock = 0.0;
            task.state = StackState::Withdrawing;
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Withdrawing => {
            task.creep_clock += dt;
            task.clamp.step(&task.tuning, dt);

            let started = task.withdraw_from.unwrap_or(pos);
            let travelled = plane.flatten(pos - started).length();
            // Far enough that the arm tips are clear of the crate's near
            // face — which is the *arm reach*, not the whole carry
            // offset. The load sat `carry_forward` out, but the tips only
            // ever reached `CLAMP_REACH` past the chassis, so backing the
            // full offset reverses half a metre further than it needs to
            // and costs 290 ticks a cycle.
            let clear = travelled >= CLAMP_REACH + task.tuning.creep_tolerance;

            if !clear && task.creep_clock < task.tuning.creep_timeout {
                return StackAction::Creep {
                    velocity: -task.facing * task.tuning.creep_speed,
                };
            }

            // Clear of the stack. Step 9: back to rest height, and only
            // now is it safe to turn away and look for the next one.
            task.withdraw_from = None;
            task.creep_clock = 0.0;
            task.park_clamp();
            task.state = StackState::Settling;
            StackAction::None
        }

        StackState::Hauling => {
            let Some(carry) = task.carry else {
                task.state = StackState::Idle;
                return StackAction::None;
            };
            let pose = carried_pose(pos, task.facing, task.clamp, carry, base);

            // Tipped over: the hold point has swung out over open space
            // and the cargo is sweeping the scene sideways. Put it down
            // where it is rather than carrying on.
            if tipped(agent_transform, ground, task.tuning) {
                return give_up(task, agent, pose);
            }

            // Cargo is in hand, so set it down rather than drop to Idle.
            let Some(job) = task.job else {
                return give_up(task, agent, pose);
            };
            // Can't get there: wedged on the way, or no route at all. Take
            // the load to the next spot with room instead, and only put it
            // down where it stands if there is none. Checked **before**
            // the final approach below, which returns early: a crate
            // sitting where the machine has to stand stalls it right there,
            // and checking only afterwards left it stalled for good.
            if agent.stuck() || agent.state == AgentState::Blocked {
                task.trouble = Some(Trouble::Stuck);
                if task.supervised {
                    // Stuck with a load: the supervisor decides whether to
                    // back out, try another spot or set it down.
                    task.state = StackState::Stalled;
                    agent.stop();
                    return StackAction::Creep { velocity: DVec3::ZERO };
                }
                if retarget(task, agent, board, plane, ground, src, crates, pos) {
                    return StackAction::None;
                }
                return give_up(task, agent, pose);
            }

            let (column, rot) = board.place_target(job.spot, plane, ground, crates, task.tuning);

            // Place when the *agent* is close enough, not when the cargo
            // happens to be over the column.
            //
            // Gating on the cargo looks more precise and is much worse:
            // the agent is sent to a tile beside the site, so whether its
            // cargo lands over the column depends on it stopping at
            // exactly `carry_forward` while facing the right way. Missing
            // that window means it never places at all — measured, the
            // agent hauled a crate in circles indefinitely with the cargo
            // 0.45 m from a 0.25 m tolerance.
            //
            // The drop pose puts the crate on the column regardless, so
            // the cargo's own position at the moment of release decides
            // nothing.
            let offset = plane.flatten(pos - column).length();
            if offset <= task.tuning.place_reach {
                // Close enough to aim: drive at a standing spot one
                // `carry_forward` short of the tower, so the arms — and
                // the cargo riding on them — end up over the pile.
                //
                // The direction is taken from where the agent *is*, once,
                // rather than from `facing`. Deriving it from `facing`
                // makes the goal move as the robot turns toward it, so
                // the agent chases a point that keeps sliding away and
                // the haul never finishes. Measured: stuck in `Hauling`
                // for the whole run.
                //
                // Set **once**, on the tick the approach begins.
                // `set_goal` clears the agent's path, so calling it every
                // tick re-plans from scratch every tick and the agent
                // never takes a single step — measured as a haul that ran
                // for the entire scene without arriving.
                if !task.final_approach {
                    task.final_approach = true;
                    //
                    // Aim *through* the tower rather than at a standing
                    // spot short of it, and stop on the cargo instead.
                    //
                    // Picking a spot means predicting where the walker
                    // will come to rest, and it does not stop on its goal
                    // — it stops within `goal_radius`, on whichever side
                    // it happened to approach from. Measured: aiming at
                    // `carry_forward` left the agent 1.52 m out with the
                    // load 0.47 m short; aiming at `carry_forward -
                    // goal_radius` put it 0.30 m out with the load 0.75 m
                    // *past*. Splitting the difference is tuning to
                    // noise.
                    //
                    // Driving through and stopping on the load is the
                    // measurement that actually matters, and it has no
                    // constant in it.
                    //
                    // Stop **short**, by the same standoff a pickup uses.
                    // The haul used to aim through the tower and drive
                    // right up to it, so the load was already over the
                    // pile by the time the mast moved — and raising a
                    // crate through the stack it is about to sit on is
                    // how a machine knocks its own work down. Lining up
                    // and lifting happen out here; going in is `Lining`'s
                    // job, after the mast is at height.
                    //
                    // The standing spot is on a **face normal** of what is
                    // already on the pile, not on the bearing the machine
                    // happened to arrive from. Approaching off-axis puts
                    // the load down rotated against the box below it,
                    // which is the same skew the pickup end had.
                    // `column`/`rot` were already read from `place_target`
                    // above, once for this tick — both arms unified, since
                    // `place_target` itself already falls back to the
                    // column at `Quat::IDENTITY` when nothing is stacked.
                    // Computed once, here, at the latch by design:
                    // `set_goal` clears the path, so recomputing every
                    // tick would re-plan every tick and the agent would
                    // never take a step (see above). `Lining` is what
                    // corrects per tick, once the mast is at height.
                    // From a free side: the one facing the machine if its
                    // lane is clear out past the standoff, else the next.
                    let depth = (task.tuning.haul_standoff / plane.tile_size_m as f64).ceil() as i32;
                    let side = placing_tile_at(plane, src, &board.blocked_tiles(), pos, column, depth);
                    let from = plane.tile_center(side.0, side.1, ground);
                    task.place_from = Some(from);
                    let (aim, _) =
                        approach_pose(column, rot, from, task.tuning.haul_standoff);
                    agent.set_goal(DVec3::new(aim.x, aim.y, ground.height(DVec2::new(aim.x, aim.y))));
                    // Planned with the stack **unblocked**. The standing
                    // spot is inside the site tile, and
                    // `astar_tile_grid` returns no route at all for a
                    // goal that is itself blocked — so with the ring in
                    // place the approach never planned, the agent
                    // reported `Blocked`, and the load only arrived by
                    // the luck of the facing slew dragging it there.
                    //
                    // The ring keeps the agent from clipping the tower
                    // while walking *past* it. Driving up to set a load
                    // down is the one time it has to be let in.
                    plan_around(agent, plane, src, pos, &Default::default());
                }

                // Stop and raise once the **cargo** is over the column.
                // Arriving at its own goal is not the same as having the
                // load in place, and releasing before it is means
                // flinging the crate the rest of the way — the teleport
                // at this end of the haul.
                // Step 4 ends at the standoff, not on top of the pile.
                // Raising happens out here, and only then does the
                // machine go in — which is `Lining`.
                //
                // Gated on the walker having arrived, **not** on also being
                // within `haul_standoff + goal_radius` of the column. That
                // window was 2 cm too tight to be reliable: when the
                // standing spot is on the tile the machine already stands
                // on, the route is empty, the walker reports `Arrived`
                // without moving, and a machine 2.98 m out against a
                // 2.96 m window waited there for good. Where it stops does
                // not matter here — this branch only runs inside
                // `place_reach`, where the load is still clear of the
                // pile, and `Lining` drives it to the exact pose.
                //
                // Or near enough the standing spot, which is the same
                // argument: `Lining` takes it the rest of the way. The
                // walker brakes hard into its goal and then inches the last
                // few tens of centimetres, and beside a standing stack its
                // avoidance pushes back against that, so it settled in at a
                // few centimetres a second. Measured on 1 m tiles: 1.5 to
                // 6.5 s of every placement spent crawling there.
                //
                // Only once it has slowed, though: near the spot it can
                // still be braking from walking pace, and raising stops the
                // machine dead, which from 1.2 m/s was a jolt.
                let near = task.speed <= CRAWL_SPEED
                    && agent.goal.is_some_and(|g| plane.flatten(g - pos).length() <= agent.tuning.goal_radius * 1.5);
                if agent.state == AgentState::Arrived || near {
                    agent.stop();
                    task.lift_clock = 0.0;
                    task.creep_clock = 0.0;
                    task.state = StackState::Raising;
                }
                // `None`, not a `Creep::ZERO`: `Hauling` is the walker's
                // state, not a manoeuvre — `manoeuvring()` does not
                // include it, so `super::drive_agent` is still driving
                // the body this tick. `Creep` would write velocity
                // outright and fight the walker's own command; `None`
                // lets the machine coast the one tick it takes to notice
                // it has arrived, with the load riding over the pile
                // exactly as `carried_pose` places it regardless.
                return StackAction::None;
            }

            StackAction::None
        }

        StackState::Stalled => {
            // Keep reporting while stalled, so a supervisor that looks late
            // still sees why.
            task.trouble = task.trouble.or(Some(Trouble::Stuck));
            StackAction::Creep { velocity: DVec3::ZERO }
        }

        StackState::Settling => {
            task.settle_clock += dt;
            // No cargo held here, so there is nothing to set down.
            let Some(job) = task.job else {
                task.job = None;
                task.state = StackState::Idle;
                return StackAction::None;
            };

            // Chain-anchored: is the topmost crate actually resting on
            // the one below it, rather than measured against the fixed
            // tile the stack was started on. See `JobBoard::chain`.
            if board.top_placed(job.spot, plane, ground, crates, task.tuning).is_some_and(|k| k.sleeping) {
                task.job = None;
                task.state = StackState::Idle;
                return StackAction::None;
            }

            // A crate that has been rocking for several seconds is not
            // going to settle. Re-deriving the pile next tick is the
            // recovery, and it is why the chain counts from the world
            // rather than from a tally.
            if task.settle_clock >= task.tuning.settle_timeout {
                task.job = None;
                task.state = StackState::Idle;
            }
            StackAction::None
        }
    }
}

/// The direction one of a box's side faces looks, flattened onto the
/// ground: whichever of its three axes is nearest horizontal.
///
/// Not simply its local X. A crate can lie on any face, and on its side
/// its X points up — flattened, that is nothing, and squaring up to it
/// squared up to an arbitrary direction. Measured: crates dropped on their
/// sides were approached at an angle and carried up to 40 degrees crooked
/// in the clamp, while every upright one was square.
fn face_axis(rot: Quat) -> DVec3 {
    let axis = [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z]
        .map(|a| (rot * a).as_dvec3())
        .into_iter()
        .min_by(|a, b| a.z.abs().total_cmp(&b.z.abs()))
        .unwrap_or(DVec3::X);
    let flat = DVec3::new(axis.x, axis.y, 0.0).normalize_or_zero();
    if flat.length_squared() < 0.5 { DVec3::X } else { flat }
}

/// `rot` with its tilt taken out: whichever of the box's axes is nearest
/// vertical is turned to point straight up (or down) by the smallest
/// rotation that does it. The box keeps its heading and which face is on
/// top, which is what a crate squared up between two pads keeps.
fn level(rot: Quat) -> Quat {
    let axes = [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z].map(|a| rot * a);
    let up = axes
        .into_iter()
        .max_by(|a, b| a.z.abs().total_cmp(&b.z.abs()))
        .unwrap_or(glam::Vec3::Z);
    let to = if up.z >= 0.0 { glam::Vec3::Z } else { glam::Vec3::NEG_Z };
    (Quat::from_rotation_arc(up, to) * rot).normalize()
}

/// The grip height that meets `crate_` at its mid-height, measured from
/// the mast base.
///
/// Wherever the crate lies — above the machine or below it on a hill — the
/// pads close on its middle. There is nothing to keep out of the ground:
/// a crate's middle is half a crate above whatever it is resting on.
fn grip_target_for(crate_: &CrateInfo, base: f64) -> f64 {
    crate_.pos.z - base
}

/// Plan the agent's route to its goal around the crates in its obstacle
/// list as well as the tiles in `extra`.
///
/// The obstacles' tiles are blocked for the search except the ones the
/// route starts and ends on: A* finds no route at all to a blocked goal,
/// and a machine standing next to a crate may have it spilling into its
/// own tile. If nothing gets through — a crate boxed in by others, say —
/// it plans as it used to, through them, and leaves the steering to find
/// a way round on the spot; a machine that walks into a crate is better
/// than one that gives up on the job.
fn plan_around<T: TileSource>(
    agent: &mut Agent3D,
    plane: NavPlane,
    src: &T,
    from: DVec3,
    extra: &HashSet<(i32, i32)>,
) -> bool {
    let mut blocked = plane.blocked_cells_from(&agent.obstacles, agent.avoid.self_radius);
    blocked.extend(extra.iter().copied());
    blocked.remove(&plane.pos_to_tile(from));
    if let Some(goal) = agent.goal {
        blocked.remove(&plane.pos_to_tile(goal));
    }
    super::replan(agent, plane, src, from, &blocked) || super::replan(agent, plane, src, from, extra)
}

/// Give up on the job's spot for a while and send the load to the next
/// spot with room that a route reaches, walking there from `from`.
///
/// Returns whether one was found; the task is then `Hauling` toward it,
/// with the haul's approach reset. Every spot tried and found unreachable
/// is skipped too, so a load is not sent round the same blocked spots.
#[allow(clippy::too_many_arguments)]
fn retarget<T: TileSource>(
    task: &mut StackTask,
    agent: &mut Agent3D,
    board: &JobBoard,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    crates: &[CrateInfo],
    from: DVec3,
) -> bool {
    let Some(job) = task.job else { return false };
    task.skip_spot(job.spot);
    // Without the load itself, which would read as a stray over whichever
    // spot it is held above.
    let others: Vec<CrateInfo> = crates.iter().filter(|c| c.id != job.cargo).copied().collect();
    while let Some(spot) = board.open_spot(plane, ground, &others, task.tuning, |s| task.spot_skipped(s)) {
        let blocked = board.blocked_tiles();
        let depth = (task.tuning.haul_standoff / plane.tile_size_m as f64).ceil() as i32;
        let approach = placing_tile_at(plane, src, &blocked, from, board.column(spot, plane, ground), depth);
        agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
        if plan_around(agent, plane, src, from, &blocked) {
            task.job = Some(Job { cargo: job.cargo, spot });
            task.final_approach = false;
            task.place_from = None;
            task.state = StackState::Hauling;
            return true;
        }
        task.skip_spot(spot);
    }
    false
}

/// A step has failed while holding a load. Unsupervised, put it down where
/// it is, as the task always has. Supervised, stop and hold it, and say so:
/// letting go is the supervisor's decision, and it may have a better one
/// than dropping a crate off the ground wherever the machine stands.
fn give_up(task: &mut StackTask, agent: &mut Agent3D, pose: CarryPose) -> StackAction {
    if task.supervised && task.carry.is_some() {
        task.state = StackState::Stalled;
        task.trouble = Some(Trouble::WouldDrop);
        agent.stop();
        return StackAction::Creep { velocity: DVec3::ZERO };
    }
    release_here(task, agent, pose)
}

/// Give a stalled or interrupted task its machine back.
///
/// Empty-handed, it starts over from Idle. Holding a load, it plans the haul
/// afresh from where it now stands: to the spot it was going to, else to
/// another with room. Returns false, and stays [`StackState::Stalled`], if
/// there is nowhere it can take the load from here.
#[allow(clippy::too_many_arguments)]
pub fn resume_stacker<T: TileSource>(
    task: &mut StackTask,
    agent: &mut Agent3D,
    board: &JobBoard,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    crates: &[CrateInfo],
    pos: DVec3,
) -> bool {
    task.trouble = None;
    task.turn_hint = None;
    task.final_approach = false;
    task.place_from = None;
    task.creep_clock = 0.0;
    task.lift_clock = 0.0;
    task.last_pos = None;
    if task.carry.is_none() {
        task.abandon(agent);
        return true;
    }
    task.state = StackState::Hauling;
    if let Some(job) = task.job.filter(|j| !task.spot_skipped(j.spot)) {
        let blocked = board.blocked_tiles();
        let depth = (task.tuning.haul_standoff / plane.tile_size_m as f64).ceil() as i32;
        let approach = placing_tile_at(plane, src, &blocked, pos, board.column(job.spot, plane, ground), depth);
        agent.set_goal(plane.tile_center(approach.0, approach.1, ground));
        if plan_around(agent, plane, src, pos, &blocked) {
            return true;
        }
    }
    if retarget(task, agent, board, plane, ground, src, crates, pos) {
        return true;
    }
    task.state = StackState::Stalled;
    false
}

/// Put the load down where the machine stands, **on the ground**: lowered
/// to rest on what is under it rather than let go wherever the arms are.
/// The task goes Idle. For a supervisor that has found somewhere clear to
/// set a load down; the crate is a loose one after this, like any other.
pub fn release_on_ground(task: &mut StackTask, agent: &mut Agent3D, ground: &Heightfield, pos: DVec3) -> StackAction {
    let Some(carry) = task.carry else { return StackAction::None };
    let base = mast_base(ground, pos);
    let mut pose = carried_pose(pos, task.facing, task.clamp, carry, base);
    pose.pos.z = ground.height(glam::DVec2::new(pose.pos.x, pose.pos.y)) + carry.half_extents[2];
    task.carry = None;
    task.job = None;
    task.target = None;
    task.state = StackState::Idle;
    task.trouble = None;
    agent.stop();
    task.clamp.target = task.tuning.clamp_rest_height;
    task.clamp.width_target = task.tuning.open_width;
    StackAction::Release { id: carry.id, pose, velocity: DVec3::ZERO }
}

/// Put the carried crate down where the agent is standing.
fn release_here(task: &mut StackTask, agent: &mut Agent3D, pose: CarryPose) -> StackAction {
    let Some(carry) = task.carry.take() else {
        return StackAction::None;
    };
    task.job = None;
    task.state = StackState::Idle;
    agent.stop();
    // Reset the clamp rather than leaving it wherever the abandoned carry
    // left it — otherwise the next pickup starts with the arms shut at
    // some arbitrary height instead of parked open.
    task.park_clamp();
    // The pose is handed back as-is, including its rotation — an
    // emergency drop (tipped over, timed out, wedged) does not square the
    // crate up the way a normal `Placing` release does, and a crate that
    // lands on a corner here is an accepted caveat of bailing out rather
    // than something this path tries to fix.
    StackAction::Release {
        id: carry.id,
        pose,
        velocity: DVec3::new(0.0, 0.0, -RELEASE_SPEED),
    }
}

/// Where a machine should stand to put its arms either side of a crate.
///
/// Square on to one face, `standoff` back from the crate's centre along
/// that face's normal, so driving straight forward from here takes the
/// arms in along two faces of the crate rather than
/// across a corner.
///
/// # Why a cardinal face and not the bearing to the crate
///
/// A crate is a box. Approaching on the bearing the machine happens to
/// arrive on means meeting it at whatever angle that is, and an arm
/// entering a box off-axis catches a corner and shoves it. Picking the
/// nearest face makes the approach square by construction, and the four
/// faces are exactly the four directions a 4-connected route can leave
/// from anyway.
pub fn approach_pose(
    crate_pos: DVec3,
    crate_rot: Quat,
    from: DVec3,
    standoff: f64,
) -> (DVec3, DVec3) {
    let d = DVec3::new(from.x - crate_pos.x, from.y - crate_pos.y, 0.0);

    // The crate's **own** four faces, not the world's.
    //
    // Squaring up to world axes lines the machine up with north rather
    // than with the box, so a crate lying at any other angle got picked
    // up skew — and then snapped straight as it became cargo, which
    // reads as the box magically squaring itself in the clamp. A machine
    // lines up with its load.
    let face_x = face_axis(crate_rot);
    let face_y = DVec3::new(-face_x.y, face_x.x, 0.0);

    // Whichever of the four is most directly toward the approach.
    let (along_x, along_y) = (d.dot(face_x), d.dot(face_y));
    let normal = if d.length_squared() < 1e-12 {
        face_x
    } else if along_x.abs() >= along_y.abs() {
        face_x * along_x.signum()
    } else {
        face_y * along_y.signum()
    };
    let stand = DVec3::new(
        crate_pos.x + normal.x * standoff,
        crate_pos.y + normal.y * standoff,
        from.z,
    );
    // Facing is *into* the crate, the opposite of the face normal.
    (stand, -normal)
}

/// Rotate a vector about Z by `by` radians, in the XY plane.
///
/// `glam::Quat * DVec3` does not exist — the crate's quaternions only
/// multiply `Vec3`/`DVec3` isn't implemented for `Quat` at all here — so
/// planar aiming corrections go through this instead of building a
/// throwaway quaternion for a rotation that is two dimensional anyway.
fn yawed(v: DVec3, by: f64) -> DVec3 {
    let (s, c) = by.sin_cos();
    DVec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
}

/// How far a machine still has to creep, along its own facing, to put
/// the arms where they should be.
///
/// Positive means forward, negative means back out. The result is signed
/// distance along `facing` only: sideways error is deliberately ignored,
/// because a clamp already lined up on a face has none worth correcting
/// and chasing it would make the machine crab sideways into the crate.
///
/// # Why this is not the walker's job
///
/// [`super::drive_agent`] routes over tiles and stops within
/// `goal_radius` — 0.30 m by default, on whichever side it approached
/// from. Putting arms around a crate needs a tolerance an order of magnitude tighter
/// than that along one axis. So the approach uses the walker to get
/// *near* and this to close the last half metre, which is the same split
/// a real machine makes between driving and jockeying.
pub fn creep_remaining(pos: DVec3, facing: DVec3, want: DVec3) -> f64 {
    let f = DVec3::new(facing.x, facing.y, 0.0).normalize_or_zero();
    if f.length_squared() < 0.5 {
        return 0.0;
    }
    DVec3::new(want.x - pos.x, want.y - pos.y, 0.0).dot(f)
}

/// Move a machine with omni wheels to a pose: position `stand`, heading
/// `face`.
///
/// Returns `None` once it is there, and otherwise the action for this
/// tick.
///
/// # Why this is one move and not three legs
///
/// These machines have omni wheels, so translation and rotation are
/// independent: the body can slide in any direction regardless of which
/// way it points. That makes "get to this pose" a single move — drive
/// straight at the spot while turning to the final heading — rather than
/// the turn/drive/turn a wheeled machine is stuck with.
///
/// It is worth saying why, because the wheeled version was tried and it
/// is genuinely hard. The reachable set from a pose is "along the current
/// heading", so position and heading cannot both be corrected at once:
/// turning does not reduce the distance, and a controller that tests both
/// together has no gradient to follow. Measured going round in circles,
/// the offset grew from 1.7 m to 3.1 m while the cross-track error
/// flipped sign every second. Splitting it into sequential legs fixes the
/// divergence but introduces its own stalls at the hand-off points.
///
/// Omni wheels dissolve the problem rather than solving it. The cost is
/// that the machine strafes, which reads as a hovercraft unless the
/// *model* has omni wheels on it — so the mesh has to show them.
fn drive_to_pose(
    task: &mut StackTask,
    plane: NavPlane,
    pos: DVec3,
    stand: DVec3,
    face: DVec3,
    speed: f64,
) -> Option<StackAction> {
    // Generous next to `creep_tolerance`: this is "close enough to stop",
    // and a tighter one only makes the machine hunt.
    let on_spot = task.tuning.creep_tolerance * 2.0;
    // cos(4 degrees). Tight enough that the arms go in square, loose
    // enough that the facing filter can actually reach it.
    const AIMED: f64 = 0.9976;

    let off = plane.flatten(stand - pos);
    let facing = task.facing.normalize_or_zero();

    // Always turning toward the final heading. With omni wheels this
    // costs nothing — it does not steer the translation.
    task.steer_to = Some(face);

    let there = off.length() <= on_spot;
    let square = facing.dot(face) >= AIMED;
    if there && square {
        return None;
    }

    if there {
        // On the spot, still turning. Hold position rather than drifting
        // off it while the heading catches up.
        return Some(StackAction::Creep { velocity: DVec3::ZERO });
    }

    // Straight at the spot, in world space, easing into the stop so it
    // does not overshoot.
    //
    // The floor on the taper is what stops the last centimetre
    // taking forever. `Creep` sets velocity outright, but the solver
    // still applies friction, and a command below what friction can
    // cancel is a machine that does not move at all — measured
    // stalled 7 mm short of a 40 mm tolerance for a whole timeout,
    // heading already perfect. So the floor is a *speed*, not a
    // fraction: whatever the taper says, the machine is told to move
    // fast enough to actually go.
    const BRAKE_ZONE: f64 = 0.4;
    const CRAWL: f64 = 0.35;
    let taper = (off.length() / BRAKE_ZONE).clamp(0.0, 1.0);
    let speed = (speed * taper).max(CRAWL);
    Some(StackAction::Creep {
        velocity: off.normalize_or_zero() * speed,
    })
}

/// The same, `tiles` tiles out rather than one.
fn approach_tile_at(plane: NavPlane, from: DVec3, target: DVec3, tiles: i32) -> (i32, i32) {
    let d = plane.flatten(from - target);
    let step = if d.length_squared() < 1e-9 {
        DVec3::X
    } else if d.x.abs() >= d.y.abs() {
        DVec3::new(d.x.signum(), 0.0, 0.0)
    } else {
        DVec3::new(0.0, d.y.signum(), 0.0)
    };
    plane.pos_to_tile(target + step * (plane.tile_size_m as f64) * tiles as f64)
}

/// Slow enough to stop dead without a jolt, m/s: the walker's own crawl
/// into a goal.
const CRAWL_SPEED: f64 = 0.25;
/// How fast a hinted turn goes round, rad/s.
const HINTED_TURN_RATE: f64 = 2.5;

/// What an idle stacker would take on: see [`choose_job`].
struct Chosen {
    job: Option<Job>,
    /// It is on a spot the task was passing over, the only one left.
    from_skipped: bool,
    /// With no job, the nearest crate waiting that it can't pick up.
    unpickable: Option<CrateId>,
}

/// The job an idle stacker takes from where it stands. Only crates it can
/// get its arms round without touching anything else: knocked down among
/// the stacks, a crate with no clear side is left for a supervisor to shove
/// into the open, since going in after it anyway is how stacks get knocked
/// over. Spots are passed over only while there are others to use: with
/// every other spot closed or full, one passed over is still better than
/// standing idle until its time is up.
#[allow(clippy::too_many_arguments)]
fn choose_job<T: TileSource>(
    task: &StackTask,
    board: &JobBoard,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    crates: &[CrateInfo],
    pos: DVec3,
) -> Chosen {
    let placed: HashSet<CrateId> = board.all_placed().collect();
    let loose: Vec<&CrateInfo> = crates
        .iter()
        .filter(|c| !c.carried_by_other && !placed.contains(&c.id) && !task.blacklisted(c.id) && !task.hold_off.contains(&c.id))
        .collect();
    let unpickable: HashSet<CrateId> = loose
        .iter()
        .filter(|c| pick_side(task, c, crates, plane, ground, src, pos).is_none())
        .map(|c| c.id)
        .collect();
    let excluded = |id: CrateId| task.blacklisted(id) || unpickable.contains(&id) || task.hold_off.contains(&id);
    let mut job = board.next_job(plane, ground, pos, crates, task.tuning, excluded, |s| task.spot_skipped(s));
    let mut from_skipped = false;
    if job.is_none() && !task.skipped_spots.is_empty() {
        job = board.next_job(plane, ground, pos, crates, task.tuning, excluded, |_| false);
        from_skipped = job.is_some();
    }
    let unpickable = job.is_none().then(|| {
        loose
            .iter()
            .filter(|c| unpickable.contains(&c.id))
            .min_by(|a, b| plane.flatten(a.pos - pos).length().total_cmp(&plane.flatten(b.pos - pos).length()))
            .map(|c| c.id)
    });
    Chosen { job, from_skipped, unpickable: unpickable.flatten() }
}

/// Whether an idle stacker standing at `pos` would find a job: for a
/// supervisor with the machine off doing something else (going to park,
/// say) to know there is work to come back for.
#[allow(clippy::too_many_arguments)]
pub fn job_waiting<T: TileSource>(
    task: &StackTask,
    board: &JobBoard,
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    crates: &[CrateInfo],
    pos: DVec3,
) -> bool {
    choose_job(task, board, plane, ground, src, crates, pos).job.is_some()
}

/// The side of `c` to pick it up from: a unit face normal, the one facing
/// the machine first, whose standoff and driven-in poses leave the open arms
/// and the body touching nothing but `c`, standing on walkable ground.
/// `None` if every side is crowded, or if something is resting on `c`:
/// pulled out from under another crate, it would bring that one down.
#[allow(clippy::too_many_arguments)]
pub fn pick_side<T: TileSource>(
    task: &StackTask,
    c: &CrateInfo,
    crates: &[CrateInfo],
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    pos: DVec3,
) -> Option<DVec3> {
    if crates.iter().any(|o| resting_on(o, c)) {
        return None;
    }
    let toward = plane.flatten(pos - c.pos).normalize_or_zero();
    let mut sides = grip_sides(c)?;
    sides.sort_by(|a, b| b.dot(toward).total_cmp(&a.dot(toward)));
    sides.into_iter().find(|n| side_blockers(task, c, crates, plane, ground, src, *n).is_some_and(|b| b.is_empty()))
}

/// Is `top` sitting on `under`: over it, a layer up?
fn resting_on(top: &CrateInfo, under: &CrateInfo) -> bool {
    let h = under.layer_height();
    top.id != under.id && (top.pos - under.pos).truncate().length() < h * 0.75 && top.pos.z > under.pos.z + h * 0.5
}

/// The four sides `c` can be gripped from, as unit face normals: those of
/// the two box axes lying flattest, whichever face it came to rest on, so a
/// cube knocked onto its side is gripped as well as one standing. `None` if
/// it is up on an edge or a corner, with no side to grip.
pub fn grip_sides(c: &CrateInfo) -> Option<[DVec3; 4]> {
    let mut axes = [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z].map(|a| c.rot * a);
    axes.sort_by(|a, b| a.z.abs().total_cmp(&b.z.abs()));
    if axes[1].z.abs() > 0.5 {
        return None;
    }
    let flat = |v: glam::Vec3| DVec3::new(v.x as f64, v.y as f64, 0.0).normalize_or_zero();
    let (ax, ay) = (flat(axes[0]), flat(axes[1]));
    Some([ax, -ax, ay, -ay])
}

/// What is in the way of picking `c` up from side `n`: every crate the
/// body would touch, at the standoff and driven in. `None` if the machine
/// couldn't stand there at all. Crates in [`StackTask::may_nudge`] don't
/// count.
///
/// The body only. The clamp arms have no collider and pass through the
/// stacks beside a cube harmlessly, as they do setting one down in a packed
/// area; counting them made nearly every stacked cube in a packed area
/// impossible to pick up, so a crooked one could never be taken off.
#[allow(clippy::too_many_arguments)]
pub fn side_blockers<T: TileSource>(
    task: &StackTask,
    c: &CrateInfo,
    crates: &[CrateInfo],
    plane: NavPlane,
    ground: &Heightfield,
    src: &T,
    n: DVec3,
) -> Option<Vec<CrateId>> {
    let carried = task.carry.map(|k| k.id);
    let ignore = |id: CrateId| id == c.id || Some(id) == carried || task.may_nudge.contains(&id);
    let mut out = Vec::new();
    for d in [task.tuning.clamp_standoff, task.tuning.carry_forward] {
        let at = c.pos + n * d;
        let tile = plane.pos_to_tile(at);
        if src.blocks(tile.0, tile.1) {
            return None;
        }
        let base = mast_base(ground, at);
        let stand = DVec3::new(at.x, at.y, base + task.tuning.body_half[2]);
        let clamp = Clamp {
            height: grip_target_for(c, base),
            target: grip_target_for(c, base),
            width: task.tuning.open_width,
            width_target: task.tuning.open_width,
        };
        let mut body = super::footprint::footprint(stand, -n, &task.tuning, clamp, None, base);
        body.parts.truncate(1);
        for id in body.hits(crates, ignore) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    Some(out)
}

/// Would turning to `next` swing the arms or the load into a crate they are
/// not touching already? The crate, if so.
///
/// Only new contacts count: a machine already brushing something must still
/// be able to turn away from it. The crate being gripped and the stack the
/// load is going onto are the machine's business and are left out.
fn turn_blocked(
    task: &StackTask,
    board: &JobBoard,
    plane: NavPlane,
    ground: &Heightfield,
    crates: &[CrateInfo],
    pos: DVec3,
    next: DVec3,
) -> Option<CrateId> {
    let _ = plane;
    let base = mast_base(ground, pos);
    let own = task.job.map(|j| board.placed(j.spot).to_vec()).unwrap_or_default();
    let carried = task.carry.map(|c| c.id);
    let ignore = |id: CrateId| Some(id) == carried || Some(id) == task.target || own.contains(&id);
    let now = super::footprint::footprint(pos, task.facing, &task.tuning, task.clamp, task.carry, base).hits(crates, ignore);
    let then = super::footprint::footprint(pos, next, &task.tuning, task.clamp, task.carry, base).hits(crates, ignore);
    then.into_iter().find(|id| !now.contains(id))
}

/// The tile to stand on beside a spot to set a load down on it.
///
/// The side facing `from` if it is free, as [`approach_tile_at`] picks;
/// otherwise the next side round toward `from`, then the others. A spot in
/// a packed stockpile has stacks on some sides, and routing to the tile of
/// a standing stack is a route that can never be walked: the load was put
/// straight back down where it was lifted.
///
/// Free means the whole lane out `depth` tiles, not just the first: the
/// machine stands off further than one tile, and a stack two tiles out on
/// an otherwise open side is where it would stand. Failing that, any side
/// whose first tile is free; failing that, the facing side, so the caller's
/// planning decides.
fn placing_tile_at<T: TileSource>(
    plane: NavPlane,
    src: &T,
    blocked: &HashSet<(i32, i32)>,
    from: DVec3,
    target: DVec3,
    depth: i32,
) -> (i32, i32) {
    let d = plane.flatten(from - target);
    let sign = |v: f64| if v < 0.0 { -1.0 } else { 1.0 };
    let (major, minor) = if d.x.abs() >= d.y.abs() {
        (DVec3::new(sign(d.x), 0.0, 0.0), DVec3::new(0.0, sign(d.y), 0.0))
    } else {
        (DVec3::new(0.0, sign(d.y), 0.0), DVec3::new(sign(d.x), 0.0, 0.0))
    };
    let free = |step: DVec3, n: i32| {
        (1..=n).all(|k| {
            let t = plane.pos_to_tile(target + step * (plane.tile_size_m as f64 * k as f64));
            !src.blocks(t.0, t.1) && !blocked.contains(&t)
        })
    };
    let sides = [major, minor, -minor, -major];
    for n in [depth.max(1), 1] {
        if let Some(step) = sides.into_iter().find(|s| free(*s, n)) {
            return plane.pos_to_tile(target + step * plane.tile_size_m as f64);
        }
    }
    approach_tile_at(plane, from, target, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Beside a spot whose facing side holds a stack, the load goes to the
    /// next free side rather than onto the stack's tile.
    #[test]
    fn a_placing_tile_skips_sides_taken_by_stacks() {
        struct Open;
        impl TileSource for Open {
            fn dims(&self) -> (u32, u32) {
                (10, 10)
            }
            fn blocks(&self, c: i32, r: i32) -> bool {
                c < 0 || r < 0 || c >= 10 || r >= 10
            }
        }
        let plane = NavPlane::new((10, 10), 1.0);
        let spot = plane.tile_xy(5, 5).extend(0.0);
        let from = spot + DVec3::new(4.0, 1.0, 0.0);
        let none = HashSet::new();
        assert_eq!(placing_tile_at(plane, &Open, &none, from, spot, 1), (6, 5), "the side facing the machine");
        let east = HashSet::from([(6, 5)]);
        // Next toward the machine: north, which is row 4.
        assert_eq!(placing_tile_at(plane, &Open, &east, from, spot, 1), (5, 4));
        let three = HashSet::from([(6, 5), (5, 4), (5, 6)]);
        assert_eq!(placing_tile_at(plane, &Open, &three, from, spot, 1), (4, 5), "the far side, as a last resort");
        // A stack two tiles out on the facing side takes that side too, when
        // the machine stands off further than one tile.
        let two_out = HashSet::from([(7, 5)]);
        assert_eq!(placing_tile_at(plane, &Open, &two_out, from, spot, 3), (5, 4));
        assert_eq!(placing_tile_at(plane, &Open, &two_out, from, spot, 1), (6, 5));
    }

    fn tuning() -> StackTuning {
        StackTuning::for_agent_and_crate(
            [0.5, 0.5, 0.25],
            [0.5, 0.5, 0.5],
            1.5,
            3,
            WalkTuning3D::default(),
        )
    }

    /// Whatever the tile size, the placing reach covers the distance a
    /// loaded walker is held off a standing stack: the haul standoff, the
    /// walker's acceptance radius, and the stack's half-width. On 1 m tiles
    /// the tile-derived reach alone fell 0.4 m short of where the walker
    /// actually stopped, and the second crate was never placed.
    #[test]
    fn the_placing_reach_covers_the_loaded_standoff_on_small_tiles() {
        for tile in [1.0, 1.5, 2.0] {
            let walk = WalkTuning3D::default();
            let t = StackTuning::for_agent_and_crate([0.4, 0.4, 0.35], [0.49, 0.49, 0.49], tile, 2, walk);
            let held_off = t.haul_standoff + walk.goal_radius + 0.49;
            assert!(t.place_reach >= held_off - 1e-9, "tile {tile}: reach {} < {held_off}", t.place_reach);
        }
    }

    /// A crate with another resting on it is never picked up: the top one
    /// goes first. Taking a stack apart, pulling out its bottom would bring
    /// the rest down.
    #[test]
    fn a_crate_with_another_on_it_is_not_pickable() {
        struct Open;
        impl TileSource for Open {
            fn dims(&self) -> (u32, u32) {
                (20, 20)
            }
            fn blocks(&self, c: i32, r: i32) -> bool {
                c < 0 || r < 0 || c >= 20 || r >= 20
            }
        }
        let plane = NavPlane::new((20, 20), 1.5);
        let ground = Heightfield::flat(DVec2::splat(0.0), DVec2::splat(30.0), 0.0);
        let task = StackTask::new(tuning());
        let at = plane.tile_xy(10, 10).extend(0.5);
        let info = |id: u32, pos: DVec3| CrateInfo {
            id: CrateId(id),
            pos,
            rot: Quat::IDENTITY,
            half_extents: [0.5; 3],
            carried_by_other: false,
            sleeping: true,
        };
        let crates = [info(0, at), info(1, at + DVec3::Z)];
        let from = at + DVec3::new(5.0, 0.0, 0.0);
        assert!(pick_side(&task, &crates[0], &crates, plane, &ground, &Open, from).is_none(), "the bottom");
        assert!(pick_side(&task, &crates[1], &crates, plane, &ground, &Open, from).is_some(), "the top");
    }

    /// A turn that would swing the open arms into a crate is refused, and
    /// names the crate; turning the other way, clear of it, is not. A crate
    /// the arms already touch doesn't block turning away from it.
    #[test]
    fn a_turn_into_a_crate_is_blocked_and_one_away_is_not() {
        let t = tuning();
        let mut task = StackTask::new(t);
        task.facing = DVec3::X;
        let plane = NavPlane::new((20, 20), 1.5);
        let ground = Heightfield::flat(DVec2::splat(0.0), DVec2::splat(30.0), 0.0);
        let board = JobBoard::new(Vec::new());
        let pos = DVec3::new(15.0, 15.0, t.body_half[2]);
        let crate_at = |id: u32, at: DVec3| CrateInfo {
            id: CrateId(id),
            pos: at,
            rot: Quat::IDENTITY,
            half_extents: [0.5; 3],
            carried_by_other: false,
            sleeping: true,
        };
        // Off to the left, where an arm reaches once turned a quarter: not
        // between the arms, where a crate being gripped would be, but
        // across one of them.
        let beside = [crate_at(7, pos + DVec3::new(t.open_width * 0.5 + 0.4, t.carry_forward, 0.5 - t.body_half[2]))];
        assert_eq!(turn_blocked(&task, &board, plane, &ground, &beside, pos, DVec3::Y), Some(CrateId(7)));
        assert_eq!(turn_blocked(&task, &board, plane, &ground, &beside, pos, DVec3::NEG_Y), None);
        // Already touching it, turning away is allowed.
        task.facing = DVec3::Y;
        assert_eq!(turn_blocked(&task, &board, plane, &ground, &beside, pos, DVec3::X), None);
    }

    /// The clamp, parked.
    fn parked(t: StackTuning) -> Clamp {
        Clamp {
            height: t.clamp_rest_height,
            target: t.clamp_rest_height,
            width: t.open_width,
            width_target: t.open_width,
        }
    }

    /// The cargo must clear the agent's own body, or the solver spends
    /// every tick resolving a contact between the agent and the thing it
    /// is holding.
    #[test]
    fn the_carry_offset_clears_the_agent() {
        let t = tuning();
        let agent_half_x = 0.5;
        let crate_half_x = 0.5;
        assert!(
            t.carry_forward > agent_half_x + crate_half_x,
            "carry_forward {} does not clear {} + {}",
            t.carry_forward,
            agent_half_x,
            crate_half_x,
        );
    }

    /// And it must clear the finished stack, or the agent walks its cargo
    /// through the tower on the way to the top of it.
    #[test]
    fn the_carry_offset_clears_the_finished_stack() {
        let t = tuning();
        let crate_half_z = 0.5;
        // `carry_up` is the grip height above the mast base, and the
        // grip is the cargo's centre — so the cargo's bottom face is half
        // a crate below it.
        let cargo_bottom = t.carry_up - crate_half_z;
        // Top of a two-high stack, which is what exists while the third
        // layer is being carried in.
        let stack_top = 2.0 * (crate_half_z * 2.0);
        assert!(
            cargo_bottom >= stack_top,
            "cargo rides at {cargo_bottom} which is below the {stack_top} stack top",
        );
    }

    /// A set-down is a set-down: the crate is let go at rest with its
    /// bottom a hair above what it lands on, so it arrives far below the
    /// speed at which the solver starts bouncing things.
    #[test]
    fn a_set_down_lands_far_below_the_restitution_threshold() {
        let t = tuning();
        let g = crate::physics3d::GRAVITY.z.abs();
        let threshold = crate::physics3d::solver::RESTITUTION_THRESHOLD;
        let impact = (2.0 * g * t.set_down_gap).sqrt();
        assert!(
            impact < threshold * 0.25,
            "a crate set down from {} arrives at {impact:.3} m/s — that is a drop, \
             not a set-down, against the {threshold} m/s bounce threshold",
            t.set_down_gap,
        );
    }

    /// But it is released clear of what it lands on, never already inside
    /// it, or the solver shoves it out sideways as it lets go.
    #[test]
    fn a_set_down_releases_within_the_gap_of_the_measured_top() {
        let t = tuning();
        let slop = crate::physics3d::solver::PENETRATION_SLOP;
        assert!(t.set_down_gap > 0.0 && t.set_down_gap < slop);
        // A crate gripped 3 mm off-centre, placed from a mast standing
        // 0.2 m below the stack's base: its bottom face ends up exactly the
        // gap above the measured top.
        let carry = Carry {
            id: CrateId(1),
            half_extents: [0.5; 3],
            offset: DVec3::new(1.2, 0.0, -0.003),
            rot_offset: Quat::IDENTITY,
            squaring: None,
        };
        let (top_z, base) = (1.43, -0.2);
        let clamp = Clamp { height: place_grip_height(top_z, carry, base, t), ..parked(t) };
        let pose = carried_pose(DVec3::new(0.0, 0.0, 0.3), DVec3::X, clamp, carry, base);
        let bottom = pose.pos.z - 0.5;
        assert!((bottom - top_z - t.set_down_gap).abs() < 1e-12, "bottom at {bottom}");
    }

    /// Layer heights come from the nominal crate size, so settling error
    /// in one layer cannot compound into the next.
    #[test]
    fn each_layer_is_dropped_at_its_nominal_height() {
        let t = tuning();
        let z0 = drop_height_for_layer(0.0, 0, 0.5, t);
        let z1 = drop_height_for_layer(0.0, 1, 0.5, t);
        let z2 = drop_height_for_layer(0.0, 2, 0.5, t);
        assert!((z0 - (0.5 + t.set_down_gap)).abs() < 1e-9, "layer 0 at {z0}");
        assert!((z1 - z0 - 1.0).abs() < 1e-9, "layer 1 is {} above layer 0", z1 - z0);
        assert!((z2 - z1 - 1.0).abs() < 1e-9, "layer 2 is {} above layer 1", z2 - z1);
    }

    /// `offset.z` is recorded wherever the grip closed — here 1 cm off the
    /// crate's centre — so the grip height has to correct for it, not just
    /// put the grip half a crate above the measured top face.
    #[test]
    fn place_grip_height_clears_the_measured_top_face() {
        let t = tuning();
        let carry = Carry {
            id: CrateId(1),
            half_extents: [0.5, 0.5, 0.5],
            offset: DVec3::new(0.0, 0.0, -0.01),
            rot_offset: Quat::IDENTITY,
            squaring: None,
        };
        let top_z = 1.0;
        let mast_base = 0.0;
        let got = place_grip_height(top_z, carry, mast_base, t);
        let want = 1.51 + t.set_down_gap;
        assert!((got - want).abs() < 1e-9, "got {got}, want {want}");
    }

    /// The arms grip the crate along its whole side, not by one end.
    #[test]
    fn the_arms_reach_past_the_crate_centre() {
        let t = tuning();
        // How much of the crate's 1 m side the pads cover, measured from
        // the chassis front face: the load's near face is `carry_forward -
        // crate_half` from the machine's centre, and the arms end
        // `CLAMP_REACH` past the front face.
        let near_face = t.carry_forward - 0.5 - 0.5;
        let covered = (CLAMP_REACH - near_face).min(1.0);
        assert!(
            covered > 0.5,
            "the pads cover only {covered:.2} m of a 1 m side — they close short of              the load's centre and hold it by one end",
        );

        // And the load sits back against the carriage rather than out at
        // the arm tips.
        let gap = t.carry_forward - 0.5 - 0.5;
        assert!(
            gap > 0.0 && gap < CLAMP_REACH * 0.5,
            "the load rides {gap:.3} m off the chassis; it should be hard \
             against the carriage, not carried at arm's length",
        );
    }

    /// Open, the arms clear the crate's sides; shut, they meet them.
    #[test]
    fn the_open_arms_clear_the_crate_sides() {
        let t = tuning();
        assert_eq!(t.grip_width, 1.0);
        let per_side = (t.open_width - t.grip_width) * 0.5;
        assert!(
            per_side > t.creep_tolerance * 4.0,
            "open arms clear each side by {per_side:.3} m, inside what the lateral \
             correction can leave the machine off-centre",
        );
    }

    /// The mast and the arms move at their own rates, and `step` only
    /// reports arrived when both have.
    #[test]
    fn clamp_step_moves_height_and_width_at_their_rates() {
        let t = tuning();
        let mut c = parked(t);
        c.target = c.height + 1.0;
        c.width_target = t.grip_width;
        let dt = 1.0 / 60.0;
        let (h0, w0) = (c.height, c.width);
        assert!(!c.step(&t, dt));
        assert!((c.height - h0 - t.lift_rate * dt as f64).abs() < 1e-9);
        assert!((w0 - c.width - t.clamp_rate * dt as f64).abs() < 1e-9);
        let mut ticks = 1;
        while !c.step(&t, dt) {
            ticks += 1;
            assert!(ticks < 1000);
        }
        assert!(c.settled());
        assert_eq!((c.height, c.width), (h0 + 1.0, t.grip_width));
        // The slower of the two sets the pace.
        let slowest = (1.0 / t.lift_rate).max((w0 - t.grip_width) / t.clamp_rate);
        assert!(((ticks as f64) * dt as f64 - slowest).abs() < 2.0 * dt as f64);
    }

    /// A loaded machine stops far enough back that its **load** clears
    /// the stack, with the walker's slop already paid for.
    ///
    /// `clamp_standoff` is sized for an empty machine: arm tips a metre
    /// out, clear of a crate on the ground. A loaded one is sized by its
    /// load — the load's far face is at `carry_forward + crate_half` — and
    /// the walker stops within `goal_radius` of its
    /// goal on either side. Stopping at the empty standoff put the load
    /// 5 cm from the stacked crate, so it arrived up to a quarter of a
    /// metre inside it. That was the collision while lining up before
    /// the raise.
    #[test]
    fn the_haul_standoff_clears_the_load_after_walker_slop() {
        let t = tuning();
        let walk = WalkTuning3D::default();
        // The load's far face, out from the machine's centre.
        let load_face = t.carry_forward + 0.5;
        // Worst case: the walker stopped `goal_radius` closer than asked.
        let worst_centre = t.haul_standoff - walk.goal_radius;
        // Where that puts the load's face relative to the column, less
        // the stacked crate's own half-width.
        let gap = (worst_centre - load_face) - 0.5;
        assert!(
            gap >= APPROACH_CLEARANCE - 1e-9,
            "after the walker's worst-case stop the load is {gap:.3} m from \
             the stacked crate; it must keep at least {APPROACH_CLEARANCE:.3} m",
        );
    }

    /// And at the standoff the arm *tips* are outside the crate, so
    /// squaring up cannot sweep a metre of arm through it.
    #[test]
    fn the_clamp_standoff_keeps_the_arms_clear() {
        let t = tuning();
        // Where the tips sit relative to the crate's near face. The
        // machine's centre is `clamp_standoff` out; the tips are
        // `CLAMP_REACH` ahead of that centre's front face.
        let tips_to_near_face = t.clamp_standoff - 0.5 - CLAMP_REACH - 0.5;
        assert!(
            tips_to_near_face > 0.0,
            "at the standoff the arm tips are {tips_to_near_face:.3} m \
             past the crate's near face — already inside it before the \
             machine has driven anywhere",
        );
    }

    /// The approach is square on to a face, never across a corner.
    ///
    /// An arm passing a box off-axis catches a corner and shoves it,
    /// which is the whole reason this exists rather than just aiming at
    /// the crate's centre from wherever the machine happens to be.
    #[test]
    fn the_approach_squares_up_to_a_face() {
        let c = DVec3::new(4.0, 4.0, 0.5);
        // Coming from several bearings, including diagonals, which are
        // the ones a bearing-based approach gets wrong.
        for from in [
            DVec3::new(0.0, 4.2, 0.35),
            DVec3::new(4.3, 0.0, 0.35),
            DVec3::new(8.0, 3.6, 0.35),
            DVec3::new(1.0, 1.0, 0.35),
            DVec3::new(7.0, 6.5, 0.35),
        ] {
            let (stand, facing) = approach_pose(c, Quat::IDENTITY, from, 1.5);

            // Square: the approach runs along exactly one axis.
            let along = DVec3::new(stand.x - c.x, stand.y - c.y, 0.0);
            let off_axis = along.x.abs().min(along.y.abs());
            assert!(
                off_axis < 1e-9,
                "from {from:?} the standing spot {stand:?} is off both axes \
                 by {off_axis:.4} — that is a corner approach",
            );

            // And the machine faces into the crate from there.
            let to_crate = DVec3::new(c.x - stand.x, c.y - stand.y, 0.0).normalize();
            assert!(
                (facing - to_crate).length() < 1e-9,
                "from {from:?} facing is {facing:?} but the crate is at \
                 {to_crate:?}",
            );
        }
    }

    /// And it stands the asked-for distance back, so the arms start
    /// clear of the crate rather than already inside it.
    #[test]
    fn the_approach_stands_off_by_the_distance_asked_for() {
        let c = DVec3::new(0.0, 0.0, 0.5);
        for standoff in [0.8, 1.5, 2.0] {
            let (stand, _) = approach_pose(c, Quat::IDENTITY, DVec3::new(5.0, 0.3, 0.35), standoff);
            let d = DVec3::new(stand.x - c.x, stand.y - c.y, 0.0).length();
            assert!(
                (d - standoff).abs() < 1e-9,
                "asked for {standoff} m, got {d:.4} m",
            );
        }
    }

    /// The creep measures along the machine's own axis, and is signed.
    #[test]
    fn the_creep_is_signed_distance_along_the_facing() {
        let pos = DVec3::new(0.0, 0.0, 0.35);
        let facing = DVec3::X;

        // A metre ahead.
        let ahead = creep_remaining(pos, facing, DVec3::new(1.0, 0.0, 0.35));
        assert!((ahead - 1.0).abs() < 1e-9, "ahead: {ahead}");

        // Half a metre behind, which is what backing out asks for.
        let behind = creep_remaining(pos, facing, DVec3::new(-0.5, 0.0, 0.35));
        assert!((behind + 0.5).abs() < 1e-9, "behind: {behind}");
    }

    /// Sideways error is ignored rather than corrected.
    ///
    /// A machine already lined up on a face has no sideways error worth
    /// chasing, and steering at one would make it crab into the crate it
    /// is trying to get under.
    #[test]
    fn the_creep_ignores_sideways_error() {
        let pos = DVec3::new(0.0, 0.0, 0.35);
        // A metre ahead but also a metre to the side: the forward part is
        // still exactly one metre.
        let d = creep_remaining(pos, DVec3::X, DVec3::new(1.0, 1.0, 0.35));
        assert!((d - 1.0).abs() < 1e-9, "got {d}, wanted the forward part only");
    }

    /// The carry is a rigid child of the machine: recorded once at
    /// pickup, it reproduces the exact same offset and rotation relative
    /// to the machine no matter where the machine has since moved to.
    ///
    /// Pose A is where the crate would have been recorded (facing +X);
    /// pose B is a later tick, translated and turned 90 degrees. The
    /// crate must have moved by exactly the rigid transform between A and
    /// B — not slid, not snapped, not lagged.
    #[test]
    fn the_carry_is_rigid() {
        let t = tuning();
        let clamp = parked(t);
        let agent_a = DVec3::new(1.0, 2.0, 0.25);
        let facing_a = DVec3::X;
        let crate_pos = DVec3::new(2.5, 2.3, 0.56);
        let crate_rot = Quat::from_rotation_z(0.1);

        let left_a = DVec3::new(-facing_a.y, facing_a.x, 0.0);
        let d = crate_pos - agent_a;
        let yaw_a = facing_a.y.atan2(facing_a.x) as f32;
        let carry = Carry {
            id: CrateId(1),
            half_extents: [0.5, 0.5, 0.5],
            offset: DVec3::new(
                d.dot(facing_a),
                d.dot(left_a),
                crate_pos.z - (0.0 + clamp.height),
            ),
            rot_offset: Quat::from_rotation_z(-yaw_a) * crate_rot,
            squaring: None,
        };

        let agent_b = DVec3::new(-3.0, 4.0, 0.25);
        let facing_b = DVec3::Y;
        let pose = carried_pose(agent_b, facing_b, clamp, carry, 0.0);

        let r = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let rel = crate_pos - agent_a;
        let rotated = (r * rel.as_vec3()).as_dvec3();
        let want_pos = agent_b + rotated;
        assert!(
            (pose.pos.x - want_pos.x).abs() < 1e-6 && (pose.pos.y - want_pos.y).abs() < 1e-6,
            "got {:?}, wanted {:?}",
            pose.pos,
            want_pos,
        );
        assert!(
            (pose.pos.z - crate_pos.z).abs() < 1e-6,
            "z should track the original height: got {}, wanted {}",
            pose.pos.z,
            crate_pos.z,
        );
        let want_rot = r * crate_rot;
        assert!(
            pose.rot.angle_between(want_rot) < 1e-6,
            "got {:?}, wanted {:?}",
            pose.rot,
            want_rot,
        );

        // A zero facing (degenerate — the agent is stationary on the tick
        // it picks a crate up) must still produce a finite pose.
        let degenerate = carried_pose(agent_b, DVec3::ZERO, clamp, carry, 0.0);
        assert!(degenerate.pos.is_finite(), "degenerate facing gave {:?}", degenerate.pos);
    }

    /// Ground rising 10 degrees toward +x.
    fn hillside() -> Heightfield {
        let t = 10f64.to_radians().tan();
        Heightfield::from_fn(DVec2::splat(-12.0), 0.5, (49, 49), |q| q.x * t)
    }

    /// A creep is laid along the ground: the horizontal part the manoeuvre
    /// asked for is kept exactly, and the result is tangent to the slope,
    /// so the machine neither digs into the hill nor launches off it.
    #[test]
    fn a_creep_on_a_hillside_runs_along_the_ground() {
        let g = hillside();
        let n = g.smooth_normal(DVec2::ZERO, GROUND_FOOTPRINT);
        for v in [DVec3::new(0.3, 0.0, 0.0), DVec3::new(-0.2, 0.1, 0.0), DVec3::new(0.0, 0.4, 0.0)] {
            let got = along_ground(v, n);
            assert_eq!((got.x, got.y), (v.x, v.y), "horizontal part changed");
            assert!(got.dot(n).abs() < 1e-12, "{got:?} is not along the ground");
        }
        // Uphill climbs, downhill descends, across stays level.
        assert!(along_ground(DVec3::X, n).z > 0.0);
        assert!(along_ground(-DVec3::X, n).z < 0.0);
        assert_eq!(along_ground(DVec3::Y, n).z, 0.0);
        // Level ground leaves a creep exactly as it was.
        assert_eq!(along_ground(DVec3::new(0.3, -0.1, 0.0), DVec3::Z), DVec3::new(0.3, -0.1, 0.0));
    }

    /// Standing square on a hill is not tipping over. Judged against world
    /// up, a 10 degree slope and a 15 degree limit leave 5 degrees before
    /// the machine dumps its load; judged against the ground, it has the
    /// full 15.
    #[test]
    fn a_machine_square_on_a_hillside_is_not_tipped() {
        let g = hillside();
        let t = tuning();
        let n = g.smooth_normal(DVec2::ZERO, GROUND_FOOTPRINT);
        let square = Transform3D {
            pos: DVec3::new(0.0, 0.0, 0.25),
            rot: Quat::from_rotation_arc(glam::Vec3::Z, n.as_vec3()),
        };
        assert!(!tipped(&square, &g, t), "square on the slope read as tipped");
        // Rolled well past the limit relative to the slope: tipped.
        let rolled = Transform3D {
            rot: Quat::from_rotation_x((t.max_carry_tilt_deg as f32 + 5.0).to_radians()) * square.rot,
            ..square
        };
        assert!(tipped(&rolled, &g, t), "rolled past the limit and not tipped");
    }

    /// The load rides the hill with the machine: its height follows the
    /// ground under the mast, and a pickup recorded against that same
    /// ground leaves the crate exactly where it was lying.
    #[test]
    fn a_pickup_on_a_hillside_does_not_move_the_crate() {
        let g = hillside();
        let agent = DVec3::new(2.0, -1.0, 0.0);
        let clamp = Clamp { height: 0.7, target: 0.7, ..parked(tuning()) };
        let crate_pos = DVec3::new(3.25, -1.0, g.height(DVec2::new(3.25, -1.0)) + 0.5);
        let base = mast_base(&g, agent);
        // What `Inserting` records at the pickup edge.
        let carry = Carry {
            id: CrateId(7),
            half_extents: [0.5; 3],
            offset: DVec3::new(1.25, 0.0, crate_pos.z - (base + clamp.height)),
            rot_offset: Quat::IDENTITY,
            squaring: None,
        };
        let held = carried_pose(agent, DVec3::X, clamp, carry, base);
        assert!((held.pos - crate_pos).length() < 1e-12, "pickup moved the crate to {:?}", held.pos);

        // Driven a metre uphill, the load climbs exactly as the ground
        // under the machine does.
        let ahead = agent + DVec3::new(1.0, 0.0, 0.0);
        let moved = carried_pose(ahead, DVec3::X, clamp, carry, mast_base(&g, ahead));
        let climb = mast_base(&g, ahead) - base;
        assert!((moved.pos.z - held.pos.z - climb).abs() < 1e-12);
    }

    /// The clamp meets a crate at its middle wherever it lies — above the
    /// machine or below it on a hill.
    #[test]
    fn the_clamp_grips_a_crate_at_its_centre_uphill_or_down() {
        let g = hillside();
        let crate_at = |x: f64| CrateInfo {
            id: CrateId(1),
            pos: DVec3::new(x, 0.0, g.height(DVec2::new(x, 0.0)) + 0.5),
            rot: Quat::IDENTITY,
            half_extents: [0.5; 3],
            carried_by_other: false,
            sleeping: true,
        };
        let base = mast_base(&g, DVec3::ZERO);
        for x in [1.25, -1.25] {
            let c = crate_at(x);
            let grip = grip_target_for(&c, base);
            assert!((base + grip - c.pos.z).abs() < 1e-12, "grip misses the centre at x={x}");
        }
        assert!(grip_target_for(&crate_at(1.25), base) > grip_target_for(&crate_at(-1.25), base));
    }

    /// Levelling strips a slope's tilt and nothing else: the heading and
    /// the face on top survive, and a level box is left exactly alone.
    #[test]
    fn levelling_a_tilted_crate_keeps_its_heading() {
        let yawed = Quat::from_rotation_z(0.6);
        assert!(level(yawed).angle_between(yawed) < 1e-5, "a level box was turned");
        let on_slope = Quat::from_rotation_y(0.17) * yawed;
        let l = level(on_slope);
        assert!((l * glam::Vec3::Z - glam::Vec3::Z).length() < 1e-5, "still tilted");
        let heading = |q: Quat| {
            let x = q * glam::Vec3::X;
            x.y.atan2(x.x)
        };
        assert!((heading(l) - heading(on_slope)).abs() < 0.02, "heading changed");
        // Lying on its side: the face that was nearest up ends up on top.
        let on_side = Quat::from_rotation_x(1.5);
        let l = level(on_side);
        let up_axis = on_side * glam::Vec3::Y;
        assert!(up_axis.z.abs() > 0.99);
        assert!(((l * glam::Vec3::Y).z.abs() - 1.0).abs() < 1e-5);
    }

    /// The machine goes round every crate but the three it means to reach:
    /// the one it is fetching, the one it holds, and its own stack.
    #[test]
    fn obstacles_are_every_crate_but_the_ones_being_worked_on() {
        let plane = NavPlane::new((15, 15), 1.5);
        let board = JobBoard::new(vec![super::super::jobs::Spot { tile: (3, 2), capacity: 2 }]);
        let site = plane.tile_xy(3, 2);
        let at = |id: u32, x: f64, y: f64| CrateInfo {
            id: CrateId(id),
            pos: DVec3::new(x, y, 0.5),
            rot: Quat::IDENTITY,
            half_extents: [0.5; 3],
            carried_by_other: false,
            sleeping: true,
        };
        let crates = [
            at(1, 0.0, 0.0),             // loose: in the way
            at(2, 4.0, -3.0),            // being fetched
            at(3, 2.0, 2.0),             // being carried
            at(4, site.x + 0.1, site.y), // on the stack being built
        ];
        let mut board = board;
        board.record_placed(super::super::jobs::SpotId(0), CrateId(4));
        let mut task = StackTask::new(tuning());
        task.target = Some(CrateId(2));
        task.job = Some(Job { cargo: CrateId(2), spot: super::super::jobs::SpotId(0) });
        task.carry = Some(Carry {
            id: CrateId(3),
            half_extents: [0.5; 3],
            offset: DVec3::ZERO,
            rot_offset: Quat::IDENTITY,
            squaring: None,
        });
        let obs = task.obstacles(&board, &crates);
        assert_eq!(obs.len(), 1, "{obs:?}");
        assert_eq!(obs[0].pos, crates[0].pos);
        assert!((obs[0].radius - 0.5f64.hypot(0.5)).abs() < 1e-12);

        // With no job, the stack's crates are just crates.
        task.job = None;
        assert_eq!(task.obstacles(&board, &crates).len(), 2);

        // A stray sitting on the site is not the stack: it is in the way.
        task.job = Some(Job { cargo: CrateId(2), spot: super::super::jobs::SpotId(0) });
        let stray = [crates[0], crates[1], crates[2], crates[3], at(5, site.x, site.y + 0.2)];
        assert_eq!(task.obstacles(&board, &stray).len(), 2);
    }

    /// A load that cannot reach its spot is sent to the next one, and the
    /// spot it gave up on is skipped — not retried with the very next load.
    #[test]
    fn an_unreachable_spot_sends_the_load_to_the_next() {
        struct Open;
        impl TileSource for Open {
            fn dims(&self) -> (u32, u32) {
                (15, 15)
            }
            fn blocks(&self, c: i32, r: i32) -> bool {
                c < 0 || r < 0 || c >= 15 || r >= 15
            }
        }
        use super::super::jobs::Spot;
        let plane = NavPlane::new((15, 15), 1.5);
        let ground = Heightfield::flat(DVec2::splat(-12.0), DVec2::splat(12.0), 0.0);
        let board = JobBoard::new(vec![
            Spot { tile: (3, 2), capacity: 2 },
            Spot { tile: (6, 2), capacity: 2 },
            Spot { tile: (9, 2), capacity: 2 },
        ]);
        let mut task = StackTask::new(tuning());
        task.job = Some(Job { cargo: CrateId(4), spot: SpotId(0) });
        task.state = StackState::Hauling;
        let mut agent = Agent3D::new(WalkTuning3D::default());
        let from = DVec3::new(0.0, -3.0, 0.25);

        assert!(retarget(&mut task, &mut agent, &board, plane, &ground, &Open, &[], from));
        assert_eq!(task.job, Some(Job { cargo: CrateId(4), spot: SpotId(1) }));
        assert_eq!(task.state, StackState::Hauling);
        assert!(agent.path.is_some(), "the new haul is planned");
        assert!(task.spot_skipped(SpotId(0)));

        // Blocked again: on to the third, still skipping the first.
        assert!(retarget(&mut task, &mut agent, &board, plane, &ground, &Open, &[], from));
        assert_eq!(task.job.map(|j| j.spot), Some(SpotId(2)));
        // And with every spot skipped there is nowhere to go.
        assert!(!retarget(&mut task, &mut agent, &board, plane, &ground, &Open, &[], from));

        // The skips expire, so a cleared spot is used again.
        task.tick_blacklist(task.tuning.spot_skip_time + 0.1);
        assert!(!task.spot_skipped(SpotId(0)));
    }

    /// Closing the clamp pushes a crooked, off-centre crate square and
    /// centred between the pads — gradually, in step with the arms, not in
    /// one snap.
    #[test]
    fn closing_the_clamp_squares_the_crate_up_in_step() {
        let clamp = Clamp { height: 0.5, target: 0.5, width: 1.2, width_target: 1.0 };
        // Lying 8 degrees off the machine's heading and 4 cm to its left.
        let lay_rot = Quat::from_rotation_z(8f32.to_radians());
        let lay = DVec3::new(1.26, 0.04, 0.0);
        let mut carry = Carry {
            id: CrateId(1),
            half_extents: [0.5; 3],
            offset: DVec3::new(lay.x, 0.0, lay.z),
            rot_offset: lay_rot,
            squaring: None,
        };
        carry.rot_offset = Quat::from_rotation_z(-carry.square_yaw() as f32) * lay_rot;
        assert!(carry.square_yaw().abs() < 1e-6, "the held pose is not square");
        let at = |done: f64| {
            let c = Carry { squaring: Some(Squaring { offset: lay, rot_offset: lay_rot, done }), ..carry };
            carried_pose(DVec3::ZERO, DVec3::X, clamp, c, 0.0)
        };
        let yaw = |p: CarryPose| {
            let x = p.rot * glam::Vec3::X;
            x.y.atan2(x.x).to_degrees()
        };
        // Open: exactly where it lay.
        assert!((at(0.0).pos - (lay + DVec3::new(0.0, 0.0, 0.5))).length() < 1e-9);
        assert!((yaw(at(0.0)) - 8.0).abs() < 1e-3);
        // Half closed: half way.
        assert!((at(0.5).pos.y - 0.02).abs() < 1e-9);
        assert!((yaw(at(0.5)) - 4.0).abs() < 1e-2);
        // Shut: centred and square.
        assert!(at(1.0).pos.y.abs() < 1e-9);
        assert!(yaw(at(1.0)).abs() < 1e-3);
    }

    /// A crate lying on its side is squared up to like an upright one:
    /// by the faces it actually has facing sideways.
    #[test]
    fn a_crate_on_its_side_is_approached_and_held_square() {
        // On its side (local X straight up), turned 20 degrees about up.
        let rot = Quat::from_rotation_z(20f32.to_radians()) * Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        assert!((rot * glam::Vec3::X).z > 0.99, "the fixture is not on its side");
        let (_, into) = approach_pose(DVec3::ZERO, rot, DVec3::new(-3.0, -0.4, 0.0), 2.0);
        let yaw = into.y.atan2(into.x).to_degrees().rem_euclid(90.0);
        assert!((yaw - 20.0).abs() < 1e-3, "approached at {yaw} degrees, not square to a face");

        // Gripped a few degrees off: squaring cancels exactly that.
        let facing_yaw = 20f32.to_radians() + 0.05;
        let lay = Quat::from_rotation_z(-facing_yaw) * level(rot);
        let carry = Carry {
            id: CrateId(1),
            half_extents: [0.5; 3],
            offset: DVec3::ZERO,
            rot_offset: lay,
            squaring: None,
        };
        assert!((carry.square_yaw() + 0.05).abs() < 1e-4, "residual {}", carry.square_yaw());
    }
}
