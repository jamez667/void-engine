//! Small per-frame pose requests: a held limb ([`Pull`]), a limp one ([`Limp`])
//! and hips moved off the clip pose ([`Hips`]).

use glam::Vec3;

/// CPU state for one character: what to pose and which morphs are on.
/// A held limb: see [`crate::character::Character::pull`].
#[derive(Clone)]
pub struct Pull {
    /// Joints root to tip; each joint is the bones sharing one pivot, turned
    /// together (a rig's control and deform bones), pivot bone first.
    pub chain: Vec<Vec<usize>>,
    /// The held spot: a bone and an offset in its frame.
    pub bone: usize,
    pub offset: Vec3,
    /// Where the held spot should be (world).
    pub target: Vec3,
}

/// A limb gone limp (a forearm and hand resting in her lap): it hangs from
/// its first joint, where the pose puts it, and falls under gravity onto its
/// `rests` instead of following the clips. See [`crate::character::Character::limp`].
#[derive(Clone)]
pub struct Limp {
    /// Joints root to tip, as in [`Pull::chain`]; the first pivot is pinned.
    pub chain: Vec<Vec<usize>>,
    /// The far end of the last segment: this bone's head (e.g. a finger).
    pub tip: usize,
    /// What it lies on: capsules from one bone's head to another's, radius in metres.
    pub rests: Vec<(usize, usize, f32)>,
    /// How far (radians) the last segment may bend off the one before (a wrist).
    pub bend: f32,
    pub(super) pts: Vec<Vec3>,
    pub(super) prev: Vec<Vec3>,
}

impl Limp {
    pub fn new(chain: Vec<Vec<usize>>, tip: usize, rests: Vec<(usize, usize, f32)>, bend: f32) -> Self {
        Limp { chain, tip, rests, bend, pts: Vec::new(), prev: Vec::new() }
    }
}

/// Her hips moved off the pose (hands holding them): see [`crate::character::Character::hips`].
#[derive(Clone)]
pub struct Hips {
    /// How far (model-space metres) the hips move from where the pose has them.
    pub offset: Vec3,
    /// Leg chains whose spot (a foot) stays planted where the pose has it.
    pub legs: Vec<Pull>,
    /// Pelvis roll (radians, about her facing axis; + lifts her left hip),
    /// with the spine turned back so only the pelvis tips: weight on one leg,
    /// the free knee unlocking (feet stay planted).
    pub roll: f32,
}
