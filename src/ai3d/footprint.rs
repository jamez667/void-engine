//! The stacking machine's own shape: what it would hit if it stood here.
//!
//! The physics only knows the machine as its chassis box. The clamp arms
//! have no collider and the carried crate is a ghost (both on purpose: see
//! [`super::task`]), so nothing stops them passing through a stack when
//! the machine turns. This is how the machine knows anyway: its body, its
//! two arms and its load as oriented boxes at a pose, tested against the
//! crates with the same box test the physics uses.

use glam::{DVec3, Quat};

use super::task::{carried_pose, Carry, Clamp, CrateId, CrateInfo, StackTuning, CLAMP_PAD, CLAMP_REACH};
use crate::collision::narrow3d::obb_vs_obb;

/// How deep an overlap has to be to count, metres. Grazing a crate's face
/// by a millimetre, as arms closing on one do, is not a hit.
const SLOP: f64 = 0.01;
/// The arms' box, beyond the pad: the beam behind it, and how tall.
const ARM_BEAM: f64 = 0.04;
const ARM_HALF_HEIGHT: f64 = 0.15;

/// One box of the machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part {
    pub centre: DVec3,
    pub half: [f64; 3],
    pub rot: Quat,
}

/// The machine as boxes: body, arms, and load if it has one.
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    pub parts: Vec<Part>,
}

/// The machine standing at `pos`, facing `facing`, its clamp where `clamp`
/// has it, holding `carry` if anything, over ground at `mast_base`.
pub fn footprint(pos: DVec3, facing: DVec3, tuning: &StackTuning, clamp: Clamp, carry: Option<Carry>, mast_base: f64) -> Footprint {
    let f = DVec3::new(facing.x, facing.y, 0.0).normalize_or(DVec3::X);
    let left = DVec3::new(-f.y, f.x, 0.0);
    let rot = Quat::from_rotation_z(f.y.atan2(f.x) as f32);
    let mut parts = vec![Part { centre: pos, half: tuning.body_half, rot }];
    let front = tuning.body_half[0];
    let lift = mast_base + clamp.height;
    for side in [-1.0, 1.0] {
        let across = clamp.width * 0.5 + (CLAMP_PAD + ARM_BEAM) * 0.5;
        parts.push(Part {
            centre: DVec3::new(pos.x, pos.y, lift) + f * (front + CLAMP_REACH * 0.5) + left * side * across,
            half: [CLAMP_REACH * 0.5, (CLAMP_PAD + ARM_BEAM) * 0.5, ARM_HALF_HEIGHT],
            rot,
        });
    }
    if let Some(c) = carry {
        let pose = carried_pose(pos, f, clamp, c, mast_base);
        parts.push(Part { centre: pose.pos, half: c.half_extents, rot: pose.rot });
    }
    Footprint { parts }
}

impl Footprint {
    /// Every crate any part overlaps by more than a graze, except those
    /// `ignore` says to leave out.
    pub fn hits(&self, crates: &[CrateInfo], ignore: impl Fn(CrateId) -> bool) -> Vec<CrateId> {
        crates
            .iter()
            .filter(|c| !ignore(c.id))
            .filter(|c| {
                self.parts.iter().any(|p| {
                    obb_vs_obb(p.centre, p.half, p.rot, c.pos, c.half_extents, c.rot).is_some_and(|(_, depth)| depth > SLOP)
                })
            })
            .map(|c| c.id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai3d::steer::WalkTuning3D;

    fn tuning() -> StackTuning {
        StackTuning::for_agent_and_crate([0.4, 0.4, 0.35], [0.47, 0.47, 0.47], 1.0, 2, WalkTuning3D::default())
    }

    fn crate_at(id: u32, pos: DVec3) -> CrateInfo {
        CrateInfo {
            id: CrateId(id),
            pos,
            rot: Quat::IDENTITY,
            half_extents: [0.47; 3],
            carried_by_other: false,
            sleeping: true,
        }
    }

    fn clamp(_t: &StackTuning, width: f64) -> Clamp {
        Clamp { height: 0.47, target: 0.47, width, width_target: width }
    }

    /// Open arms either side of a crate, as when about to grip it, touch
    /// nothing; swung round onto it, they hit it.
    #[test]
    fn open_arms_pass_either_side_of_a_crate_and_hit_it_side_on() {
        let t = tuning();
        let c = clamp(&t, t.open_width);
        let reach = t.body_half[0] + CLAMP_REACH * 0.5;
        let target = [crate_at(1, DVec3::new(reach, 0.0, 0.47))];
        let square = footprint(DVec3::new(0.0, 0.0, 0.35), DVec3::X, &t, c, None, 0.0);
        assert!(square.hits(&target, |_| false).is_empty(), "the open arms should clear the crate between them");
        let swung = footprint(DVec3::new(0.0, 0.0, 0.35), DVec3::new(1.0, 0.6, 0.0), &t, c, None, 0.0);
        assert_eq!(swung.hits(&target, |_| false), vec![CrateId(1)]);
    }

    /// A stack beside the machine is hit by the arms when it turns toward
    /// it, and not when it faces away.
    #[test]
    fn turning_toward_a_stack_beside_it_hits_it() {
        let t = tuning();
        let c = clamp(&t, 0.0);
        let beside = [crate_at(7, DVec3::new(0.0, 1.3, 0.47))];
        let away = footprint(DVec3::new(0.0, 0.0, 0.35), DVec3::X, &t, c, None, 0.0);
        assert!(away.hits(&beside, |_| false).is_empty());
        let toward = footprint(DVec3::new(0.0, 0.0, 0.35), DVec3::Y, &t, c, None, 0.0);
        assert_eq!(toward.hits(&beside, |_| false), vec![CrateId(7)]);
        assert!(toward.hits(&beside, |id| id == CrateId(7)).is_empty(), "an ignored crate is not a hit");
    }
}
