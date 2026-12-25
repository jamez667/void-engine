//! Hair that moves: strands of particles through each hairstyle, stepped on
//! the GPU (hair.wgsl), that the vertex shader moves her hair by.
//!
//! Her hair is cards skinned rigidly to the head bone, so on its own it turns
//! with her head like a helmet. Here each style (its `Hair <Style> | ...`
//! materials) is cut into [`VOXEL`] cells, a particle at each cell's centroid.
//! The particles on her scalp are roots, carried by the head; every other
//! particle hangs from the one before it along the shortest way back through
//! the hair to a root, so the hair is strands (a tree of them, branching from
//! the scalp) that bend at every link. Each 60 Hz step a particle keeps its
//! momentum and falls under gravity, then, strand by strand from the roots
//! out, it's put back at its rest length from the one it hangs from and bent
//! a little toward its rest angle there: stiffly at the roots, hardly at all
//! further along (by distance along the hair from the scalp). So hair turns
//! with her head at the scalp but hangs where gravity takes it further down.
//! It keeps out of ellipsoids fitted to her head, neck, chest, back,
//! shoulders and upper arms, each carried by its bone, and out of any
//! capsules the caller adds (her hands). Each hair vertex follows its nearest four particles.

use glam::Vec3;

mod build;
mod colliders;
mod sim;

pub use colliders::{body_shapes, mesh_points, BodyShape, MeshPt};
pub(crate) use colliders::{her_skin, shapes_for, Kind};
pub use sim::{HairSim, HairSnapshot};
pub(crate) use build::Built;

/// Lays out `c`'s hair, at most `budget` particles; `None` for no hair.
pub(crate) fn plan(c: &crate::character::format::VChar, budget: usize) -> Option<Built> { build::build(c, budget) }

impl Built {
    /// Particles laid out.
    pub(crate) fn count(&self) -> u32 { self.parts.len() as u32 }
    /// Three u32 a vertex (see [`crate::character::swing`]).
    pub(crate) fn bind(&self) -> &[u32] { &self.bind }
}

/// Lattice cell, metres (grown if a character would need over 65535 particles).
pub(super) const VOXEL: f32 = 0.025;
/// Capsules [`HairSim::set_colliders`] takes at most.
pub const MAX_CAPS: usize = 64;

/// A voxel grid cell index.
pub(super) type Cell = (i32, i32, i32);
pub(super) fn cell(p: Vec3, s: f32) -> Cell { ((p.x / s).floor() as i32, (p.y / s).floor() as i32, (p.z / s).floor() as i32) }
pub(super) fn around(c: Cell, r: i32) -> impl Iterator<Item = Cell> {
    (-r..=r).flat_map(move |x| (-r..=r).flat_map(move |y| (-r..=r).map(move |z| (c.0 + x, c.1 + y, c.2 + z))))
}
