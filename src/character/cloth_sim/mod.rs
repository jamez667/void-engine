//! Loose garments that hang and swing (docs/specs/02-cloth.md): particles
//! through each garment the caller names, stepped on the GPU (cloth.wgsl),
//! that the vertex shader moves the garment by.
//!
//! A garment is skinned to her as exported; here each one is cut into
//! voxel cells (hair's), a particle at each cell's centroid, joined to its
//! neighbours through the garment's triangles. Particles at her skin (a
//! waistband, a bodice) are pinned there; the rest keep their momentum, fall
//! under gravity, hold their lengths to each other and their distance
//! through the cloth to the nearest pin, and keep out of her hips, legs and
//! anything the caller adds (her hands, the seat under her, the floor).

mod build;
mod sim;

pub use sim::{ClothSim, ClothSnapshot, Fabric, SKIN_GAP};
pub(crate) use build::Built;

/// What a material is, for the cloth ([`crate::character::gpu::CharacterGpuOpts::cloth`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClothRole {
    /// Cloth. The strength (0..1, DAZ's "Dynamics Strength") is how far
    /// its loose parts may stray from where they're skinned, as a share of
    /// their distance through the cloth to the nearest pin. Past 1 it eases
    /// in sooner than a long skirt's (a short drape, hanging from just
    /// under its pins), never past that distance itself.
    Sim(f32),
    /// Cloth that nothing holds: no pins, no tether to where it's skinned
    /// (a sheet dropped on something).
    Loose,
    /// A lining or underlayer: moved with the `Sim` cloth of its outfit
    /// nearest it, so it can't poke through.
    Follow,
    /// Skinned as exported.
    Skinned,
}

/// Lays out `c`'s cloth, at most `budget` particles; `None` for none.
pub(crate) fn plan(c: &crate::character::format::VChar, role: fn(&str) -> ClothRole, budget: usize) -> Option<Built> {
    build::build(c, role, budget)
}

impl Built {
    /// Particles laid out.
    pub(crate) fn count(&self) -> u32 { self.parts.len() as u32 }
    /// Three u32 a vertex (see [`crate::character::swing`]).
    pub(crate) fn bind(&self) -> &[u32] { &self.bind }
}
