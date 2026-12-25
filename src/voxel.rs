//! A blocky voxel volume: rock that can be bored.
//!
//! A heightfield cannot hold a tunnel. It is one height per column, so the
//! ground under a hill is solid all the way down and there is nowhere for a
//! hole to be. The underground is a grid of cubes instead, each either air or
//! a material, and digging is setting cubes to air.
//!
//! # A generated base and a sparse overlay
//!
//! A volume the size of a world is far too many voxels to hold, and nearly all
//! of them are never touched. So the volume does not store its rock. It holds
//! the game's **generator**, a function from a voxel coordinate to what is
//! there, and asks it on every read. Only a chunk that something has **edited**
//! is stored, copied out of the generator on its first edit and read from then
//! on. An unmined world costs the generator and nothing else, and the edited
//! chunks are exactly what a save file has to keep.
//!
//! What the rock *is* (strata, veins, caves) is the game's business, the same
//! split [`crate::terrain`] makes: a material is a `u8` the engine never
//! interprets beyond "zero is air".
//!
//! # Chunks
//!
//! The volume is cut into cubes of [`CHUNK`](crate::voxel::CHUNK) voxels a side. They are the unit
//! of storage, and the unit a renderer rebuilds: [`VoxelVolume::take_dirty`](crate::voxel::VoxelVolume::take_dirty)
//! names the chunks an edit changed, including a neighbour whose boundary
//! faces the edit exposed.
//!
//! Coordinates are integer voxel indices from the volume's minimum corner,
//! `0..dims` on each axis. [`VoxelVolume::world_to_voxel`](crate::voxel::VoxelVolume::world_to_voxel) and
//! [`VoxelVolume::voxel_min`](crate::voxel::VoxelVolume::voxel_min) convert to and from metres.

use std::collections::{HashMap, HashSet};

use glam::{DVec3, IVec3};

/// Edge length of a chunk, in voxels.
pub const CHUNK: i32 = 32;
const CHUNK_VOLUME: usize = (CHUNK * CHUNK * CHUNK) as usize;

/// One voxel: two bytes.
///
/// `material` 0 is air; every other value is a solid the game defines.
/// `grade` is the game's too: the state or quality of that material, such as
/// the fraction of ore in a voxel of vein.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Voxel {
    pub material: u8,
    pub grade: u8,
}

impl Voxel {
    /// Empty space.
    pub const AIR: Voxel = Voxel { material: 0, grade: 0 };

    pub const fn new(material: u8, grade: u8) -> Self {
        Self { material, grade }
    }

    pub const fn is_air(self) -> bool {
        self.material == 0
    }
}

/// What the volume holds wherever nothing has edited it.
///
/// Called on every read of an unedited voxel, so it must be cheap and
/// **deterministic**: the same coordinate has to give the same voxel every
/// time, or rock changes under a bot that only looked at it.
pub type Generator = Box<dyn Fn(IVec3) -> Voxel + Send + Sync>;

/// A box of voxels over a generator, with the edited chunks stored.
pub struct VoxelVolume {
    origin: DVec3,
    size: f64,
    dims: IVec3,
    generator: Generator,
    edits: HashMap<IVec3, Box<[Voxel]>>,
    dirty: HashSet<IVec3>,
}

impl VoxelVolume {
    /// A volume of `dims` voxels, each `size` metres on a side, with its
    /// minimum corner at `origin`.
    pub fn new(origin: DVec3, size: f64, dims: IVec3, generator: Generator) -> Self {
        assert!(size > 0.0, "a voxel must have a size");
        assert!(dims.min_element() > 0, "a volume must hold at least one voxel");
        Self { origin, size, dims, generator, edits: HashMap::new(), dirty: HashSet::new() }
    }

    pub fn origin(&self) -> DVec3 {
        self.origin
    }

    pub fn voxel_size(&self) -> f64 {
        self.size
    }

    /// The extent in voxels.
    pub fn dims(&self) -> IVec3 {
        self.dims
    }

    pub fn contains(&self, p: IVec3) -> bool {
        p.cmpge(IVec3::ZERO).all() && p.cmplt(self.dims).all()
    }

    /// The voxel at `p`, or `None` outside the volume.
    ///
    /// Outside is not air. A caller deciding whether a face is exposed must
    /// treat `None` as rock, or the volume's own boundary is drawn as a wall
    /// round the whole world.
    pub fn get(&self, p: IVec3) -> Option<Voxel> {
        if !self.contains(p) {
            return None;
        }
        let (chunk, local) = split(p);
        Some(match self.edits.get(&chunk) {
            Some(voxels) => voxels[index(local)],
            None => (self.generator)(p),
        })
    }

    /// Replace the voxel at `p`, returning what was there. Outside the
    /// volume nothing happens and `None` comes back.
    ///
    /// The first edit in a chunk copies the whole chunk out of the generator,
    /// so from then on it is stored and its edits persist.
    pub fn set(&mut self, p: IVec3, v: Voxel) -> Option<Voxel> {
        let old = self.get(p)?;
        if old == v {
            return Some(old);
        }
        let (chunk, local) = split(p);
        let generator = &self.generator;
        let dims = self.dims;
        let voxels = self.edits.entry(chunk).or_insert_with(|| {
            let min = chunk * CHUNK;
            let mut out = vec![Voxel::AIR; CHUNK_VOLUME].into_boxed_slice();
            for z in 0..CHUNK {
                for y in 0..CHUNK {
                    for x in 0..CHUNK {
                        let at = min + IVec3::new(x, y, z);
                        // Voxels past the far edge of a partial chunk are
                        // never read, since `get` checks bounds first.
                        if at.cmplt(dims).all() {
                            out[index(IVec3::new(x, y, z))] = generator(at);
                        }
                    }
                }
            }
            out
        });
        voxels[index(local)] = v;

        // The chunk changed, and so does any neighbour this voxel faces
        // across a chunk boundary, since its face there is now exposed or
        // covered.
        self.dirty.insert(chunk);
        for axis in 0..3 {
            if local[axis] == 0 {
                let mut n = chunk;
                n[axis] -= 1;
                self.dirty.insert(n);
            } else if local[axis] == CHUNK - 1 {
                let mut n = chunk;
                n[axis] += 1;
                self.dirty.insert(n);
            }
        }
        Some(old)
    }

    /// The voxel containing the world point `w`. It may be outside the
    /// volume; check with [`Self::contains`].
    pub fn world_to_voxel(&self, w: DVec3) -> IVec3 {
        ((w - self.origin) / self.size).floor().as_ivec3()
    }

    /// The minimum corner of voxel `p`, in metres.
    pub fn voxel_min(&self, p: IVec3) -> DVec3 {
        self.origin + p.as_dvec3() * self.size
    }

    /// The centre of voxel `p`, in metres.
    pub fn voxel_centre(&self, p: IVec3) -> DVec3 {
        self.voxel_min(p) + DVec3::splat(self.size * 0.5)
    }

    /// The chunk holding voxel `p`.
    pub fn chunk_of(&self, p: IVec3) -> IVec3 {
        split(p).0
    }

    /// How many chunks the volume spans on each axis. The last on an axis is
    /// partial when the dims are not a multiple of [`CHUNK`].
    pub fn chunk_dims(&self) -> IVec3 {
        (self.dims + IVec3::splat(CHUNK - 1)) / CHUNK
    }

    /// The voxels chunk `c` covers inside the volume, as `min..max`
    /// (exclusive), or `None` if the chunk is outside it.
    pub fn chunk_bounds(&self, c: IVec3) -> Option<(IVec3, IVec3)> {
        if !(c.cmpge(IVec3::ZERO).all() && c.cmplt(self.chunk_dims()).all()) {
            return None;
        }
        let min = c * CHUNK;
        Some((min, (min + IVec3::splat(CHUNK)).min(self.dims)))
    }

    /// How many chunks are stored rather than generated.
    pub fn edited_chunks(&self) -> usize {
        self.edits.len()
    }

    /// The chunks changed since the last call, inside the volume, and clear
    /// the record. Sorted, so a rebuild visits them in the same order every
    /// run.
    pub fn take_dirty(&mut self) -> Vec<IVec3> {
        let dims = self.chunk_dims();
        let mut out: Vec<IVec3> = self
            .dirty
            .drain()
            .filter(|c| c.cmpge(IVec3::ZERO).all() && c.cmplt(dims).all())
            .collect();
        out.sort_by_key(|c| (c.z, c.y, c.x));
        out
    }
}

/// Split a voxel coordinate into its chunk and its place in that chunk.
fn split(p: IVec3) -> (IVec3, IVec3) {
    let c = IVec3::splat(CHUNK);
    (p.div_euclid(c), p.rem_euclid(c))
}

fn index(local: IVec3) -> usize {
    (local.x + local.y * CHUNK + local.z * CHUNK * CHUNK) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROCK: Voxel = Voxel::new(1, 0);

    fn solid(dims: IVec3) -> VoxelVolume {
        VoxelVolume::new(DVec3::ZERO, 0.5, dims, Box::new(|_| ROCK))
    }

    #[test]
    fn an_unedited_volume_stores_nothing() {
        let v = solid(IVec3::splat(64));
        assert_eq!(v.get(IVec3::new(10, 20, 30)), Some(ROCK));
        assert_eq!(v.edited_chunks(), 0);
    }

    #[test]
    fn an_edit_is_kept_and_its_neighbours_are_untouched() {
        let mut v = solid(IVec3::splat(64));
        let p = IVec3::new(5, 6, 7);
        assert_eq!(v.set(p, Voxel::AIR), Some(ROCK));
        assert_eq!(v.get(p), Some(Voxel::AIR));
        assert_eq!(v.get(p + IVec3::X), Some(ROCK));
        assert_eq!(v.edited_chunks(), 1);
    }

    #[test]
    fn an_edit_inside_a_chunk_dirties_only_that_chunk() {
        let mut v = solid(IVec3::splat(64));
        v.set(IVec3::new(5, 6, 7), Voxel::AIR);
        assert_eq!(v.take_dirty(), vec![IVec3::ZERO]);
        assert!(v.take_dirty().is_empty(), "the record clears");
    }

    /// A voxel on a chunk face is drawn by its neighbour too: the face the
    /// neighbour's rock shows across the boundary appears or vanishes.
    #[test]
    fn an_edit_on_a_chunk_boundary_dirties_the_neighbour() {
        let mut v = solid(IVec3::splat(64));
        v.set(IVec3::new(CHUNK - 1, 5, 5), Voxel::AIR);
        assert_eq!(v.take_dirty(), vec![IVec3::ZERO, IVec3::X]);
    }

    #[test]
    fn setting_the_same_voxel_is_not_an_edit() {
        let mut v = solid(IVec3::splat(64));
        v.set(IVec3::ONE, ROCK);
        assert_eq!(v.edited_chunks(), 0);
        assert!(v.take_dirty().is_empty());
    }

    #[test]
    fn outside_the_volume_is_not_air() {
        let mut v = solid(IVec3::splat(8));
        assert_eq!(v.get(IVec3::new(-1, 0, 0)), None);
        assert_eq!(v.get(IVec3::new(0, 8, 0)), None);
        assert_eq!(v.set(IVec3::new(8, 0, 0), Voxel::AIR), None);
        assert_eq!(v.edited_chunks(), 0);
    }

    /// The generator is asked for the voxels of a chunk on its first edit,
    /// so what was generated survives the copy.
    #[test]
    fn a_stored_chunk_keeps_what_was_generated() {
        let mut v = VoxelVolume::new(
            DVec3::ZERO,
            1.0,
            IVec3::splat(40),
            Box::new(|p| Voxel::new(1 + (p.x % 3) as u8, p.z as u8)),
        );
        v.set(IVec3::ZERO, Voxel::AIR);
        assert_eq!(v.get(IVec3::new(4, 9, 11)), Some(Voxel::new(2, 11)));
        // A partial chunk past 32 still reads its generated voxels.
        v.set(IVec3::new(35, 0, 0), Voxel::AIR);
        assert_eq!(v.get(IVec3::new(39, 39, 39)), Some(Voxel::new(1, 39)));
    }

    #[test]
    fn world_and_voxel_coordinates_agree() {
        let v = VoxelVolume::new(DVec3::new(-24.0, -24.0, -8.0), 0.5, IVec3::splat(96), Box::new(|_| ROCK));
        let p = v.world_to_voxel(DVec3::new(0.1, 0.3, 0.0));
        assert_eq!(p, IVec3::new(48, 48, 16));
        assert_eq!(v.voxel_min(p), DVec3::new(0.0, 0.0, 0.0));
        assert_eq!(v.voxel_centre(p), DVec3::new(0.25, 0.25, 0.25));
        assert_eq!(v.chunk_of(p), IVec3::new(1, 1, 0));
        assert_eq!(v.chunk_dims(), IVec3::splat(3));
        assert_eq!(v.chunk_bounds(IVec3::new(2, 0, 0)), Some((IVec3::new(64, 0, 0), IVec3::new(96, 32, 32))));
        assert_eq!(v.chunk_bounds(IVec3::new(3, 0, 0)), None);
    }
}
