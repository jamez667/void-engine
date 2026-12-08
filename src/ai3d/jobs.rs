//! Where crates go: a row of storage spots and the jobs that fill them.
//!
//! [`StackTask`](super::task::StackTask) executes one job at a time — walk
//! to a crate, carry it, set it down — and knows nothing about what comes
//! after. The board is what decides *which* crate goes on *which* spot
//! next, so the task can run forever rather than stopping once a single
//! pile is built. It never "finishes": [`JobBoard::next_job`] returning
//! `None` means every spot is full or nothing loose is left, and the
//! caller is expected to idle and re-poll rather than treat that as a
//! terminal state — a spot that later loses a crate, or a crate that
//! later appears, makes a job available again on some future poll.

use std::collections::HashSet;

use glam::{DVec2, DVec3, Quat};

use super::nav::NavPlane;
use crate::terrain::Heightfield;
use super::task::{CrateId, CrateInfo, StackTuning};

/// A storage spot's identity. Mirrors [`CrateId`]: not an index, so a
/// caller can hand it back across ticks without the board's `Vec` order
/// being load-bearing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpotId(pub u32);

/// One storage spot: a tile to stack on and how high it may go.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Spot {
    pub tile: (i32, i32),
    pub capacity: u32,
}

/// One unit of work: carry this crate to this spot.
///
/// Not `crate` — reserved word.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub cargo: CrateId,
    pub spot: SpotId,
}

/// Which crates the task has placed on which spot, and the bookkeeping to
/// hand out the next job.
///
/// `placed` is parallel to `spots`: `placed[i]` is the crates this task
/// has set down on `spots[i]`, in no particular order. It is the board's
/// only durable state — everything else ([`JobBoard::standing`],
/// [`JobBoard::chain`]) is recomputed from the world every call, the same
/// "count, don't trust a tally" reasoning the single-site task used for
/// `layers_standing`.
#[derive(Clone, Debug, Default)]
pub struct JobBoard {
    spots: Vec<Spot>,
    placed: Vec<Vec<CrateId>>,
    /// Spots taken out of use for now: nothing is stacked on them until
    /// they are opened again. See [`JobBoard::close_spot`].
    closed: HashSet<SpotId>,
    /// Loads other machines are already taking to each spot. See
    /// [`JobBoard::set_claims`].
    claims: std::collections::HashMap<SpotId, u32>,
}

impl JobBoard {
    /// A board over these spots, none of them occupied yet.
    pub fn new(spots: Vec<Spot>) -> Self {
        let placed = vec![Vec::new(); spots.len()];
        Self { spots, placed, closed: HashSet::new(), claims: Default::default() }
    }

    pub fn spots(&self) -> &[Spot] {
        &self.spots
    }

    /// Add a spot, empty, and return its id. For a game whose player marks
    /// storage as it goes rather than a fixed yard.
    pub fn add_spot(&mut self, spot: Spot) -> SpotId {
        self.spots.push(spot);
        self.placed.push(Vec::new());
        SpotId(self.spots.len() as u32 - 1)
    }

    /// Take a placed crate off the board's books: it is a loose crate
    /// again, to be fetched and stacked like any other. For taking a stack
    /// down to get at something behind it. The spot it was on, if any.
    pub fn unplace(&mut self, id: CrateId) -> Option<SpotId> {
        let i = self.placed.iter().position(|p| p.contains(&id))?;
        self.placed[i].retain(|c| *c != id);
        Some(SpotId(i as u32))
    }

    /// Close a spot, or open it again. A closed spot is never handed out,
    /// so a stack taken down to dig something out isn't built straight back
    /// up in the way.
    pub fn close_spot(&mut self, id: SpotId, closed: bool) {
        if closed {
            self.closed.insert(id);
        } else {
            self.closed.remove(&id);
        }
    }

    pub fn is_closed(&self, id: SpotId) -> bool {
        self.closed.contains(&id)
    }

    /// Every crate placed on any spot.
    pub fn all_placed(&self) -> impl Iterator<Item = CrateId> + '_ {
        self.placed.iter().flatten().copied()
    }

    /// Take back the most recently added spot, if nothing has been placed
    /// on it. Only the last, so every other spot keeps its id.
    ///
    /// The caller must also make sure no job is heading for it: a task
    /// carrying a crate to a spot that has vanished has nowhere to put it.
    pub fn pop_spot_if_empty(&mut self) -> bool {
        match self.placed.last() {
            Some(p) if p.is_empty() => {
                self.spots.pop();
                self.placed.pop();
                self.closed.remove(&SpotId(self.spots.len() as u32));
                true
            }
            _ => false,
        }
    }

    pub fn spot(&self, id: SpotId) -> Option<Spot> {
        self.spots.get(id.0 as usize).copied()
    }

    /// The crates this task has placed on `id`, empty for an unknown id.
    pub fn placed(&self, id: SpotId) -> &[CrateId] {
        self.placed.get(id.0 as usize).map_or(&[], |v| v.as_slice())
    }

    /// The tallest capacity configured on any spot, 0 if there are none.
    pub fn max_capacity(&self) -> u32 {
        self.spots.iter().map(|s| s.capacity).max().unwrap_or(0)
    }

    /// World-space centre of a spot's tile, on the ground — the one
    /// spot-to-world conversion, so every caller goes through it rather
    /// than reimplementing `tile_center`.
    pub fn column(&self, id: SpotId, plane: NavPlane, ground: &Heightfield) -> DVec3 {
        let tile = self.spot(id).map_or((0, 0), |s| s.tile);
        plane.tile_center(tile.0, tile.1, ground)
    }

    /// The same, in XY only, for the planar questions that do not care
    /// how high the ground is.
    fn column_xy(&self, id: SpotId, plane: NavPlane) -> DVec2 {
        let tile = self.spot(id).map_or((0, 0), |s| s.tile);
        plane.tile_xy(tile.0, tile.1)
    }

    /// Flatten a round pad under every spot, `pad_radius` across, easing
    /// back into the land around it over `falloff`.
    ///
    /// A stack is only as level as what it stands on. A crate set down on
    /// a slope rests tilted, the next one lands on a tilted face, and the
    /// tower leans more with every layer until it goes over — so a site is
    /// levelled before anything is built on it, the way a real one is. Each
    /// pad settles at the mean height of the ground it replaces, so as
    /// much is cut as is filled.
    ///
    /// Call it when a spot is set up. Re-running it over a pad that is
    /// already level changes nothing.
    pub fn level_spots(&self, plane: NavPlane, ground: &mut Heightfield, pad_radius: f64, falloff: f64) {
        for i in 0..self.spots.len() as u32 {
            let c = self.column_xy(SpotId(i), plane);
            let level = ground.mean_in_disc(c, pad_radius);
            ground.level_disc(c, pad_radius, level, falloff);
        }
    }

    /// The layer height, taken from whatever crates exist.
    fn layer_height(crates: &[CrateInfo]) -> Option<f64> {
        crates.first().map(CrateInfo::layer_height)
    }

    /// The crates standing on `id`, bottom to top, counted from the world
    /// rather than trusted from `placed`.
    ///
    /// A counter drifts the moment a stack topples; the crates are the
    /// truth. Each layer is measured against **the one below it**, not
    /// against the fixed tile.
    ///
    /// A settled tower shifts as a unit — the bottom crate creeps as it
    /// beds in and everything above rides along with it. Measuring every
    /// layer against the tile the stack was started on therefore reports
    /// a perfectly good three-high tower as zero layers once the base has
    /// drifted past the tolerance, which is what it did: 0.49/1.43/2.42
    /// stacked squarely on each other, counted as nothing, because the
    /// base had moved 0.57 m. Chaining asks the question that matters: is
    /// this crate resting on that one?
    ///
    /// The base layer is found by height alone, not by position, and only
    /// among crates this task actually *placed*. A loose crate lying on
    /// the ground sits at exactly the base layer's height, so height alone
    /// would count scrap in the yard as a tower — measured once as three
    /// crates on the ground coming back as two, with the mast raised to
    /// place a third layer on top of nothing.
    ///
    /// "Resting on the ground" is measured against the ground **under that
    /// crate**, and every layer above against the base crate's own
    /// measured height. Nothing here assumes the ground is level — only
    /// that each crate is sitting on what is below it.
    pub fn chain<'a>(
        &self,
        id: SpotId,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &'a [CrateInfo],
        tuning: StackTuning,
    ) -> Vec<&'a CrateInfo> {
        let mut out = Vec::new();
        let Some(spot) = self.spot(id) else { return out };
        let Some(h) = Self::layer_height(crates) else { return out };
        let placed = self.placed(id);
        let centre = plane.tile_xy(spot.tile.0, spot.tile.1);
        let tile_center = DVec3::new(centre.x, centre.y, 0.0);

        let base = crates
            .iter()
            .filter(|c| {
                let floor = ground.height(DVec2::new(c.pos.x, c.pos.y));
                !c.carried_by_other
                    && placed.contains(&c.id)
                    && (c.pos.z - (floor + h * 0.5)).abs() <= tuning.settle_z_tolerance
            })
            .min_by(|a, b| {
                let da = plane.flatten(a.pos - tile_center).length();
                let db = plane.flatten(b.pos - tile_center).length();
                da.total_cmp(&db)
            });
        let Some(base) = base else { return out };
        out.push(base);
        let mut column = DVec3::new(base.pos.x, base.pos.y, 0.0);

        let mut n = 1u32;
        while n < spot.capacity {
            let expect = base.pos.z + n as f64 * h;
            let found = crates.iter().find(|c| {
                !c.carried_by_other
                    && placed.contains(&c.id)
                    && plane.flatten(c.pos - column).length() <= tuning.settle_xy_tolerance
                    && (c.pos.z - expect).abs() <= tuning.settle_z_tolerance
            });
            let Some(c) = found else { break };
            // The next layer is measured against where this one actually
            // is, so the tower is allowed to lean without being
            // discounted.
            column = DVec3::new(c.pos.x, c.pos.y, column.z);
            out.push(c);
            n += 1;
        }
        out
    }

    /// How many layers are standing on `id`.
    pub fn standing(
        &self,
        id: SpotId,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &[CrateInfo],
        tuning: StackTuning,
    ) -> u32 {
        self.chain(id, plane, ground, crates, tuning).len() as u32
    }

    /// The topmost crate standing on `id`, used to aim the next drop so
    /// the tower is built on itself rather than on the spot it started
    /// from.
    pub fn top_placed<'a>(
        &self,
        id: SpotId,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &'a [CrateInfo],
        tuning: StackTuning,
    ) -> Option<&'a CrateInfo> {
        self.chain(id, plane, ground, crates, tuning).last().copied()
    }

    /// Where the next crate on `id` actually goes: the live block, never a
    /// snapshot.
    ///
    /// A settled stack creeps as it beds in (0.57 m of base drift is on
    /// record for this module), so aiming at the tile centre lands the
    /// second layer off the first the moment the base has moved. If a
    /// crate is already standing, the target is *that crate's* xy, its top
    /// face z (`pos.z + half_extents[2]`), and its rotation — the tower is
    /// built on itself. Otherwise the target is the tile centre on the
    /// ground, via [`JobBoard::column`].
    ///
    /// Deliberately not driven by a layer count: a count says how many
    /// crates are stacked, not where the top face actually sits, and it is
    /// the top face — not the count — that the next drop has to clear.
    pub fn place_target(
        &self,
        id: SpotId,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &[CrateInfo],
        tuning: StackTuning,
    ) -> (DVec3, Quat) {
        match self.top_placed(id, plane, ground, crates, tuning) {
            Some(k) => (
                DVec3::new(k.pos.x, k.pos.y, k.pos.z + k.half_extents[2].abs()),
                k.rot,
            ),
            None => (self.column(id, plane, ground), Quat::IDENTITY),
        }
    }

    /// Whether `id` has room for another layer, counted from the world so
    /// a stack that fell mid-job reads as room again before the next
    /// [`JobBoard::prune`] — the task does not have to wait for its own
    /// bookkeeping to notice.
    pub fn has_room(
        &self,
        id: SpotId,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &[CrateInfo],
        tuning: StackTuning,
    ) -> bool {
        let Some(spot) = self.spot(id) else { return false };
        let claimed = self.claims.get(&id).copied().unwrap_or(0);
        self.standing(id, plane, ground, crates, tuning) + claimed < spot.capacity
    }

    /// Loads other machines are already on their way to set down, by spot.
    /// A spot's room counts them as if they were stacked, so two machines
    /// sharing a board never take more to a spot than it holds. Set before
    /// each machine is driven, from every *other* machine's job.
    pub fn set_claims(&mut self, claims: std::collections::HashMap<SpotId, u32>) {
        self.claims = claims;
    }

    /// Total crates standing across every spot.
    pub fn total_standing(
        &self,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &[CrateInfo],
        tuning: StackTuning,
    ) -> u32 {
        (0..self.spots.len() as u32)
            .map(|i| self.standing(SpotId(i), plane, ground, crates, tuning))
            .sum()
    }

    /// Whether a crate this board did not put there is sitting on spot
    /// `id` — within `reach` of its column and not one of its placed
    /// crates.
    ///
    /// Nothing can be stacked there: the stray is not part of the stack,
    /// so the next layer would be lowered straight into it.
    pub fn occupied_by_stranger(&self, id: SpotId, plane: NavPlane, crates: &[CrateInfo], reach: f64) -> bool {
        let column = self.column_xy(id, plane);
        let placed = self.placed(id);
        crates.iter().any(|c| {
            !c.carried_by_other
                && !placed.contains(&c.id)
                && DVec2::new(c.pos.x, c.pos.y).distance(column) <= reach
        })
    }

    /// The next job to run, or `None` if no spot has room or no crate
    /// qualifies.
    ///
    /// Picks the **first** spot in index order with room that
    /// `skip_spot` does not rule out, then the
    /// planar-nearest crate to `from` that is not carried by something
    /// else, not already placed on any spot, not `excluded` (the task's
    /// own blacklist, taken as a closure since the field stays private to
    /// it).
    ///
    /// A crate in a spot's column that isn't on the spot's books is a
    /// stray, and is fetched like any other, on the ground or up on the
    /// stack: left there, it blocks its spot for good (see
    /// [`JobBoard::occupied_by_stranger`]) and nothing else ever moves it.
    /// Measured: a stack knocked aside just as a load was set on it left
    /// the load askew on top, off the books, and the hauler idle for good.
    /// Pulling a stray out from under another is prevented where crates are
    /// picked up (a crate with another resting on it has no side to grip),
    /// so strays come off the top down.
    #[allow(clippy::too_many_arguments)]
    pub fn next_job(
        &self,
        plane: NavPlane,
        ground: &Heightfield,
        from: DVec3,
        crates: &[CrateInfo],
        tuning: StackTuning,
        excluded: impl Fn(CrateId) -> bool,
        skip_spot: impl Fn(SpotId) -> bool,
    ) -> Option<Job> {
        let spot = self.open_spot(plane, ground, crates, tuning, skip_spot)?;

        let already_placed: HashSet<CrateId> = self.placed.iter().flatten().copied().collect();
        let cargo = crates
            .iter()
            .filter(|c| !c.carried_by_other)
            .filter(|c| !already_placed.contains(&c.id))
            .filter(|c| !excluded(c.id))
            .min_by(|a, b| {
                let da = plane.flatten(a.pos - from).length();
                let db = plane.flatten(b.pos - from).length();
                da.total_cmp(&db)
            })?
            .id;

        Some(Job { cargo, spot })
    }

    /// The first spot, in index order, with room for another layer, not
    /// occupied by a stray crate, and not `skip`ped — the task skips a spot
    /// it could not get to for a while, so its load goes to the next one
    /// rather than nowhere.
    ///
    /// `crates` must not include a crate being carried: held out over a
    /// spot, it would read as a stray sitting on it.
    pub fn open_spot(
        &self,
        plane: NavPlane,
        ground: &Heightfield,
        crates: &[CrateInfo],
        tuning: StackTuning,
        skip: impl Fn(SpotId) -> bool,
    ) -> Option<SpotId> {
        let reach = tuning.settle_xy_tolerance * 2.0;
        (0..self.spots.len() as u32).map(SpotId).find(|&id| {
            !skip(id)
                && !self.closed.contains(&id)
                && self.has_room(id, plane, ground, crates, tuning)
                && !self.occupied_by_stranger(id, plane, crates, reach)
        })
    }

    /// Tiles a stacked spot occupies, for a caller's pathfinding
    /// `extra_blocked`.
    ///
    /// **The spot tile only, not a ring around it.** Blocking a ring kept
    /// an agent's body clear of the tower, and it also kept the agent
    /// three metres from a tower its arms reach barely one metre over —
    /// so the crate had to be flung the remaining distance, which is the
    /// teleport at the far end of the haul. A machine drives up to the
    /// stack and sets the load down from where it is standing; it does
    /// not stand off and throw. The tower is still protected, by the tile
    /// itself and by the cargo riding above it.
    pub fn blocked_tiles(&self) -> HashSet<(i32, i32)> {
        self.spots
            .iter()
            .zip(self.placed.iter())
            .filter(|(_, placed)| !placed.is_empty())
            .map(|(spot, _)| spot.tile)
            .collect()
    }

    /// Record that `cargo` was set down on `id`. The only production
    /// write to `placed`.
    pub fn record_placed(&mut self, id: SpotId, cargo: CrateId) {
        if let Some(slot) = self.placed.get_mut(id.0 as usize) {
            slot.push(cargo);
        }
    }

    /// Drop any crate no longer part of a spot's standing chain.
    ///
    /// Run this on **Idle entry only**, not every tick. During `Settling`
    /// the crate just placed rocks before it sleeps and can transiently
    /// leave `chain`'s tolerance; pruning in that window would mark it
    /// loose while it is still sitting on the pile, and the very next
    /// poll would send the task straight back to fetch it. Idle is the
    /// one point where the previous job is genuinely over. Mid-job
    /// collapses are still caught in the meantime — [`JobBoard::has_room`]
    /// and [`JobBoard::standing`] measure positions fresh every tick, so a
    /// stack that falls reads as having room before `prune` ever runs.
    pub fn prune(&mut self, plane: NavPlane, ground: &Heightfield, crates: &[CrateInfo], tuning: StackTuning) {
        for i in 0..self.spots.len() {
            let id = SpotId(i as u32);
            let keep: HashSet<CrateId> =
                self.chain(id, plane, ground, crates, tuning).iter().map(|c| c.id).collect();
            self.placed[i].retain(|c| keep.contains(c));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai3d::steer::WalkTuning3D;

    fn plane() -> NavPlane {
        NavPlane::new((15, 15), 1.5)
    }

    fn tuning() -> StackTuning {
        StackTuning::for_agent_and_crate([0.5, 0.5, 0.35], [0.5; 3], 1.5, 3, WalkTuning3D::default())
    }

    /// Ground sloping 8 degrees toward +x, with a raised bump, so no two
    /// places stand at the same height.
    fn rough() -> Heightfield {
        let t = 8f64.to_radians().tan();
        Heightfield::from_fn(DVec2::splat(-12.0), 0.5, (49, 49), |q| {
            q.x * t + 0.4 * (-(q - DVec2::new(-3.0, 4.0)).length_squared() / 4.0).exp()
        })
    }

    fn crate_at(id: u32, pos: DVec3) -> CrateInfo {
        CrateInfo {
            id: CrateId(id),
            pos,
            rot: Quat::IDENTITY,
            half_extents: [0.5; 3],
            carried_by_other: false,
            sleeping: true,
        }
    }

    /// A levelled pad is flat across its whole radius, whatever the land
    /// under it was doing, and the land well outside is left alone.
    #[test]
    fn levelling_the_spots_leaves_a_flat_pad_under_each() {
        let p = plane();
        let mut g = rough();
        let board = JobBoard::new(vec![
            Spot { tile: (3, 2), capacity: 3 },
            Spot { tile: (11, 9), capacity: 3 },
        ]);
        let far = DVec2::new(10.0, -10.0);
        let far_before = g.height(far);
        board.level_spots(p, &mut g, 1.0, 1.0);
        for i in 0..2 {
            let c = board.column_xy(SpotId(i), p);
            let level = g.height(c);
            for d in [DVec2::new(0.7, 0.0), DVec2::new(0.0, -0.7), DVec2::new(-0.5, 0.5)] {
                assert!((g.height(c + d) - level).abs() < 1e-9, "spot {i} not flat at {d}");
            }
            assert!(g.slope_deg(c, 0.5) < 1e-6, "spot {i} still sloped");
        }
        assert_eq!(g.height(far), far_before, "levelling reached land far from any spot");
    }

    /// A tower built on a pad well above zero is still a tower: the base
    /// is found against the ground under it, each layer against the base.
    #[test]
    fn a_stack_on_raised_ground_is_counted() {
        let p = plane();
        let t = tuning();
        let mut g = rough();
        let mut board = JobBoard::new(vec![Spot { tile: (3, 2), capacity: 3 }]);
        board.level_spots(p, &mut g, 1.0, 1.0);
        let col = board.column(SpotId(0), p, &g);
        assert!(col.z.abs() > 0.3, "the pad should not be at zero, got {}", col.z);

        // Bedded in by a few millimetres each, the way the solver leaves
        // them.
        let crates = [
            crate_at(1, col + DVec3::new(0.01, 0.0, 0.497)),
            crate_at(2, col + DVec3::new(0.02, -0.01, 1.494)),
            crate_at(3, col + DVec3::new(0.02, -0.01, 2.49)),
        ];
        for c in &crates {
            board.record_placed(SpotId(0), c.id);
        }
        assert_eq!(board.standing(SpotId(0), p, &g, &crates, t), 3);
        let (top, _) = board.place_target(SpotId(0), p, &g, &crates, t);
        assert!((top.z - (crates[2].pos.z + 0.5)).abs() < 1e-12);
    }

    /// An empty spot's target is its tile centre on the ground, which is
    /// what the first layer is set down onto.
    #[test]
    fn an_empty_spot_is_targeted_on_the_ground() {
        let p = plane();
        let g = rough();
        let board = JobBoard::new(vec![Spot { tile: (5, 6), capacity: 2 }]);
        let (target, rot) = board.place_target(SpotId(0), p, &g, &[], tuning());
        assert_eq!(rot, Quat::IDENTITY);
        assert_eq!(target.z, g.height(DVec2::new(target.x, target.y)));
    }

    /// A skipped spot is passed over; the next one with room is chosen.
    #[test]
    fn a_skipped_spot_hands_its_turn_to_the_next() {
        let p = plane();
        let g = rough();
        let board = JobBoard::new(vec![
            Spot { tile: (3, 2), capacity: 2 },
            Spot { tile: (6, 2), capacity: 2 },
        ]);
        let t = tuning();
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(0)));
        assert_eq!(board.open_spot(p, &g, &[], t, |s| s == SpotId(0)), Some(SpotId(1)));
        assert_eq!(board.open_spot(p, &g, &[], t, |_| true), None);

        let loose = [crate_at(1, DVec3::new(0.0, -3.0, 0.5))];
        let job = board.next_job(p, &g, DVec3::ZERO, &loose, t, |_| false, |s| s == SpotId(0));
        assert_eq!(job.map(|j| j.spot), Some(SpotId(1)));
    }

    /// Spots can be added as the player marks them, and the last taken
    /// back while it is empty.
    #[test]
    fn spots_can_be_added_and_the_last_taken_back_while_empty() {
        let mut board = JobBoard::new(Vec::new());
        assert!(!board.pop_spot_if_empty());
        let a = board.add_spot(Spot { tile: (3, 2), capacity: 2 });
        let b = board.add_spot(Spot { tile: (6, 2), capacity: 2 });
        assert_eq!((a, b), (SpotId(0), SpotId(1)));
        assert_eq!(board.placed(b), &[] as &[CrateId]);
        assert!(board.pop_spot_if_empty());
        assert_eq!(board.spots().len(), 1);
        board.record_placed(a, CrateId(4));
        assert!(!board.pop_spot_if_empty(), "a spot with a crate on it stays");
        assert_eq!(board.spots().len(), 1);
    }

    /// A crate taken off the books is loose again, and a closed spot is
    /// passed over until it is opened.
    #[test]
    fn a_crate_can_be_unplaced_and_a_spot_closed() {
        let p = plane();
        let g = rough();
        let t = tuning();
        let mut board = JobBoard::new(vec![Spot { tile: (3, 2), capacity: 2 }, Spot { tile: (6, 2), capacity: 2 }]);
        board.record_placed(SpotId(0), CrateId(4));
        assert_eq!(board.unplace(CrateId(4)), Some(SpotId(0)));
        assert!(board.placed(SpotId(0)).is_empty());
        assert_eq!(board.unplace(CrateId(4)), None);
        board.close_spot(SpotId(0), true);
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(1)));
        board.close_spot(SpotId(0), false);
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(0)));
    }

    /// A stray on a spot, on the ground or up on the stack, is fetched, or
    /// the spot it blocks is lost for good.
    #[test]
    fn a_stray_on_the_ground_in_a_column_is_fetched() {
        let p = plane();
        let g = rough();
        let t = tuning();
        let board = JobBoard::new(vec![Spot { tile: (3, 2), capacity: 2 }, Spot { tile: (6, 2), capacity: 2 }]);
        let c0 = board.column(SpotId(0), p, &g);
        let half = 0.5;
        let on_ground = [crate_at(9, c0 + DVec3::new(0.1, 0.0, half))];
        let job = board.next_job(p, &g, DVec3::ZERO, &on_ground, t, |_| false, |_| false);
        assert_eq!(job.map(|j| j.cargo), Some(CrateId(9)));
        let up_high = [crate_at(9, c0 + DVec3::new(0.1, 0.0, half * 3.0))];
        let job = board.next_job(p, &g, DVec3::ZERO, &up_high, t, |_| false, |_| false);
        assert_eq!(job.map(|j| j.cargo), Some(CrateId(9)));
    }

    /// A spot with one slot left, and another machine's load already
    /// heading to it, has no room for a second.
    #[test]
    fn a_claimed_slot_is_not_handed_out_twice() {
        let p = plane();
        let g = rough();
        let t = tuning();
        let mut board = JobBoard::new(vec![Spot { tile: (3, 2), capacity: 1 }, Spot { tile: (6, 2), capacity: 1 }]);
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(0)));
        board.set_claims([(SpotId(0), 1)].into());
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(1)));
        board.set_claims([(SpotId(0), 1), (SpotId(1), 1)].into());
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), None);
        board.set_claims(Default::default());
        assert_eq!(board.open_spot(p, &g, &[], t, |_| false), Some(SpotId(0)));
    }

    /// A spot with a stray crate on it is not open: stacking there would
    /// lower the next layer into the stray.
    #[test]
    fn a_spot_with_a_stray_on_it_is_passed_over() {
        let p = plane();
        let g = rough();
        let mut board = JobBoard::new(vec![
            Spot { tile: (3, 2), capacity: 2 },
            Spot { tile: (6, 2), capacity: 2 },
        ]);
        let t = tuning();
        let c0 = board.column(SpotId(0), p, &g);
        let stray = [crate_at(9, c0 + DVec3::new(0.2, 0.0, 0.5))];
        assert!(board.occupied_by_stranger(SpotId(0), p, &stray, 0.75));
        assert_eq!(board.open_spot(p, &g, &stray, t, |_| false), Some(SpotId(1)));
        // Once it is part of the stack, it is not a stray.
        board.record_placed(SpotId(0), CrateId(9));
        assert!(!board.occupied_by_stranger(SpotId(0), p, &stray, 0.75));
    }
}
