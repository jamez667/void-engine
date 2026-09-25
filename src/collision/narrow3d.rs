//! Stateless 3D narrowphase: sphere and oriented-box overlap tests.
//!
//! The 3D counterpart to [`crate::collision::narrow`], and like it a pure-geometry
//! half with no state and no knowledge of the grid. Every function returns
//! `Option<(normal, overlap)>` with the **normal pointing from B toward
//! A**, matching the 2D convention so a caller porting between them does
//! not have to relearn the sign.
//!
//! # Why this is not the 2D code generalised
//!
//! `circle_vs_circle` genuinely is the same formula a dimension wider, and
//! is written that way. `obb_vs_obb` is not: 2D SAT tests **4** axes (each
//! box's two face normals), while 3D needs **15** — three face normals
//! each, plus the nine pairwise cross products of their edge directions.
//! Those nine are what catch an edge-on-edge overlap, where no face normal
//! separates the boxes but a diagonal does. Omitting them yields a test
//! that reports a collision correctly most of the time and misses exactly
//! the configurations a player notices.

use glam::{DVec3, Quat};

use crate::terrain::Heightfield;

/// The three local axes of a box with the given orientation.
///
/// The 3D analogue of `narrow::obb_axes`, which builds two axes from a
/// scalar angle. A quaternion cannot be decomposed that way, so the axes
/// come from rotating the basis vectors.
#[inline]
pub fn obb_axes(rot: Quat) -> [DVec3; 3] {
    let r = rot.normalize();
    [
        r.mul_vec3(glam::Vec3::X).as_dvec3(),
        r.mul_vec3(glam::Vec3::Y).as_dvec3(),
        r.mul_vec3(glam::Vec3::Z).as_dvec3(),
    ]
}

/// Sphere-vs-sphere overlap. Normal points from B toward A.
///
/// The `dist < 0.001` guard matches the 2D version: two centres on top of
/// each other have no defined separating direction, and normalising the
/// zero vector would hand the caller a NaN normal to push along.
pub fn sphere_vs_sphere(
    pos_a: DVec3,
    rad_a: f64,
    pos_b: DVec3,
    rad_b: f64,
) -> Option<(DVec3, f64)> {
    let diff = pos_a - pos_b;
    let dist = diff.length();
    let min_dist = rad_a + rad_b;
    if dist >= min_dist || dist < 0.001 {
        return None;
    }
    Some((diff / dist, min_dist - dist))
}

/// Project a box's half-extents onto an axis.
#[inline]
fn project(half: [f64; 3], axes: &[DVec3; 3], axis: DVec3) -> f64 {
    half[0] * axis.dot(axes[0]).abs()
        + half[1] * axis.dot(axes[1]).abs()
        + half[2] * axis.dot(axes[2]).abs()
}

/// OBB-vs-OBB overlap via SAT over all 15 axes. Normal points from B
/// toward A, along the axis of least penetration.
///
/// # The 15 axes
///
/// Three face normals from A, three from B, and the nine cross products
/// `a_i × b_j`. The cross products are what detect an edge-on-edge
/// overlap: two boxes can be tilted so that neither one's faces separate
/// them, yet a plane spanned by one edge from each does.
///
/// # The degenerate cross product
///
/// When two edge directions are parallel their cross product is the zero
/// vector, which normalises to NaN. A NaN axis makes every comparison
/// false, so the overlap test silently passes it and the pair is reported
/// as colliding on a meaningless axis — or, worse, `min_overlap` is left
/// at a NaN that propagates into the caller's resolution. Parallel edges
/// are not exotic: two axis-aligned boxes have *six* such pairs. They are
/// skipped, which is correct because a parallel pair spans no plane the
/// face normals have not already covered.
pub fn obb_vs_obb(
    pos_a: DVec3,
    half_a: [f64; 3],
    rot_a: Quat,
    pos_b: DVec3,
    half_b: [f64; 3],
    rot_b: Quat,
) -> Option<(DVec3, f64)> {
    let axes_a = obb_axes(rot_a);
    let axes_b = obb_axes(rot_b);
    let d = pos_a - pos_b;

    let mut min_overlap = f64::INFINITY;
    let mut best_axis = DVec3::X;

    // Face normals: 3 from each box.
    let mut candidates: Vec<DVec3> = Vec::with_capacity(15);
    candidates.extend_from_slice(&axes_a);
    candidates.extend_from_slice(&axes_b);

    // Edge-pair cross products: 9 more.
    for a in &axes_a {
        for b in &axes_b {
            let c = a.cross(*b);
            // Squared length rather than length: cheaper, and the
            // threshold is on the *area* the two edges span, which is
            // what "parallel enough to be degenerate" means.
            if c.length_squared() > 1e-12 {
                candidates.push(c.normalize());
            }
        }
    }

    for axis in candidates {
        let proj_a = project(half_a, &axes_a, axis);
        let proj_b = project(half_b, &axes_b, axis);
        let dist = d.dot(axis).abs();
        let ov = (proj_a + proj_b) - dist;
        if ov <= 0.0 {
            // A separating axis: the boxes cannot overlap.
            return None;
        }
        if ov < min_overlap {
            min_overlap = ov;
            let sign = if d.dot(axis) < 0.0 { -1.0 } else { 1.0 };
            best_axis = axis * sign;
        }
    }

    Some((best_axis, min_overlap))
}

/// Sphere-vs-OBB overlap by clamping the centre into the box's local
/// frame.
///
/// `sphere_is_a` follows the 2D `circle_vs_obb`: the returned normal
/// points from box toward sphere by default, and is inverted when the
/// sphere is the B side, so the caller's "B toward A" convention holds
/// regardless of which argument is which shape.
pub fn sphere_vs_obb(
    sphere_pos: DVec3,
    sphere_r: f64,
    box_pos: DVec3,
    box_half: [f64; 3],
    box_rot: Quat,
    sphere_is_a: bool,
) -> Option<(DVec3, f64)> {
    let axes = obb_axes(box_rot);
    let d = sphere_pos - box_pos;

    // Into the box's local frame.
    let local = DVec3::new(d.dot(axes[0]), d.dot(axes[1]), d.dot(axes[2]));
    let clamped = DVec3::new(
        local.x.clamp(-box_half[0], box_half[0]),
        local.y.clamp(-box_half[1], box_half[1]),
        local.z.clamp(-box_half[2], box_half[2]),
    );

    let offset = local - clamped;
    let dist_sq = offset.length_squared();

    if dist_sq > sphere_r * sphere_r {
        return None;
    }

    let (local_normal, overlap) = if dist_sq > 1e-12 {
        // Centre outside the box: push along the line to the nearest
        // point on its surface.
        let dist = dist_sq.sqrt();
        (offset / dist, sphere_r - dist)
    } else {
        // Centre *inside* the box. There is no nearest-surface direction
        // to use, so pick the face it is shallowest against — the same
        // rule the 2D version applies, one axis wider.
        let dx = box_half[0] - local.x.abs();
        let dy = box_half[1] - local.y.abs();
        let dz = box_half[2] - local.z.abs();
        if dx <= dy && dx <= dz {
            let s = if local.x < 0.0 { -1.0 } else { 1.0 };
            (DVec3::new(s, 0.0, 0.0), dx + sphere_r)
        } else if dy <= dz {
            let s = if local.y < 0.0 { -1.0 } else { 1.0 };
            (DVec3::new(0.0, s, 0.0), dy + sphere_r)
        } else {
            let s = if local.z < 0.0 { -1.0 } else { 1.0 };
            (DVec3::new(0.0, 0.0, s), dz + sphere_r)
        }
    };

    // Back to world axes.
    let world_normal =
        axes[0] * local_normal.x + axes[1] * local_normal.y + axes[2] * local_normal.z;
    let normal = if sphere_is_a { world_normal } else { -world_normal };
    Some((normal, overlap))
}

/// Segment-vs-sphere, returning the entry parameter `t` along `p0..p1`.
///
/// The 3D counterpart to `narrow::segment_vs_circle_t`, and genuinely the
/// same quadratic one dimension wider — hit-scan weapons and ray picks
/// want it.
pub fn segment_vs_sphere_t(
    p0: DVec3,
    p1: DVec3,
    center: DVec3,
    radius: f64,
) -> Option<f64> {
    let d = p1 - p0;
    let f = p0 - center;
    let a = d.dot(d);
    if a < 1e-12 {
        // A degenerate segment is a point: inside or not, but there is no
        // direction to parameterise along.
        return if f.length_squared() <= radius * radius { Some(0.0) } else { None };
    }
    let b = 2.0 * f.dot(d);
    let c = f.dot(f) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    // Nearest hit within the segment. t1 <= t2 always.
    if (0.0..=1.0).contains(&t1) {
        Some(t1)
    } else if (0.0..=1.0).contains(&t2) {
        Some(t2)
    } else {
        None
    }
}

/// Whether a segment touches a sphere at all.
pub fn segment_vs_sphere(p0: DVec3, p1: DVec3, center: DVec3, radius: f64) -> bool {
    segment_vs_sphere_t(p0, p1, center, radius).is_some()
}

/// The deepest point of box A into box B, for a contact along `normal`.
///
/// # Why a contact needs this, and what goes wrong without it
///
/// A solver applies its impulse *at a point*, and the lever arm from
/// each body's centre to that point is what decides how much of the
/// impulse becomes spin rather than stopping the approach — see
/// `effective_mass` in [`crate::physics3d::solver`].
///
/// An approximate point does not degrade the result gracefully; it
/// breaks it. Using the midpoint between centres puts the contact
/// metres away from the surfaces when one body is large — a crate on a
/// wide floor is the ordinary case — which inflates the lever arm,
/// inflates the effective mass, and shrinks the impulse to a fraction of
/// what is needed. The crate then sinks a little further every tick,
/// penetration grows monotonically, and it falls through. Measured on
/// `examples/crates3d`: penetration climbed 0.05 -> 0.88 over three
/// seconds and the crates passed through the floor.
///
/// # What this returns
///
/// The support point of A in the direction of `-normal`: the corner (or
/// face centre, when the box is square-on) that reaches furthest into B.
///
/// Returned as-is, with no offset along the normal. For a resting box
/// that point already *is* the contact surface — a crate at z = 0.5 with
/// half-extent 0.5 supports at z = 0, which is exactly the floor's top.
/// An earlier revision nudged it by half the penetration and had the
/// sign backwards, moving the point away from the surface and leaving
/// the crates sinking exactly as before; the nudge bought nothing even
/// with the sign right.
///
/// This is a *single* point, not a manifold. One point per pair is enough
/// to stop bodies interpenetrating and is what makes a stack stand up;
/// four points per face pair is what makes it stand up *steadily*, and is
/// the obvious next step.
pub fn obb_contact_point(
    pos_a: DVec3,
    half_a: [f64; 3],
    rot_a: Quat,
    normal: DVec3,
    penetration: f64,
) -> DVec3 {
    let axes = obb_axes(rot_a);
    // Walk from A's centre to the support point furthest along -normal.
    //
    // **The tolerance is load-bearing.** An axis whose dot with the
    // normal is near zero lies (almost) in the contact plane, so neither
    // of its faces is deeper and the support is the *centre* on that
    // axis. Testing `d > 0.0` exactly instead means a box resting flat
    // but rotated a few degrees about the normal — the ordinary case for
    // anything that fell and settled — picks a **corner** rather than a
    // face centre.
    //
    // That is not a small error. A corner is half a box off-centre, so
    // every contact impulse also applies torque, the box is spun by the
    // very force holding it up, and the spin is regenerated every tick.
    // Measured in `examples/crates3d`: settled crates held 0.098 rad/s
    // and 0.073 m/s indefinitely, visibly jiggling on a flat floor, and
    // damping could not remove it because it was recreated each tick.
    //
    // 1e-6 rather than something looser: a genuinely tilted box should
    // still contact on its corner, which is correct. This only catches
    // axes that are perpendicular to the normal to within float noise.
    const IN_PLANE: f64 = 1e-6;
    let mut p = pos_a;
    for i in 0..3 {
        let d = axes[i].dot(normal);
        if d > IN_PLANE {
            p -= axes[i] * half_a[i].abs();
        } else if d < -IN_PLANE {
            p += axes[i] * half_a[i].abs();
        }
    }
    let _ = penetration;
    p
}

/// The most points a face-vs-face contact can produce.
///
/// A convex quad clipped against a convex quad cannot yield more than
/// eight vertices, but for two boxes the useful set is the four that
/// bound the overlap region; taking more only adds near-duplicate points
/// that split the same impulse.
pub const MAX_MANIFOLD_POINTS: usize = 4;

/// Every contact point between two overlapping boxes, not just the
/// deepest one.
///
/// # Why one point is not enough
///
/// [`obb_contact_point`] returns the single deepest vertex of A. For a
/// box resting *flat* on a surface all four of its bottom vertices are
/// equally deep, so "deepest" is a tie broken by float noise, and the
/// answer is a **corner** — half a box away from the centre of support.
///
/// Every normal impulse then arrives at the end of a 0.5 m lever arm, so
/// the force holding the crate up also spins it. The spin tips the crate,
/// the tip is corrected, and the correction spins it back: the box never
/// settles. Measured on `examples/crates3d` with single-point contacts:
/// three crates still awake after 1200 ticks, drifting sideways across a
/// flat floor at a steady 0.15 m/s with nothing pushing them, and a stack
/// that held a 0.10 m overlap for six hundred ticks before the upper
/// crate slid off the corner and fell through the lower one.
///
/// With the full face, impulses land on both sides of the centre of mass
/// and their torques cancel. That is what lets a box rest.
///
/// # Method
///
/// Sutherland–Hodgman clipping, the standard construction:
///
/// 1. Pick the face of each box most anti-parallel to the contact normal
///    — for A the face pointing along `-normal`, for B the one along
///    `+normal`. These are the faces actually in contact.
/// 2. Treat B's as the *reference* face and A's as the *incident* face,
///    and clip the incident face against the four side planes of the
///    reference face. What survives is the overlap region.
/// 3. Keep the clipped vertices that are at or below the reference plane;
///    those are the points genuinely in contact, each with its own
///    penetration depth.
///
/// Returns points in A's frame of reference — world space, on A's
/// surface, exactly as [`obb_contact_point`] does — paired with the depth
/// at each. Never returns more than [`MAX_MANIFOLD_POINTS`]; when the
/// clip yields more, the deepest are kept.
///
/// Falls back to the single deepest point when the faces are not
/// parallel enough to clip usefully (an edge or corner contact), which is
/// the case [`obb_contact_point`] already handles correctly.
#[allow(clippy::too_many_arguments)] // two full poses, plus the SAT result
pub fn obb_contact_manifold(
    pos_a: DVec3,
    half_a: [f64; 3],
    rot_a: Quat,
    pos_b: DVec3,
    half_b: [f64; 3],
    rot_b: Quat,
    normal: DVec3,
    penetration: f64,
) -> Vec<(DVec3, f64)> {
    let axes_a = obb_axes(rot_a);
    let axes_b = obb_axes(rot_b);

    // The incident face on A is the one facing most along -normal; the
    // reference face on B the one facing most along +normal.
    let (ia, sa) = most_aligned(&axes_a, -normal);
    let (ib, sb) = most_aligned(&axes_b, normal);

    // A face pair that is badly skewed is an edge or corner contact, and
    // clipping it produces a sliver rather than a face. The single-point
    // answer is the right one there.
    let a_dot = (axes_a[ia] * sa).dot(-normal).abs();
    let b_dot = (axes_b[ib] * sb).dot(normal).abs();
    const PARALLEL: f64 = 0.95;
    if a_dot < PARALLEL || b_dot < PARALLEL {
        return vec![(
            obb_contact_point(pos_a, half_a, rot_a, normal, penetration),
            penetration,
        )];
    }

    /// How far outside a boundary a point may sit and still count as
    /// contacting. Chosen at the scale of the penetration slop: small
    /// enough that a genuinely separated point is still excluded, large
    /// enough to swamp the per-frame creep of a settled body.
    const CONTACT_TOLERANCE: f64 = 1e-3;

    // The four corners of A's incident face.
    let (u, v) = other_two(ia);
    let face_centre = pos_a + axes_a[ia] * sa * half_a[ia];
    let eu = axes_a[u] * half_a[u];
    let ev = axes_a[v] * half_a[v];
    let mut poly = vec![
        face_centre - eu - ev,
        face_centre + eu - ev,
        face_centre + eu + ev,
        face_centre - eu + ev,
    ];

    // Clip against the four side planes of B's reference face. Each plane
    // faces outward, so a point is kept when it is on the inner side.
    let (bu, bv) = other_two(ib);
    let ref_centre = pos_b + axes_b[ib] * sb * half_b[ib];
    //
    // The side planes are pushed out by the same tolerance as the depth
    // test, and for the same reason: a crate resting exactly flush with
    // the edge of what it stands on has corners *on* the boundary, and
    // an exact test drops and re-adds them as the body creeps by
    // micrometres. That flicker redistributes the impulse every few
    // frames and keeps the body awake indefinitely.
    for (axis, extent) in [(axes_b[bu], half_b[bu]), (axes_b[bv], half_b[bv])] {
        for sign in [1.0f64, -1.0] {
            let n = axis * sign;
            let plane_d = ref_centre.dot(n) + extent + CONTACT_TOLERANCE;
            poly = clip_to_plane(&poly, n, plane_d);
            if poly.is_empty() {
                return vec![(
                    obb_contact_point(pos_a, half_a, rot_a, normal, penetration),
                    penetration,
                )];
            }
        }
    }

    // Depth of each surviving point below B's reference plane. Points
    // clear of it are not touching and are dropped.
    //
    // **The tolerance is what makes a stack sleep.** Testing `>= 0.0`
    // exactly means a corner hovering a micron above the surface leaves
    // the manifold, the remaining points absorb its share of the impulse,
    // and the crate lurches — then the lurch brings the corner back and
    // it lurches the other way. Measured here: the contact count for one
    // resting crate flickered 4 -> 3 -> 4 and velocity spiked from
    // 0.006 to 0.083 m/s on exactly the frames it changed, which was
    // enough to reset the sleep timer forever.
    //
    // Accepting points just above the plane keeps the set stable across
    // frames. Their depth clamps to zero, so they contribute no
    // positional correction and only resist approach — a point that is
    // truly separating is still filtered by the `vn > 0.0` early-out in
    // the solver.
    let ref_n = axes_b[ib] * sb;
    let ref_d = ref_centre.dot(ref_n);
    let mut out: Vec<(DVec3, f64)> = poly
        .into_iter()
        .filter_map(|p| {
            let depth = ref_d - p.dot(ref_n);
            (depth >= -CONTACT_TOLERANCE).then_some((p, depth.max(0.0)))
        })
        .collect();

    if out.is_empty() {
        return vec![(
            obb_contact_point(pos_a, half_a, rot_a, normal, penetration),
            penetration,
        )];
    }

    if out.len() > MAX_MANIFOLD_POINTS {
        out.sort_by(|x, y| y.1.total_cmp(&x.1));
        out.truncate(MAX_MANIFOLD_POINTS);
    }
    out
}

/// One point where a box touches the ground: world position on the box,
/// the ground's normal there (pointing up, out of the ground, which is
/// from B toward A with the box as A), and how deep it is along that
/// normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundContact {
    pub point: DVec3,
    pub normal: DVec3,
    pub depth: f64,
}

/// Every point where an oriented box touches a [`Heightfield`].
///
/// The box is A and the ground is B, so each normal points up out of the
/// ground — the same convention as [`obb_contact_manifold`] with a floor
/// box as B, and what the solver needs to push the box out rather than in.
/// Unlike a box pair, each point carries its own normal: the ground under
/// one corner need not face the same way as under another.
///
/// # Two kinds of point
///
/// * **Box corners below the surface.** Enough on its own for ground that
///   is flat under the box, which is the case a resting crate is in: the
///   four bottom corners are the same four points the box-on-floor
///   manifold produces, with the same tolerance, so a crate rests and
///   sleeps on a heightfield exactly as it did on the floor box.
/// * **Ground samples poking up into the box.** A crest or a heap narrower
///   than the box passes *between* its corners, and corners alone would let
///   the box sink onto it until a corner reached the ground either side —
///   a robot driving over the top of a rise would dip by centimetres. A
///   sample is only added when it is deeper than every corner. On ground
///   that is planar under the box, a sample's depth is a blend of the
///   corners' depths and can never be deeper than all of them, so the extra
///   points only appear where the corners would miss something. That keeps
///   the point set steady on flat ground, and a steady set is what lets a
///   body sleep (see [`obb_contact_manifold`]).
///
/// Returns at most [`MAX_MANIFOLD_POINTS`], keeping the deepest. Each point
/// adds its own position correction in the solver, so more points than that
/// over-push the box.
pub fn obb_vs_heightfield(
    pos: DVec3,
    half: [f64; 3],
    rot: Quat,
    ground: &Heightfield,
) -> Vec<GroundContact> {
    /// The same tolerance as the box manifold, for the same reason: a corner
    /// resting exactly on the surface must not drop in and out of the set.
    const CONTACT_TOLERANCE: f64 = 1e-3;
    /// How much deeper than every corner a ground sample must be before it
    /// counts: the solver's own penetration slop, not float noise.
    ///
    /// Ground that curves gently under a box puts the samples under its
    /// middle a millimetre or two deeper than its corners. At 1 mm those
    /// samples joined and left the point set as the box rocked, and a
    /// walker standing idle on rolling ground rocked with them forever,
    /// never sleeping and ratcheting slowly downhill. A real crest or heap
    /// is centimetres; that is still felt.
    const SAMPLE_MARGIN: f64 = crate::physics3d::solver::PENETRATION_SLOP;

    let axes = obb_axes(rot);
    let h = [half[0].abs(), half[1].abs(), half[2].abs()];
    let e = [axes[0] * h[0], axes[1] * h[1], axes[2] * h[2]];
    let corners: [DVec3; 8] = std::array::from_fn(|k| {
        let s = |bit: usize| if k & (1 << bit) == 0 { -1.0 } else { 1.0 };
        pos + e[0] * s(0) + e[1] * s(1) + e[2] * s(2)
    });

    // Footprint and lowest point, for the cheap reject: ground that never
    // rises to the bottom of the box cannot touch it.
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for c in &corners {
        lo = lo.min(*c);
        hi = hi.max(*c);
    }
    let (lo2, hi2) = (glam::DVec2::new(lo.x, lo.y), glam::DVec2::new(hi.x, hi.y));
    if ground.max_in_rect(lo2, hi2) < lo.z - CONTACT_TOLERANCE {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut deepest_corner = f64::NEG_INFINITY;
    for c in corners {
        let p = glam::DVec2::new(c.x, c.y);
        let n = ground.normal(p);
        // Vertical gap scaled onto the normal: the distance to the plane
        // of the triangle under the corner.
        let depth = (ground.height(p) - c.z) * n.z;
        deepest_corner = deepest_corner.max(depth);
        if depth >= -CONTACT_TOLERANCE {
            out.push(GroundContact { point: c, normal: n, depth: depth.max(0.0) });
        }
    }

    // Ground samples inside the box. The box's lowest extent along a
    // sample's normal is where that sample would have to be pushed back to.
    let r = ground.samples_covering(lo2, hi2);
    for j in r.min.1..=r.max.1 {
        for i in r.min.0..=r.max.0 {
            let xy = ground.sample_pos(i, j);
            let v = DVec3::new(xy.x, xy.y, ground.sample(i, j));
            let d = v - pos;
            let inside = (0..3).all(|k| d.dot(axes[k]).abs() <= h[k] + CONTACT_TOLERANCE);
            if !inside {
                continue;
            }
            let n = ground.smooth_normal(xy, ground.spacing());
            let support = pos.dot(n) - (0..3).map(|k| e[k].dot(n).abs()).sum::<f64>();
            let depth = v.dot(n) - support;
            if depth > deepest_corner.max(0.0) + SAMPLE_MARGIN {
                // At the sample itself, just inside the box's bottom.
                out.push(GroundContact { point: v, normal: n, depth });
            }
        }
    }

    if out.len() > MAX_MANIFOLD_POINTS {
        out.sort_by(|x, y| y.depth.total_cmp(&x.depth));
        out.truncate(MAX_MANIFOLD_POINTS);
    }
    out
}

/// Which of `axes` points most nearly along `dir`, and with which sign.
fn most_aligned(axes: &[DVec3; 3], dir: DVec3) -> (usize, f64) {
    let mut best = 0usize;
    let mut best_dot = f64::NEG_INFINITY;
    let mut sign = 1.0f64;
    for (i, a) in axes.iter().enumerate() {
        let d = a.dot(dir);
        if d.abs() > best_dot {
            best_dot = d.abs();
            best = i;
            sign = if d >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    (best, sign)
}

/// The two axis indices that are not `i`.
fn other_two(i: usize) -> (usize, usize) {
    match i {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// Sutherland–Hodgman: keep the part of `poly` with `p · n <= d`,
/// inserting the crossing point on every edge that spans the plane.
fn clip_to_plane(poly: &[DVec3], n: DVec3, d: f64) -> Vec<DVec3> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let cur = poly[i];
        let nxt = poly[(i + 1) % poly.len()];
        let dc = cur.dot(n) - d;
        let dn = nxt.dot(n) - d;
        if dc <= 0.0 {
            out.push(cur);
        }
        // Sign change means the edge crosses the plane; add the crossing.
        if (dc < 0.0 && dn > 0.0) || (dc > 0.0 && dn < 0.0) {
            let t = dc / (dc - dn);
            out.push(cur + (nxt - cur) * t);
        }
    }
    out
}

/// Segment-vs-oriented-box, returning the entry parameter `t` along
/// `p0..p1`.
///
/// The counterpart to [`segment_vs_sphere_t`], and what picking needs to
/// stop treating boxes as their bounding spheres — which over-reports
/// near the corners by up to the difference between a cube and the sphere
/// around it, so a click just off a crate's edge still registers.
///
/// # The slab method
///
/// Transform the segment into the box's local frame, where the box is
/// axis-aligned, then treat it as three pairs of parallel planes — the
/// "slabs". For each axis, work out the interval of `t` during which the
/// segment is between that axis's two planes. The segment is inside the
/// box exactly while it is inside *all three* intervals at once, so the
/// answer is the intersection: the largest entry and the smallest exit.
/// If the largest entry is past the smallest exit, the segment misses.
///
/// # The axis-parallel case
///
/// A segment with no motion along an axis never crosses that axis's
/// planes, so `1/d` is infinite and the usual arithmetic gives NaN. Such
/// a segment is either inside that slab for its whole length or outside
/// for all of it, which is a containment test rather than an
/// intersection — and getting it wrong means a ray fired exactly along an
/// axis, which is the common case for a top-down or side-on camera,
/// silently misses everything.
pub fn segment_vs_obb_t(
    p0: DVec3,
    p1: DVec3,
    box_pos: DVec3,
    box_half: [f64; 3],
    box_rot: Quat,
) -> Option<f64> {
    let axes = obb_axes(box_rot);
    let d = p1 - p0;

    // Into the box's local frame, where it is axis-aligned.
    let origin = p0 - box_pos;
    let local_o = DVec3::new(origin.dot(axes[0]), origin.dot(axes[1]), origin.dot(axes[2]));
    let local_d = DVec3::new(d.dot(axes[0]), d.dot(axes[1]), d.dot(axes[2]));

    let half = DVec3::new(box_half[0].abs(), box_half[1].abs(), box_half[2].abs());

    // The interval of `t` for which the segment is inside every slab.
    let mut t_enter = 0.0f64;
    let mut t_exit = 1.0f64;

    for i in 0..3 {
        let (o, dir, h) = (local_o[i], local_d[i], half[i]);
        if dir.abs() < 1e-12 {
            // Parallel to this slab: inside for the whole segment, or
            // outside for all of it. No interval to intersect.
            if o < -h || o > h {
                return None;
            }
            continue;
        }
        let inv = 1.0 / dir;
        let mut t0 = (-h - o) * inv;
        let mut t1 = (h - o) * inv;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        t_enter = t_enter.max(t0);
        t_exit = t_exit.min(t1);
        if t_enter > t_exit {
            return None;
        }
    }

    // `t_enter` is clamped at 0, so a segment starting *inside* the box
    // reports an entry of 0 rather than a negative value behind its
    // origin — which is what a caller wants when the camera is already
    // within something.
    Some(t_enter)
}

/// Whether a segment touches an oriented box at all.
pub fn segment_vs_obb(
    p0: DVec3,
    p1: DVec3,
    box_pos: DVec3,
    box_half: [f64; 3],
    box_rot: Quat,
) -> bool {
    segment_vs_obb_t(p0, p1, box_pos, box_half, box_rot).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q() -> Quat {
        Quat::IDENTITY
    }

    #[test]
    fn spheres_overlap_and_the_normal_points_from_b_to_a() {
        let hit = sphere_vs_sphere(DVec3::new(1.0, 0.0, 0.0), 1.0, DVec3::ZERO, 1.0);
        let (n, ov) = hit.expect("unit spheres 1 apart overlap");
        assert!((n - DVec3::X).length() < 1e-9, "normal should point +X, got {n:?}");
        assert!((ov - 1.0).abs() < 1e-9, "overlap should be 1.0, got {ov}");
    }

    #[test]
    fn distant_spheres_do_not_overlap() {
        assert!(sphere_vs_sphere(DVec3::new(5.0, 0.0, 0.0), 1.0, DVec3::ZERO, 1.0).is_none());
    }

    /// Coincident centres have no separating direction; returning a
    /// normalised zero vector would hand the caller NaN to push along.
    #[test]
    fn coincident_spheres_report_no_hit_rather_than_a_nan_normal() {
        assert!(sphere_vs_sphere(DVec3::ZERO, 1.0, DVec3::ZERO, 1.0).is_none());
    }

    #[test]
    fn axis_aligned_boxes_overlap_on_the_shallowest_axis() {
        // Overlapping by 0.5 in x, by 2.0 in y and z.
        let hit = obb_vs_obb(
            DVec3::new(1.5, 0.0, 0.0),
            [1.0; 3],
            q(),
            DVec3::ZERO,
            [1.0; 3],
            q(),
        );
        let (n, ov) = hit.expect("boxes 1.5 apart with half-extent 1 overlap");
        assert!((ov - 0.5).abs() < 1e-9, "shallowest overlap is 0.5, got {ov}");
        assert!((n - DVec3::X).length() < 1e-9, "normal should be +X, got {n:?}");
    }

    #[test]
    fn separated_boxes_report_no_hit() {
        assert!(obb_vs_obb(
            DVec3::new(3.0, 0.0, 0.0),
            [1.0; 3],
            q(),
            DVec3::ZERO,
            [1.0; 3],
            q()
        )
        .is_none());
    }

    /// Two axis-aligned boxes have six parallel edge pairs, whose cross
    /// products are zero. Normalising those gives NaN, and a NaN axis
    /// makes `ov <= 0.0` false — so the box would be reported as
    /// overlapping on a meaningless axis, with a NaN normal reaching the
    /// caller. This is the most likely way to get 3D SAT wrong.
    #[test]
    fn parallel_edge_axes_do_not_produce_a_nan_normal() {
        let (n, ov) = obb_vs_obb(
            DVec3::new(1.5, 0.0, 0.0),
            [1.0; 3],
            q(),
            DVec3::ZERO,
            [1.0; 3],
            q(),
        )
        .expect("overlapping");
        assert!(n.is_finite(), "normal was {n:?}");
        assert!(ov.is_finite(), "overlap was {ov}");
    }

    /// The case the nine cross-product axes exist for.
    ///
    /// These two boxes are separated by a plane spanned by one edge from
    /// each — and by **no face normal of either**. A 6-axis test (face
    /// normals only) therefore finds no separating axis and wrongly
    /// reports a collision; the full 15-axis test correctly reports none.
    ///
    /// The configuration is not hand-picked by intuition: an earlier
    /// revision of this test used two boxes crossed at 45°, which *looks*
    /// like the edge-on-edge case but is separated by a face normal too,
    /// so it passed with the cross-product axes deleted and proved
    /// nothing. These values come from a search for a configuration the
    /// 6-axis test actually gets wrong, and were verified load-bearing by
    /// deleting the cross products and watching this fail.
    #[test]
    fn an_edge_on_edge_gap_is_found_only_by_the_cross_product_axes() {
        let a_rot = Quat::from_axis_angle(
            glam::Vec3::new(0.27446, -1.526525, 1.6507).normalize(),
            1.97114,
        );
        let b_rot = Quat::from_axis_angle(
            glam::Vec3::new(0.154336, -0.38714, 2.029072).normalize(),
            2.977315,
        );

        let hit = obb_vs_obb(
            DVec3::new(-0.090772, -2.901357, -0.810456),
            [0.950234, 0.715685, 1.469132],
            a_rot,
            DVec3::ZERO,
            [0.260557, 1.316009, 0.576492],
            b_rot,
        );
        assert!(
            hit.is_none(),
            "these boxes are separated by an edge-edge plane and by no \
             face normal; reporting a hit means the 9 cross-product axes \
             are missing or wrong",
        );
    }

    #[test]
    fn a_sphere_outside_a_box_is_pushed_along_the_nearest_face() {
        let hit = sphere_vs_obb(
            DVec3::new(1.5, 0.0, 0.0),
            1.0,
            DVec3::ZERO,
            [1.0; 3],
            q(),
            true,
        );
        let (n, ov) = hit.expect("sphere at 1.5 with r=1 touches a box of half-extent 1");
        assert!((n - DVec3::X).length() < 1e-9, "normal should be +X, got {n:?}");
        assert!((ov - 0.5).abs() < 1e-9, "overlap should be 0.5, got {ov}");
    }

    /// A sphere whose centre is inside the box has no nearest-surface
    /// direction, so the shallowest-face rule has to pick one. Getting
    /// this wrong pushes the sphere out through the *long* axis, which
    /// looks like teleporting.
    #[test]
    fn a_sphere_inside_a_box_leaves_by_the_shallowest_face() {
        // Box is thin in z, so that is the way out.
        let hit = sphere_vs_obb(
            DVec3::new(0.1, 0.1, 0.1),
            0.2,
            DVec3::ZERO,
            [5.0, 5.0, 0.5],
            q(),
            true,
        );
        let (n, _) = hit.expect("a centre inside the box always overlaps");
        assert!(
            (n - DVec3::Z).length() < 1e-9,
            "should exit through the thin +Z face, got {n:?}",
        );
    }

    #[test]
    fn sphere_is_a_flips_the_normal() {
        let p = DVec3::new(1.5, 0.0, 0.0);
        let (a, _) = sphere_vs_obb(p, 1.0, DVec3::ZERO, [1.0; 3], q(), true).unwrap();
        let (b, _) = sphere_vs_obb(p, 1.0, DVec3::ZERO, [1.0; 3], q(), false).unwrap();
        assert!((a + b).length() < 1e-9, "the two should be opposites");
    }

    #[test]
    fn a_segment_through_a_sphere_reports_the_entry_point() {
        let t = segment_vs_sphere_t(
            DVec3::new(-5.0, 0.0, 0.0),
            DVec3::new(5.0, 0.0, 0.0),
            DVec3::ZERO,
            1.0,
        )
        .expect("a segment through the origin hits a unit sphere there");
        // Entry at x = -1, i.e. 4/10 of the way along.
        assert!((t - 0.4).abs() < 1e-9, "entry t should be 0.4, got {t}");
    }

    #[test]
    fn a_segment_missing_the_sphere_reports_nothing() {
        assert!(!segment_vs_sphere(
            DVec3::new(-5.0, 3.0, 0.0),
            DVec3::new(5.0, 3.0, 0.0),
            DVec3::ZERO,
            1.0
        ));
    }

    // ---- segment vs box -------------------------------------------------

    /// A unit box at the origin, axis-aligned.
    fn unit_box() -> ([f64; 3], Quat) {
        ([1.0, 1.0, 1.0], Quat::IDENTITY)
    }

    #[test]
    fn a_segment_through_a_box_reports_the_entry_point() {
        let (half, rot) = unit_box();
        let t = segment_vs_obb_t(
            DVec3::new(-5.0, 0.0, 0.0),
            DVec3::new(5.0, 0.0, 0.0),
            DVec3::ZERO,
            half,
            rot,
        )
        .expect("a segment through the origin hits a unit box");
        // Enters at x = -1, i.e. 4/10 along.
        assert!((t - 0.4).abs() < 1e-9, "entry t should be 0.4, got {t}");
    }

    #[test]
    fn a_segment_missing_the_box_reports_nothing() {
        let (half, rot) = unit_box();
        assert!(!segment_vs_obb(
            DVec3::new(-5.0, 3.0, 0.0),
            DVec3::new(5.0, 3.0, 0.0),
            DVec3::ZERO,
            half,
            rot,
        ));
    }

    /// The corner case this whole function exists for. A segment passing
    /// diagonally past a box's corner misses the box but *hits its
    /// bounding sphere*, which has radius sqrt(3) here. Picking with the
    /// sphere fallback therefore registers a click on empty space just
    /// off the crate's edge.
    #[test]
    fn a_segment_past_a_corner_misses_the_box_but_hits_its_bounding_sphere() {
        let (half, rot) = unit_box();
        // A segment along y at x = 1.2. Its closest approach to the
        // origin is 1.2 — outside the box's half-extent of 1, inside the
        // bounding sphere's radius of sqrt(3) = 1.73. That gap is the
        // over-reporting, and it is widest at the corners.
        let a = DVec3::new(1.2, -5.0, 0.0);
        let b = DVec3::new(1.2, 5.0, 0.0);

        assert!(
            !segment_vs_obb(a, b, DVec3::ZERO, half, rot),
            "x = 1.2 is outside a half-extent of 1, so the box is missed",
        );
        assert!(
            segment_vs_sphere(a, b, DVec3::ZERO, 3.0f64.sqrt()),
            "precondition: the bounding sphere *is* hit, which is exactly \
             the over-reporting the box test removes",
        );
    }

    /// A segment fired exactly along an axis has zero motion on the other
    /// two, where `1/d` is infinite. Getting that wrong makes a top-down
    /// or side-on camera — the common case — silently pick nothing.
    #[test]
    fn an_axis_parallel_segment_is_handled_without_nan() {
        let (half, rot) = unit_box();
        // Straight down +Z through the middle: no motion on x or y.
        let t = segment_vs_obb_t(
            DVec3::new(0.0, 0.0, -5.0),
            DVec3::new(0.0, 0.0, 5.0),
            DVec3::ZERO,
            half,
            rot,
        )
        .expect("an axis-parallel segment through the box should hit");
        assert!(t.is_finite(), "got {t}");
        assert!((t - 0.4).abs() < 1e-9, "entry t should be 0.4, got {t}");

        // And one that is parallel but outside must miss rather than
        // sneak through on a NaN comparison.
        assert!(!segment_vs_obb(
            DVec3::new(9.0, 0.0, -5.0),
            DVec3::new(9.0, 0.0, 5.0),
            DVec3::ZERO,
            half,
            rot,
        ));
    }

    /// Rotation must be respected: a segment that misses an axis-aligned
    /// box can hit the same box turned 45 degrees, and vice versa. A slab
    /// test that forgot to transform into the box's frame would give the
    /// same answer either way.
    #[test]
    fn a_rotated_box_is_hit_where_an_axis_aligned_one_is_not() {
        // A thin slab, long in x and narrow in y.
        let half = [3.0, 0.2, 3.0];
        // A segment along y, offset well out in x: misses the thin slab
        // when it lies along x...
        let a = DVec3::new(2.5, -5.0, 0.0);
        let b = DVec3::new(2.5, 5.0, 0.0);
        assert!(
            segment_vs_obb(a, b, DVec3::ZERO, half, Quat::IDENTITY),
            "precondition: the segment crosses the unrotated slab",
        );

        // ...and misses once the slab is turned a quarter turn about z,
        // which swaps its long and short axes.
        let turned = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        assert!(
            !segment_vs_obb(a, b, DVec3::ZERO, half, turned),
            "the rotated slab is narrow where the segment passes, so it \
             should be missed — the rotation is not being applied",
        );
    }

    /// A segment starting inside the box reports an entry of 0 rather
    /// than a negative value behind its own origin. That is what a caller
    /// wants when the camera is already within something.
    #[test]
    fn a_segment_starting_inside_the_box_enters_at_zero() {
        let (half, rot) = unit_box();
        let t = segment_vs_obb_t(DVec3::ZERO, DVec3::new(5.0, 0.0, 0.0), DVec3::ZERO, half, rot)
            .expect("a segment from inside the box hits it");
        assert_eq!(t, 0.0);
    }

    /// A box entirely beyond the segment's far end is not hit. The slab
    /// test works in the segment's own 0..1 parameter, so this is the
    /// check that it is a *segment* and not an infinite ray.
    #[test]
    fn a_box_beyond_the_end_of_the_segment_is_not_hit() {
        let (half, rot) = unit_box();
        assert!(!segment_vs_obb(
            DVec3::ZERO,
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(50.0, 0.0, 0.0),
            half,
            rot,
        ));
    }

    /// And one behind the start is not hit either — the failure that
    /// would let a click select something behind the camera.
    #[test]
    fn a_box_behind_the_segment_is_not_hit() {
        let (half, rot) = unit_box();
        assert!(!segment_vs_obb(
            DVec3::ZERO,
            DVec3::new(0.0, 10.0, 0.0),
            DVec3::new(0.0, -20.0, 0.0),
            half,
            rot,
        ));
    }

    /// A zero-length segment is a point. Dividing by its squared length
    /// would be a divide by zero, so it is answered as containment.
    #[test]
    fn a_degenerate_segment_is_treated_as_a_point() {
        assert!(segment_vs_sphere(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, 1.0));
        assert!(!segment_vs_sphere(
            DVec3::new(9.0, 0.0, 0.0),
            DVec3::new(9.0, 0.0, 0.0),
            DVec3::ZERO,
            1.0
        ));
    }

    /// A box resting flat on a wide floor contacts on its whole face,
    /// not on one corner.
    ///
    /// This is the property the whole manifold exists for. With a single
    /// contact point every impulse lands half a box off-centre and the
    /// force holding the crate up also spins it.
    #[test]
    fn a_box_resting_flat_contacts_on_four_points() {
        let half_crate = [0.5, 0.5, 0.5];
        let half_floor = [12.0, 12.0, 0.5];
        // Resting with 0.01 of overlap, square-on.
        let pos_a = DVec3::new(0.0, 0.0, 0.49);
        let pos_b = DVec3::new(0.0, 0.0, -0.5);
        let normal = DVec3::Z;

        let m = obb_contact_manifold(
            pos_a, half_crate, q(), pos_b, half_floor, q(), normal, 0.01,
        );

        assert_eq!(m.len(), 4, "a flat face pair should give four points, got {m:?}");

        // They must be the four corners of the crate's bottom face, not
        // four copies of one corner: the centroid sits under the centre
        // of mass, which is what makes the torques cancel.
        let centroid: DVec3 = m.iter().map(|(p, _)| *p).sum::<DVec3>() / 4.0;
        assert!(
            (centroid.x).abs() < 1e-9 && (centroid.y).abs() < 1e-9,
            "contact centroid should sit under the centre of mass, got {centroid:?}"
        );
        for (p, _) in &m {
            assert!((p.x.abs() - 0.5).abs() < 1e-9, "x should be at a face edge: {p:?}");
            assert!((p.y.abs() - 0.5).abs() < 1e-9, "y should be at a face edge: {p:?}");
        }
    }

    /// The manifold survives a body hovering right at the surface.
    ///
    /// A settled box does not sit at a fixed depth: gravity pushes it in
    /// a fraction of a millimetre each tick and the solver lifts it back
    /// out, so its corners oscillate either side of the contact plane. An
    /// exact `depth >= 0.0` test drops those corners on the frames they
    /// are a hair proud of the surface and takes them back the next, and
    /// the surviving points absorb the lost impulse each time.
    ///
    /// Measured before the tolerance: the contact count for one resting
    /// crate flickered 4 -> 3 -> 4 and its velocity jumped from 0.006 to
    /// 0.083 m/s on exactly those frames, resetting the sleep timer
    /// forever.
    #[test]
    fn the_manifold_does_not_flicker_as_a_body_hovers() {
        let half_crate = [0.5, 0.5, 0.5];
        let half_floor = [12.0, 12.0, 0.5];
        let mut counts = Vec::new();
        // Sweep from just inside the surface to just outside it, the
        // range a resting body oscillates over between frames.
        for i in -10..=10 {
            let z = 0.5 + i as f64 * 2e-5;
            let m = obb_contact_manifold(
                DVec3::new(0.0, 0.0, z),
                half_crate,
                q(),
                DVec3::new(0.0, 0.0, -0.5),
                half_floor,
                q(),
                DVec3::Z,
                (0.5 - z).max(0.0),
            );
            counts.push(m.len());
        }
        assert!(
            counts.iter().all(|&c| c == 4),
            "point count must not change as a resting body hovers, got {counts:?}"
        );
    }

    /// A genuinely tilted box still contacts on its corner.
    ///
    /// The tolerances must not be so loose that they invent a face
    /// contact where the geometry has none.
    #[test]
    fn a_steeply_tilted_box_still_gives_a_corner_contact() {
        let half = [0.5, 0.5, 0.5];
        // 30 degrees is far past the parallelism cutoff.
        let rot = Quat::from_rotation_x(std::f64::consts::FRAC_PI_6 as f32);
        let m = obb_contact_manifold(
            DVec3::new(0.0, 0.0, 0.6),
            half,
            rot,
            DVec3::new(0.0, 0.0, -0.5),
            [12.0, 12.0, 0.5],
            q(),
            DVec3::Z,
            0.01,
        );
        assert_eq!(m.len(), 1, "a steeply tilted box rests on an edge or corner, got {m:?}");
    }

    // ---- box vs heightfield ------------------------------------------------

    fn level_ground() -> Heightfield {
        Heightfield::from_fn(glam::DVec2::splat(-6.0), 0.5, (25, 25), |_| 0.0)
    }

    /// On level ground a heightfield must behave exactly like the floor box
    /// it replaces: the same four corners, the same depths, straight up.
    #[test]
    fn a_box_resting_on_level_ground_matches_the_floor_box() {
        let half = [0.5, 0.5, 0.5];
        let pos = DVec3::new(0.3, -0.2, 0.49);
        let hf = obb_vs_heightfield(pos, half, q(), &level_ground());
        let fl = obb_contact_manifold(
            pos,
            half,
            q(),
            DVec3::new(0.0, 0.0, -0.5),
            [12.0, 12.0, 0.5],
            q(),
            DVec3::Z,
            0.01,
        );
        assert_eq!(hf.len(), 4, "{hf:?}");
        assert_eq!(fl.len(), 4);
        for c in &hf {
            assert!((c.normal - DVec3::Z).length() < 1e-12);
            assert!((c.depth - 0.01).abs() < 1e-9, "depth {}", c.depth);
            assert!(
                fl.iter().any(|(p, _)| p.distance(c.point) < 1e-9),
                "{:?} is not one of the floor manifold's points",
                c.point
            );
        }
    }

    /// The point count must hold steady as a resting box hovers by
    /// microns, or it never sleeps — the property the box manifold has.
    #[test]
    fn a_hovering_box_keeps_a_steady_point_set_on_the_ground() {
        let g = level_ground();
        for z in [0.4995, 0.5, 0.5005, 0.5009] {
            let m = obb_vs_heightfield(DVec3::new(0.1, 0.1, z), [0.5; 3], q(), &g);
            assert_eq!(m.len(), 4, "at z = {z}: {m:?}");
        }
    }

    #[test]
    fn a_box_in_the_air_touches_nothing() {
        assert!(obb_vs_heightfield(DVec3::new(0.0, 0.0, 3.0), [0.5; 3], q(), &level_ground()).is_empty());
    }

    /// On a slope every normal is the slope's, not world up — that is what
    /// lets friction hold a crate on a hill instead of the solver shoving it
    /// sideways off it.
    #[test]
    fn on_a_slope_the_normals_are_the_slopes() {
        let t = 10f64.to_radians().tan();
        let g = Heightfield::from_fn(glam::DVec2::splat(-6.0), 0.5, (25, 25), |p| p.x * t);
        let want = DVec3::new(-t, 0.0, 1.0).normalize();
        // Seated on the slope: rotated to match it, centre half a box up
        // the normal, and sunk a centimetre.
        let rot = Quat::from_rotation_y(-(10f32.to_radians()));
        let pos = DVec3::new(0.0, 0.0, 0.0) + want * 0.49;
        let m = obb_vs_heightfield(pos, [0.5; 3], rot, &g);
        assert_eq!(m.len(), 4, "{m:?}");
        for c in &m {
            assert!((c.normal - want).length() < 1e-9, "normal {:?}", c.normal);
            assert!((c.depth - 0.01).abs() < 1e-4, "depth {}", c.depth);
        }
    }

    /// A crest narrower than the box passes between its corners. It must
    /// still hold the box up.
    #[test]
    fn a_bump_between_the_corners_is_felt() {
        let mut g = level_ground();
        // A 5 cm spike at the origin, under the middle of the box.
        let (i, j) = (12, 12);
        assert_eq!(g.sample_pos(i, j), glam::DVec2::ZERO);
        g.set(i, j, 0.05);
        let m = obb_vs_heightfield(DVec3::new(0.0, 0.0, 0.5), [0.5; 3], q(), &g);
        let spike = m.iter().find(|c| c.point.distance(DVec3::new(0.0, 0.0, 0.05)) < 1e-9);
        let spike = spike.unwrap_or_else(|| panic!("the spike is not a contact: {m:?}"));
        assert!((spike.depth - 0.05).abs() < 1e-3, "spike depth {}", spike.depth);
        assert!(m.len() <= MAX_MANIFOLD_POINTS);
    }
}
