// Cloth physics (cloth_sim, docs/specs/02-cloth.md): each substep (several
// a 60 Hz step) is cs_target (where each particle's skin carries it; momentum and gravity),
// cs_solve a few times over (lengths, pins, colliders, itself; read one
// buffer, write the other), then cs_finish (friction); after a step's last
// substep, cs_smooth and cs_show (the offsets and turns the vertex shader
// adds). cs_clear empties the self-collision grid first. With her skin as a
// collider (ClothSim::set_body), cs_mesh_clear and cs_mesh_skin carry its
// points to this frame and hash them once a frame, and cs_mesh pushes the
// cloth out of the skin round it each substep.
// Every pass is one thread a particle, across the GPU.

struct Particle {
    rest: vec4<f32>,     // xyz bind position, w distance through the cloth to its pin (0: pinned)
    joints: vec2<u32>,   // its bones (u16 pairs)
    weights: u32,        // and how much (unorm8x4)
    pin: u32,            // the pinned particle it hangs from
    reach: f32,          // how far from where it's skinned it may go
    garment: u32,
    e0: u32,             // its edges: the first, and how many
    en: u32,
};

struct Sim {
    count: u32,
    // Where its offsets go in the shared `disp` (hair's come first).
    base: u32,
    reset: u32,
    nbody: u32,
    ncaps: u32,
    nboxes: u32,
    // Garments worn (bit g % 32 of word g / 32), and those just put on.
    worn: vec2<u32>,
    fresh: vec2<u32>,
    damp: f32,
    stretch: f32,
    bend: f32,
    // The floor's height, world, if `has_floor`; else her model's origin's.
    floor: f32,
    has_floor: u32,
    // Self-collision's hash cells (a power of two).
    nhash: u32,
    // This substep's share of the way from where her skin was to where it
    // is now, and gravity's (a substep's time squared, in steps').
    frac: f32,
    grav: f32,
    // Speed kept while touching a box or the floor; how close two bits of
    // the cloth may come, bind space.
    grip: f32,
    thick: f32,
    // Air: swing kept a substep across the cloth (it sails), and along it.
    air: f32,
    // Held (a hand, a mouse): the particle +1 (0: none), and where, world.
    grab: u32,
    // Her skin as a collider (cs_mesh) on.
    mesh_on: u32,
    // Her skin's hash cells (a power of two), after the cloth's in `grid`.
    mhash: u32,
    grab_at: vec4<f32>,
    // How far off her skin the cloth is kept (ClothSim::set_skin_gap).
    skin_gap: f32,
};

// Capsules (two entries each: xyz one end and w its radius, xyz the other
// end), then boxes (four each: three half axes, then xyz the centre).
struct Coll { c: array<vec4<f32>, 64> };

struct Model { m: mat4x4<f32> };

@group(0) @binding(0) var<storage, read> parts: array<Particle>;
// Two u32 an edge: the particle at its other end (BEND set: a bend edge), its rest length (f32 bits).
@group(0) @binding(1) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> model: Model;
@group(0) @binding(4) var<uniform> sim: Sim;
// Two per particle: where it was last step, and where its skin carries it.
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
// Where each particle is: cs_solve reads `xs` and writes `ys` (the other
// bind group has them swapped).
@group(0) @binding(6) var<storage, read_write> xs: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> ys: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> disp: array<vec4<f32>>;
// Her body's shapes, bind space (as hair.wgsl's `body`).
@group(0) @binding(9) var<storage, read> body: array<vec4<f32>>;
@group(0) @binding(10) var<uniform> coll: Coll;
// Self-collision: each hash cell's first particle (+1; 0 for none), then
// each particle's next in its cell (+1); then the same for her skin's
// points (`mesh_grid`).
@group(0) @binding(11) var<storage, read_write> grid: array<atomic<u32>>;
// Her skin below the head (as hair.wgsl's `mesh`): each point's bind
// position and normal, bones and weights; and where it is this frame
// (position, normal). A group of its own, as hair's.
struct MeshPt { pos: vec4<f32>, nrm: vec4<f32>, joints: vec2<u32>, weights: u32, _p: u32 };
@group(1) @binding(0) var<storage, read> mesh: array<MeshPt>;
@group(1) @binding(1) var<storage, read_write> mesh_at: array<vec4<f32>>;

const BEND: u32 = 0x80000000u;
const WG: u32 = 64u;
// Gravity per step squared (9.8 m/s^2 at 60 Hz).
const GRAVITY: f32 = 0.00272;
// Its skin moved further than this in a step (a teleport, a cut): start over.
const SNAP: f32 = 0.3;
// A particle stands for cloth this far around it.
const PART_R: f32 = 0.008;
// Cloth keeps at least this far off a box (and a thickness): rounded over
// its edges, so a triangle spanning one never cuts its corner.
const BOX_R: f32 = 0.012;
// How much of the stretch stiffness an edge keeps squashed, and how close
// (of their rest distance) near neighbours may gather before they're
// pushed apart: a flared skirt hanging gathers its hem in smoothly.
const COMPRESS: f32 = 0.1;
const GATHER: f32 = 0.4;
// Her skin's hash cells are this wide (and skin further than this from a
// particle doesn't touch it).
const MESH_REACH: f32 = 0.03;
// Skin points walked per hash cell at most.
const MESH_CELL_MAX: u32 = 32u;
// Particles walked per hash cell at most.
const CELL_MAX: u32 = 32u;
// Capsules at most (the rest of `coll` holds up to eight boxes).
const MAX_CAPS: u32 = 16u;

fn worn(i: u32) -> bool {
    let g = parts[i].garment;
    return ((select(sim.worn.x, sim.worn.y, g >= 32u) >> (g % 32u)) & 1u) != 0u;
}

fn just_on(i: u32) -> bool {
    let g = parts[i].garment;
    return ((select(sim.fresh.x, sim.fresh.y, g >= 32u) >> (g % 32u)) & 1u) != 0u;
}

fn skinned(i: u32) -> vec3<f32> {
    let p = parts[i];
    let w = unpack4x8unorm(p.weights);
    let s = bones[p.joints.x & 0xffffu] * w.x + bones[p.joints.x >> 16u] * w.y
          + bones[p.joints.y & 0xffffu] * w.z + bones[p.joints.y >> 16u] * w.w;
    return (model.m * s * vec4<f32>(p.rest.xyz, 1.0)).xyz;
}

fn affine_inverse(m: mat4x4<f32>) -> mat4x4<f32> {
    let a = m[0].xyz;
    let b = m[1].xyz;
    let c = m[2].xyz;
    let r0 = cross(b, c);
    let r1 = cross(c, a);
    let r2 = cross(a, b);
    let inv = transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / dot(a, r0));
    let t = -(inv * m[3].xyz);
    return mat4x4<f32>(vec4<f32>(inv[0], 0.0), vec4<f32>(inv[1], 0.0), vec4<f32>(inv[2], 0.0), vec4<f32>(t, 1.0));
}

fn floor_y() -> f32 {
    return select(model.m[3].y, sim.floor, sim.has_floor != 0u);
}

fn finite(v: vec3<f32>) -> bool {
    return all(abs(v) < vec3<f32>(1e6));
}

fn hash_cell(c: vec3<i32>) -> u32 {
    let h = (u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u);
    return h & (sim.nhash - 1u);
}

fn cell_of(x: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(x / (sim.thick * length(model.m[0].xyz))));
}

@compute @workgroup_size(64)
fn cs_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < sim.nhash) { atomicStore(&grid[id.x], 0u); }
}

@compute @workgroup_size(64)
fn cs_target(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count || !worn(i)) { return; }
    let now = skinned(i);
    var cur = xs[i].xyz;
    var prev = state[i * 2u].xyz;
    let tprev = state[i * 2u + 1u].xyz;
    var t = mix(tprev, now, sim.frac);
    var next = t;
    if (sim.reset != 0u || just_on(i) || !finite(cur) || distance(now, tprev) > SNAP) {
        t = now;
        next = now;
        cur = now;
        prev = now;
    } else if (parts[i].rest.w > 0.0) {
        // Carried with her skin, plus its own swing, and falling.
        let sc = length(model.m[0].xyz);
        let vh = t - tprev;
        var vr = cur - prev - vh;
        // Air: it holds a sheet up flat far more than one sliding edge on.
        let n = facing(i, cur);
        let across = n * dot(vr, n);
        vr = across * sim.air + (vr - across);
        next = cur + vh + vr * sim.damp + vec3<f32>(0.0, -GRAVITY * sim.grav * sc, 0.0);
    }
    state[i * 2u] = vec4<f32>(cur, 1.0);
    state[i * 2u + 1u] = vec4<f32>(t, 1.0);
    xs[i] = vec4<f32>(next, 1.0);
    let h = hash_cell(cell_of(next));
    atomicStore(&grid[sim.nhash + i], atomicExchange(&grid[h], i + 1u));
}

// This step's body shapes: world to their unit space (radius 1), and back;
// their middles' half lengths.
var<workgroup> to_unit: array<mat4x4<f32>, 16>;
var<workgroup> to_world: array<mat4x4<f32>, 16>;
var<workgroup> half: array<f32, 16>;

// Out of the capsule a-b (radius r) on `home`'s side of it: the nearest
// way out unless that's the far side from `home` (her body), so cloth
// never ends up outside a hand: a hand that dips into the skirt isn't
// caught in it, and cloth never splits round one.
fn out_of_capsule(x: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32, home: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let h = clamp(dot(x - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
    let q = a + ab * h;
    let d = x - q;
    let l = length(d);
    if (l >= r || l <= 1e-6) { return x; }
    // `home` square across the capsule from q.
    let u = ab / max(length(ab), 1e-8);
    let to = home - q - u * dot(home - q, u);
    if (dot(d, to) < 0.0 && dot(to, to) > 1e-12) { return q + normalize(to) * r; }
    return q + d * (r / l);
}

// The box (three half axes, centre): the nearest point on it and how far
// x is from it, or inside, the nearest point on its nearest face and minus
// how deep.
fn box_near(x: vec3<f32>, ax: vec3<f32>, ay: vec3<f32>, az: vec3<f32>, c: vec3<f32>) -> vec4<f32> {
    let d = x - c;
    var axes = array<vec3<f32>, 3>(ax, ay, az);
    var near = c;
    var inside = true;
    var best = 1e9;
    var face = c;
    for (var k = 0u; k < 3u; k++) {
        let a = axes[k];
        let l = max(length(a), 1e-6);
        let n = a / l;
        let u = dot(d, n);
        near += n * clamp(u, -l, l);
        if (abs(u) > l) { inside = false; }
        if (l - abs(u) < best) { best = l - abs(u); face = x + n * sign(u + 1e-9) * (l - abs(u)); }
    }
    if (inside) { return vec4<f32>(face, -best); }
    return vec4<f32>(near, distance(x, near));
}

fn box_r() -> f32 {
    return max(BOX_R, sim.thick * length(model.m[0].xyz));
}

// Particle `j` where it's shown (its skin plus cs_smooth's offset), or
// (`rest`) where its skin carries it.
fn spot(j: u32, rest: bool) -> vec3<f32> {
    return state[j * 2u + 1u].xyz + select(ys[j].xyz, vec3<f32>(0.0), rest);
}

// The way the cloth faces at particle `i` at `x` (either way; zero if its
// edges all lie on one line), its neighbours where they're shown, or
// (`rest`) where her skin carries them.
fn facing_at(i: u32, x: vec3<f32>, rest: bool) -> vec3<f32> {
    // The first two stretch edges turn the way it faced at rest (build.rs
    // puts them first), however it has folded since; every edge's turn from
    // the first, bend edges' too (two apart: smoother, over its crinkles),
    // turned that way, summed.
    let p = parts[i];
    if (p.en < 2u || (edges[p.e0 + 1u].x & BEND) != 0u) { return vec3<f32>(0.0); }
    let a = spot(edges[p.e0].x, rest) - x;
    let way = cross(a, spot(edges[p.e0 + 1u].x, rest) - x);
    var sum = vec3<f32>(0.0);
    for (var k = p.e0 + 1u; k < p.e0 + p.en; k++) {
        let c = cross(a, spot(edges[k].x & ~BEND, rest) - x);
        sum += select(-c, c, dot(c, way) >= 0.0);
    }
    return select(vec3<f32>(0.0), normalize(sum), dot(sum, sum) > 1e-14);
}

fn facing(i: u32, x: vec3<f32>) -> vec3<f32> { return facing_at(i, x, false); }

// The shortest turn from `a` to `b` (unit, or zero: none), as a quaternion
// (xyz axis * sin, w cos of half the angle).
fn turn(a: vec3<f32>, b: vec3<f32>) -> vec4<f32> {
    if (dot(a, a) == 0.0 || dot(b, b) == 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let w = 1.0 + dot(a, b);
    // Turned right round: about any axis across `a`.
    if (w < 1e-5) {
        let o = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(a.x) > 0.9);
        return vec4<f32>(normalize(cross(a, o)), 0.0);
    }
    return normalize(vec4<f32>(cross(a, b), w));
}

// Out to box_r() off a box (so rounded over its edges and corners).
fn out_of_box(x: vec3<f32>, ax: vec3<f32>, ay: vec3<f32>, az: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let b = box_near(x, ax, ay, az, c);
    let r = box_r();
    if (b.w >= r) { return x; }
    if (b.w > 1e-6) { return b.xyz + (x - b.xyz) * (r / b.w); }
    // In it (or on it): out through the nearest face.
    let out = b.xyz - x;
    if (dot(out, out) < 1e-12) { return x; }
    return b.xyz + normalize(out) * r;
}

// Resting on the floor or a box.
fn touching(x: vec3<f32>) -> bool {
    if (x.y < floor_y() + PART_R * 1.5) { return true; }
    for (var b = 0u; b < sim.nboxes; b++) {
        let o = MAX_CAPS * 2u + b * 4u;
        if (box_near(x, coll.c[o].xyz, coll.c[o + 1u].xyz, coll.c[o + 2u].xyz, coll.c[o + 3u].xyz).w < box_r() * 1.2) { return true; }
    }
    return false;
}

@compute @workgroup_size(64)
fn cs_solve(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < sim.nbody) {
        let c = body[li * 4u + 3u];
        let e = mat4x4<f32>(vec4<f32>(body[li * 4u].xyz, 0.0), vec4<f32>(body[li * 4u + 1u].xyz, 0.0),
                            vec4<f32>(body[li * 4u + 2u].xyz, 0.0), vec4<f32>(c.xyz, 1.0));
        let w = model.m * bones[bitcast<u32>(c.w)] * e;
        to_world[li] = w;
        to_unit[li] = affine_inverse(w);
        half[li] = body[li * 4u].w;
    }
    workgroupBarrier();
    let i = id.x;
    if (i >= sim.count || !worn(i)) { return; }
    let p = parts[i];
    var x = xs[i].xyz;
    let t = state[i * 2u + 1u].xyz;
    if (p.rest.w <= 0.0) { ys[i] = vec4<f32>(t, 1.0); return; }
    // Each edge back toward its rest length, the corrections averaged
    // (Jacobi): half each, or all of it against a pinned end.
    var sum = vec3<f32>(0.0);
    var n = 0.0;
    for (var k = p.e0; k < p.e0 + p.en; k++) {
        let e = edges[k];
        let j = e.x & ~BEND;
        let d = x - xs[j].xyz;
        let l = length(d);
        if (l < 1e-7) { continue; }
        // Squashed along a stretch edge, it gives (cloth gathers rather than buckling).
        let rest = bitcast<f32>(e.y);
        // A bend edge only stops a crease: folding is free down to its rest.
        if ((e.x & BEND) != 0u && l >= rest) { n += 1.0; continue; }
        let stiff = select(select(sim.stretch, sim.stretch * COMPRESS, l < rest), sim.bend, (e.x & BEND) != 0u);
        let share = select(0.5, 1.0, parts[j].rest.w <= 0.0);
        sum -= d * ((l - rest) / l * stiff * share);
        n += 1.0;
    }
    if (n > 0.0) { x += sum / n * 1.5; }
    let sc = length(model.m[0].xyz);
    // Off the rest of the cloth: no nearer another particle than `thick`,
    // nor than they sit apart at rest (neighbours aren't pushed apart).
    let xi = xs[i].xyz;
    let c0 = cell_of(xi);
    var push = vec3<f32>(0.0);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                var j1 = atomicLoad(&grid[hash_cell(c0 + vec3<i32>(dx, dy, dz))]);
                for (var walked = 0u; j1 != 0u && walked < CELL_MAX; walked++) {
                    let j = j1 - 1u;
                    j1 = atomicLoad(&grid[sim.nhash + j]);
                    if (j == i) { continue; }
                    let d = xi - xs[j].xyz;
                    let l = length(d);
                    let h = min(sim.thick, distance(p.rest.xyz, parts[j].rest.xyz) * GATHER) * sc;
                    if (l < h && l > 1e-7) { push += d * ((h - l) / l * 0.5); }
                }
            }
        }
    }
    let lpush = length(push);
    if (lpush > sim.thick * sc) { push *= sim.thick * sc / lpush; }
    x += push;
    // No further from where it's skinned than its reach.
    let pin = state[p.pin * 2u + 1u].xyz;
    let dt = x - t;
    let lt = length(dt);
    if (lt > p.reach * sc) { x = t + dt * (p.reach * sc / lt); }
    // Out of her body, the caller's capsules and boxes, and above the floor.
    for (var c = 0u; c < sim.nbody; c++) {
        let u = (to_unit[c] * vec4<f32>(x, 1.0)).xyz;
        let mid = vec3<f32>(clamp(u.x, -half[c], half[c]), 0.0, 0.0);
        let l = length(u - mid);
        if (l < 1.0 && l > 1e-6) { x = (to_world[c] * vec4<f32>(mid + (u - mid) / l, 1.0)).xyz; }
    }
    // No further from its pin than through the cloth, after her body: a body
    // shape (padded) bulging past the seam would shove the skirt's top off it.
    let dp = x - pin;
    let lp = length(dp);
    if (lp > p.rest.w * sc) { x = pin + dp * (p.rest.w * sc / lp); }
    // Her body's side of a hand: the middle of her body shape nearest it.
    var core = pin;
    var near = 1e9;
    for (var c = 0u; c < sim.nbody; c++) {
        let u = (to_unit[c] * vec4<f32>(x, 1.0)).xyz;
        let mid = vec3<f32>(clamp(u.x, -half[c], half[c]), 0.0, 0.0);
        if (length(u - mid) < near) { near = length(u - mid); core = (to_world[c] * vec4<f32>(mid, 1.0)).xyz; }
    }
    for (var c = 0u; c < sim.ncaps; c++) {
        let a = coll.c[c * 2u];
        x = out_of_capsule(x, a.xyz, coll.c[c * 2u + 1u].xyz, a.w + PART_R, core);
    }
    for (var b = 0u; b < sim.nboxes; b++) {
        let o = MAX_CAPS * 2u + b * 4u;
        x = out_of_box(x, coll.c[o].xyz, coll.c[o + 1u].xyz, coll.c[o + 2u].xyz, coll.c[o + 3u].xyz);
    }
    x.y = max(x.y, floor_y() + PART_R);
    // Held: the grabbed particle and those around it (at rest) go with the hand.
    if (sim.grab != 0u) {
        let g = parts[sim.grab - 1u].rest.xyz;
        let off = p.rest.xyz - g;
        if (length(off) <= sim.thick * 1.5) { x = sim.grab_at.xyz + off * sc; }
    }
    ys[i] = vec4<f32>(x, 1.0);
}

@compute @workgroup_size(64)
fn cs_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count || !worn(i)) { return; }
    var x = xs[i].xyz;
    let t = state[i * 2u + 1u].xyz;
    if (!finite(x)) {
        x = t;
        xs[i] = vec4<f32>(t, 1.0);
        state[i * 2u] = vec4<f32>(t, 1.0);
    }
    // Resting on the floor or a box: it slides, but slowly.
    if (touching(x)) {
        let prev = state[i * 2u].xyz;
        state[i * 2u] = vec4<f32>(mix(x, prev, sim.grip), 1.0);
    }
}

// Particle `j`'s offset from its skin: as solved (`src` 0), or as
// smoothed so far, in `ys` (1) or `disp` (2).
fn off_in(j: u32, src: u32) -> vec3<f32> {
    if (src == 0u) { return xs[j].xyz - state[j * 2u + 1u].xyz; }
    if (src == 1u) { return ys[j].xyz; }
    return disp[sim.base + j].xyz;
}

// Its offset averaged with its neighbours' (two rings round); pinned ones
// stay on their skin.
fn smoothed(i: u32, src: u32) -> vec4<f32> {
    let p = parts[i];
    if (p.rest.w <= 0.0) { return vec4<f32>(0.0); }
    var off = off_in(i, src);
    for (var k = p.e0; k < p.e0 + p.en; k++) { off += off_in(edges[k].x & ~BEND, src); }
    return vec4<f32>(off / f32(p.en + 1u), 0.0);
}

// Where it's shown, smoothed a few times over (cloth_sim's SMOOTH): solved
// offsets into `ys` (free once a substep's solved), then back and forth
// between `disp` and `ys`, ending in `ys`. The garment takes the cloth's
// swing and folds, not its particles' own crinkle (finer than the
// garment's modelled detail).
@compute @workgroup_size(64)
fn cs_smooth(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count && worn(i)) { ys[i] = smoothed(i, 0u); }
}

@compute @workgroup_size(64)
fn cs_smooth_disp(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count && worn(i)) { disp[sim.base + i] = smoothed(i, 1u); }
}

@compute @workgroup_size(64)
fn cs_smooth_ys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count && worn(i)) { ys[i] = smoothed(i, 2u); }
}

// ClothSim::set_off: no offset, no turn (w 0), as exported.
@compute @workgroup_size(64)
fn cs_rest(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count) { disp[sim.base + i] = vec4<f32>(0.0); }
}

// The offsets the vertex shader adds (cs_smooth's), and in disp's second
// half (w 1: it has one) each particle's turn since rest, from the way it
// faces where her skin carries it to the way it faces as shown, for the
// vertex shader to turn her garment's own normals by.
@compute @workgroup_size(64)
fn cs_show(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count || !worn(i)) { return; }
    let t = state[i * 2u + 1u].xyz;
    var x = t + ys[i].xyz;
    // Smoothing eases it toward its target, which near a pin (under a belt)
    // can be inside her: shown out of her skin again.
    if (sim.mesh_on != 0u && parts[i].rest.w > 0.0) { x = out_of_skin(x, sim.skin_gap); }
    disp[sim.base + i] = vec4<f32>(x - t, 1.0);
    disp[arrayLength(&disp) / 2u + sim.base + i] = turn(facing_at(i, t, true), facing(i, x));
}

// Its turn averaged with its neighbours' (two rings round), from disp's
// second half (0) or `ys` (1, free once cs_show has read it): a facing is
// the slope of the cloth, finer-grained than where it is, and each
// particle's alone lights the garment in blotches.
fn turn_in(j: u32, src: u32) -> vec4<f32> {
    if (src == 0u) { return disp[arrayLength(&disp) / 2u + sim.base + j]; }
    return ys[j];
}

fn smoothed_turn(i: u32, src: u32) -> vec4<f32> {
    let p = parts[i];
    let own = turn_in(i, src);
    var sum = own;
    for (var k = p.e0; k < p.e0 + p.en; k++) {
        // q and -q are the same turn: all on its side.
        let q = turn_in(edges[k].x & ~BEND, src);
        sum += select(-q, q, dot(q, own) >= 0.0);
    }
    return select(own, normalize(sum), dot(sum, sum) > 1e-12);
}

@compute @workgroup_size(64)
fn cs_turn_ys(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count && worn(i)) { ys[i] = smoothed_turn(i, 0u); }
}

@compute @workgroup_size(64)
fn cs_turn_disp(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < sim.count && worn(i)) { disp[arrayLength(&disp) / 2u + sim.base + i] = smoothed_turn(i, 1u); }
}

fn mesh_cell(x: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(x / (MESH_REACH * length(model.m[0].xyz))));
}

fn mesh_hash(c: vec3<i32>) -> u32 {
    let h = (u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u);
    return h & (sim.mhash - 1u);
}

// Where her skin's hash starts in `grid`: after the cloth's cells and links.
fn mesh_grid() -> u32 { return sim.nhash + sim.count; }

@compute @workgroup_size(64)
fn cs_mesh_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < sim.mhash) { atomicStore(&grid[mesh_grid() + id.x], 0u); }
}

// Carry her skin's points to this frame, and hash them.
@compute @workgroup_size(64)
fn cs_mesh_skin(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&mesh)) { return; }
    let p = mesh[i];
    let w = unpack4x8unorm(p.weights);
    let s = bones[p.joints.x & 0xffffu] * w.x + bones[p.joints.x >> 16u] * w.y
          + bones[p.joints.y & 0xffffu] * w.z + bones[p.joints.y >> 16u] * w.w;
    let m = model.m * s;
    let at = (m * vec4<f32>(p.pos.xyz, 1.0)).xyz;
    mesh_at[i * 2u] = vec4<f32>(at, 1.0);
    mesh_at[i * 2u + 1u] = vec4<f32>(normalize((m * vec4<f32>(p.nrm.xyz, 0.0)).xyz), 0.0);
    let g = mesh_grid();
    let h = g + mesh_hash(mesh_cell(at));
    atomicStore(&grid[g + sim.mhash + i], atomicExchange(&grid[h], i + 1u));
}

// After a substep's solves: each free particle out of her skin.
@compute @workgroup_size(64)
fn cs_mesh(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count || !worn(i) || parts[i].rest.w <= 0.0) { return; }
    xs[i] = vec4<f32>(out_of_skin(xs[i].xyz, sim.skin_gap), 1.0);
}

// `x` out of her skin, along the normal of the skin point nearest it (of
// those in the cells round it), to `gap` out.
fn out_of_skin(x: vec3<f32>, gap: f32) -> vec3<f32> {
    let sc = length(model.m[0].xyz);
    let g = mesh_grid();
    var best = MESH_REACH * MESH_REACH * sc * sc;
    var found = false;
    var bp = vec3<f32>(0.0);
    var bn = vec3<f32>(0.0);
    let c0 = mesh_cell(x);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                var k1 = atomicLoad(&grid[g + mesh_hash(c0 + vec3<i32>(dx, dy, dz))]);
                for (var walked = 0u; k1 != 0u && walked < MESH_CELL_MAX; walked++) {
                    let k = k1 - 1u;
                    k1 = atomicLoad(&grid[g + sim.mhash + k]);
                    let q = mesh_at[k * 2u].xyz;
                    let d = x - q;
                    let dd = dot(d, d);
                    if (dd < best) { best = dd; found = true; bp = q; bn = mesh_at[k * 2u + 1u].xyz; }
                }
            }
        }
    }
    if (!found) { return x; }
    let h = dot(x - bp, bn);
    return x + bn * max(gap * sc - h, 0.0);
}
