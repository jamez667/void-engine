// Hair physics (hair_sim.rs): one 60 Hz step is one workgroup of cs_step, then cs_mesh
// pushing the hair out of her skin.
// Every particle moves on under its momentum and gravity, then the strands
// are settled level by level from the roots out: each particle back at its
// rest length from the one it hangs from, bent a little toward its rest
// angle there, and out of the colliders.

struct Particle {
    rest: vec4<f32>,  // xyz bind position, w distance along the hair from the scalp (0: root)
    link: vec4<u32>,  // x the particle it hangs from (NONE: a root), zw how near each body shape's middle it may go
};

struct Sim {
    head: u32,
    count: u32,
    reset: u32,
    // Strand levels in `levels` (level 0 the roots).
    levels: u32,
    // The bend back toward rest per step at the loosest, and momentum kept per step.
    bend_tip: f32,
    damp: f32,
    // The bend at the roots, and how far along the hair (metres) it eases to bend_tip.
    bend_root: f32,
    loose_at: f32,
    // Moving air (m/s^2 at the loosest) and the sim's clock (seconds).
    air: f32,
    time: f32,
    // Hair-on-hair friction: moving slower than this against the head
    // (metres per step) stops dead, twice it not at all; 0 none.
    still: f32,
    // Capsules in `caps` to keep out of (her hands, say).
    ncaps: u32,
    // Ellipsoids in `body`; how much of gravity the rest shape already holds.
    nbody: u32,
    hold: f32,
    _p0: u32,
    _p1: u32,
};

// Each capsule two entries: xyz one end and w its radius, xyz the other end.
struct Caps { c: array<vec4<f32>, 128> };

struct Model { m: mat4x4<f32> };

@group(0) @binding(0) var<storage, read> parts: array<Particle>;
@group(0) @binding(1) var<storage, read> levels: array<u32>;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> model: Model;
@group(0) @binding(4) var<uniform> sim: Sim;
// Two per particle: where it was last step, and where the head carries it.
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> disp: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> xs: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> caps: Caps;
// Her body's shapes, bind space, four entries each: its three axes (as long
// as its radii; the first's w how far, in radii, its middle runs each way
// along it: a capsule, or 0 an ellipsoid), then xyz its centre and w the
// bone carrying it (bits).
@group(0) @binding(9) var<storage, read> body: array<vec4<f32>>;
// Each body shape's unit space to world this step, for looking at (HairSim::snapshot).
@group(0) @binding(10) var<storage, read_write> shapes: array<mat4x4<f32>>;

// Her skin below the head as a collider (hair_sim.rs's mesh_points): each
// point's bind position and normal, its bones (u16 pairs) and their weights
// (unorm8x4); and where each point is this frame (position, normal).
struct MeshPt { pos: vec4<f32>, nrm: vec4<f32>, joints: vec2<u32>, weights: u32, _p: u32 };
@group(1) @binding(0) var<storage, read> mesh: array<MeshPt>;
@group(1) @binding(1) var<storage, read_write> mesh_at: array<vec4<f32>>;

const NONE: u32 = 0xffffffffu;
// Skin further than this from a particle doesn't touch it (hair_sim.rs's MESH_REACH).
const MESH_REACH: f32 = 0.05;
const MESH_WG: u32 = 64u;
const WG: u32 = 256u;
// Gravity per step squared (9.8 m/s^2 at 60 Hz).
const GRAVITY: f32 = 0.00272;
// The head moved further than this in a step (a teleport, a cut): start over.
const SNAP: f32 = 0.3;
// A particle stands for hair this far around it.
const PART_R: f32 = 0.01;

// This step's body shapes: world to their unit space (radius 1), and back;
// and their middles' half lengths.
var<workgroup> to_unit: array<mat4x4<f32>, 32>;
var<workgroup> to_world: array<mat4x4<f32>, 32>;
var<workgroup> half: array<f32, 32>;

fn out_of(x: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> vec3<f32> {
    let ab = b - a;
    let h = clamp(dot(x - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
    let q = a + ab * h;
    let d = x - q;
    let l = length(d);
    if (l < r && l > 1e-6) { return q + d * (r / l); }
    return x;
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

// v turned the way that takes unit a to unit b.
fn arc(a: vec3<f32>, b: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let c = dot(a, b);
    if (c < -0.999) { return v; }
    let k = cross(a, b);
    return v * c + cross(k, v) + k * (dot(k, v) / (1.0 + c));
}

fn integrate(i: u32, m: mat4x4<f32>, g0: vec3<f32>) {
    let p = parts[i];
    let t = (m * vec4<f32>(p.rest.xyz, 1.0)).xyz;
    var cur = xs[i].xyz;
    var prev = state[i * 2u].xyz;
    var tprev = state[i * 2u + 1u].xyz;
    if (sim.reset != 0u || distance(t, tprev) > SNAP) { cur = t; prev = t; tprev = t; }
    var next = t;
    if (p.link.x != NONE) {
        let s = smoothstep(0.0, sim.loose_at, p.rest.w);
        // A faint draught: slow gusts, out of step across her hair.
        let ph = dot(p.rest.xyz, vec3<f32>(9.0, 5.0, 7.0));
        let w = vec3<f32>(sin(sim.time * 2.1 + ph) + 0.5 * sin(sim.time * 3.7 + ph * 1.7),
                          0.3 * sin(sim.time * 2.9 + ph * 0.6),
                          sin(sim.time * 2.6 + ph * 1.3) + 0.5 * sin(sim.time * 4.3 + ph * 0.4))
              * (0.6 + 0.4 * sin(sim.time * 0.37));
        let a = w * sim.air * s / 3600.0;
        // Carried with the head, plus its own swing, stilled by friction when slow.
        let vh = t - tprev;
        var vr = cur - prev - vh;
        if (sim.still > 0.0) { vr *= smoothstep(sim.still, 2.0 * sim.still, length(vr)); }
        next = cur + vh + vr * sim.damp + g0 + a;
    }
    state[i * 2u] = vec4<f32>(cur, 1.0);
    state[i * 2u + 1u] = vec4<f32>(t, 1.0);
    xs[i] = vec4<f32>(next, 1.0);
}

fn settle(i: u32, m: mat4x4<f32>) {
    let p = parts[i];
    let pi = p.link.x;
    let pp = parts[pi];
    let xp = xs[pi].xyz;
    let seg = (m * vec4<f32>(p.rest.xyz - pp.rest.xyz, 0.0)).xyz;
    let len = length(seg);
    if (len < 1e-6) { xs[i] = vec4<f32>(xp, 1.0); return; }
    // Its rest angle at the joint: the rest link, turned as the link above
    // it has turned (at a root, as the head has).
    var want = seg / len;
    let gi = pp.link.x;
    if (gi != NONE) {
        let ar = (m * vec4<f32>(pp.rest.xyz - parts[gi].rest.xyz, 0.0)).xyz;
        let ac = xp - xs[gi].xyz;
        if (dot(ar, ar) > 1e-12 && dot(ac, ac) > 1e-12) { want = normalize(arc(normalize(ar), normalize(ac), want)); }
    }
    var x = xs[i].xyz;
    let d = x - xp;
    let l = length(d);
    var dir = want;
    if (l > 1e-6) {
        let k = mix(sim.bend_root, sim.bend_tip, smoothstep(0.0, sim.loose_at, p.rest.w));
        let b = mix(d / l, want, k);
        if (dot(b, b) > 1e-8) { dir = normalize(b); }
    }
    x = xp + dir * len;
    // Her shapes overlap (chest into upper chest, shoulder into arm), so pushing out of one can
    // push into the next: go round again until a round moves nothing, a few rounds at most.
    for (var round = 0u; round < 4u; round++) {
        var moved = false;
        for (var c = 0u; c < sim.nbody; c++) {
            // How near its middle this particle may go (see hair_sim.rs).
            let word = select(p.link.z, p.link.w, c >= 8u);
            let keep = f32((word >> (4u * (c % 8u))) & 15u) / 15.0;
            let u = (to_unit[c] * vec4<f32>(x, 1.0)).xyz;
            let mid = vec3<f32>(clamp(u.x, -half[c], half[c]), 0.0, 0.0);
            let l = length(u - mid);
            if (l < keep && l > 1e-6) { x = (to_world[c] * vec4<f32>(mid + (u - mid) * (keep / l), 1.0)).xyz; moved = true; }
        }
        if (!moved) { break; }
    }
    for (var c = 0u; c < sim.ncaps; c++) {
        let a = caps.c[c * 2u];
        x = out_of(x, a.xyz, caps.c[c * 2u + 1u].xyz, a.w + PART_R);
    }
    xs[i] = vec4<f32>(x, 1.0);
}

@compute @workgroup_size(256)
fn cs_step(@builtin(local_invocation_index) li: u32) {
    let m = model.m * bones[sim.head];
    if (li < sim.nbody) {
        let c = body[li * 4u + 3u];
        let e = mat4x4<f32>(vec4<f32>(body[li * 4u].xyz, 0.0), vec4<f32>(body[li * 4u + 1u].xyz, 0.0),
                            vec4<f32>(body[li * 4u + 2u].xyz, 0.0), vec4<f32>(c.xyz, 1.0));
        let w = model.m * bones[bitcast<u32>(c.w)] * e;
        to_world[li] = w;
        to_unit[li] = affine_inverse(w);
        half[li] = body[li * 4u].w;
        shapes[li] = w;
    }
    workgroupBarrier();
    // Gravity, less what the rest shape already hangs under as the head carries it.
    let sc = length(model.m[0].xyz);
    let down = normalize((m * vec4<f32>(0.0, -1.0, 0.0, 0.0)).xyz);
    let g0 = (vec3<f32>(0.0, -1.0, 0.0) - down * sim.hold) * GRAVITY * sc;
    for (var i = li; i < sim.count; i += WG) { integrate(i, m, g0); }
    storageBarrier();
    workgroupBarrier();
    for (var lv = 1u; lv < sim.levels; lv++) {
        let e = levels[lv + 1u];
        for (var i = levels[lv] + li; i < e; i += WG) { settle(i, m); }
        storageBarrier();
        workgroupBarrier();
    }
    for (var i = li; i < sim.count; i += WG) {
        disp[i] = vec4<f32>(xs[i].xyz - state[i * 2u + 1u].xyz, 0.0);
    }
}

// Carry her skin's points to this frame.
@compute @workgroup_size(64)
fn cs_mesh_skin(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&mesh)) { return; }
    let p = mesh[i];
    let w = unpack4x8unorm(p.weights);
    let s = bones[p.joints.x & 0xffffu] * w.x + bones[p.joints.x >> 16u] * w.y
          + bones[p.joints.y & 0xffffu] * w.z + bones[p.joints.y >> 16u] * w.w;
    let m = model.m * s;
    mesh_at[i * 2u] = vec4<f32>((m * vec4<f32>(p.pos.xyz, 1.0)).xyz, 1.0);
    mesh_at[i * 2u + 1u] = vec4<f32>(normalize((m * vec4<f32>(p.nrm.xyz, 0.0)).xyz), 0.0);
}

var<workgroup> tile: array<vec4<f32>, 128>;

// After a step: each particle out of her skin, along the normal of the
// skin point nearest it, to a particle's width out.
@compute @workgroup_size(64)
fn cs_mesh(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = gid.x;
    let live = i < sim.count && parts[min(i, sim.count - 1u)].link.x != NONE;
    var x = vec3<f32>(0.0, 1e6, 0.0);
    if (live) { x = xs[i].xyz; }
    var best = MESH_REACH * MESH_REACH;
    var found = false;
    var bp = vec3<f32>(0.0);
    var bn = vec3<f32>(0.0);
    let n = arrayLength(&mesh);
    for (var base = 0u; base < n; base += MESH_WG) {
        let k = base + li;
        if (k < n) { tile[li * 2u] = mesh_at[k * 2u]; tile[li * 2u + 1u] = mesh_at[k * 2u + 1u]; }
        workgroupBarrier();
        let e = min(MESH_WG, n - base);
        for (var t = 0u; t < e; t++) {
            let d = x - tile[t * 2u].xyz;
            let dd = dot(d, d);
            if (dd < best) { best = dd; found = true; bp = tile[t * 2u].xyz; bn = tile[t * 2u + 1u].xyz; }
        }
        workgroupBarrier();
    }
    if (!found) { return; }
    let h = dot(x - bp, bn);
    if (h < PART_R) {
        x += bn * (PART_R - h);
        xs[i] = vec4<f32>(x, 1.0);
        disp[i] = vec4<f32>(x - state[i * 2u + 1u].xyz, 0.0);
    }
}

