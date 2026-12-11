// Hair physics (hair_sim.rs): one 60 Hz step is cs_predict then ITERS
// passes of cs_solve, ping-ponging the particles between buffers a and b.

struct Particle {
    rest: vec4<f32>,   // xyz bind position, w distance along the hair from the scalp (0: root)
    body: vec4<f32>,   // xyz nearest body point (bind), w closest it may come (< -1: none)
    bnrm: vec4<f32>,   // xyz that point's normal (bind), w its vertex (bits)
    bskin: vec4<u32>,  // its joints (u16 pairs), weights (unorm8x4); w neighbours first << 5 | count
};

struct Sim {
    head: u32,
    count: u32,
    reset: u32,
    _pad: u32,
    // The pull back to rest per step at the loosest, and momentum kept per step.
    k_tip: f32,
    damp: f32,
    // How much a tie resists being pushed shorter (1: as much as stretching).
    slack: f32,
    // How far along the hair (metres) the pull eases from 1 to k_tip.
    loose_at: f32,
    // Moving air (m/s^2 at the loosest) and the sim's clock (seconds).
    air: f32,
    time: f32,
    // Hair-on-hair friction: moving slower than this against the head
    // (metres per step) stops dead, twice it not at all; 0 none.
    still: f32,
    // Capsules in `caps` to keep out of (her hands, say).
    ncaps: u32,
};

// Each capsule two entries: xyz one end and w its radius, xyz the other end.
struct Caps { c: array<vec4<f32>, 128> };

struct Model { m: mat4x4<f32> };

@group(0) @binding(0) var<storage, read> parts: array<Particle>;
@group(0) @binding(1) var<storage, read> ties: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> model: Model;
@group(0) @binding(4) var<uniform> sim: Sim;
// Two per particle: where it was last step, and where the head carries it.
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> disp: array<vec4<f32>>;
// Her vertex positions with this frame's morphs (breathing) applied, unskinned.
@group(0) @binding(7) var<storage, read> pos: array<f32>;
@group(0) @binding(8) var<uniform> caps: Caps;
@group(1) @binding(0) var<storage, read> cur_in: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> cur_out: array<vec4<f32>>;

// Gravity per step squared (9.8 m/s^2 at 60 Hz).
const GRAVITY: f32 = 0.00272;
// How much of each tie's stretch a pass undoes.
const TIE: f32 = 0.8;

// Further than this from where the head carries it (a teleport, a cut):
// start from there.
const SNAP: f32 = 0.3;
// A particle stands for hair this far around it (half a lattice cell),
// so a thin finger between two particles still moves the hair.
const PART_R: f32 = 0.01;

@compute @workgroup_size(64)
fn cs_predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count) { return; }
    let p = parts[i];
    let m = model.m * bones[sim.head];
    let t = (m * vec4<f32>(p.rest.xyz, 1.0)).xyz;
    var cur = cur_out[i].xyz;
    var prev = state[i * 2u].xyz;
    var tprev = state[i * 2u + 1u].xyz;
    if (sim.reset != 0u || distance(cur, t) > SNAP) { cur = t; prev = t; tprev = t; }
    // The rest drape already hangs under gravity: only the head's tilt from
    // upright pulls the hair off it.
    let down = normalize((m * vec4<f32>(0.0, -1.0, 0.0, 0.0)).xyz);
    let k = mix(1.0, sim.k_tip, smoothstep(0.0, sim.loose_at, p.rest.w));
    let g = (vec3<f32>(0.0, -1.0, 0.0) - down) * GRAVITY * (1.0 - k);
    // A faint draught: slow gusts, out of step across her hair.
    let ph = dot(p.rest.xyz, vec3<f32>(9.0, 5.0, 7.0));
    let w = vec3<f32>(sin(sim.time * 2.1 + ph) + 0.5 * sin(sim.time * 3.7 + ph * 1.7),
                      0.3 * sin(sim.time * 2.9 + ph * 0.6),
                      sin(sim.time * 2.6 + ph * 1.3) + 0.5 * sin(sim.time * 4.3 + ph * 0.4))
          * (0.6 + 0.4 * sin(sim.time * 0.37));
    let a = w * sim.air * (1.0 - k) / 3600.0;
    // Its swing against the head, stilled by friction when slow.
    let vh = t - tprev;
    var vr = cur - prev - vh;
    if (sim.still > 0.0) { vr *= smoothstep(sim.still, 2.0 * sim.still, length(vr)); }
    let next = mix(cur + (vh + vr) * sim.damp + g + a, t, k);
    state[i * 2u] = vec4<f32>(cur, 1.0);
    state[i * 2u + 1u] = vec4<f32>(t, 1.0);
    cur_out[i] = vec4<f32>(next, 1.0);
}

fn skin(s: vec4<u32>) -> mat4x4<f32> {
    let w = unpack4x8unorm(s.z);
    return bones[s.x & 0xffffu] * w.x + bones[s.x >> 16u] * w.y + bones[s.y & 0xffffu] * w.z + bones[s.y >> 16u] * w.w;
}

@compute @workgroup_size(64)
fn cs_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count) { return; }
    let p = parts[i];
    let t = state[i * 2u + 1u].xyz;
    var x = cur_in[i].xyz;
    if (p.rest.w <= 0.001) {
        x = t;
    } else {
        // Back toward each neighbour's rest distance, averaged (Jacobi).
        var corr = vec3<f32>(0.0);
        let first = p.bskin.w >> 5u;
        let n = p.bskin.w & 31u;
        for (var k = 0u; k < n; k++) {
            let e = ties[first + k];
            let d = x - cur_in[e.x].xyz;
            let l = length(d);
            // Hair doesn't stretch but bends and bunches freely: a tie pushed
            // shorter than its rest length gives most of the way.
            let r = bitcast<f32>(e.y);
            if (l > 1e-6) { corr += d * ((r - l) / l) * select(0.5, 0.5 * sim.slack, l < r); }
        }
        if (n > 0u) { x += corr / f32(n) * TIE; }
        // Out of the capsules (a hand through her hair pushes it aside).
        for (var c = 0u; c < sim.ncaps; c++) {
            let a = caps.c[c * 2u];
            let b = caps.c[c * 2u + 1u].xyz;
            let ab = b - a.xyz;
            let h = clamp(dot(x - a.xyz, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
            let q = a.xyz + ab * h;
            let d = x - q;
            let l = length(d);
            let r = a.w + PART_R;
            if (l < r && l > 1e-6) { x = q + d * (r / l); }
        }
        // Out of the body: no nearer its surface than it may come.
        if (p.body.w > -1.0) {
            let mb = model.m * skin(p.bskin);
            let v = bitcast<u32>(p.bnrm.w) * 3u;
            let b = (mb * vec4<f32>(pos[v], pos[v + 1u], pos[v + 2u], 1.0)).xyz;
            let nb = normalize((mb * vec4<f32>(p.bnrm.xyz, 0.0)).xyz);
            let h = dot(x - b, nb);
            if (h < p.body.w) { x += nb * (p.body.w - h); }
        }
    }
    cur_out[i] = vec4<f32>(x, 1.0);
    disp[i] = vec4<f32>(x - t, 0.0);
}
