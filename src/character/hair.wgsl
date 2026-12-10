// Hair physics (hair_sim.rs): one 60 Hz step is cs_predict then ITERS
// passes of cs_solve, ping-ponging the particles between buffers a and b.

struct Particle {
    rest: vec4<f32>,   // xyz bind position, w pull back to it per step (1: root)
    body: vec4<f32>,   // xyz nearest body point (bind), w closest it may come (< -1: none)
    bnrm: vec4<f32>,   // xyz that point's normal (bind), w its vertex (bits)
    bskin: vec4<u32>,  // its joints (u16 pairs), weights (unorm8x4); w neighbours first << 5 | count
};

struct Sim {
    head: u32,
    count: u32,
    reset: u32,
    _pad: u32,
};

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
@group(1) @binding(0) var<storage, read> cur_in: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> cur_out: array<vec4<f32>>;

// Momentum kept per step: low enough that a swing settles in about a second.
const DAMP: f32 = 0.9;
// Gravity per step squared (9.8 m/s^2 at 60 Hz).
const GRAVITY: f32 = 0.00272;
// How much of each tie's stretch a pass undoes.
const TIE: f32 = 0.8;

// Further than this from where the head carries it (a teleport, a cut):
// start from there.
const SNAP: f32 = 0.3;

@compute @workgroup_size(64)
fn cs_predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= sim.count) { return; }
    let p = parts[i];
    let m = model.m * bones[sim.head];
    let t = (m * vec4<f32>(p.rest.xyz, 1.0)).xyz;
    var cur = cur_out[i].xyz;
    var prev = state[i * 2u].xyz;
    if (sim.reset != 0u || distance(cur, t) > SNAP) { cur = t; prev = t; }
    // The rest drape already hangs under gravity: only the head's tilt from
    // upright pulls the hair off it.
    let down = normalize((m * vec4<f32>(0.0, -1.0, 0.0, 0.0)).xyz);
    let g = (vec3<f32>(0.0, -1.0, 0.0) - down) * GRAVITY * (1.0 - p.rest.w);
    let next = mix(cur + (cur - prev) * DAMP + g, t, p.rest.w);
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
    if (p.rest.w >= 0.999) {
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
            if (l > 1e-6) { corr += d * ((bitcast<f32>(e.y) - l) / l) * 0.5; }
        }
        if (n > 0u) { x += corr / f32(n) * TIE; }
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
