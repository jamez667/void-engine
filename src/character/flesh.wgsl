// Soft flesh (docs/specs/04-flesh.md, flesh_sim/): one workgroup a block,
// every substep of a frame in one dispatch. Thread i is node i; all of them
// take turns at the skin samples.

const N: u32 = 6u;
const PER: u32 = 216u;
const ITERS: u32 = 4u;
// How far off a collider her skin is kept (metres).
const CLEAR: f32 = 0.006;
// A bone jumping further than this in one frame (a cut, a new clip) starts
// its flesh at rest rather than flinging it (metres).
const JUMP: f32 = 0.1;
// The fastest flesh moves against its bone (metres a second): a kink in a clip
// (a foot planted in one frame) sets it wobbling, not snapping.
const SLIP: f32 = 0.4;
// Pushes are summed as integers (millionths of a metre).
const FIX: f32 = 1e6;
// How far each node's displacement goes towards its neighbours' average,
// each iteration: the block moves as one piece of flesh, not a cloud of
// nodes each swinging its own way.
const HOLD: f32 = 0.6;

// How much of the field reaches lattice point `q` (in node spacings): all of
// it inside, none at the box's faces, eased over the outer spacing, so the
// box fades into plain skinning with no seam (character.wgsl's the same).
fn window(q: vec3<f32>) -> f32 {
    let top = f32(N - 1u);
    let e = smoothstep(vec3<f32>(0.0), vec3<f32>(1.0), q) * smoothstep(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(top) - q);
    return e.x * e.y * e.z;
}

struct Spot {
    a: vec4<u32>,    // bone, first sample, samples, first node
    box: vec4<f32>,  // corner (bind space), node spacing
    k: vec4<f32>,    // stiff, damp, most swing, most push
    g: vec4<f32>,    // x how far it sags bent over level
};

struct U {
    frame: mat4x4<f32>,    // world to the stable frame the nodes step in
    unframe: mat4x4<f32>,  // and back
    info: vec4<u32>,       // substeps, reset, capsules, boxes
    t: vec4<f32>,          // x seconds a substep
    spots: array<Spot, 6>,
    caps: array<vec4<f32>, 32>,   // each: a.xyz r, b.xyz (stable frame)
    boxes: array<vec4<f32>, 16>,  // each: three half axes, then the centre
};

@group(0) @binding(0) var<storage, read> nodes: array<vec4<f32>>;
// Each: bind position (f32 bits); joints (u16 pairs) and weights (unorm8x4).
@group(0) @binding(1) var<storage, read> samples: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> model: mat4x4<f32>;
@group(0) @binding(4) var<uniform> u: U;
// Per node: where it is, how fast, where its bone carried it (stable frame).
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
// Per node: its displacement, world.
@group(0) @binding(6) var<storage, read_write> out: array<vec4<f32>>;

var<workgroup> px: array<vec3<f32>, 216>;
var<workgroup> pd: array<vec3<f32>, 216>;
var<workgroup> acc: array<atomic<i32>, 864>;

fn coords(i: u32) -> vec3<i32> { return vec3<i32>(i32(i % N), i32(i / N % N), i32(i / (N * N))); }

// Out of the capsules and boxes by `clear`: the push. Out of a capsule on the
// side facing `mid` (the flesh's middle), even from past its axis: an arm
// never ends up inside her, wrapped in flesh.
fn out_of(p: vec3<f32>, mid: vec3<f32>, clear: f32) -> vec3<f32> {
    var push = vec3<f32>(0.0);
    for (var c = 0u; c < u.info.z; c++) {
        let a = u.caps[c * 2u];
        let b = u.caps[c * 2u + 1u].xyz;
        let q = p + push;
        let ab = b - a.xyz;
        let t = clamp(dot(q - a.xyz, ab) / max(dot(ab, ab), 1e-9), 0.0, 1.0);
        let on = a.xyz + ab * t;
        let e = q - on;
        let d = length(e);
        let want = a.w + clear;
        if (d >= want) { continue; }
        // Towards the middle, square to the axis.
        var side = (mid - on) - ab * dot(mid - on, ab) / max(dot(ab, ab), 1e-9);
        side /= max(length(side), 1e-9);
        if (d > 1e-6 && dot(e, side) >= 0.0) { push += e / d * (want - d); }
        else { push += side * want - e; }
    }
    for (var k = 0u; k < u.info.w; k++) {
        let q = p + push - u.boxes[k * 4u + 3u].xyz;
        var best = 1e9;
        var dir = vec3<f32>(0.0);
        var inside = true;
        for (var ax = 0u; ax < 3u; ax++) {
            let h = u.boxes[k * 4u + ax].xyz;
            let len = length(h);
            let s = dot(q, h) / max(len, 1e-9);
            let gap = len + clear - abs(s);
            if (gap <= 0.0) { inside = false; break; }
            if (gap < best) { best = gap; dir = h / len * select(-1.0, 1.0, s >= 0.0); }
        }
        if (inside) { push += dir * best; }
    }
    return push;
}

@compute @workgroup_size(256)
fn cs_step(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let s = u.spots[g.x];
    let me = i < PER;
    let gi = s.a.w + min(i, PER - 1u);
    let r = nodes[gi];
    let pin = r.w > 0.5;
    let home = u.frame * model * bones[s.a.x];
    let now = (home * vec4<f32>(r.xyz, 1.0)).xyz;
    var x = now;
    var v = vec3<f32>(0.0);
    var prev = now;
    if (u.info.y == 0u && distance(state[gi * 3u + 2u].xyz, now) < JUMP) {
        x = state[gi * 3u].xyz;
        v = state[gi * 3u + 1u].xyz;
        prev = state[gi * 3u + 2u].xyz;
    }
    let h = u.t.x;
    let sub = u.info.x;
    let c = coords(i);
    // How fast its bone carries it: the flesh is damped moving against that, not through the air.
    let tv = (now - prev) / (h * f32(sub));
    for (var k = 0u; k < sub; k++) {
        let tgt = mix(prev, now, f32(k + 1u) / f32(sub));
        let start = x;
        // Lag what the bone does, and spring back; never swing past its most.
        if (pin) { x = tgt; } else {
            // Damped implicitly: a long step (a hitch) can't overshoot and flip it back and forth.
            v = (v + ((tgt - x) * s.k.x + tv * s.k.y) * h) / (1.0 + s.k.y * h);
            let rv = v - tv;
            let rl = length(rv);
            if (rl > SLIP) { v = tv + rv / rl * SLIP; }
            x += v * h;
            let sw = x - tgt;
            let l = length(sw);
            if (l > s.k.z) { x = tgt + sw / l * s.k.z; }
        }
        if (me) { pd[i] = x - tgt; }
        workgroupBarrier();
        // One piece of flesh: each node's displacement towards its neighbours' (26, Jacobi).
        for (var it = 0u; it < ITERS; it++) {
            var d = x - tgt;
            if (me && !pin) {
                var sum = vec3<f32>(0.0);
                var n = 0.0;
                for (var dz = -1; dz <= 1; dz++) {
                    for (var dy = -1; dy <= 1; dy++) {
                        for (var dx = -1; dx <= 1; dx++) {
                            let o = vec3<i32>(dx, dy, dz);
                            let q = c + o;
                            if (all(o == vec3<i32>(0)) || any(q < vec3<i32>(0)) || any(q >= vec3<i32>(i32(N)))) { continue; }
                            sum += pd[u32(q.x) + u32(q.y) * N + u32(q.z) * N * N];
                            n += 1.0;
                        }
                    }
                }
                d = mix(d, sum / max(n, 1.0), HOLD);
            }
            workgroupBarrier();
            if (me) { x = tgt + d; pd[i] = d; }
            workgroupBarrier();
        }
        // Her skin out of the colliders, each sample's push spread back onto its nodes.
        for (var a = i; a < PER * 4u; a += 256u) { atomicStore(&acc[a], 0); }
        workgroupBarrier();
        for (var m = i; m < s.a.z; m += 256u) {
            let sa = s.a.y + m;
            let b = bitcast<vec3<f32>>(samples[sa * 2u].xyz);
            let jw = samples[sa * 2u + 1u];
            let j0 = jw.x;
            let j1 = jw.y;
            let w = unpack4x8unorm(jw.z);
            let sk = bones[j0 & 0xffffu] * w.x + bones[j0 >> 16u] * w.y + bones[j1 & 0xffffu] * w.z + bones[j1 >> 16u] * w.w;
            let q = (b - s.box.xyz) / s.box.w;
            let c0 = clamp(floor(q), vec3<f32>(0.0), vec3<f32>(f32(N - 2u)));
            let f = q - c0;
            let base = u32(c0.x) + u32(c0.y) * N + u32(c0.z) * N * N;
            var off = vec3<f32>(0.0);
            for (var corner = 0u; corner < 8u; corner++) {
                let o = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
                let wt = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) * select(1.0 - f.z, f.z, o.z == 1u);
                off += pd[base + o.x + o.y * N + o.z * N * N] * wt;
            }
            let p = (u.frame * model * sk * vec4<f32>(b, 1.0)).xyz + off * window(q);
            let push = out_of(p, (home * vec4<f32>(s.box.xyz + vec3<f32>(s.box.w * 0.5 * f32(N - 1u)), 1.0)).xyz, CLEAR);
            if (dot(push, push) < 1e-12) { continue; }
            for (var corner = 0u; corner < 8u; corner++) {
                let o = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
                let wt = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) * select(1.0 - f.z, f.z, o.z == 1u);
                let j = base + o.x + o.y * N + o.z * N * N;
                atomicAdd(&acc[j * 4u], i32(push.x * wt * FIX));
                atomicAdd(&acc[j * 4u + 1u], i32(push.y * wt * FIX));
                atomicAdd(&acc[j * 4u + 2u], i32(push.z * wt * FIX));
                atomicAdd(&acc[j * 4u + 3u], i32(wt * FIX));
            }
        }
        workgroupBarrier();
        if (me && !pin) {
            let wsum = f32(atomicLoad(&acc[i * 4u + 3u])) / FIX;
            if (wsum > 1e-4) {
                x += vec3<f32>(f32(atomicLoad(&acc[i * 4u])), f32(atomicLoad(&acc[i * 4u + 1u])), f32(atomicLoad(&acc[i * 4u + 2u]))) / FIX / wsum;
            }
            // Never pushed past its most.
            let off = x - tgt;
            let l = length(off);
            if (l > s.k.w) { x = tgt + off / l * s.k.w; }
            v = (x - start) / h;
        }
        if (me) { px[i] = x; }
        workgroupBarrier();
    }
    if (me) {
        state[gi * 3u] = vec4<f32>(x, 0.0);
        state[gi * 3u + 1u] = vec4<f32>(v, 0.0);
        state[gi * 3u + 2u] = vec4<f32>(now, 0.0);
        // Droop: down, less the way down was in her rest pose (carried by the bone), so
        // none stood as she was built and the most bent over level or further, the pinned
        // core staying put.
        let down = normalize((u.frame * vec4<f32>(0.0, -1.0, 0.0, 0.0)).xyz);
        let was = normalize((home * vec4<f32>(0.0, -1.0, 0.0, 0.0)).xyz);
        let turn = (down - was) * 0.70710677;
        let sag = select(turn / max(1.0, length(turn)) * s.g.x, vec3<f32>(0.0), pin);
        out[gi] = vec4<f32>((u.unframe * vec4<f32>(x - now + sag, 0.0)).xyz, 0.0);
    }
}
