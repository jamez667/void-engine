// One skinned character. Forward, no HDR target: lit, tonemapped and
// written straight to an sRGB (swapchain) target, so VR needs no post pass.

struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
};

struct Scene {
    model: mat4x4<f32>,
    key_dir: vec4<f32>,    // xyz towards the light
    key_col: vec4<f32>,
    fill_dir: vec4<f32>,
    fill_col: vec4<f32>,
    front_dir: vec4<f32>,  // xyz towards a light square-on from the camera
    front_col: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    params: vec4<f32>,     // x exposure, y alpha-to-coverage on
    look: vec4<f32>,       // x display LUT on, y cutout softness, z environment reflection (Lighting)
    // Presses on her (fingertips, his thighs), three each: xyz centre (world),
    // w radius; xyz her outward normal, w width (0: a fingertip's); x how far
    // it sinks into her skin (what bulges out around it).
    dents: array<vec4<f32>, 48>,
    // Soft flesh swinging on its springs, two each: xyz centre (world), w
    // radius; xyz how far it's swung.
    jiggles: array<vec4<f32>, 8>,
    // Her arms, for her breasts to flatten round (see ARMS): two each, xyz one end, w radius;
    // xyz the other end. Then her arms' bones (first, last: left xy, right zw), which don't move;
    // her chest's middle (xyz), which her breasts press toward; each breast's middle, w its reach.
    arms: array<vec4<f32>, 16>,
};

// Soft flesh (flesh_sim, fleshed), a storage buffer of its own (too big for a
// downlevel GPU's uniforms): each spot's box, xyz its corner (bind space), w
// node spacing (0: no spot); the bones whose flesh takes none of it, two each
// (a bit a bone, the first 256). Then every node's displacement (world),
// FLESH_NODES a spot.
struct Flesh {
    spots: array<vec4<f32>, 8>,
    limbs: array<vec4<u32>, 16>,
    nodes: array<vec4<f32>>,
};

struct Light {
    pos_r: vec4<f32>,      // xyz world, w radius
    col: vec4<f32>,
};

struct Lights {
    info: vec4<f32>,       // x count, y shadow map on
    shadow: mat4x4<f32>,   // world to the shadow map's clip space
    l: array<Light, 16>,
};

struct Material {
    color: vec4<f32>,
    flags: vec4<u32>,      // x flags bits
    iris: vec4<f32>,       // eyes: rgb hue for the iris (base alpha), w how much
    thin: vec4<f32>,       // thin-wall gloss: x weight (0 none), y IOR, z roughness, w open (CharacterGpu::set_thin_wall)
    surf: vec4<f32>,       // x roughness, below 0 the stock gloss (CharacterGpu::set_roughness); y 1 when t_rough is the material's own
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<uniform> scene: Scene;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> lights: Lights;
@group(0) @binding(4) var shadow_map: texture_depth_2d;
@group(0) @binding(5) var shadow_smp: sampler_comparison;
@group(0) @binding(6) var display_lut: texture_3d<f32>;
@group(0) @binding(7) var lut_smp: sampler;
// Hair physics (hair_sim.rs): per vertex, three words (particle indices as
// u16 pairs, weights unorm8x4; zero off the hair); each particle's offset.
@group(0) @binding(8) var<storage, read> hair_bind: array<u32>;
@group(0) @binding(9) var<storage, read> hair_disp: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> flesh: Flesh;

const FLESH_N: u32 = 6u;
const FLESH_NODES: u32 = 216u;

// How far her soft flesh has moved the point at bind position `p` (world):
// each spot whose box holds it, its nodes' displacements blended there. The
// same for every layer at the same place, so none passes through another.
// None on the flesh of the bones a spot leaves out (an arm lying on her).
fn fleshed(p: vec3<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var s = 0u; s < 8u; s++) {
        let b = flesh.spots[s];
        if (b.w <= 0.0) { continue; }
        let q = (p - b.xyz) / b.w;
        let top = f32(FLESH_N - 1u);
        if (any(q <= vec3<f32>(0.0)) || any(q >= vec3<f32>(top))) { continue; }
        var limb = 0.0;
        for (var k = 0; k < 4; k++) {
            let j = joints[k];
            if (j < 256u && ((flesh.limbs[s * 2u + j / 128u][(j / 32u) % 4u] >> (j % 32u)) & 1u) == 1u) { limb += weights[k]; }
        }
        let keep = 1.0 - smoothstep(0.0, 0.5, limb);
        if (keep <= 0.0) { continue; }
        let c = min(floor(q), vec3<f32>(top - 1.0));
        let f = q - c;
        let base = s * FLESH_NODES + u32(c.x) + u32(c.y) * FLESH_N + u32(c.z) * FLESH_N * FLESH_N;
        var d = vec3<f32>(0.0);
        for (var corner = 0u; corner < 8u; corner++) {
            let o = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
            let w = select(1.0 - f.x, f.x, o.x == 1u) * select(1.0 - f.y, f.y, o.y == 1u) * select(1.0 - f.z, f.z, o.z == 1u);
            d += flesh.nodes[base + o.x + o.y * FLESH_N + o.z * FLESH_N * FLESH_N].xyz * w;
        }
        // Faded out towards the box's faces (flesh.wgsl's window).
        let e = smoothstep(vec3<f32>(0.0), vec3<f32>(1.0), q) * smoothstep(vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(top) - q);
        sum += d * keep * e.x * e.y * e.z;
    }
    return sum;
}

// Where vertex `vi` is swung to, world space, off where its skin carries it:
// its particles' offsets, blended by its weights (none off the hair).
fn swung(vi: u32) -> vec3<f32> {
    if (vi * 3u + 2u >= arrayLength(&hair_bind)) { return vec3<f32>(0.0); }
    let hw = unpack4x8unorm(hair_bind[vi * 3u + 2u]);
    if (hw.x == 0.0) { return vec3<f32>(0.0); }
    let a = hair_bind[vi * 3u];
    let b = hair_bind[vi * 3u + 1u];
    return hair_disp[a & 0xffffu].xyz * hw.x + hair_disp[a >> 16u].xyz * hw.y
         + hair_disp[b & 0xffffu].xyz * hw.z + hair_disp[b >> 16u].xyz * hw.w;
}

// The normal of vertex `vi`: `n` (skinned) turned as its particles have
// turned since rest where they have (cloth: `disp.w` 1, its turn in disp's
// second half, see cloth.wgsl cs_show), so the garment's own folds and
// detail ride along; else `n`.
fn swung_normal(vi: u32, n: vec3<f32>) -> vec3<f32> {
    if (vi * 3u + 2u >= arrayLength(&hair_bind)) { return n; }
    let hw = unpack4x8unorm(hair_bind[vi * 3u + 2u]);
    if (hw.x == 0.0) { return n; }
    let a = hair_bind[vi * 3u];
    let b = hair_bind[vi * 3u + 1u];
    var ids = array<u32, 4>(a & 0xffffu, a >> 16u, b & 0xffffu, b >> 16u);
    let turns = arrayLength(&hair_disp) / 2u;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        if (hair_disp[ids[k]].w < 0.5) { continue; }
        let q = hair_disp[turns + ids[k]];
        // q and -q are the same turn: blend them all on one side.
        sum += select(-q, q, dot(q, sum) >= 0.0) * hw[k];
    }
    if (dot(sum, sum) < 1e-12) { return n; }
    let q = normalize(sum);
    let t = 2.0 * cross(q.xyz, n);
    return n + q.w * t + cross(q.xyz, t);
}

@group(1) @binding(0) var t_base: texture_2d<f32>;
@group(1) @binding(1) var t_nrm: texture_2d<f32>;
@group(1) @binding(2) var samp: sampler;
@group(1) @binding(3) var<uniform> mat: Material;
@group(1) @binding(4) var t_rough: texture_2d<f32>;   // per-texel roughness in R (a 1x1 where `surf.y` is 0)

const CUTOUT: u32 = 1u;
const SKIN: u32 = 2u;
const EYE: u32 = 8u;
const DENT_R: f32 = 0.03;
// Layers further than this from a finger's centre (along her normal) are
// out of reach: the far side of a limb, not a sleeve over the near side.
const DENT_REACH: f32 = 0.05;
// CharacterGpuOpts::lite sets both and ARMS to 0 and LITE to true, by editing this source: keep
// these lines as they are.
const DENTS: i32 = 16;
const JIGGLES: i32 = 4;
const LITE: bool = false;
// CharacterGpuOpts::paper sets PAPER to true the same way: she's drawn as cut paper (see `paper`).
const PAPER: bool = false;
// How much softer than its texture her hair's outline is cut (mip bias).
const PAPER_BLUR: f32 = 4.0;
// Her arm capsules (CharacterGpu::set_arms): her breasts' flesh under one moves in toward her
// chest's middle until the arm lies on it, so an arm across her chest presses them flat rather
// than passing through. Under the arm's round surface, easing off over ARM_WIDE arm radii to
// the side; the same way for every layer, so her top stays over her skin. Only near her
// breasts: all of it within ARM_IN of a breast's reach, none past ARM_OUT. Her skin keeps
// ARM_CLOTH further from the arm than her top does, so it stays under it; no more than ARM_MAX in.
const ARMS: i32 = 6;
const ARM_WIDE: f32 = 2.0;
const ARM_CLOTH: f32 = 0.004;
const ARM_IN: f32 = 0.9;
const ARM_OUT: f32 = 1.7;
const ARM_MAX: f32 = 0.08;
// Pressed-in flesh goes somewhere: it rises in a ring around the press (at
// SQUISH_AT widths out, peak SQUISH of the sink) and is pushed aside under it
// (SPREAD of the sink), about the volume pressed in.
const SQUISH: f32 = 0.3;
const SQUISH_AT: f32 = 1.7;
const SPREAD: f32 = 0.5;
// Point lights are scaled up to her HDR (key 1-2) before the tonemap.
const POINT_GAIN: f32 = 1.4;
// Skin's edge for the env_spec sky/ground reflection below: a mid rough dielectric, not the
// eyes' or glass's glass-smooth 1.0 (see `shade`'s `if (skin) { edge = ... }`).
const SKIN_ENV_EDGE: f32 = 0.35;
// Eye catchlights: a light mirrored in the moisture film, a disc about 12
// degrees in radius (a screen at arm's length) with a soft edge (cosines of its outer and inner radius),
// at the radiance of an area light that size (far above its irradiance).
const EYE_CATCH_OUTER: f32 = 0.975;
const EYE_CATCH_INNER: f32 = 0.985;
const EYE_CATCH_GAIN: f32 = 50.0;
// The cornea: radius of curvature and the limbus (the iris' edge), metres;
// the eye texture's metres per UV unit and its irises' v.
const EYE_CORNEA_R: f32 = 0.0078;
const EYE_LIMBUS: f32 = 0.006;
const EYE_UV_M: f32 = 0.048;
const EYE_IRIS_V: f32 = 0.25;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VOut {
    // Invariant: CharacterGpuOpts::cutout_prepass shades at depth Equal to its own depth pass.
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // For the debug views (scene.look.w): how far her sims swung this vertex,
    // and its main particle (u32 max: none).
    @location(3) swing: vec3<f32>,
    @location(4) @interpolate(flat) part: u32,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

@vertex
fn vs_main(v: VIn, @builtin(instance_index) rigid: u32, @builtin(vertex_index) vi: u32) -> VOut {
    let skin = bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y
             + bones[v.joints.z] * v.weights.z + bones[v.joints.w] * v.weights.w;
    let m = scene.model * skin;
    var world = (m * vec4<f32>(v.pos, 1.0)).xyz;
    // Hair and cloth swung off where her skin carries them, by their nearest
    // particles (cloth's facing its own way).
    let n = swung_normal(vi, (m * vec4<f32>(oct_decode(v.nrm), 0.0)).xyz);
    let swing = swung(vi);
    world += swing;
    // Moved with her soft flesh (not what's rigid: eyes, teeth).
    if (!LITE && rigid == 0u) { world += fleshed(v.pos, v.joints, v.weights); }
    // Pressed in by fingertips: wherever a finger reaches below this layer,
    // the layer moves in (along her body's normal there, the same for every
    // vertex so hard edges stay joined) to meet it: skin a little, a loose
    // top all the way down. Eases off around it; the deepest press wins.
    // What sinks into her skin squishes out around it (SQUISH).
    var dent = vec3<f32>(0.0);
    var bulge = vec3<f32>(0.0);
    for (var k = 0; k < DENTS * i32(rigid == 0u); k++) {
        let d = scene.dents[k * 3];
        if (d.w > 0.0) {
            let out = scene.dents[k * 3 + 1].xyz;
            let wide = scene.dents[k * 3 + 1].w;
            let sink = scene.dents[k * 3 + 2].x;
            let to = d.xyz - world;
            let h = dot(to, out);
            let side = to - out * h;
            let near = smoothstep(-DENT_REACH, -DENT_REACH + 0.01, h);
            let pen = d.w - h;
            if (pen > 0.0) {
                let lat = length(side) / max(wide, DENT_R + pen * 0.5);
                let push = pen * exp(-lat * lat) * near;
                if (push > length(dent)) { dent = out * push; }
            }
            if (sink > 0.0) {
                // Around where it meets her skin (d.w - sink out from the
                // centre), not her far side.
                let w = max(wide, DENT_R + sink * 0.5);
                let below = h - (d.w - sink);
                let l = length(side) / w;
                let ring = exp(-pow((l - SQUISH_AT) / 0.7, 2.0)) * SQUISH;
                let aside = l * exp(-l * l) * SPREAD;
                let on = near * (1.0 - smoothstep(0.5 * w, w, below));
                bulge += (out * ring - normalize(side + vec3<f32>(1e-6, 0.0, 0.0)) * aside) * sink * on;
            }
        }
    }
    // Soft flesh swinging (her bottom as she bounces): moved with its spring,
    // easing off from the middle.
    for (var j = 0; j < JIGGLES * i32(rigid == 0u); j++) {
        let c = scene.jiggles[j * 2];
        if (c.w > 0.0) {
            let r = length(world - c.xyz) / c.w;
            bulge += scene.jiggles[j * 2 + 1].xyz * exp(-r * r);
        }
    }
    world += bulge - dent;
    if (ARMS > 0) { world += arm_press(v, world, rigid); }
    var o: VOut;
    o.clip = cam.view_proj * vec4<f32>(world, 1.0);
    o.world = world;
    o.normal = n;
    o.uv = v.uv;
    o.swing = select(swing, v.pos, PAPER);
    o.part = 0xffffffffu;
    if (vi * 3u + 2u < arrayLength(&hair_bind) && unpack4x8unorm(hair_bind[vi * 3u + 2u]).x > 0.0) { o.part = hair_bind[vi * 3u] & 0xffffu; }
    return o;
}

// How her breasts' flesh at `world` moves to clear her arms (see ARMS): in to sit behind each
// arm's round surface, the deepest press winning.
fn arm_press(v: VIn, world: vec3<f32>, rigid: u32) -> vec3<f32> {
    // Her arms' own flesh stays put (two runs of bones, first to last, one an arm).
    let limbs = vec4<u32>(scene.arms[ARMS * 2]);
    var limb = 0.0;
    for (var k = 0; k < 4; k++) {
        let j = v.joints[k];
        if ((j >= limbs.x && j <= limbs.y) || (j >= limbs.z && j <= limbs.w)) { limb += v.weights[k]; }
    }
    // By where it is rather than what it's weighted to, so her skin and her top over it move
    // alike: all of it near a breast's middle, none past ARM_OUT of its reach.
    var near = 0.0;
    for (var k = 0; k < 2; k++) {
        let b = scene.arms[ARMS * 2 + 2 + k];
        if (b.w > 0.0) { near = max(near, 1.0 - smoothstep(ARM_IN * b.w, ARM_OUT * b.w, distance(world, b.xyz))); }
    }
    let w = near * (1.0 - smoothstep(0.0, 0.5, limb));
    if (w <= 0.0 || rigid != 0u) { return vec3<f32>(0.0); }
    let chest = scene.arms[ARMS * 2 + 1].xyz;
    let gap = select(0.0, ARM_CLOTH, (mat.flags.x & SKIN) != 0u);
    var push = vec3<f32>(0.0);
    for (var k = 0; k < ARMS; k++) {
        let a = scene.arms[k * 2];
        if (a.w <= 0.0) { continue; }
        let r = a.w + gap;
        let ax = scene.arms[k * 2 + 1].xyz - a.xyz;
        let u = ax / max(length(ax), 1e-6);
        let c = a.xyz + ax * clamp(dot(world - a.xyz, ax) / max(dot(ax, ax), 1e-8), 0.0, 1.0);
        // In toward her chest's middle, square to the arm: the same way for every layer under
        // it, so whichever was outer stays outer (how far only grows with how far out it is).
        let toward = (chest - c) - u * dot(chest - c, u);
        if (dot(toward, toward) < 1e-6) { continue; }
        let d = normalize(toward);
        let q = world - c;
        let h = dot(q, d);
        let l = length(q - d * h - u * dot(q, u));
        let ll = l / (r * ARM_WIDE);
        let need = max(sqrt(max(r * r - l * l, 0.0)) - h, (r - h) * exp(-ll * ll));
        if (need > dot(push, d)) { push = d * min(need, ARM_MAX); }
    }
    return push * w;
}

// Into the shadow map: skinned, swung and fleshed, no dents.
@vertex
fn vs_shadow(v: VIn, @builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let skin = bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y
             + bones[v.joints.z] * v.weights.z + bones[v.joints.w] * v.weights.w;
    return lights.shadow * vec4<f32>((scene.model * skin * vec4<f32>(v.pos, 1.0)).xyz + swung(vi) + fleshed(v.pos, v.joints, v.weights), 1.0);
}

// Cutouts (her hair) into the shadow map: swung by the hair sim as vs_main
// has them, their see-through parts alpha-tested away in fs_shadow_cut, so
// the strands cast strand shadows rather than none (or solid cards).
struct ShadowCut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_shadow_cut(v: VIn, @builtin(vertex_index) vi: u32) -> ShadowCut {
    let skin = bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y
             + bones[v.joints.z] * v.weights.z + bones[v.joints.w] * v.weights.w;
    var world = (scene.model * skin * vec4<f32>(v.pos, 1.0)).xyz;
    world += swung(vi);
    var o: ShadowCut;
    o.clip = lights.shadow * vec4<f32>(world, 1.0);
    o.uv = v.uv;
    return o;
}

@fragment
fn fs_shadow_cut(i: ShadowCut) {
    if ((textureSample(t_base, samp, i.uv) * mat.color).a < 0.5) { discard; }
}

// How much of the overhead light reaches `p` (1 lit .. 0 shadowed): eight
// hardware-PCF taps in a ring, nudged out along `n` against acne. Outside
// the map (or none this frame): lit.
fn shadow_at(p: vec3<f32>, n: vec3<f32>) -> f32 {
    if (lights.info.y < 0.5) { return 1.0; }
    let c = lights.shadow * vec4<f32>(p + n * 0.006, 1.0);
    let uv = vec2<f32>(c.x * 0.5 + 0.5, c.y * -0.5 + 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || c.z < 0.0 || c.z > 1.0) { return 1.0; }
    let r = 2.5 / 2048.0;
    var s = textureSampleCompareLevel(shadow_map, shadow_smp, uv, c.z) * 2.0;
    for (var k = 0; k < 6; k++) {
        let a = f32(k) * 1.0472 + 0.4;
        s += textureSampleCompareLevel(shadow_map, shadow_smp, uv + vec2<f32>(cos(a), sin(a)) * r, c.z);
    }
    return s / 8.0;
}

// Normal mapping without stored tangents (cotangent frame from derivatives).
// UV v runs down the image, so the map's green (up) is -B.
fn perturb(n: vec3<f32>, p: vec3<f32>, uv: vec2<f32>, ts: vec2<f32>) -> vec3<f32> {
    let dp1 = dpdx(p); let dp2 = dpdy(p);
    let duv1 = dpdx(uv); let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, n); let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax = inverseSqrt(max(dot(t, t), dot(b, b)) + 1e-20);
    let z = sqrt(max(1.0 - dot(ts, ts), 0.0));
    return normalize(t * invmax * ts.x - b * invmax * ts.y + n * z);
}

// gpu.rs's LUT_SIZE / LUT_LO / LUT_HI.
const LUT_SIZE: f32 = 33.0;
const LUT_LO: f32 = -10.0;
const LUT_HI: f32 = 6.5;

// Exposed linear colour through the display LUT (CharacterGpu::set_display_lut),
// back to linear for the sRGB target (the LUT texture is sRGB, so sampling
// it already decodes).
fn display(x: vec3<f32>) -> vec3<f32> {
    let e = clamp((log2(max(x, vec3<f32>(exp2(LUT_LO)))) - LUT_LO) / (LUT_HI - LUT_LO), vec3<f32>(0.0), vec3<f32>(1.0));
    let uvw = e * ((LUT_SIZE - 1.0) / LUT_SIZE) + 0.5 / LUT_SIZE;
    return textureSampleLevel(display_lut, lut_smp, uvw, 0.0).rgb;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, col: vec3<f32>, skin: bool, gloss: f32, spec_k: f32) -> vec3<f32> {
    let ndl = dot(n, l);
    var diff: vec3<f32>;
    if (skin) {
        // Wrapped diffuse with a warm terminator: cheap scattering.
        let w = 0.4;
        let d = max((ndl + w) / (1.0 + w), 0.0);
        let band = max(d - max(ndl, 0.0), 0.0);
        diff = vec3<f32>(d) + vec3<f32>(0.25, 0.04, 0.02) * band;
    } else {
        diff = vec3<f32>(max(ndl, 0.0));
    }
    let h = normalize(l + v);
    let spec = pow(max(dot(n, h), 0.0), gloss) * spec_k * step(0.0, ndl);
    return col * diff + col * spec;
}

// Blender's fresnel_dielectric_cos: unpolarised reflectance into a medium
// `eta` times as dense; 1 past the critical angle (total internal reflection).
fn fresnel_dielectric(cosi: f32, eta: f32) -> f32 {
    let c = abs(cosi);
    var g = eta * eta - 1.0 + c * c;
    if (g <= 0.0) { return 1.0; }
    g = sqrt(g);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// The light arriving from around `d`: what a surface facing `d` gathers from
// the key, fill, front and sky/ground. A broad glossy lobe's reflection of
// them, as a glossy surface reflects Blender's uniform world.
fn gathered(d: vec3<f32>, key_shadow: f32) -> vec3<f32> {
    return scene.key_col.rgb * max(dot(d, normalize(scene.key_dir.xyz)), 0.0) * key_shadow
        + scene.fill_col.rgb * max(dot(d, normalize(scene.fill_dir.xyz)), 0.0)
        + scene.front_col.rgb * max(dot(d, normalize(scene.front_dir.xyz)), 0.0)
        + mix(scene.ground.rgb, scene.sky.rgb, d.y * 0.5 + 0.5);
}

struct FOut {
    @location(0) color: vec4<f32>,
};

// Cutout alpha at or above this (raised by Lighting::cutout_soft) is drawn
// solid by the cutout pass; below it is left to fs_soft's blended pass.
fn cut_at() -> f32 { return 0.4 + 0.5 * max(scene.look.y - 0.5, 0.0); }

@fragment
fn fs_main(i: VOut, @builtin(front_facing) front: bool) -> FOut {
    let s = shade(i, front);
    var alpha = s.a;
    let flags = mat.flags.x;
    if ((flags & CUTOUT) != 0u) {
        if (scene.params.y > 0.5) {
            // Alpha to coverage, sharpened so edges stay crisp at 4x MSAA
            // (the raw alpha at 4 samples comes out as a see-through
            // screen-door dither). The soft fringe below cut_at() is
            // fs_soft's, when Lighting::cutout_soft is on.
            let width = max(fwidth(alpha), 1e-4);
            alpha = clamp((alpha - cut_at()) / width + 0.5, 0.0, 1.0);
        } else if (alpha < max(cut_at(), 0.5)) {
            discard;
        }
    } else {
        alpha = 1.0;
    }
    var o: FOut;
    var rgb = s.rgb;
    if (PAPER) { o.color = vec4<f32>(rgb, height(i.world)); return o; }
    // Opt-in (scene.params.z, see CharacterGpu::premultiply_cutout): scale
    // by this fragment's own alpha. Opaque fragments already have alpha
    // 1.0 here, so this is a no-op for them; it only changes cutout (hair)
    // fragments, whose alpha comes from a mask texture rather than
    // geometric MSAA coverage and so isn't premultiplied otherwise.
    if (scene.params.z > 0.5) { rgb = rgb * alpha; }
    o.color = vec4<f32>(rgb, alpha);
    return o;
}

// CharacterGpuOpts::cutout_prepass's depth pass: which cutout fragment is nearest (fs_main's 1x
// discard rule), unshaded; the cutout pass then shades each pixel once, at depth Equal.
@fragment
fn fs_cut_depth(i: VOut) {
    // PAPER: a blurred mask, so her hair is cut in whole pieces, without loose strands, and each
    // strip has a pointed end.
    let hair = PAPER && mat.flags.y != 0u;
    let a = (textureSampleBias(t_base, samp, i.uv, select(0.0, PAPER_BLUR, hair)) * mat.color).a;
    if ((mat.flags.x & CUTOUT) != 0u && a < max(cut_at(), 0.5)) { discard; }
    if (hair) {
        let end = select(1.448, 1.383, i.swing.x < -0.055);
        if (i.swing.y < end + 0.03 * abs(fract(strips(i.swing)) - 0.5)) { discard; }
    }
}

// ...and its shaded pass: fs_main at 1x minus the discard, which would turn off early depth
// testing on tile GPUs (Mesa's V3D) and so shade every hair card again. Every fragment here
// passed the depth pass's alpha test, so it's solid: alpha 1, for a frame read back and
// composited with its alpha.
@fragment
fn fs_cut_equal(i: VOut, @builtin(front_facing) front: bool) -> FOut {
    var o: FOut;
    o.color = vec4<f32>(shade(i, front).rgb, select(1.0, height(i.world), PAPER));
    return o;
}

struct MaskedOut {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

// fs_main's cutout coverage for a 4x target whose frame is read back with
// its alpha (CharacterGpu::premultiply_cutout): the sharpened alpha picks how
// many of the 4 samples to cover, as alpha to coverage would, but each one is
// written opaque. Hardware alpha to coverage also writes that partial alpha
// into the samples it covers, so where the sharpened alpha stays fractional
// (most of the hair once she's drawn small) the frame came out see-through,
// over her shoulder as much as over the desktop. Covered samples replace
// what's under them, so the resolve's alpha is the coverage and its colour is
// premultiplied by it. The rotation varies which samples per pixel, so
// stacked strands don't all land on the same ones.
@fragment
fn fs_masked(i: VOut, @builtin(front_facing) front: bool) -> MaskedOut {
    let s = shade(i, front);
    let width = max(fwidth(s.a), 1e-4);
    let alpha = clamp((s.a - cut_at()) / width + 0.5, 0.0, 1.0);
    let n = u32(round(alpha * 4.0));
    if (n == 0u) { discard; }
    let p = vec2<u32>(i.clip.xy);
    let r = (p.x * 3u + p.y * 5u + (p.x ^ p.y)) & 3u;
    let m = (1u << n) - 1u;
    var o: MaskedOut;
    o.color = vec4<f32>(s.rgb, 1.0);
    o.mask = ((m << r) | (m >> (4u - r))) & 15u;
    return o;
}

// Cutouts' soft fringe (Lighting::cutout_soft), after the cutout pass: the
// mask's own alpha, blended (premultiplied) without writing depth. The depth
// test (less, not equal) leaves every sample the cutout pass already
// covered with this same surface alone, so only the fringe it left out
// fades in, as Blender's hashed transparency averages strands.
@fragment
fn fs_soft(i: VOut, @builtin(front_facing) front: bool) -> FOut {
    let s = shade(i, front);
    if (s.a < 0.004) { discard; }
    var o: FOut;
    o.color = vec4<f32>(s.rgb * s.a, s.a);
    return o;
}

// PAPER: the frame's alpha is how near the camera each point is, for a later pass to lay her pieces'
// shadows on each other: 0.2 at 25 cm behind the point the camera is a metre from, 1 at 25 cm before it.
fn height(p: vec3<f32>) -> f32 { return 0.6 + 1.6 * clamp(1.0 - (cam.eye.z - p.z), -0.25, 0.25); }

// A step from 0 to 1 at `at`, a pixel wide.
fn cut(x: f32, at: f32) -> f32 { return clamp((x - at) / max(fwidth(x), 1e-4) + 0.5, 0.0, 1.0); }

// PAPER: her hair is strips of paper fanned out around her crown, this many of them.
const STRIPS: f32 = 34.0;
const CROWN: vec2<f32> = vec2<f32>(0.005, -0.02);

// PAPER: which strip a point of her hair is in, by where it is at rest (VOut's `swing`), so every
// card there agrees: whole part the strip, fraction how far across it.
fn strips(rest: vec3<f32>) -> f32 {
    let at = rest.xz - CROWN;
    return atan2(at.x, at.y) * STRIPS / 6.2832 + 0.35 * sin(rest.y * 38.0 + 30.0 * at.x);
}

// PAPER: each surface in its own flat colour, its shading cut into three sheets.
fn paper(i: VOut, n: vec3<f32>, skin: bool) -> vec3<f32> {
    let hair = mat.flags.y != 0u;
    let albedo = (textureSampleBias(t_base, samp, i.uv, select(select(1.0, 0.5, skin), 6.0, hair)) * mat.color).rgb;
    let turned = dot(n, normalize(vec3<f32>(0.45, 0.5, 0.75)));
    var tone = 0.66 + 0.2 * cut(turned, 0.35) + 0.2 * cut(turned, 0.72);
    if (hair) {
        // Strips of paper, each its own shade, with a darker line where one lies over the next.
        let u = strips(i.swing);
        let strip = fract(sin(floor(u) * 12.9898) * 43758.547);
        tone = 0.75 + 0.55 * strip + 0.3 * cut(turned, 0.45) + 0.3 * cut(turned, 0.8);
        tone *= 1.0 - 0.4 * (1.0 - smoothstep(0.08, 0.2, fract(u)));
    }
    let full = scene.key_col.rgb * 0.7 + scene.fill_col.rgb * 0.3 + scene.front_col.rgb * 0.8 + 0.5 * (scene.sky.rgb + scene.ground.rgb);
    return albedo * full * tone;
}

// Lit and tonemapped colour, and the base texture's alpha (as is).
fn shade(i: VOut, front: bool) -> vec4<f32> {
    let flags = mat.flags.x;
    let base = textureSample(t_base, samp, i.uv) * mat.color;
    var albedo = base.rgb;
    if ((flags & EYE) != 0u && mat.iris.w > 0.0) {
        // The iris (alpha) in the new hue at its own lightness.
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        let hue = mat.iris.rgb / max(dot(mat.iris.rgb, luma), 1e-4);
        albedo = mix(albedo, hue * dot(albedo, luma), base.a * mat.iris.w);
    }
    var n = normalize(i.normal);
    if (!front) { n = -n; }
    // LITE: no normal map (its sample and derivatives), nor the roughness map or room lights below.
    if (!LITE) {
        let ts = textureSample(t_nrm, samp, i.uv).xy * 2.0 - 1.0;
        n = perturb(n, i.world, i.uv, ts);
    }
    let v = normalize(cam.eye.xyz - i.world);
    let skin = (flags & SKIN) != 0u;
    if (PAPER && (flags & EYE) == 0u) {
        let c = paper(i, n, skin) * scene.params.x;
        if (scene.look.x > 0.5) { return vec4<f32>(display(c), base.a); }
        return vec4<f32>(aces(c), base.a);
    }
    var gloss = 24.0; var spec_k = 0.06;
    if (skin) { gloss = 18.0; spec_k = 0.12; }
    // Eyes have no gloss of their own (Blender's Eye: Specular 0): the shine is
    // the moisture film's, below.
    if ((flags & EYE) != 0u) { spec_k = 0.0; }
    // A roughness of its own (CharacterGpu::set_roughness): Blinn-Phong's exponent for that GGX
    // roughness, its peak scaled as a normalised lobe's from the stock one (24 at 0.06), so the
    // rougher it is the broader and dimmer the highlight. 0.5 is about the stock gloss.
    // Where it has a map, that map's texel instead of the one value (only for what was given a
    // roughness at all: not skin, eyes or the hair, which keep theirs).
    var rough = select(-1.0, mat.surf.x, !skin && (flags & EYE) == 0u);
    if (!LITE && rough >= 0.0 && mat.surf.y > 0.5) { rough = textureSample(t_rough, samp, i.uv).r; }
    if (rough >= 0.0) {
        let a = max(rough * rough, 0.02);
        gloss = max(2.0 / (a * a) - 2.0, 1.0);
        spec_k = 0.06 * (gloss + 8.0) / 32.0;
    }
    // scene.params.w (see CharacterGpu::upload, Lighting::self_shadow): gate
    // the key light itself through the shadow map, so her own nose/brow/chin
    // cast onto her face, unlike the room rig below which only ever shadows
    // point lights. Fill stays unshadowed so shadowed skin isn't pitch black.
    let key_shadow = select(1.0, shadow_at(i.world, normalize(i.normal) * select(-1.0, 1.0, front)), scene.params.w > 0.5);
    var c = light(n, v, normalize(scene.key_dir.xyz), scene.key_col.rgb, skin, gloss, spec_k) * key_shadow;
    c += light(n, v, normalize(scene.fill_dir.xyz), scene.fill_col.rgb, skin, gloss, spec_k * 0.5);
    // Square-on from the camera, unshadowed, diffuse only: softens the side
    // of self_shadow facing the viewer without the double catchlight a
    // near-view-aligned light's specular term would add to the eyes.
    c += light(n, v, normalize(scene.front_dir.xyz), scene.front_col.rgb, skin, gloss, 0.0);
    // The room's lights near her, shadowed by the one overhead map.
    var pts = vec3<f32>(0.0);
    for (var k = 0u; k < select(min(u32(lights.info.x), 16u), 0u, LITE); k++) {
        let l = lights.l[k];
        let to = l.pos_r.xyz - i.world;
        let d = length(to);
        if (d < l.pos_r.w) {
            let t = 1.0 - d / l.pos_r.w;
            pts += light(n, v, to / max(d, 1e-4), l.col.rgb * t * t, skin, gloss, spec_k);
        }
    }
    if (!LITE && lights.info.x > 0.0) { c += pts * POINT_GAIN * shadow_at(i.world, normalize(i.normal) * select(-1.0, 1.0, front)); }
    let hemi = mix(scene.ground.rgb, scene.sky.rgb, n.y * 0.5 + 0.5);
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;
    var lit = albedo * (c + hemi) + scene.sky.rgb * rim * albedo;
    // scene.look.z (Lighting::env_spec): the sky/ground reflected with a
    // dielectric's Fresnel, as a uniform world lights everything in
    // Blender: what gives her hair its sheen there.
    let r = reflect(-v, n);
    // Rough, its edges reflect less (Lagarde's roughness-aware Schlick): a rough
    // cloth's silhouette doesn't turn to a mirror of the sky as smooth glass's does.
    var edge = select(1.0, max(1.0 - rough, 0.04), rough >= 0.0);
    // Skin has no roughness map of its own (`rough` above is left at the `-1.0` sentinel for it,
    // same as the eyes), so without this it takes the full glass-smooth edge the eyes want -- a
    // bright white line wherever skin turns edge-on to the camera, worst on the lip seam's crease
    // and the jaw's silhouette. Blender's skin shader carries real specular roughness; this is
    // that, just for the one term the roughness map can't reach.
    if (skin) { edge = SKIN_ENV_EDGE; }
    let fres = 0.04 + (edge - 0.04) * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    lit += mix(scene.ground.rgb, scene.sky.rgb, r.y * 0.5 + 0.5) * fres * scene.look.z;
    // Thin wall (CharacterGpu::set_thin_wall), as DAZ's hair shader in
    // Blender: `thin.x` of the surface is a clear sheet whose Fresnel
    // reflection is a white gloss and whose rest lets through what's behind
    // (more of the same hair, so: this colour). Seen from behind (a hair
    // card's back) the sheet is the denser side, so past its critical angle
    // it's all mirror: what makes her hair's ashy sheen. Inside a head of
    // hair most of that mirror sees more hair (Blender's ray tracing finds
    // it), not the room: `thin.w` is how much sees the room, more of it
    // looking up (the crown) and through a strand's thin, see-through tips.
    if (mat.thin.x > 0.0) {
        let nf = normalize(mix(n, v, mat.thin.z * mat.thin.z));
        // Blender's hashed transparency stacks a card's front and back
        // (and the cards behind) in one pixel; one opaque card here would
        // be orange from the front and mirror-white from behind, so both
        // sides' Fresnel are averaged.
        let c = abs(dot(nf, v));
        let f = 0.5 * (fresnel_dielectric(c, mat.thin.y) + fresnel_dielectric(c, 1.0 / mat.thin.y)) * mat.thin.x;
        let open = clamp(mat.thin.w * (0.75 + 0.25 * r.y) + (1.0 - base.a) * (1.0 - mat.thin.w), 0.0, 1.0);
        lit = lit * (1.0 - f) + mix(lit, gathered(r, key_shadow), open) * f;
    }
    // Eye shine: Blender's EyeMoisture shell, a clear film (IOR 1.38, roughness
    // 0) over the eye. It mirrors the sky/ground and the lights as discs
    // (catchlights), by its Fresnel: faint face-on, strong toward the rim.
    // Over the iris the film is the cornea, a dome (EYE_CORNEA_R) bulging out
    // of the eyeball, found from the iris' centre in UV (each eye's at
    // EYE_IRIS_V, u a quarter in from its side); the eyeball's own normal is
    // smooth across but nearly flat top to bottom, so it alone would never
    // put a light above the pupil. The front light (her screen, by
    // ScreenLight) is the one that lands on the iris; the key's, from high
    // up, mostly hides under the upper lid.
    if ((flags & EYE) != 0u) {
        var g = normalize(i.normal);
        if (!front) { g = -g; }
        // The texture's u runs to her left across each eye, v down it (screen
        // derivatives are too noisy over the eye's small triangles).
        let up = normalize(scene.model[1].xyz);
        let tu = normalize(cross(up, g));
        let tv = cross(tu, g);
        let uv = fract(i.uv);
        let off = (uv - vec2<f32>(select(0.25, 0.75, uv.x > 0.5), EYE_IRIS_V)) * EYE_UV_M;
        let r2 = min(dot(off, off), EYE_CORNEA_R * EYE_CORNEA_R * 0.99);
        let dome = normalize(tu * off.x + tv * off.y + g * sqrt(EYE_CORNEA_R * EYE_CORNEA_R - r2));
        g = normalize(mix(dome, g, smoothstep(EYE_LIMBUS * 0.8, EYE_LIMBUS, sqrt(dot(off, off)))));
        let rg = reflect(-v, g);
        let f = fresnel_dielectric(dot(g, v), 1.38);
        let disc = vec2<f32>(EYE_CATCH_OUTER, EYE_CATCH_INNER);
        let catch_ = scene.key_col.rgb * smoothstep(disc.x, disc.y, dot(rg, normalize(scene.key_dir.xyz))) * key_shadow
            + scene.fill_col.rgb * smoothstep(disc.x, disc.y, dot(rg, normalize(scene.fill_dir.xyz)))
            + scene.front_col.rgb * smoothstep(disc.x, disc.y, dot(rg, normalize(scene.front_dir.xyz)));
        lit += (mix(scene.ground.rgb, scene.sky.rgb, rg.y * 0.5 + 0.5) + catch_ * EYE_CATCH_GAIN) * f;
    }
    var rgb = aces(lit * scene.params.x);
    if (scene.look.x > 0.5) { rgb = display(lit * scene.params.x); }
    if (scene.look.w > 0.5) { rgb = debug_view(u32(scene.look.w + 0.5), i, front, n, key_shadow); }
    return vec4<f32>(rgb, base.a);
}

// scene.look.w (CharacterGpu::debug_view), to see what makes a surface look
// as it does: 1 clay (its smooth normal, grey, key and fill, no texture or
// shadow), 2 facets (clay by each triangle's own normal: the geometry's
// dents), 3 the shaded normal (normal map on) as colour, 4 the key light's
// shadow alone, 5 how far her sims swung it (blue 0, green 2 cm, red 8 cm+),
// 6 its main particle (a colour each; grey none), 7 the swing's contours
// (each axis a colour, a band every 5 mm: a smooth offset field draws
// smooth bands, whatever the mesh).
fn debug_view(mode: u32, i: VOut, front: bool, shaded: vec3<f32>, key_shadow: f32) -> vec3<f32> {
    let clay = vec3<f32>(0.6);
    var g = normalize(i.normal);
    if (!front) { g = -g; }
    if (mode == 2u) { g = normalize(cross(dpdx(i.world), dpdy(i.world))); if (dot(g, cam.eye.xyz - i.world) < 0.0) { g = -g; } }
    let lit = clay * (max(dot(g, normalize(scene.key_dir.xyz)), 0.0) * 0.8 + max(dot(g, normalize(scene.fill_dir.xyz)), 0.0) * 0.3 + 0.15);
    switch mode {
        case 1u, 2u: { return lit; }
        case 3u: { return shaded * 0.5 + 0.5; }
        case 4u: { return vec3<f32>(key_shadow); }
        case 5u: {
            let t = clamp(length(i.swing) / 0.08, 0.0, 1.0);
            return select(mix(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), (t - 0.25) / 0.75), mix(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), t / 0.25), t < 0.25) * (0.4 + 0.6 * lit / 0.6);
        }
        case 6u: {
            if (i.part == 0xffffffffu) { return lit; }
            var h = i.part * 2654435761u; h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u;
            return vec3<f32>(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0 * (0.4 + 0.6 * lit / 0.6);
        }
        case 7u: {
            if (dot(i.swing, i.swing) == 0.0) { return lit; }
            let b = step(vec3<f32>(0.5), fract(i.swing / 0.005));
            return (0.25 + 0.75 * b) * (0.4 + 0.6 * lit / 0.6);
        }
        default: { return lit; }
    }
}
