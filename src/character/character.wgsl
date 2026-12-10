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
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<uniform> scene: Scene;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> lights: Lights;
@group(0) @binding(4) var shadow_map: texture_depth_2d;
@group(0) @binding(5) var shadow_smp: sampler_comparison;
@group(0) @binding(6) var display_lut: texture_3d<f32>;
@group(0) @binding(7) var lut_smp: sampler;

@group(1) @binding(0) var t_base: texture_2d<f32>;
@group(1) @binding(1) var t_nrm: texture_2d<f32>;
@group(1) @binding(2) var samp: sampler;
@group(1) @binding(3) var<uniform> mat: Material;

const CUTOUT: u32 = 1u;
const SKIN: u32 = 2u;
const EYE: u32 = 8u;
const DENT_R: f32 = 0.03;
// Layers further than this from a finger's centre (along her normal) are
// out of reach: the far side of a limb, not a sleeve over the near side.
const DENT_REACH: f32 = 0.05;
const DENTS: i32 = 16;
const JIGGLES: i32 = 4;
// Pressed-in flesh goes somewhere: it rises in a ring around the press (at
// SQUISH_AT widths out, peak SQUISH of the sink) and is pushed aside under it
// (SPREAD of the sink), about the volume pressed in.
const SQUISH: f32 = 0.3;
const SQUISH_AT: f32 = 1.7;
const SPREAD: f32 = 0.5;
// Point lights are scaled up to her HDR (key 1-2) before the tonemap.
const POINT_GAIN: f32 = 1.4;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

@vertex
fn vs_main(v: VIn, @builtin(instance_index) rigid: u32) -> VOut {
    let skin = bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y
             + bones[v.joints.z] * v.weights.z + bones[v.joints.w] * v.weights.w;
    let m = scene.model * skin;
    var world = (m * vec4<f32>(v.pos, 1.0)).xyz;
    let n = (m * vec4<f32>(oct_decode(v.nrm), 0.0)).xyz;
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
    var o: VOut;
    o.clip = cam.view_proj * vec4<f32>(world, 1.0);
    o.world = world;
    o.normal = n;
    o.uv = v.uv;
    return o;
}

// Into the shadow map: skinned, no dents.
@vertex
fn vs_shadow(v: VIn) -> @builtin(position) vec4<f32> {
    let skin = bones[v.joints.x] * v.weights.x + bones[v.joints.y] * v.weights.y
             + bones[v.joints.z] * v.weights.z + bones[v.joints.w] * v.weights.w;
    return lights.shadow * (scene.model * skin * vec4<f32>(v.pos, 1.0));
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

struct FOut {
    @location(0) color: vec4<f32>,
};

@fragment
fn fs_main(i: VOut, @builtin(front_facing) front: bool) -> FOut {
    let flags = mat.flags.x;
    let base = textureSample(t_base, samp, i.uv) * mat.color;
    var albedo = base.rgb;
    if ((flags & EYE) != 0u && mat.iris.w > 0.0) {
        // The iris (alpha) in the new hue at its own lightness.
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        let hue = mat.iris.rgb / max(dot(mat.iris.rgb, luma), 1e-4);
        albedo = mix(albedo, hue * dot(albedo, luma), base.a * mat.iris.w);
    }
    var alpha = base.a;
    if ((flags & CUTOUT) != 0u) {
        if (scene.params.y > 0.5) {
            // Alpha to coverage: sharpen so edges stay crisp at 4x MSAA.
            // scene.look.y (Lighting::cutout_soft) widens that edge to a
            // few pixels' fade (rather than using the raw alpha, which at 4
            // samples comes out as a see-through screen-door dither).
            let width = max(fwidth(alpha), 1e-4) * (1.0 + 4.0 * scene.look.y);
            alpha = clamp((alpha - 0.4) / width + 0.5, 0.0, 1.0);
        } else if (alpha < 0.5) {
            discard;
        }
    } else {
        alpha = 1.0;
    }
    var n = normalize(i.normal);
    if (!front) { n = -n; }
    let ts = textureSample(t_nrm, samp, i.uv).xy * 2.0 - 1.0;
    n = perturb(n, i.world, i.uv, ts);
    let v = normalize(cam.eye.xyz - i.world);
    let skin = (flags & SKIN) != 0u;
    var gloss = 24.0; var spec_k = 0.06;
    if (skin) { gloss = 18.0; spec_k = 0.12; }
    if ((flags & EYE) != 0u) { gloss = 120.0; spec_k = 0.8; }
    var c = light(n, v, normalize(scene.key_dir.xyz), scene.key_col.rgb, skin, gloss, spec_k);
    c += light(n, v, normalize(scene.fill_dir.xyz), scene.fill_col.rgb, skin, gloss, spec_k * 0.5);
    // The room's lights near her, shadowed by the one overhead map.
    var pts = vec3<f32>(0.0);
    for (var k = 0u; k < min(u32(lights.info.x), 16u); k++) {
        let l = lights.l[k];
        let to = l.pos_r.xyz - i.world;
        let d = length(to);
        if (d < l.pos_r.w) {
            let t = 1.0 - d / l.pos_r.w;
            pts += light(n, v, to / max(d, 1e-4), l.col.rgb * t * t, skin, gloss, spec_k);
        }
    }
    if (lights.info.x > 0.0) { c += pts * POINT_GAIN * shadow_at(i.world, normalize(i.normal) * select(-1.0, 1.0, front)); }
    let hemi = mix(scene.ground.rgb, scene.sky.rgb, n.y * 0.5 + 0.5);
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;
    var lit = albedo * (c + hemi) + scene.sky.rgb * rim * albedo;
    // scene.look.z (Lighting::env_spec): the sky/ground reflected with a
    // dielectric's Fresnel, as a uniform world lights everything in
    // Blender: what gives her hair its sheen there.
    let r = reflect(-v, n);
    let fres = 0.04 + 0.96 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
    lit += mix(scene.ground.rgb, scene.sky.rgb, r.y * 0.5 + 0.5) * fres * scene.look.z;
    var o: FOut;
    var rgb = aces(lit * scene.params.x);
    if (scene.look.x > 0.5) { rgb = display(lit * scene.params.x); }
    o.color = vec4<f32>(rgb, alpha);
    return o;
}
