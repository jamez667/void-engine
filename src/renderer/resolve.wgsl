// The 3D scene's resolve (feature `render3d`): its high-range target
// written to the swapchain, its god rays and bloom added, exposed, and, if
// asked, tone mapped. The swapchain is sRGB, so this writes linear colour and the
// hardware encodes it.

struct Resolve {
    // x: exposure, y: tone map (0 off, 1 ACES), z: god rays (0 off, 1 on),
    // w: bloom's strength (0 off).
    exposure_tonemap: vec4<f32>,
    // x: how far from the first grade to the second, y: graded (0 off).
    grade: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Resolve;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var scene_sampler: sampler;
@group(0) @binding(3) var rays: texture_2d<f32>;
@group(0) @binding(4) var bloom: texture_2d<f32>;
// The two grades' 32³ tables (`grade3d`).
@group(0) @binding(5) var lut_a: texture_3d<f32>;
@group(0) @binding(6) var lut_b: texture_3d<f32>;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One triangle over the whole screen.
@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> Out {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: Out;
    o.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, 1.0 - y);
    return o;
}

// Narkowicz's fit of the ACES filmic curve.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_resolve(in: Out) -> @location(0) vec4<f32> {
    var hdr = textureSample(scene, scene_sampler, in.uv).rgb;
    let shafts = textureSample(rays, scene_sampler, in.uv).rgb;
    let glow = textureSample(bloom, scene_sampler, in.uv).rgb;
    if (u.exposure_tonemap.z > 0.5) {
        hdr = hdr + shafts;
    }
    hdr = hdr + glow * u.exposure_tonemap.w;
    hdr = hdr * u.exposure_tonemap.x;
    var col = clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u.exposure_tonemap.y > 0.5) {
        col = aces(hdr);
    }
    // The grade: the tone-mapped colour looked up in both tables (at their
    // texel centres), blended.
    let coord = col * (31.0 / 32.0) + vec3<f32>(0.5 / 32.0);
    let graded = mix(textureSample(lut_a, scene_sampler, coord).rgb, textureSample(lut_b, scene_sampler, coord).rgb, u.grade.x);
    if (u.grade.y > 0.5) {
        col = graded;
    }
    return vec4<f32>(col, 1.0);
}
