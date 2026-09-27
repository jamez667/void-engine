// God rays for the 3D scene (feature `render3d`): shafts of light from the
// sun (or the moon) streaming past whatever stands in front of it.
//
// Two half-resolution passes after the scene: the **mask** keeps only the
// open sky (where the depth is the far plane) that's bright near the
// light's place on screen; the **march** drags that brightness from each
// pixel back towards the light, decaying as it goes, so anything in front
// of the light cuts dark shafts through the glow. The resolve adds them.

struct Rays {
    // xy: the light's place on screen (uv), z: strength, w: fade as it
    // leaves the screen.
    light: vec4<f32>,
    // rgb: the light's colour, w: how bright the sky must be to shine.
    colour: vec4<f32>,
    // x: decay a step, y: how far towards the light it marches (0 to 1),
    // z: each step's weight, w: unused.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> rays: Rays;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var ray_sampler: sampler;

struct RayOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_rays(@builtin(vertex_index) i: u32) -> RayOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: RayOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, 1.0 - y);
    return o;
}

// The mask's own extra input: the scene's depth, to find the open sky.
@group(1) @binding(0) var scene_depth: texture_depth_2d;

@fragment
fn fs_mask(in: RayOut) -> @location(0) vec4<f32> {
    let size = textureDimensions(scene_depth);
    let px = vec2<i32>(in.uv * vec2<f32>(size));
    let depth = textureLoad(scene_depth, px, 0);
    let col = textureSample(source, ray_sampler, in.uv).rgb;
    if (depth < 0.99999) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let bright = max(max(col.r, col.g), col.b);
    let over = max(bright - rays.colour.w, 0.0);
    let aspect = f32(size.x) / f32(size.y);
    let d = (in.uv - rays.light.xy) * vec2<f32>(aspect, 1.0);
    let near = exp(-dot(d, d) * 6.0);
    return vec4<f32>(rays.colour.rgb * over * near, 1.0);
}

const STEPS: i32 = 48;

@fragment
fn fs_march(in: RayOut) -> @location(0) vec4<f32> {
    let delta = (in.uv - rays.light.xy) * (rays.params.y / f32(STEPS));
    var coord = in.uv;
    var decay = 1.0;
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < STEPS; i = i + 1) {
        coord = coord - delta;
        sum = sum + textureSample(source, ray_sampler, coord).rgb * decay * rays.params.z;
        decay = decay * rays.params.x;
    }
    return vec4<f32>(sum * rays.light.z * rays.light.w, 1.0);
}
