// The 3D geometry shader (feature `render3d`).
//
// Deliberately separate from `shader.wgsl` rather than an added branch in
// it. That file's fragment stage is a ~20-function procedural material
// system evaluated in *pattern space* — world metres on a flat plane —
// with an anti-aliasing fade driven by a per-vertex metres-per-pixel
// value. Under perspective there is no single metres-per-pixel for a
// frame, so those inputs stop meaning anything. Porting them is a real
// design question (see `docs/3d-spec.md` §8); drawing lit geometry is not,
// and this file does the second without blocking on the first.
//
// Position is camera-relative, matching `Camera3D::build_uniform`, which
// places the eye at the origin and subtracts in f64 before the f32 cast.
// A vertex handed to this shader in absolute world coordinates will lose
// precision far from the origin exactly as the 2D path would.

struct CameraUniform {
    // Same layout as the 2D path's uniform, so both share one bind group
    // layout, one buffer and one upload. `Camera3D` puts `proj * view`
    // here where `Camera2D` puts an orthographic projection alone.
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

// Per-instance transform, supplied through a dynamic-offset uniform so one
// bind group serves every instance in the frame — the same trick the 2D
// light pass uses for its per-light uniforms.
//
// This is what the 2D path has no equivalent for: `Batch` pre-transforms
// every primitive on the CPU into one monolithic buffer, so there is
// nowhere to hang a model matrix. A retained mesh is uploaded once and
// drawn at many places, so the transform has to arrive separately.
struct InstanceUniform {
    model: mat4x4<f32>,
    // Multiplied into the vertex colour, so one grey mesh can be drawn as
    // many differently tinted objects without re-uploading its vertices.
    tint: vec4<f32>,
    // x: surface detail strength, 0 for none. See `surface_detail`.
    // y: sway. z: glow, the mesh's own light. w: 1 to skip fog.
    detail: vec4<f32>,
};

@group(1) @binding(0) var<uniform> instance: InstanceUniform;

// Shadow map and the directional light that cast it.
//
// `light_view_proj` transforms a camera-relative position into the light's
// clip space, so a fragment can ask "what depth did the light record in
// my direction?" — see `shadow3d.rs` on why that is the technique here
// and why the 2D wall-mask march is not portable to 3D.
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
    // xyz = direction toward the light (normalised), w = ambient floor.
    light_dir_ambient: vec4<f32>,
    // xyz = the eye's absolute world position. Everything else here is
    // camera-relative; surface detail adds this back to stay put.
    eye: vec4<f32>,
    // The wind: xy = the way it blows (normalised), z = how hard, 0 to 1,
    // w = seconds, for its gusts.
    wind: vec4<f32>,
    // What pushes swaying meshes aside: xyz = absolute world position,
    // w = reach in metres, 0 for an unused one.
    pushers: array<vec4<f32>, MAX_PUSHERS>,
    // The light (`Light3D`): the directional light's colour and strength;
    // the sky's ambient and the ambient strength; the ground's bounce and
    // the wrap; the shadow tint and how far shade leans to it.
    sun_colour: vec4<f32>,
    sky_ambient: vec4<f32>,
    ground_wrap: vec4<f32>,
    shadow_tint: vec4<f32>,
    // The fog and its air (`Fog`, `sky_fn.wgsl`): zenith + density,
    // horizon + start, sun direction + max, sun colour + falloff, floor.
    air_zenith: vec4<f32>,
    air_horizon: vec4<f32>,
    air_sun_dir: vec4<f32>,
    air_sun_colour: vec4<f32>,
    fog_floor: vec4<f32>,
};

const MAX_PUSHERS: u32 = 8u;

@group(2) @binding(0) var<uniform> shadow: ShadowUniform;
// A *depth* texture with a *comparison* sampler: sampling returns the
// blended result of `depth <= reference` over four taps rather than a
// depth value, which is hardware PCF and gives a soft edge for free.
@group(2) @binding(1) var shadow_map: texture_depth_2d;
@group(2) @binding(2) var shadow_sampler: sampler_comparison;

// Point lights. Kept in one uniform array rather than the 2D path's
// one-fullscreen-pass-per-light, because 3D geometry is not fullscreen:
// a pass per light would re-rasterise every mesh per light, where a loop
// in the fragment shader costs only the shading.
const MAX_POINT_LIGHTS: u32 = 16u;

struct PointLight {
    // xyz = camera-relative position, w = radius. Packed into vec4s so
    // std140 needs no padding guesswork.
    pos_radius: vec4<f32>,
    // xyz = colour, w = intensity.
    color_intensity: vec4<f32>,
};

struct PointLights {
    // How many of `lights` are live this frame. A u32 padded to a full
    // 16-byte block, since std140 aligns what follows to 16 anyway.
    count: vec4<u32>,
    lights: array<PointLight, MAX_POINT_LIGHTS>,
};

@group(3) @binding(0) var<uniform> point_lights: PointLights;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal:   vec3<f32>,
    @location(2) uv:       vec2<f32>,
    @location(3) color:    vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0)       normal:        vec3<f32>,
    @location(1)       uv:            vec2<f32>,
    @location(2)       color:         vec4<f32>,
    // Camera-relative world position, needed by the fragment stage for
    // both the point-light distances and the shadow lookup.
    @location(3)       world_pos:     vec3<f32>,
};

// ---- sway -------------------------------------------------------------
//
// A swaying mesh (`MeshStore::set_sway`) carries in each vertex's `uv.x`
// how far it may bend, in metres: 0 at a blade's root or a trunk's foot,
// most at the tips. The wind bends everything its way in gusts that roll
// across the ground, so a whole field leans together; anything pushing
// (a walker) parts it round them. Only the main pass sways: the shadow
// map keeps the still shape, which on thin blades and soft canopies can't
// be told apart.

/// How far the vertex at camera-relative `p`, free to bend `reach` metres,
/// is moved.
fn sway(p: vec3<f32>, reach: f32) -> vec3<f32> {
    let world = p + shadow.eye.xyz;
    let dir = shadow.wind.xy;
    let t = shadow.wind.w;
    // Gusts: long waves rolling downwind, and a quicker flutter.
    let along = dot(world.xy, dir);
    let across = dot(world.xy, vec2<f32>(-dir.y, dir.x));
    let gust = 0.55 + 0.45 * sin(along * 0.09 - t * 1.7 + sin(across * 0.05) * 1.5);
    let flutter = 0.12 * sin(along * 0.9 + across * 0.7 - t * 4.3);
    var bend = vec3<f32>(dir * (shadow.wind.z * (gust + flutter)), 0.0);
    // Parting round anything pushing through.
    for (var i = 0u; i < MAX_PUSHERS; i = i + 1u) {
        let q = shadow.pushers[i];
        if (q.w <= 0.0) {
            continue;
        }
        let d = world.xy - q.xy;
        let dist = length(d);
        let near = clamp(1.0 - dist / q.w, 0.0, 1.0) * step(abs(world.z - q.z), 3.0);
        if (dist > 0.001) {
            bend = bend + vec3<f32>(d / dist * near * 2.0, 0.0);
        }
    }
    // Bending over, not stretching: the tip drops as it leans.
    let lean = min(length(bend.xy), 1.2);
    let side = select(vec2<f32>(0.0), normalize(bend.xy) * lean, lean > 0.0001);
    return vec3<f32>(side * reach, -lean * lean * 0.5 * reach);
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    var world = instance.model * vec4<f32>(in.position, 1.0);
    if (instance.detail.y > 0.0 && in.uv.x > 0.0) {
        world = vec4<f32>(world.xyz + sway(world.xyz, in.uv.x * instance.detail.y), 1.0);
    }
    // The 2D path writes `vec4(in.position, 0.0, 1.0)` here, pinning every
    // vertex to z = 0. This is that line with a real z and a model
    // transform in front of it.
    out.clip_position = camera.view_proj * world;

    // Normals take the model's rotation but not its translation, hence
    // mat3. This is correct for the rigid and uniformly-scaled transforms
    // `MeshDraw` builds; a *non-uniform* scale would need the inverse
    // transpose, which is not computed here because nothing produces one
    // yet and doing it per vertex is the wrong place to pay for it.
    let rot = mat3x3<f32>(
        instance.model[0].xyz,
        instance.model[1].xyz,
        instance.model[2].xyz,
    );
    out.normal = rot * in.normal;
    out.uv = in.uv;
    out.color = in.color * instance.tint;
    out.world_pos = world.xyz;
    return out;
}

/// How much of the directional light reaches this fragment: 1 = fully
/// lit, 0 = fully shadowed.
///
/// Returns 1.0 for anything outside the shadow map rather than 0.0.
/// Unshadowed is the safe default: a scene larger than the map's covered
/// radius should have its distant geometry look ordinary, not plunged
/// into darkness at a hard circular boundary.
fn shadow_factor(world_pos: vec3<f32>) -> f32 {
    let light_clip = shadow.light_view_proj * vec4<f32>(world_pos, 1.0);
    // The light's projection is orthographic, so w is 1 and this divide
    // is a formality — but doing it keeps the function correct if the
    // projection is ever swapped for a perspective one (a spotlight).
    let ndc = light_clip.xyz / light_clip.w;

    // Clip space is x,y in -1..1 but texture UVs are 0..1 with y flipped.
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, ndc.y * -0.5 + 0.5);

    // Outside the map, or behind the light's near plane: unshadowed.
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0
        || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    // `textureSampleCompare` returns the *filtered* comparison result —
    // four taps blended — rather than a single boolean, which is what
    // makes the shadow edge soft without a manual PCF loop. The depth
    // bias lives in the shadow pipeline's rasteriser state, not here.
    return textureSampleCompare(shadow_map, shadow_sampler, uv, ndc.z);
}

/// Accumulated contribution of every live point light.
///
/// Smooth radial falloff, clamped at each light's radius. Looping in the
/// fragment shader rather than taking a pass per light (what the 2D path
/// does) because 3D geometry is not fullscreen: a pass per light would
/// re-rasterise every mesh once per light, where this costs only shading.
fn point_light_contribution(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var total = vec3<f32>(0.0);
    let count = min(point_lights.count.x, MAX_POINT_LIGHTS);
    for (var i = 0u; i < count; i = i + 1u) {
        let l = point_lights.lights[i];
        let to_light = l.pos_radius.xyz - world_pos;
        let dist = length(to_light);
        let radius = l.pos_radius.w;
        if (dist >= radius || radius <= 0.0) {
            continue;
        }
        // Quadratic falloff, matching the 2D light pass's `(1 - d/r)^2`.
        let t = 1.0 - dist / radius;
        let falloff = t * t;
        let lambert = max(dot(n, to_light / max(dist, 1e-6)), 0.0);
        total = total + l.color_intensity.rgb * l.color_intensity.w * lambert * falloff;
    }
    return total;
}

// ---- surface detail ---------------------------------------------------
//
// A mesh drawn with detail (`MeshStore::set_detail`) gets texture computed
// per pixel instead of read from an image: layers of 3D value noise in
// absolute world space, so there are no UVs to stretch down a cliff and no
// tile to repeat. The vertex `uv` carries two parameters instead of
// texture coordinates, which interpolate so neighbouring surfaces blend:
//
//   u  roughness  grain at a few centimetres, lumps at a few tens, and
//                 mottling at a metre or two: soft ground
//   v  layering   rock: horizontal strata, and stones with cracks between
//                 them, small underfoot and big blocks in a wall
//
// Each layer fades out as it shrinks below a pixel (the same idea as the
// 2D path's anti-aliasing fade), so the far ground is calm rather than a
// shimmer. The layers darken and lighten the colour, and bend the normal
// through the screen-space derivatives of a matching height, so the light
// catches them.

fn hash3(c: vec3<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 13u)) * 0x5bd1e995u;
    h = h ^ (h >> 15u);
    return f32(h) * (1.0 / 4294967295.0);
}

/// Smooth value noise in 0..1.
fn value_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let x00 = mix(hash3(i), hash3(i + vec3<i32>(1, 0, 0)), u.x);
    let x10 = mix(hash3(i + vec3<i32>(0, 1, 0)), hash3(i + vec3<i32>(1, 1, 0)), u.x);
    let x01 = mix(hash3(i + vec3<i32>(0, 0, 1)), hash3(i + vec3<i32>(1, 0, 1)), u.x);
    let x11 = mix(hash3(i + vec3<i32>(0, 1, 1)), hash3(i + vec3<i32>(1, 1, 1)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/// How much of a layer with features `size` metres across survives at
/// `footprint` metres a pixel: all of it while it spans several pixels,
/// none once it's smaller than one.
fn keep(size: f32, footprint: f32) -> f32 {
    return 1.0 - smoothstep(size * 0.25, size, footprint);
}

/// Cellular noise on a plane: how far `q` is from the edge between its
/// cell and the next (0 on the edge), and a random 0..1 for its cell.
/// Cracks run along the edges, and each cell is a stone of its own shade.
fn cells(q: vec2<f32>) -> vec2<f32> {
    let i = vec2<i32>(floor(q));
    let f = fract(q);
    var f1 = 8.0;
    var f2 = 8.0;
    var id = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let c = i + vec2<i32>(x, y);
            let jitter = vec2<f32>(hash3(vec3<i32>(c, 11)), hash3(vec3<i32>(c, 23)));
            let d = length(vec2<f32>(f32(x), f32(y)) + jitter - f);
            if (d < f1) {
                f2 = f1;
                f1 = d;
                id = hash3(vec3<i32>(c, 37));
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return vec2<f32>(f2 - f1, id);
}

/// The detail at absolute world point `p` on a surface facing `n`: `x` is
/// a height, in metres, for the bumps, and `y` multiplies the colour.
fn surface_detail(p: vec3<f32>, n: vec3<f32>, rough: f32, layer: f32, footprint: f32) -> vec2<f32> {
    let grain = (value_noise3(p * 14.0) - 0.5) * keep(0.07, footprint);
    let lumps = (value_noise3(p * 3.1 + 17.3) - 0.5 + 0.5 * (value_noise3(p * 6.3 + 3.3) - 0.5)) * keep(0.32, footprint);
    let mottle = (value_noise3(p * 0.65 + 41.9) - 0.5) * keep(1.5, footprint);

    // Stones and cracks, on the plane the surface faces most: the ground
    // from above, a wall from the side, where the blocks lie in beds
    // longer than they are tall.
    var q: vec2<f32>;
    var size = 0.7;
    if (abs(n.z) > 0.7) {
        q = p.xy;
    } else if (abs(n.x) > abs(n.y)) {
        q = vec2<f32>(p.y, p.z * 1.8);
        size = 1.6;
    } else {
        q = vec2<f32>(p.x, p.z * 1.8);
        size = 1.6;
    }
    // Warped, so the cells are irregular stones rather than laid paving.
    let warp = vec2<f32>(value_noise3(p * 0.9) - 0.5, value_noise3(p * 0.9 + 9.1) - 0.5);
    let c = cells(q / size + warp * 0.9);
    let crack = (1.0 - smoothstep(0.0, 0.07, c.x)) * keep(0.1, footprint);
    let stone = (c.y - 0.5) * keep(0.7, footprint);
    let dome = min(c.x, 0.25) * keep(0.7, footprint);

    // Strata: bands along the horizontal, of uneven thickness and tone.
    let strata = (value_noise3(vec3<f32>(p.xy * 0.02, p.z * 2.8)) - 0.5) * keep(0.35, footprint);

    // Roughness is soft texture; layering is rock, with its beds, stones
    // and cracks.
    let height = rough * (0.03 * grain + 0.12 * lumps) + layer * (0.05 * strata + 0.08 * dome - 0.06 * crack);
    let shade = 1.0
        + rough * (0.4 * grain + 0.35 * lumps + 0.3 * mottle)
        + layer * (0.45 * strata + 0.3 * stone - 0.5 * crack);
    return vec2<f32>(height, shade);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Interpolating unit normals across a triangle denormalises them, so
    // renormalise before the dot or shading drifts across large faces.
    var n = normalize(in.normal);

    // Surface detail. The derivatives are taken out here, where control
    // flow is uniform, as WGSL requires; the branch below is on a uniform
    // too, so the derivatives inside it are allowed.
    let p = in.world_pos + shadow.eye.xyz;
    let dpx = dpdx(p);
    let dpy = dpdy(p);
    var colour = in.color.rgb;
    if (instance.detail.x > 0.0) {
        let footprint = max(length(dpx), length(dpy));
        let strength = instance.detail.x;
        let d = surface_detail(p, n, in.uv.x * strength, in.uv.y * strength, footprint);
        colour = colour * max(d.y, 0.0);
        // Bump: bend the normal by the height's surface gradient
        // (Mikkelsen's method), from its screen-space derivatives.
        let r1 = cross(dpy, n);
        let r2 = cross(n, dpx);
        let det = dot(dpx, r1);
        let grad = (dpdx(d.x) * r1 + dpdy(d.x) * r2) / select(det, 1e-8, abs(det) < 1e-8);
        n = normalize(n - grad);
    }

    // Directional term, gated by the shadow map. Only the *direct* light
    // is shadowed: ambient and point lights are not, which is what keeps
    // a shadowed surface readable rather than black.
    //
    // The direct light, wrapped: at wrap 0 plain Lambert, higher and it
    // reaches further round a form, so shapes turn softly.
    let w = shadow.ground_wrap.w;
    let diffuse = max((dot(n, normalize(shadow.light_dir_ambient.xyz)) + w) / (1.0 + w), 0.0);
    let lit_by = shadow_factor(in.world_pos);
    let direct = shadow.sun_colour.rgb * shadow.sun_colour.w * diffuse * lit_by;
    // The ambient: the sky's colour on what faces up, the ground's bounce
    // on what faces down, blended between; leaning to the shadow tint
    // where the direct light doesn't reach, so shade is coloured, not grey.
    var hemi = mix(shadow.ground_wrap.rgb, shadow.sky_ambient.rgb, n.z * 0.5 + 0.5) * shadow.sky_ambient.w;
    let missed = 1.0 - lit_by * min(diffuse, 1.0);
    hemi = hemi * mix(vec3<f32>(1.0), shadow.shadow_tint.rgb, missed * shadow.shadow_tint.w);
    let shade = hemi + direct + point_light_contribution(in.world_pos, n) + instance.detail.z;
    var out = colour * shade;

    // Fog: into the sky's air along this view, with distance, thickest low
    // down; see-through things (holograms, beams: `detail.w`) opt out.
    let max_fog = shadow.air_sun_dir.w;
    if (max_fog > 0.0 && instance.detail.w < 0.5) {
        let d = length(in.world_pos);
        let height = in.world_pos.z + shadow.eye.z;
        let thin = exp(-max(height - shadow.fog_floor.x, 0.0) / max(shadow.air_sun_colour.w, 0.001));
        let amount = min(1.0 - exp(-shadow.air_zenith.w * thin * max(d - shadow.air_horizon.w, 0.0)), max_fog);
        var air: Air;
        air.zenith = shadow.air_zenith.rgb;
        air.horizon = shadow.air_horizon.rgb;
        air.sun_dir = shadow.air_sun_dir.xyz;
        air.sun_colour = shadow.air_sun_colour.rgb;
        let fog = sky_air(normalize(in.world_pos), air);
        out = mix(out, fog, amount);
    }
    return vec4<f32>(out, in.color.a);
}
