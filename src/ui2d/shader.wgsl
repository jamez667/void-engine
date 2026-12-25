// ui2d's one and only shader: every primitive Canvas can draw is one
// instanced quad here, resolved to an anti-aliased SDF (rounded rect, the
// clipped-corner tile, circle/ring/arc, capsule line) or a plain textured
// sample (glyph/icon atlas, or a camera-feed array layer) in the fragment
// stage. One pipeline, one draw call per frame — see src/ui2d/shapes.rs
// for the Instance layout this mirrors field-for-field.

struct Globals {
    viewport: vec2<f32>,
    _pad: vec2<f32>,
};

struct Instance {
    rect: vec4<f32>,
    radii: vec4<f32>,
    color: vec4<f32>,
    uv_rect: vec4<f32>,
    scissor: vec4<f32>,
    shape_tex: vec4<u32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var atlas_tex: texture_2d<f32>;
@group(0) @binding(3) var atlas_samp: sampler;
@group(0) @binding(4) var feed_tex: texture_2d_array<f32>;
@group(0) @binding(5) var feed_samp: sampler;

const SHAPE_ROUND_RECT: u32 = 0u;
const SHAPE_TILE: u32 = 1u;
const SHAPE_CIRCLE: u32 = 2u;
const SHAPE_LINE: u32 = 3u;
const SHAPE_TEXTURED: u32 = 4u;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) rect: vec4<f32>,
    @location(1) @interpolate(flat) radii: vec4<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) uv_rect: vec4<f32>,
    @location(4) @interpolate(flat) scissor: vec4<f32>,
    @location(5) @interpolate(flat) shape_tex: vec4<u32>,
    @location(6) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vidx: u32, @builtin(instance_index) iidx: u32) -> VOut {
    let inst = instances[iidx];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vidx];
    let shape = inst.shape_tex.x;

    var px: vec2<f32>;
    if (shape == SHAPE_CIRCLE) {
        let center = inst.rect.xy;
        let r = inst.rect.z;
        px = center + (c * 2.0 - vec2<f32>(1.0, 1.0)) * r;
    } else if (shape == SHAPE_LINE) {
        let p0 = inst.rect.xy;
        let p1 = inst.rect.zw;
        let hw = inst.radii.x;
        let lo = min(p0, p1) - vec2<f32>(hw, hw);
        let hi = max(p0, p1) + vec2<f32>(hw, hw);
        px = mix(lo, hi, c);
    } else {
        px = inst.rect.xy + c * inst.rect.zw;
    }

    let ndc = vec2<f32>(
        px.x / globals.viewport.x * 2.0 - 1.0,
        1.0 - px.y / globals.viewport.y * 2.0,
    );

    var out: VOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.rect = inst.rect;
    out.radii = inst.radii;
    out.color = inst.color;
    out.uv_rect = inst.uv_rect;
    out.scissor = inst.scissor;
    out.shape_tex = inst.shape_tex;
    out.uv = c;
    return out;
}

// Per-corner rounded-rect SDF (Inigo Quilez's sdRoundedBox, with the
// corner radius picked per-quadrant before the uniform-radius formula).
// `rel` is the fragment's position relative to the rect's center, in
// pixels; `he` is the rect's half-extent; `radii` = (tl, tr, br, bl).
fn corner_radius(rel: vec2<f32>, radii: vec4<f32>) -> f32 {
    if (rel.x > 0.0) {
        if (rel.y > 0.0) { return radii.z; } // bottom-right
        return radii.y;                      // top-right
    } else {
        if (rel.y > 0.0) { return radii.w; } // bottom-left
        return radii.x;                      // top-left
    }
}

fn sd_rounded_box(rel: vec2<f32>, he: vec2<f32>, radii: vec4<f32>) -> f32 {
    let r = corner_radius(rel, radii);
    let q = abs(rel) - he + vec2<f32>(r, r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0, 0.0))) - r;
}

// The tile shape: a rounded rect (top-right radius forced to 0) unioned
// with a half-plane cut across that corner, `cut` pixels along each edge.
fn sd_tile(rel: vec2<f32>, he: vec2<f32>, radii: vec4<f32>, cut: f32) -> f32 {
    let radii2 = vec4<f32>(radii.x, 0.0, radii.z, radii.w);
    let base = sd_rounded_box(rel, he, radii2);
    if (cut <= 0.0) { return base; }
    let p = vec2<f32>(he.x - cut, -he.y);
    let n = normalize(vec2<f32>(1.0, -1.0));
    let cut_d = dot(rel - p, n);
    return max(base, cut_d);
}

// Disc / ring / pie-wedge SDF. `rel` is relative to the center. Angles
// are radians measured from +X, sweeping clockwise in screen space
// (Y down); `start`/`end` spanning a full turn (>= TAU) skips the wedge
// cut entirely, giving a plain disc/ring.
fn sd_arc(rel: vec2<f32>, outer_r: f32, inner_r: f32, start: f32, end: f32) -> f32 {
    let l = length(rel);
    var d: f32;
    if (inner_r <= 0.0001) {
        d = l - outer_r;
    } else {
        d = max(l - outer_r, inner_r - l);
    }
    let span = end - start;
    if (span < 6.283185 - 0.001) {
        let n0 = vec2<f32>(sin(start), -cos(start));
        let n1 = vec2<f32>(-sin(end), cos(end));
        d = max(d, max(dot(rel, n0), dot(rel, n1)));
    }
    return d;
}

// Capsule (round-capped line segment) SDF in absolute pixel space.
fn sd_capsule(px: vec2<f32>, p0: vec2<f32>, p1: vec2<f32>, hw: f32) -> f32 {
    let pa = px - p0;
    let ba = p1 - p0;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 0.0001), 0.0, 1.0);
    return length(pa - ba * h) - hw;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let px = in.pos.xy;

    if (px.x < in.scissor.x || px.x > in.scissor.x + in.scissor.z ||
        px.y < in.scissor.y || px.y > in.scissor.y + in.scissor.w) {
        discard;
    }

    let shape = in.shape_tex.x;

    if (shape == SHAPE_TEXTURED) {
        let uv = mix(in.uv_rect.xy, in.uv_rect.zw, in.uv);
        var s: vec4<f32>;
        if (in.shape_tex.y == 0u) {
            s = textureSample(atlas_tex, atlas_samp, uv);
        } else {
            s = textureSample(feed_tex, feed_samp, uv, i32(in.shape_tex.y) - 1);
        }
        let out_color = in.color * s;
        if (out_color.a <= 0.0) { discard; }
        return out_color;
    }

    var d: f32;
    if (shape == SHAPE_ROUND_RECT || shape == SHAPE_TILE) {
        let center = in.rect.xy + in.rect.zw * 0.5;
        let he = in.rect.zw * 0.5;
        let rel = px - center;
        if (shape == SHAPE_TILE) {
            d = sd_tile(rel, he, in.radii, in.uv_rect.x);
        } else {
            d = sd_rounded_box(rel, he, in.radii);
        }
    } else if (shape == SHAPE_CIRCLE) {
        let rel = px - in.rect.xy;
        d = sd_arc(rel, in.rect.z, in.radii.x, in.radii.y, in.radii.z);
    } else {
        d = sd_capsule(px, in.rect.xy, in.rect.zw, in.radii.x);
    }

    let aa = clamp(0.5 - d, 0.0, 1.0);
    if (aa <= 0.0) { discard; }
    return vec4<f32>(in.color.rgb, in.color.a * aa);
}
