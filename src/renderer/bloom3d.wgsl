// Bloom for the 3D scene (feature `render3d`): light brighter than white
// spilling softly round itself. What's over the threshold is kept at half
// size, shrunk three more times, then grown back, each level added onto
// the one above (the dual-filter chain), so a small bright thing gets a
// tight glow and a big one a wide soft halo. The resolve adds the top level.

struct Bloom {
    // x: threshold (brightness it starts at), y: knee (how softly),
    // zw: unused.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> bloom: Bloom;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var bloom_sampler: sampler;

struct BloomOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bloom(@builtin(vertex_index) i: u32) -> BloomOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: BloomOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, 1.0 - y);
    return o;
}

fn texel() -> vec2<f32> {
    return 1.0 / vec2<f32>(textureDimensions(source));
}

// The scene's light over the threshold, with a soft knee, a 2 x 2 average.
@fragment
fn fs_prefilter(in: BloomOut) -> @location(0) vec4<f32> {
    let t = texel();
    let c = (textureSample(source, bloom_sampler, in.uv + vec2<f32>(-0.5, -0.5) * t).rgb
        + textureSample(source, bloom_sampler, in.uv + vec2<f32>(0.5, -0.5) * t).rgb
        + textureSample(source, bloom_sampler, in.uv + vec2<f32>(-0.5, 0.5) * t).rgb
        + textureSample(source, bloom_sampler, in.uv + vec2<f32>(0.5, 0.5) * t).rgb) * 0.25;
    let bright = max(max(c.r, c.g), c.b);
    let threshold = bloom.params.x;
    let knee = max(bloom.params.y, 1e-4);
    let soft = clamp(bright - threshold + knee, 0.0, 2.0 * knee);
    let over = max(soft * soft / (4.0 * knee), bright - threshold);
    return vec4<f32>(c * (over / max(bright, 1e-4)), 1.0);
}

// Down a level: the middle and four half-texel corners.
@fragment
fn fs_down(in: BloomOut) -> @location(0) vec4<f32> {
    let t = texel();
    var sum = textureSample(source, bloom_sampler, in.uv).rgb * 4.0;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(-t.x, -t.y)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(t.x, -t.y)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(-t.x, t.y)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(t.x, t.y)).rgb;
    return vec4<f32>(sum / 8.0, 1.0);
}

// Up a level, a tent of eight, added onto what's there.
@fragment
fn fs_up(in: BloomOut) -> @location(0) vec4<f32> {
    let t = texel();
    var sum = textureSample(source, bloom_sampler, in.uv + vec2<f32>(-2.0 * t.x, 0.0)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(2.0 * t.x, 0.0)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(0.0, -2.0 * t.y)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(0.0, 2.0 * t.y)).rgb;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(-t.x, -t.y)).rgb * 2.0;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(t.x, -t.y)).rgb * 2.0;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(-t.x, t.y)).rgb * 2.0;
    sum = sum + textureSample(source, bloom_sampler, in.uv + vec2<f32>(t.x, t.y)).rgb * 2.0;
    return vec4<f32>(sum / 12.0, 1.0);
}
