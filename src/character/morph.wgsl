// Morphs: one dispatch per active target, adding weighted deltas.
struct MorphParams {
    first: u32,
    count: u32,
    weight: f32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> entries: array<u32>;
@group(0) @binding(1) var<storage, read_write> positions: array<f32>;
@group(0) @binding(2) var<uniform> mp: MorphParams;

@compute @workgroup_size(64)
fn cs_morph(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= mp.count) { return; }
    let e = (mp.first + id.x) * 3u;
    let v = entries[e] * 3u;
    let a = unpack2x16float(entries[e + 1u]);
    let b = unpack2x16float(entries[e + 2u]);
    positions[v] += a.x * mp.weight;
    positions[v + 1u] += a.y * mp.weight;
    positions[v + 2u] += b.x * mp.weight;
}
