// The sky's air, shared (feature `render3d`): the colour of the atmosphere
// looking along a direction, with nothing in it. Included by `sky.wgsl`,
// which draws the sky with its sun, moon, planet, galaxy and clouds over
// this, and by `shader3d.wgsl`, whose fog fades distant geometry into
// exactly this, so far hills melt into the sky behind them.
//
// World space is Z-up. Every direction is a unit vector.

struct Air {
    zenith: vec3<f32>,
    horizon: vec3<f32>,
    // Towards the sun, and its colour times its strength.
    sun_dir: vec3<f32>,
    sun_colour: vec3<f32>,
};

// The atmosphere along `dir`: a gradient from the horizon up to the zenith,
// a glow round the sun (a Mie-like forward peak), and the sunset's colour
// pooling along the horizon on the sun's side, the more the lower the sun.
// Below the horizon it's the horizon's haze, a touch darker.
fn sky_air(dir: vec3<f32>, air: Air) -> vec3<f32> {
    let h = dir.z;
    let up = pow(clamp(h, 0.0, 1.0), 0.45);
    var col = mix(air.horizon, air.zenith, up);
    if (h < 0.0) {
        col = air.horizon * (1.0 - min(-h * 1.5, 0.35));
    }
    let toward = max(dot(dir, air.sun_dir), 0.0);
    // The glow: a broad halo and a tight bright core.
    col = col + air.sun_colour * (pow(toward, 6.0) * 0.12 + pow(toward, 48.0) * 0.35);
    // Sunset: warm light along the horizon on the sun's side, strongest as
    // the sun sits low.
    let flat_dir = normalize(vec2<f32>(dir.x, dir.y) + vec2<f32>(1e-5, 0.0));
    let flat_sun = normalize(vec2<f32>(air.sun_dir.x, air.sun_dir.y) + vec2<f32>(1e-5, 0.0));
    let side = pow(max(dot(flat_dir, flat_sun), 0.0), 3.0);
    let low = 1.0 - clamp(air.sun_dir.z * 3.0, 0.0, 1.0);
    let band = exp(-abs(h) * 7.0);
    col = col + air.sun_colour * band * side * low * 0.25;
    return max(col, vec3<f32>(0.0));
}
