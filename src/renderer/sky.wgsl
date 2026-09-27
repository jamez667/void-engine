// The sky (feature `render3d`), drawn first behind the 3D scene: the air
// (`sky_fn.wgsl`, prepended), and in it a galaxy of stars with a nebula
// band, a huge ringed planet, a phased moon, the sun's disc, and long
// streaked clouds in front of them all.
//
// World space is Z-up; directions are unit vectors. Colours are linear and
// may go past 1: the resolve tone maps them.

struct SkyUniform {
    // Camera-relative clip to view-ray: the eye is at the origin.
    inv_view_proj: mat4x4<f32>,
    // The stars' turn about the pole, as the night goes round.
    sky_rot: mat4x4<f32>,
    // xyz towards the sun; w its disc's brightness.
    sun: vec4<f32>,
    // The sun's colour times its strength; w unused.
    sun_colour: vec4<f32>,
    // xyz towards the moon; w how bright its lit face is.
    moon: vec4<f32>,
    // The moon's colour; w its angular radius, radians.
    moon_colour: vec4<f32>,
    // xyz towards the ringed planet; w its angular radius.
    giant: vec4<f32>,
    // The zenith's colour; w how far into night, 0 to 1.
    zenith: vec4<f32>,
    // The horizon's colour; w the galaxy's strength.
    horizon: vec4<f32>,
    // x cloud cover 0 to 1, y time (seconds), zw the wind's way.
    clouds: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sky_u: SkyUniform;

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    var o: SkyOut;
    o.pos = vec4<f32>(x, y, 1.0, 1.0);
    o.ndc = vec2<f32>(x, y);
    return o;
}

// ---- noise ----------------------------------------------------------------

fn hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i).x;
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0)).x;
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0)).x;
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0)).x;
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0)).x;
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0)).x;
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0)).x;
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0)).x;
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm(p: vec3<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var o = 0; o < 5; o = o + 1) {
        sum = sum + amp * vnoise(q);
        q = q * 2.03 + vec3<f32>(17.1, 9.2, 3.7);
        amp = amp * 0.5;
    }
    return sum;
}

// ---- the galaxy -------------------------------------------------------------

// The palette's nebula colours, linear.
const PINK: vec3<f32> = vec3<f32>(1.0, 0.114, 0.39);
const VIOLET: vec3<f32> = vec3<f32>(0.147, 0.05, 0.35);
const TEAL: vec3<f32> = vec3<f32>(0.114, 0.79, 1.0);

// A layer of stars on a grid of directions `scale` to the radian: in each
// cell, one star or none, `density` of them lit, twinkling.
fn stars(g: vec3<f32>, scale: f32, density: f32, size: f32, t: f32) -> vec3<f32> {
    let p = g * scale;
    let c = floor(p);
    let f = fract(p);
    let r = hash3(c);
    if (r.x > density) {
        return vec3<f32>(0.0);
    }
    let at = 0.2 + 0.6 * hash3(c + vec3<f32>(17.0, 31.0, 7.0));
    let d = length(f - at);
    let s = size * (0.6 + 0.8 * r.y);
    let b = smoothstep(s, 0.0, d) * (0.5 + 2.5 * r.z * r.z);
    let twinkle = 0.7 + 0.3 * sin(t * (1.5 + 4.0 * r.y) + r.z * 60.0);
    let tint = mix(vec3<f32>(0.75, 0.82, 1.0), vec3<f32>(1.0, 0.82, 0.72), r.y);
    return tint * b * twinkle;
}

// The galaxy along `g` (already turned with the night): stars everywhere,
// thicker along a band on a great circle, and the band's nebula in the
// palette's pink, violet and teal, with dark dust across it.
fn galaxy(g: vec3<f32>, t: f32) -> vec3<f32> {
    let pole = normalize(vec3<f32>(0.35, 0.75, 0.55));
    let b = dot(g, pole);
    let core = exp(-b * b * 22.0);
    let wide = exp(-b * b * 4.0);
    let n1 = fbm(g * 2.6);
    let n2 = fbm(g * 5.3 + vec3<f32>(11.0, 3.0, 7.0));
    let dust = smoothstep(0.52, 0.72, fbm(g * 7.5 + vec3<f32>(5.0, 1.0, 9.0)));
    var col = VIOLET * wide * 0.18
        + mix(VIOLET, PINK, smoothstep(0.35, 0.75, n1)) * core * (0.25 + 0.9 * n1)
        + TEAL * core * smoothstep(0.5, 0.8, n2) * 0.4;
    col = col * (1.0 - dust * 0.85 * core);
    col = col + stars(g, 160.0, 0.18 + 0.5 * core, 0.16, t) * 0.8;
    col = col + stars(g, 55.0, 0.08, 0.07, t * 0.7) * 1.6;
    col = col + stars(g, 420.0, 0.05 + 0.6 * core, 0.22, t * 1.3) * 0.35;
    return col;
}

// ---- bodies ---------------------------------------------------------------

// Where `dir` lands on a disc at `centre` of angular radius `r`: its x, y
// across the disc (radius 1 at the limb, and further out for rings), and a
// frame to turn them back into directions.
struct Disc {
    p: vec2<f32>,
    rho: f32,
    t1: vec3<f32>,
    t2: vec3<f32>,
};

fn disc(dir: vec3<f32>, centre: vec3<f32>, r: f32) -> Disc {
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(centre.z) > 0.95);
    let t1 = normalize(cross(up, centre));
    let t2 = cross(centre, t1);
    let p = vec2<f32>(dot(dir, t1), dot(dir, t2)) / sin(r);
    var d: Disc;
    d.p = p;
    d.rho = length(p);
    d.t1 = t1;
    d.t2 = t2;
    return d;
}

// A sphere's surface normal at disc point `d`, facing us.
fn sphere_normal(d: Disc, centre: vec3<f32>) -> vec3<f32> {
    let nz = sqrt(max(1.0 - d.rho * d.rho, 0.0));
    return normalize(d.t1 * d.p.x + d.t2 * d.p.y - centre * nz);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far = sky_u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w);
    let sun = sky_u.sun.xyz;
    let night = sky_u.zenith.w;
    let t = sky_u.clouds.y;
    let h = dir.z;

    var air: Air;
    air.zenith = sky_u.zenith.rgb;
    air.horizon = sky_u.horizon.rgb;
    air.sun_dir = sun;
    air.sun_colour = sky_u.sun_colour.rgb;
    var col = sky_air(dir, air);

    // The galaxy, dimmed through the thick air near the horizon.
    let through = smoothstep(-0.02, 0.35, h);
    let g = (sky_u.sky_rot * vec4<f32>(dir, 0.0)).xyz;
    col = col + galaxy(g, t) * sky_u.horizon.w * through;

    // By day the bright air washes bodies out a little.
    let seen = mix(0.6, 1.0, night);

    // The ringed planet, low on its horizon, lit by the sun.
    let gd = disc(dir, sky_u.giant.xyz, sky_u.giant.w);
    if (dot(dir, sky_u.giant.xyz) > 0.0 && gd.rho < 2.6) {
        let tilt = 0.38;
        let q = vec2<f32>(gd.p.x * cos(tilt) - gd.p.y * sin(tilt), gd.p.x * sin(tilt) + gd.p.y * cos(tilt));
        // Its rings: a thin ellipse round it, banded, passing in front of
        // its lower half and behind its upper.
        let rr = length(vec2<f32>(q.x, q.y / 0.2));
        let ringed = smoothstep(1.35, 1.42, rr) * (1.0 - smoothstep(2.25, 2.35, rr));
        let bands = 0.55 + 0.45 * sin(rr * 38.0) * sin(rr * 9.0 + 1.3);
        let ring_col = mix(vec3<f32>(0.7, 0.55, 0.62), vec3<f32>(0.95, 0.8, 0.7), bands);
        let ring_lit = 0.35 + 0.65 * clamp(sun.z * 3.0 + 0.3, 0.0, 1.0);
        let ring_a = ringed * (0.35 + 0.5 * bands) * seen;
        if (gd.rho < 1.0) {
            let n = sphere_normal(gd, sky_u.giant.xyz);
            let lit = max(dot(n, sun), 0.0) * 0.9 + 0.04;
            let v = q.y + fbm(vec3<f32>(q * 3.0, 1.0)) * 0.18;
            let stripes = 0.5 + 0.5 * sin(v * 13.0);
            let body = mix(vec3<f32>(0.42, 0.22, 0.55), vec3<f32>(0.95, 0.55, 0.45), stripes) * lit;
            let edge = smoothstep(1.0, 0.985, gd.rho);
            col = mix(col, body, edge * seen);
            // The rings' shadow across it.
            let shade = smoothstep(0.03, 0.0, abs(q.y + 0.12)) * 0.5;
            col = col * (1.0 - shade * edge);
            if (q.y < 0.0) {
                col = mix(col, ring_col * ring_lit, ring_a);
            }
        } else {
            col = mix(col, ring_col * ring_lit, ring_a);
        }
    }

    // The moon: phased by the sun, cratered, a faint glow of shine on its
    // dark side, and a halo at night.
    let md = disc(dir, sky_u.moon.xyz, sky_u.moon_colour.w);
    if (dot(dir, sky_u.moon.xyz) > 0.0 && md.rho < 1.0) {
        let n = sphere_normal(md, sky_u.moon.xyz);
        let lit = max(dot(n, sun), 0.0);
        let craters = 0.65 + 0.35 * smoothstep(0.3, 0.7, fbm(n * 5.0 + vec3<f32>(2.0)));
        let face = sky_u.moon_colour.rgb * (lit * sky_u.moon.w * craters + 0.025);
        col = mix(col, face, smoothstep(1.0, 0.97, md.rho) * seen);
    }
    let toward_moon = max(dot(dir, sky_u.moon.xyz), 0.0);
    col = col + sky_u.moon_colour.rgb * pow(toward_moon, 600.0) * 0.35 * night * sky_u.moon.w;

    // The sun's disc.
    let ds = dot(dir, sun);
    col = col + sky_u.sun_colour.rgb * sky_u.sun.w * smoothstep(0.99985, 0.99992, ds);

    // Clouds: long wisps on a high layer, streaked along the wind, lit by
    // the sun on their sun side, thinning overhead and down at the horizon.
    let cover = sky_u.clouds.x;
    if (h > 0.01 && cover > 0.0) {
        let wind = normalize(sky_u.clouds.zw + vec2<f32>(1e-4, 0.0));
        let plane = dir.xy / h;
        let along = dot(plane, wind);
        let across = dot(plane, vec2<f32>(-wind.y, wind.x));
        let c = vec3<f32>(along * 0.22 - t * 0.02, across * 1.6, t * 0.004);
        let n = fbm(c);
        let a = smoothstep(1.0 - cover * 0.7, 1.15 - cover * 0.7, n)
            * smoothstep(0.01, 0.12, h) * (1.0 - 0.6 * smoothstep(0.5, 1.0, h));
        let sunward = pow(max(dot(dir, sun), 0.0), 3.0);
        let day = 1.0 - night;
        let cloud = air.horizon * (0.9 + 0.5 * day) + air.sun_colour * (0.08 + 0.45 * sunward);
        col = mix(col, cloud * (0.3 + 0.7 * day), a * 0.85);
    }

    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
