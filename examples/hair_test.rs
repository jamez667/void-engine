//! Headless hair test: steps a character's strand hair on the GPU with no window, her head
//! looking ahead, down (as at a laptop) and over each shoulder in turn, and writes the hair and
//! its body colliders four times a second as text (`s <half> <mat4>` per collider, `p x y z
//! parent style` per particle) for plotting. Also prints, per dump, how many particles sit inside
//! each collider by more than 3% of its radius. Her skin from the shoulders up goes in too
//! (`b x y z`), skinned that frame, to see how the colliders fit her, and her skin mesh is used as
//! a collider of its own: each dump counts the particles more than 5 mm under it.
//!
//! cargo run --release --example hair_test --features character -- <her.vchar> <out dir> [secs]
use std::collections::HashMap;
use std::fmt::Write;
use std::path::PathBuf;

use glam::{Mat4, Vec3};
use void_engine::character::gpu::{CharacterGpu, Lighting};
use void_engine::character::format::{VChar, MAT_SKIN};
use void_engine::character::Character;

/// The hair style she wears.
const WORN: &str = "MediumNoBangs";
/// Skin lookup cells, metres: a particle's nearest skin is searched in its own and the 26 around.
const CELL: f32 = 0.03;
fn cell(p: Vec3) -> (i32, i32, i32) { ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32, (p.z / CELL).floor() as i32) }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(asset), Some(out)) = (args.first(), args.get(1)) else {
        eprintln!("usage: hair_test <her.vchar> <out dir> [secs]");
        std::process::exit(2);
    };
    let secs: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16.0);
    std::fs::create_dir_all(out).expect("out dir");
    let data = VChar::load(&PathBuf::from(asset)).expect("load vchar");
    let mut her = Character::new(&data);
    her.play(None);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("no Vulkan adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("hair_test"),
            required_features: CharacterGpu::required_features(&data),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        },
        None,
    ))
    .expect("device");
    let mut gpu = CharacterGpu::new(&device, &queue, &data, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    let dt = 1.0 / 60.0;
    gpu.hair_dt = Some(dt);

    // Where she looks, model space (she faces +Z), each held 2.5 s.
    let looks = [Vec3::new(0.0, 1.5, 2.0), Vec3::new(0.0, 0.9, 0.45), Vec3::new(1.6, 1.3, 0.6), Vec3::new(-1.6, 1.3, 0.6), Vec3::new(0.0, 0.8, 0.35), Vec3::new(0.0, 1.6, 2.0)];
    let frames = (secs / dt) as u32;
    let mut skin_v = vec![false; data.positions.len()];
    for s in &data.submeshes {
        if data.materials[s.material as usize].flags & MAT_SKIN != 0 {
            for &v in &data.indices[s.first as usize..(s.first + s.count) as usize] { skin_v[v as usize] = true; }
        }
    }
    let skin_tris: Vec<u32> = data.submeshes.iter().filter(|s| data.materials[s.material as usize].flags & MAT_SKIN != 0)
        .flat_map(|s| data.indices[s.first as usize..(s.first + s.count) as usize].iter().copied()).collect();
    let mut dump = 0;
    for f in 0..frames {
        let t = f as f32 * dt;
        her.look_at = Some(her.model.transform_point3(looks[(t / 2.5) as usize % looks.len()]));
        her.update(dt);
        let model = her.model;
        let skin = her.skin().to_vec();
        gpu.upload(&queue, &skin, model, &Lighting::default(), &[(Mat4::IDENTITY, Vec3::ZERO)]);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hair_test") });
        gpu.encode_morphs(&queue, &mut enc, &her.morph_weights);
        queue.submit([enc.finish()]);
        if f % 15 != 14 { continue; }
        let Some(h) = gpu.hair.snapshot(&device, &queue) else { eprintln!("no hair on this character"); return };
        let mut text = String::new();
        for (m, half) in &h.shapes {
            let _ = writeln!(text, "s {half} {}", m.to_cols_array().map(|v| v.to_string()).join(" "));
        }
        // Her skin, skinned on the CPU this frame, with its normals: written from the shoulders
        // up (`b x y z`, every other vertex) to see how the colliders sit in her, and used as a
        // collider itself to count hair that's gone into her.
        let at: Vec<Vec3> = data.vertices.iter().enumerate().map(|(v, pv)| {
            if !skin_v[v] { return Vec3::ZERO; }
            let p = Vec3::from(data.positions[v]);
            let mut w = Vec3::ZERO;
            for (j, wt) in pv.joints.iter().zip(pv.weights) {
                if wt > 0 { w += skin[*j as usize].transform_point3(p) * (wt as f32 / 255.0); }
            }
            model.transform_point3(w)
        }).collect();
        let mut normal = vec![Vec3::ZERO; at.len()];
        for t in skin_tris.chunks(3) {
            let (a, b, c) = (at[t[0] as usize], at[t[1] as usize], at[t[2] as usize]);
            let n = (b - a).cross(c - a);
            for &v in t { normal[v as usize] += n; }
        }
        let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for v in (0..at.len()).filter(|v| skin_v[*v] && at[*v].y > 0.9) {
            grid.entry(cell(at[v])).or_default().push(v);
            if v % 2 == 0 && at[v].y > 1.05 { let _ = writeln!(text, "b {} {} {}", at[v].x, at[v].y, at[v].z); }
        }
        let mut inside = vec![0u32; h.shapes.len()];
        // Particles under her skin by more than 5 mm (all styles, the worn one), and the deepest.
        let (mut in_skin, mut in_worn, mut deepest) = (0u32, 0u32, 0f32);
        let mut under = String::new();
        for ((p, par), st) in h.points.iter().zip(&h.parents).zip(&h.styles) {
            let par = if *par == u32::MAX { -1 } else { *par as i64 };
            let _ = writeln!(text, "p {} {} {} {par} {}", p.x, p.y, p.z, st.replace(' ', "_"));
            if par < 0 { continue; }
            let (cx, cy, cz) = cell(*p);
            let near = (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| (cx + x, cy + y, cz + z))))
                .filter_map(|k| grid.get(&k)).flatten()
                .min_by(|a, b| at[**a].distance_squared(*p).total_cmp(&at[**b].distance_squared(*p)));
            if let Some(&v) = near {
                let depth = -(*p - at[v]).dot(normal[v].normalize_or_zero());
                if depth > 0.005 {
                    in_skin += 1;
                    let _ = writeln!(under, "u {} {} {} {depth} {}", p.x, p.y, p.z, st.replace(' ', "_"));
                    if st.contains(WORN) { in_worn += 1; }
                    deepest = deepest.max(depth);
                }
            }
            for (k, (m, half)) in h.shapes.iter().enumerate() {
                let u = m.inverse().transform_point3(*p);
                let mid = Vec3::new(u.x.clamp(-half, *half), 0.0, 0.0);
                if (u - mid).length() < 0.97 { inside[k] += 1; }
            }
        }
        text += &under;
        std::fs::write(format!("{out}/h{dump:04}.txt"), text).expect("write dump");
        println!("t={t:5.2} inside per collider {inside:?}  under her skin: {in_skin} ({in_worn} {WORN}), deepest {:.1} cm", deepest * 100.0);
        dump += 1;
    }
}
