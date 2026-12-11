//! Headless hair test: steps a character's strand hair on the GPU with no window, her head
//! looking ahead, down (as at a laptop) and over each shoulder in turn, and writes the hair and
//! its body colliders four times a second as text (`s <half> <mat4>` per collider, `p x y z
//! parent style` per particle) for plotting. Also prints, per dump, how many particles sit inside
//! each collider by more than 3% of its radius.
//!
//! cargo run --release --example hair_test --features character -- <her.vchar> <out dir> [secs]
use std::fmt::Write;
use std::path::PathBuf;

use glam::{Mat4, Vec3};
use void_engine::character::gpu::{CharacterGpu, Lighting};
use void_engine::character::format::VChar;
use void_engine::character::Character;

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
            required_features: CharacterGpu::required_features(),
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
        let mut inside = vec![0u32; h.shapes.len()];
        for ((p, par), st) in h.points.iter().zip(&h.parents).zip(&h.styles) {
            let par = if *par == u32::MAX { -1 } else { *par as i64 };
            let _ = writeln!(text, "p {} {} {} {par} {}", p.x, p.y, p.z, st.replace(' ', "_"));
            if par < 0 { continue; }
            for (k, (m, half)) in h.shapes.iter().enumerate() {
                let u = m.inverse().transform_point3(*p);
                let mid = Vec3::new(u.x.clamp(-half, *half), 0.0, 0.0);
                if (u - mid).length() < 0.97 { inside[k] += 1; }
            }
        }
        std::fs::write(format!("{out}/h{dump:04}.txt"), text).expect("write dump");
        println!("t={t:5.2} inside per collider {inside:?}");
        dump += 1;
    }
}
