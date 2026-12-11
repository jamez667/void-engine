//! Add per-texel roughness maps to a `.vchar` without re-exporting it. `rough.json` is the
//! side output of memosy.ai-vr `blender/rough_export.py` (material name -> where its roughness
//! comes from). Every material it names with an image source gets a BC4 roughness texture sized
//! to its base map (shared between materials with the same source); everything else in the
//! file (meshes, bones, morphs, clips, the existing textures) is written back byte for byte,
//! and the file becomes version 2.
//!
//! ```text
//! cargo run --release --example vchar_rough --features character-pack -- <in.vchar> <rough.json> <out.vchar>
//! ```

use std::collections::HashMap;
use std::path::PathBuf;

use void_engine::character::format::VChar;
use void_engine::character::pack::{roughness_texture, RoughSpec};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        eprintln!("usage: vchar_rough <in.vchar> <rough.json> <out.vchar>");
        std::process::exit(2);
    }
    let mut c = VChar::load(&PathBuf::from(&args[0]))?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[1])?).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut made: HashMap<String, i32> = HashMap::new();
    let (mut mapped, mut scalar, mut none) = (0, 0, 0);
    for i in 0..c.materials.len() {
        let name = c.materials[i].name.clone();
        let Some(spec) = RoughSpec::from_json(&json[name.as_str()]) else {
            if json[name.as_str()]["value"].is_number() { scalar += 1 } else { none += 1 }
            continue;
        };
        // Sized like the base map, 1024 without one.
        let budget = match c.materials[i].base_tex {
            t if t >= 0 => c.textures[t as usize].width.max(c.textures[t as usize].height),
            _ => 1024,
        };
        let key = format!("{}|{budget}", spec.key());
        let id = match made.get(&key) {
            Some(&id) => id,
            None => {
                let t = roughness_texture(&spec, budget)?;
                println!("texture {} {}x{} from {} ({})", c.textures.len(), t.width, t.height, spec.image, spec.channel);
                c.textures.push(t);
                let id = c.textures.len() as i32 - 1;
                made.insert(key, id);
                id
            }
        };
        println!("  {name} -> {id}");
        c.materials[i].rough_tex = id;
        mapped += 1;
    }
    println!("{mapped} materials with a roughness map ({} new textures), {scalar} scalar only, {none} none", made.len());
    c.save(&PathBuf::from(&args[2]))
}
