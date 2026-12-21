//! Per-texel roughness maps for a packed character, from `rough.json` (the Blender
//! extension's `rough` command: material name -> where its roughness comes from).

use std::collections::HashMap;
use std::path::Path;

use crate::character::format::VChar;
use crate::character::pack::{roughness_textures, RoughSpec};

/// Gives every material `json` names with an image source a BC4 roughness texture sized to
/// its base map (1024 without one), shared between materials with the same source. Maps
/// whose source hasn't changed are reused from `cache` (`tex/.cache`), the rest built in
/// parallel. Nothing else in `c` changes.
pub fn add_roughness(c: &mut VChar, json: &serde_json::Value, cache: Option<&Path>) -> std::io::Result<()> {
    let mut made: HashMap<String, i32> = HashMap::new();
    let mut specs = Vec::new();
    let (mut mapped, mut scalar, mut none) = (0, 0, 0);
    for i in 0..c.materials.len() {
        let name = c.materials[i].name.clone();
        let Some(spec) = RoughSpec::from_json(&json[name.as_str()]) else {
            if json[name.as_str()]["value"].is_number() { scalar += 1 } else { none += 1 }
            continue;
        };
        let budget = match c.materials[i].base_tex {
            t if t >= 0 => c.textures[t as usize].width.max(c.textures[t as usize].height),
            _ => 1024,
        };
        let key = format!("{}|{budget}", spec.key());
        let id = match made.get(&key) {
            Some(&id) => id,
            None => {
                let id = (c.textures.len() + specs.len()) as i32;
                println!("texture {id} from {} ({})", spec.image, spec.channel);
                specs.push((spec, budget));
                made.insert(key, id);
                id
            }
        };
        println!("  {name} -> {id}");
        c.materials[i].rough_tex = id;
        mapped += 1;
    }
    c.textures.extend(roughness_textures(specs, cache)?);
    println!("{mapped} materials with a roughness map ({} new textures), {scalar} scalar only, {none} none", made.len());
    Ok(())
}
