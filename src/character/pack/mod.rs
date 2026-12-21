//! Blender export -> `.vchar`.
//!
//! The exporter (memosy.ai-vr `blender/vchar_export.py`) writes plain float
//! arrays and texture paths; everything that decides the GPU layout happens
//! here: normal/UV/weight quantisation, texture resizing to each material's
//! budget, mips, and BC7/BC5 encoding.

mod cache;
mod manifest;
mod texture;

pub use cache::roughness_textures;
pub use manifest::{pack, pack_cached};
pub use texture::{islands, repad, roughness_texture, RoughSpec, UvTri};

fn err(m: impl Into<String>) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::InvalidData, m.into()) }
