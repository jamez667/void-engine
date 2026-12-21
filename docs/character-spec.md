# Character + XR spec

One skinned VR character with a small VRAM budget. It shares the GPU with a local LLM, so every byte counts.
There are two client-only features:

- `character`: the `.vchar` format, CPU pose and morph state, and the wgpu renderer.
- `xr`: an OpenXR session rendering through wgpu on Vulkan. It implies `character`.
- `character-pack` adds the offline packer (`examples/vchar_pack.rs`).

See docs/character-pipeline.md for how a `.vchar` is actually built: the Blender extension and
the `void` CLI's export/pack/masks/rough stages.

## Pipeline

```
Blender (.blend, Daz/MHX rig)
  └─ tools/blender/void_engine (export)   -> manifest.json + data.bin
       └─ void char build (character-pack) -> <name>.vchar + tex/*.vtex   (docs/character-pipeline.md)
            └─ Character + CharacterGpu  (runtime), clips added from *.vclip
```

- **Exporter:** writes plain float streams, bone rest matrices, morph deltas and texture paths. Clips are
  baked separately to `.vclip` files (`void_engine.export.write_vclip`), so a mesh change doesn't re-bake them. It
  can still embed clips in the manifest. It converts z-up to y-up as (x, z, −y), so the character faces +Z with feet at y = 0.
- **Packer:** does everything that sets the GPU layout:
  - octahedral Snorm16 normals;
  - Unorm16 UVs, with the UDIM tile folded out, so the sampler repeats;
  - 4 × u16 joints and 4 × u8 weights;
  - power-of-two textures within each material's budget, a full mip chain, and BC7 sRGB base / BC5 normal
    encoding. Packed `_MRO` maps are never treated as normals.
  - Textures encode in parallel. The packer reuses the ones already in `tex/` beside its output
    (`pack_cached`) when a texture's dedupe key, source files (size and mtime), padded UV islands, encode flags
    and `PACK_TEX_VERSION` all match. The cache index is `tex/.cache/<key hash>`, holding the `.vtex` path.
- **Exporter contract** (`pack.rs`): `manifest.json` holds `streams` (`pos`, `nrm`, `uv`, `joints`, `weights`,
  as `[offset, bytes]` into `data.bin`), `submeshes` (`material`, `indices`), `materials` (`name`, `budget`,
  `mode`, `base`, `alpha`, `alpha_scale`, `normal`, `rough`, `color`), `bones` (`name`, `parent`, `rest`),
  `morphs` (`name`, `index`, `delta`) and an optional `clips` (`name`, `fps`, `frames`, `data`).

## Files

- **`.vchar`:** `VCHR`, then a version. Version 1 has no roughness maps. Version 2 holds the textures inline;
  `VChar::write` still writes it to a plain stream. Version 3 (`VChar::save`) lists them as paths relative to
  itself, `tex/<fnv64 of the file>.vtex`, and `VChar::load` reads them back in, so in memory every version is
  the same. A save writes only the `.vtex` files that aren't there yet and never deletes old ones.
- **`.vtex`** (`character::tex`): `VTEX`, u32 version 1, then a version 2 `.vchar`'s texture record:
  `[format, width, height]`, mip count, each mip length-prefixed.
- **`.vclip`** (`character::clip`): u32 header length, JSON `{name, fps, frames, bones[, speed]}`, then
  `frames × bones × 10` f32 (each bone's local translation xyz, rotation xyzw, scale xyz).
  `Character::add_clip_file` matches tracks to bones by name. A clip named `idle` or `squat` also becomes the
  idle loop or squat track. Load `idle` first, since other clips fill missing tracks from its first frame.
- `examples/vchar_split.rs` moves an older `.vchar`'s clips to `.vclip` files and its textures to `tex/`.

## Runtime (`character`)

### `Character` (CPU)
- Each update rebuilds the pose from rest: idle clip, then the squat clip sampled at `squat` depth (0..1; the
  first half of the clip). After the solve, the springs step.
- `squat_cycle: Some(period)` drives `squat` itself.
- **Spring bones** (`pectoral.L/R`) are simulated in world space, so moving `model` (a grab or a drop) makes them
  swing. Their deflection angle is clamped.
- **Morphs:** they are set by name.
  - Visemes are `v` followed by upper-case letters (`vAA`, `vM`, …).
  - `set_viseme` cross-fades to one viseme.
- `hip_height01()` is 1 standing and lower when squatting. It drives toy sync.

### `CharacterGpu`
- **Positions:** base → work copy, then one compute dispatch per active morph (|w| > 1e-3).
- **Shading:** skinned in the vertex shader from a storage bone array. Forward lit (key, fill, hemisphere, rim,
  wrapped diffuse on skin), then ACES tonemapping straight into the sRGB target. No HDR target and no post pass.
- **Passes:** opaque (cull back), then cutout (cull none, alpha-to-coverage when MSAA > 1).
- **Cameras:** up to `MAX_VIEWS` (4) camera slots, using dynamic offsets at a 256-byte stride. Slots 0/1 are the
  eyes; spare slots are free for spectator or snapshot cameras.
- **Needs** `Features::TEXTURE_COMPRESSION_BC`.
- **Budget:** the reference character (Memosy, 308 bones, 25 morphs) uses 48.7 MB of VRAM in total. Render
  targets are separate: per eye at 4× MSAA they cost about 2 × 16 B per pixel.

## XR (`xr`)

### Loader and devices
- **Loader:** `openxr_loader.dll` is loaded at runtime from `OPENXR_LOADER`, then PATH / the exe folder, then
  SteamVR's copy. This avoids the CMake static-loader build.
- **Interop:** the Vulkan instance and device are created *through* the runtime (`XR_KHR_vulkan_enable2`), with
  the extensions and features wgpu-hal would enable. They are then wrapped with `wgpu-hal`'s `from_raw` and
  `wgpu::Instance::from_hal`.
- **GPU choice:** the runtime picks the physical device the headset is attached to.
- **Ownership:** wgpu never destroys runtime-owned handles. The instance and swapchain images carry drop
  guards, and the device has `handle_is_owned = false`.

### Rendering
- **Swapchain:** one sRGB image with 2 array layers. Each eye renders into its layer view at the recommended
  size, with no multiview. The app's MSAA target resolves into the layer.
- **Projection:** off-axis, right-handed, depth 0..1. A test checks that it matches `perspective_rh`.
- **Frame loop:**
  1. `begin_frame` returns `Render(Frame)`, `Idle` or `Exit`.
  2. The app draws into `target(&frame, eye)` and submits.
  3. The app calls `end_frame(frame)`.
- **Hidden sessions:** `always_render` draws even when the runtime says the app isn't visible (headset off the
  face). Use it for tests and snapshots.

### Input
- Grip pose, grip, trigger, stick, stick click and primary/secondary per hand, in stage space.
- Bindings are suggested for Touch, Index, Vive and khr/simple. A profile whose paths the runtime rejects is
  skipped.

## Privacy
Head and controller poses exist only in memory for the current frame. They are never logged or stored.
