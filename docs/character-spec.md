# Character + XR spec

One skinned VR character with a small VRAM budget. It shares the GPU with a local LLM, so every byte counts.
There are two client-only features:

- `character`: the `.vchar` format, CPU pose and morph state, and the wgpu renderer.
- `xr`: an OpenXR session rendering through wgpu on Vulkan. It implies `character`.
- `character-pack` adds the offline packer (`examples/vchar_pack.rs`).

## Pipeline

```
Blender (.blend, Daz/MHX rig)
  └─ vchar_export.py   (memosy.ai-vr/blender)  -> manifest.json + data.bin
       └─ vchar_pack   (character-pack)         -> <name>.vchar
            └─ Character + CharacterGpu         (runtime)
```

- **Exporter:** writes plain float streams, bone rest matrices, morph deltas, baked clips (`idle`, `squat`) and
  texture paths. It converts z-up to y-up as (x, z, −y), so the character faces +Z with feet at y = 0.
- **Packer:** does everything that sets the GPU layout:
  - octahedral Snorm16 normals;
  - Unorm16 UVs, with the UDIM tile folded out, so the sampler repeats;
  - 4 × u16 joints and 4 × u8 weights;
  - power-of-two textures within each material's budget, a full mip chain, and BC7 sRGB base / BC5 normal
    encoding. Packed `_MRO` maps are never treated as normals.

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
