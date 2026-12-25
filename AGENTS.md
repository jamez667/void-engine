# void_engine

Homegrown 2D/3D game engine in Rust: wgpu renderer, ECS, input, fixed timestep loop. Extracted from void-claim; the `terrain` module came from idle-city-sim. No dependency on either game.

## ECS

Homegrown, not Bevy. Components = plain `Clone` structs in `TypeId`-keyed `HashMap<TypeId, Box<dyn Any>>` inside `World`. No `#[derive(Component)]` macro.

```rust
world.spawn() -> EntityId          // EntityId = u32 index + u32 generation
world.insert(id, component)
world.get::<T>(id) -> Option<&T>
world.iter::<T>()                  // all entities with T
world.iter2::<A, B>()              // entities with both A and B
world.despawn(id)
```

`iter`/`iter2`/`iter_mut` are lazy and allocation-free — keep them that way. They used to collect into a raw-pointer `Vec`; splitting the `alive`/`generations` borrow from the storage borrow removed the need (and all `unsafe` in the ECS), but the collect cost ~83% of query time, so don't reintroduce it.

## Renderer

wgpu-based. All draws via `Renderer::batch` (`Batch` struct). Accumulates verts, flushes once/frame.

Positions `[f32; 2]` at batch site (GPU req). World pos `DVec2`, cast to `Vec2` only after subtracting camera so values stay f32-safe.

**No sprite/image assets in the batch renderer** — solid-color and procedural shader materials only (`shader.wgsl`'s ~20-function procedural material system). The one exception is `character`/`character-pack`: a single packed, skinned character gets GPU-decoded BC7/BC5 textures from a Blender export (`docs/character-pipeline.md`); that pipeline doesn't reopen the door to sprites/PNGs for general game art.

3D (`render3d` feature) is additive *beside* 2D, never a widen-in-place: `Vertex3D`/`Camera3D` sit next to `Vertex`/`Camera2D`. Widening the existing types in place would move the buffer caps derived from `size_of::<Vertex>()` and break the ~408 `Batch` call sites across void-claim and mini-miner-2. See `docs/3d-spec.md`.

## Fixed timestep

`App::fixed_update` runs at a fixed rate over `SimCtx` (world + input + dt, no renderer). `ClientApp::render` runs every frame with an `alpha` interp factor.

Two drivers: `run()` (winit window, 60 Hz, needs `client`) and `run_headless()` (no window, 30 Hz default). Both share the accumulator, `can_advance` deferral/refund, and input-edge rules.

Tick rate is per-`Timestep` (`Timestep::with_hz`), not a global — read `dt` from `SimCtx`, never from the `FIXED_DT` constant, or logic breaks at non-60 Hz rates.

## Features

`client` (default) gates `wgpu` and every module needing it: `renderer`, `ui`, `fx`, `text`, plus `ClientApp`/`run`. `window` (default, implies `client`) adds winit — a consumer hosting its own surface with no event loop (e.g. the Android `character` build) takes `client` without `window`. `winit`'s `KeyCode`/`MouseButton` are used as plain data by `input`/`keybinds`, which stay compiled in every build (headless replay harness included) via `input::keycode_shim` when `window` is off. Headless builds (`default-features = false`) link no GPU stack — `cargo tree -e normal` must show no `wgpu`.

Other features: `audio` (rodio), `persist` (save/restore via bincode), `ledger`/`ledger-pg` (append-only value tracking, Postgres-backed), `admin` (operator status page), `net`/`replication` (QUIC transport + area-of-interest replication), `render3d` (3D path).

## RNG

`rng::Pcg32::range_i(lo, hi)` is **inclusive of `hi`** (unlike Rust's `lo..hi`). Use `range_i(0, n - 1)` to index — `range_i(0, len)` reads one past the end. This has shipped index-out-of-bounds bugs in consumer games before.

## Testing / CI

CI is GitHub Actions (`.github/workflows/ci.yml`; free, the repo is public). Woodpecker was used 2026-09 to 2026-12 and is gone — don't bring it back. The toolchain is pinned there (`RUST_TOOLCHAIN`) to the dev machine's `rustc --version`; bump both together. Feature axes (one parallel matrix job each): default, `net`, `--no-default-features` (headless), `persist`, `ledger`, `ledger-pg`, `admin`, `replication`, `render3d`, `ui2d`, `ui2d,window` — copy the exact invocation from `ci.yml` rather than reconstructing it (e.g. headless is `--no-default-features`, not a `headless` feature). `RUSTDOCFLAGS="-D warnings"` is a real gate too (intra-doc links), run per axis. No `cargo fmt --check` — the codebase is hand-aligned; rustfmt would rewrite it wholesale, so that's a deliberate separate change, not a CI gate.

In `//!` module docs and type-level docs, intra-doc links like ``[`foo`]`` do **not** resolve against items in the same file (rustdoc resolves module headers before those items are in scope). Qualify with `crate::path` from the start, inline or as a reference definition — this only fails under the `-D warnings` doc gate, so it surfaces late.

CI runners have no GPU: a test that needs a wgpu adapter must skip (return early) when `request_adapter` yields none, never `expect` one — `GpuContext::new_headless` panics without an adapter. Links into a feature-gated module (e.g. `ui2d`'s `window`-only half) or to a private item can't be intra-doc links from code compiled without it; write them as plain code spans.

`TODO.md` entries accrete status notes at the bottom over time without the header checkbox/summary being revised — read an entry end to end before trusting its header; the header is the half that's more likely to be stale.

## Consumers

Other repos depend on this engine via its git remote (`github.com/jamez667/void-engine`), not a path dependency — changes here only reach them after being pushed to `main` (then `cargo update -p void_engine` on their side):

- **void-claim** — hard client-server MMO, no offline mode (`crates/void_sim`, `crates/void_claim`, `crates/tilemap_editor`).
- **void-miner** (`../void-miner`) — single-player + co-op forklift/colony game. Currently has a local `[patch]` override to `../void-engine` while its terrain work lands; remove once that's merged upstream.
- **mini-miner-2** (`../mini-miner-2`) — single-player, pins to a specific `rev` rather than tracking `main`.
- **idle-city-sim** (`city` crate) — single-player, origin of the `terrain` module.

## Specs

- `docs/specs/` describes how the system is meant to work, and why. It is not a ticket list: a reader who has never seen the code should be able to predict the code from the spec.
- One file per subsystem, `NN-slug.md` (next free `NN`). Shape: `# NN — Title`, the status lines, `## Principle` (the one commitment the spec protects), then structure, then consequences. Name the paths/modules it governs.
- Every spec starts, under its title, with:
  ```
  Status: Planned | Partial | Done — what's built; what isn't yet
  Updated: YYYY-MM-DD
  ```
  For `Partial`, name the sections or items not built yet (e.g. `Partial — §1–3 built; §4 sync and §5 export not started`).
- Change the spec in the same commit as the code it governs, and update `Status` and `Updated`. A new subsystem needs a spec. When code and spec disagree, fix one of them; don't leave them apart.
- A spec over 40,000 characters splits into `docs/specs/<name>/NN-<slug>.md`, one file per `##` section, with `<name>.md` kept as an index linking each section. Move the text; don't rewrite it.

## File size

- Source files over 500 lines: consider splitting. Over 1000 lines: split before adding more. Lockfiles, generated and vendored code are exempt.

## Duplication

- Before writing a new function or type, search this repo (and sibling crates/packages) for one that already does the job; reuse or extend it.
- Before committing 40+ added lines, take a distinctive 3-word phrase from each new function/type, search the workspace for it, and merge any duplicate you find instead of shipping both.

## Keeping this file current

- When you're corrected about how this repo works, or hit a non-obvious gotcha, add a terse bullet here (or to the nearest nested AGENTS.md) in the same change.

## Git
- Solo project: commit straight to `main`, no feature branches.
