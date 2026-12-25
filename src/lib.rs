//! A 2D game engine: ECS, fixed-timestep loop, wgpu renderer, netcode
//! primitives.
//!
//! # Client and headless builds
//!
//! The `client` feature (on by default) carries everything that needs a
//! GPU: the renderer's GPU-facing pieces (batching, cameras, the 3D
//! pipeline), `fx`, and bitmap text. The `window` feature (also on by
//! default, and layered on top of `client`) adds everything that also needs
//! an actual OS window: winit itself, the windowed half of the renderer
//! (`Renderer`/`GpuContext`), the immediate-mode UI, and the winit event
//! loop behind `run`. A build that wants the GPU but not a window — the
//! `character` feature's `CharacterGpu`, which draws into whatever device
//! and target it is handed, is the example — turns `window` off without
//! losing `client`:
//!
//! ```toml
//! void_engine = { version = "0.1", default-features = false, features = ["character"] }
//! ```
//!
//! A dedicated server turns both off:
//!
//! ```toml
//! void_engine = { version = "0.1", default-features = false }
//! ```
//!
//! and drives the simulation with `run_headless` instead. What survives is
//! the whole simulation surface — [`World`], `collision`, `pathfind`,
//! `terrain`, `physics`, `time`, `rng`, `sector`, `tilegrid` and (with the
//! `net` feature) `net`. Game logic written against [`App`] compiles into
//! both; only `ClientApp` needs the GPU, and only `run` needs a window.

/// A read-only operator status page over HTTP — the `admin` feature.
///
/// Surfaces the ledger audits, the reservation backlog and the loop's own
/// tick health, none of which had a caller before it existed. Binds
/// nothing unless a game calls `admin::serve`.
#[cfg(feature = "admin")]
pub mod admin;
/// Point-to-point walking for a 3D agent: grid pathfinding across a floor
/// plane, and the steering that turns the next waypoint into a force on
/// an ordinary dynamic rigid body.
///
/// Not `client`-gated, for the reason [`pick3d`] is not: a dedicated
/// server walks its NPCs with exactly this code, and AI that only exists
/// while someone is looking at it is not AI.
pub mod ai3d;
pub mod app;
/// The headless fixed-tick driver. Available in every build.
pub mod app_headless;
#[cfg(feature = "audio")]
pub mod audio;
/// Steering around obstacles: which way an agent should actually go,
/// given where it wants to go and what is in the way.
///
/// Dimension-free and mover-agnostic, because the engine's two movers
/// work in opposite ways — [`walk`] moves a position, [`ai3d`] applies a
/// force — and neither can use the other's code. What they share is the
/// decision, so the decision is what lives here.
///
/// The planning half of the same job is [`pathfind`]. Most agents want
/// both; the module docs say why.
pub mod avoid;
/// One skinned VR character on a small VRAM budget — client-only.
#[cfg(feature = "character")]
pub mod character;
pub mod collision;
pub mod components;
pub mod ecs;
/// Visual effects drawn into a `Batch` — client-only.
#[cfg(feature = "client")]
pub mod fx;
pub mod input;
pub mod log;
pub mod math;
#[cfg(feature = "net")]
pub mod net;
pub mod pathfind;
pub mod perf;
/// Saving and loading a `World` — component name registry, snapshots,
/// checkpoints. Off by default; a game that never saves carries none of it.
#[cfg(feature = "persist")]
pub mod persist;
pub mod physics;
/// Rigid-body dynamics for the 3D path: gravity, contact resolution,
/// friction, restitution and sleeping.
///
/// Separate from [`physics`], which is a bare integrator for both
/// dimensions. This is the collision *response* the engine has never had
/// — `collision`'s docs say it hands back a pair list and leaves
/// resolution to the caller, and for 2D that stays true.
pub mod physics3d;
/// Turning a screen pixel into "what did the player click on" — ray
/// unprojection and raycasting against the 3D grid.
///
/// Not `client`-gated: a server validating a client's claimed hit runs
/// exactly the same cast, and that is the half that must not be trusted
/// to the client.
pub mod pick3d;
pub mod render_math;
/// wgpu renderer — client-only.
#[cfg(feature = "client")]
pub mod renderer;
pub mod rng;
pub mod sector;
/// Bitmap text, drawn into a `Batch` — client-only.
#[cfg(feature = "client")]
pub mod text;
pub mod terrain;
pub mod tile_collide;
pub mod tilegrid;
pub mod time;
/// Immediate-mode UI widgets, drawn into a `Batch` — client-only, and needs
/// a window (it takes key/mouse input as winit types directly; see the
/// `window` feature).
#[cfg(all(feature = "client", feature = "window"))]
pub mod ui;
/// A slim, 2D-only renderer for tool/HUD-style apps: one wgpu pass, SDF
/// primitives, TrueType text via a glyph atlas, RGBA/SVG textures, and
/// unified mouse+touch pointer events — no ECS, no fixed-timestep loop,
/// redraws only on demand. Client-only; see `docs/specs/01-ui2d.md`.
///
/// Separate from `crate::ui` (the `Batch`-drawn immediate-mode widgets
/// used by the fixed-timestep game loop) rather than layered on it — that
/// module's widgets assume `fx`'s batch renderer and `App`'s ~62Hz poll,
/// both of which this exists specifically to not need.
#[cfg(feature = "ui2d")]
pub mod ui2d;
pub mod util;
/// Blocky voxel volumes: the rock under a heightfield, which can hold a
/// tunnel where a heightfield cannot.
///
/// Not `client`-gated, for the reason [`terrain`] is not: a server has to
/// know where the rock is as much as a client has to draw it. The drawing
/// half is `Mesh3D::push_voxel_chunk`, behind `render3d`.
pub mod voxel;
pub mod walk;
pub mod world;
/// OpenXR session rendering through wgpu (Vulkan) — client-only.
#[cfg(feature = "xr")]
pub mod xr;

pub use app::{App, SimCtx};
pub use app_headless::{Exit, HeadlessConfig, TickHealth, run_headless, run_headless_with};
#[cfg(all(feature = "client", feature = "window"))]
pub use app::{ClientApp, run};
pub use ecs::{EntityId, World};
pub use input::InputState;
pub use perf::PerfSnapshot;
#[cfg(all(feature = "client", feature = "window"))]
pub use renderer::Renderer;
pub use math::*;
