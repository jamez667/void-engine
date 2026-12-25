//! A slim, 2D-only renderer for tool/HUD-style apps: one `wgpu` render
//! pass, anti-aliased SDF primitives, TrueType text through a glyph
//! atlas, RGBA/SVG textures, and unified mouse+touch pointer events. No
//! ECS, no fixed-timestep loop — see `docs/specs/01-ui2d.md` for the
//! full rationale and `crate::ui2d::window::Ui2dApp` for the on-demand
//! redraw contract the `window` feature's event loop runs apps under.
//!
//! # Layout
//!
//! - [`crate::ui2d::shapes`] — the one GPU instance struct every
//!   primitive compiles down to.
//! - [`crate::ui2d::canvas`] — the immediate-mode draw list
//!   ([`crate::ui2d::canvas::Canvas`]) apps build each frame.
//! - [`crate::ui2d::atlas`] — the shelf packer backing the shared
//!   glyph/icon texture.
//! - [`crate::ui2d::text`] — TrueType rasterisation and layout
//!   ([`crate::ui2d::text::TextSystem`]).
//! - [`crate::ui2d::svg`] — SVG icon and art rasterisation
//!   ([`crate::ui2d::svg::IconSystem`], [`crate::ui2d::svg::rasterize_rgba`]).
//! - [`crate::ui2d::texture`] — the camera-feed texture array
//!   ([`crate::ui2d::texture::FeedArray`]).
//! - [`crate::ui2d::pointer`] — unified mouse/touch
//!   [`crate::ui2d::pointer::PointerEvent`]s.
//! - `crate::ui2d::renderer` — the pipeline and draw call
//!   (`crate::ui2d::renderer::Renderer`).
//! - `crate::ui2d::window` — the winit integration and on-demand event
//!   loop, behind the `window` feature on top of `ui2d`.
//! - `crate::ui2d::offscreen` — a headless run loop that opens no
//!   window at all, for bench/screenshot tooling; also behind `window`
//!   (see that module's doc comment for why).
//! - `render_thread` (private) — the dedicated thread both `window` and
//!   `offscreen` spawn to own tick/render/present with late-latched input
//!   (Phase 2, P1-B; `docs/specs/03-ui2d-performance.md`).
//!
//! # Example
//!
//! ```no_run
//! use void_engine::ui2d::canvas::{Canvas, Color, Radii};
//! use glam::Vec2;
//!
//! let mut canvas = Canvas::new(Vec2::new(1920.0, 1080.0));
//! canvas.rounded_rect(Vec2::new(100.0, 100.0), Vec2::new(200.0, 80.0), Radii::all(12.0), Color::hex("#1b1f24"));
//! ```

pub mod atlas;
pub mod canvas;
pub mod pointer;

/// The one backend `ui2d`'s window/offscreen run loops ask [`crate::
/// renderer::context::GpuContext::new_with_backends`]/[`crate::renderer::
/// context::GpuContext::new_headless_with_backends`] to probe, instead of
/// [`wgpu::Backends::all()`] — see `docs/specs/03-ui2d-performance.md` P3/
/// P4. A `ui2d` app targets exactly one platform's native backend (DX12 on
/// Windows, Vulkan elsewhere — notably the Jetson target), so probing the
/// rest (Vulkan+GL on Windows, say) only adds adapter-enumeration cost and
/// idle driver-loader RSS with no fallback ever actually used. `GpuContext`
/// itself keeps defaulting to `all()` for its other, non-`ui2d` consumers
/// (the engine's game renderer), who may run on hardware where that
/// fallback matters.
#[cfg(feature = "window")]
pub(crate) fn preferred_backends() -> wgpu::Backends {
    if cfg!(windows) { wgpu::Backends::DX12 } else { wgpu::Backends::VULKAN }
}
/// The pipeline and the one draw call. Needs `window`, not just `ui2d`/
/// `client`: it builds on [`crate::renderer::context::GpuContext`], which
/// — like the engine's other `Renderer` — lives under the `window`
/// feature gate (even though [`crate::renderer::context::GpuContext::
/// new_headless`] stands up a device/queue with no window at all, for
/// `crate::ui2d::offscreen`), so a build with `client` but not `window`
/// (the Android `character` path's shape) has no `GpuContext` for this to
/// hold.
#[cfg(feature = "window")]
pub mod renderer;
pub mod shapes;
pub mod svg;
pub mod text;
pub mod texture;
/// winit integration and the on-demand event loop. Feature `window`.
#[cfg(feature = "window")]
pub mod window;
/// A headless run loop with no winit `EventLoop` and no window — the
/// `window`-feature gate is only because it reuses [`crate::ui2d::
/// renderer::Renderer`] and [`crate::renderer::context::GpuContext`],
/// both gated there for unrelated reasons (see `renderer`'s doc comment
/// above); nothing in this module ever imports winit.
#[cfg(feature = "window")]
pub mod offscreen;
/// The render thread `window` and `offscreen` both spawn. Not part of the
/// public API — `RenderThreadMsg`/`drive` are implementation detail shared
/// between those two modules only.
#[cfg(feature = "window")]
mod render_thread;

pub use canvas::{Canvas, Color, Radii};
pub use pointer::{PointerEvent, PointerPhase};
#[cfg(feature = "window")]
pub use renderer::Renderer;
pub use text::{FontId, TextSystem};
pub use svg::IconSystem;
pub use texture::FeedArray;
#[cfg(feature = "window")]
pub use window::{Ui2dApp, run};
#[cfg(feature = "window")]
pub use offscreen::run_offscreen;
