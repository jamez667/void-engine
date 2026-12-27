//! The `ui2d` winit integration: window creation, unifying `Touch` and
//! mouse input into [`crate::ui2d::pointer::PointerEvent`], and an
//! on-demand event loop (`ControlFlow::Wait` — the winit thread only
//! reacts to real OS events, never polls). Needs the `window` feature in
//! addition to `ui2d`; see `src/app.rs` for why windowing is a separate
//! feature from the GPU client it sits on.
//!
//! Phase 2 (P1-B, `docs/specs/03-ui2d-performance.md`): tick/render/present
//! run on a dedicated render thread (`super::render_thread`), not here.
//! This module's only jobs are creating the window, forwarding input (with
//! a timestamp taken as early as possible, same as before) to that thread,
//! and reacting to close/resize — it never calls into `wgpu` and can never
//! be blocked by a GPU present, which is what used to delay noticing the
//! *next* input event while the current frame's present was still pending.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::Instant;
use glam::Vec2;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowAttributes, WindowId};

use super::canvas::Canvas;
use super::pointer::{MOUSE_POINTER_ID, PointerEvent, PointerPhase};
use super::render_thread::{self, RenderThreadMsg};
use super::renderer::Renderer;
use crate::renderer::context::GpuContext;

/// What a `ui2d` app implements to run under [`run`]. Unlike
/// [`crate::app::ClientApp`] there is no fixed timestep and no `World` —
/// a `ui2d` app owns whatever state it animates (e.g. a simulated
/// vehicle) itself and advances it by wall-clock `dt` in [`Ui2dApp::tick`].
///
/// `Send`: the whole app moves onto `super::render_thread`'s dedicated
/// thread once the window exists (Phase 2) — it's constructed here, on
/// whichever thread calls [`run`]/[`super::run_offscreen`], but never
/// touched by that thread again afterwards.
pub trait Ui2dApp: Send + 'static {
    /// One pointer (mouse or touch) event, already unified. Most apps hit-test
    /// against their own layout here and mutate their own state.
    fn pointer_event(&mut self, ev: PointerEvent);

    /// Advance animations by `dt` seconds and draw the current frame into
    /// `canvas`. Return `true` if another frame should be drawn
    /// immediately after this one (something is still animating) — `ui2d`
    /// keeps redrawing back-to-back while this is `true` and goes idle
    /// (no further redraw until the next input or resize) once it returns
    /// `false`.
    fn tick(&mut self, dt: f32, canvas: &mut Canvas, renderer: &mut Renderer) -> bool;

    fn resized(&mut self, _width: u32, _height: u32) {}
    fn window_title(&self) -> &'static str { "ui2d app" }
    /// Initial window size in physical pixels.
    fn window_size(&self) -> (u32, u32) { (1920, 1080) }

    /// Fixed outer-window position in physical screen pixels, or `None` to
    /// let the OS place the window. Pinning this (together with
    /// [`Ui2dApp::decorated`] returning `false`) makes the window's client
    /// area start at a known absolute screen position, which input-replay
    /// tooling (e.g. a bench harness driving real OS clicks) needs in order
    /// to translate an app's own content-space coordinates into screen
    /// coordinates it can click.
    fn window_position(&self) -> Option<(i32, i32)> { None }

    /// Whether the window should have OS decorations (title bar, borders).
    /// Defaults to `true`; an app pinning [`Ui2dApp::window_position`] for
    /// coordinate-accurate input replay will usually also want `false` here,
    /// since decorations would otherwise offset the client area from the
    /// pinned outer position by an OS/theme-dependent amount.
    fn decorated(&self) -> bool { true }

    /// Called exactly once, right after the very first frame is presented,
    /// with the time elapsed since the `process_start` passed to [`run`].
    /// Cold-start instrumentation (M3 in `docs/specs/01-ui-bakeoff.md`) reads
    /// this rather than timing `resumed`/the first `tick` itself, since the
    /// expensive part — font/icon/feed uploads into a freshly created GPU
    /// context — happens lazily inside that first `tick`/`render`, not
    /// before it.
    fn after_first_present(&mut self, _elapsed: std::time::Duration) {}

    /// Called once, right after the GPU context (adapter/device request —
    /// the bulk of cold start's `GpuContext::new`/`new_headless` cost) is
    /// ready, with the time elapsed since `process_start`. M3 stage
    /// attribution alongside [`Ui2dApp::after_first_present`]'s total; see
    /// `docs/specs/03-ui2d-performance.md` P4.
    fn stage_gpu_ready(&mut self, _elapsed: std::time::Duration) {}

    /// Called once, right after [`Renderer::new`] (pipeline/shader build +
    /// atlas/feed texture setup) returns, with the time elapsed since
    /// `process_start`.
    fn stage_renderer_ready(&mut self, _elapsed: std::time::Duration) {}

    /// Called once per redraw, right after `tick` + `render` return, with
    /// how long that took (CPU tick + CPU record + any GPU-completion wait
    /// inside `render`). Unlike the frame *interval* — which under Fifo/the
    /// offscreen simulated vblank grid reflects display cadence, not CPU
    /// cost, once a frame finishes well inside one period — this is the
    /// per-frame work time the plan's P2 asks to shrink and keep visible
    /// even offscreen. Default no-op.
    fn frame_work(&mut self, _dur: std::time::Duration) {}

    /// Checked once per frame, right after `render`. Returning `true` closes
    /// the window and returns from [`run`] — for a one-shot mode (e.g.
    /// `--screenshot`/`--bench`) that drives a fixed number of frames through
    /// `tick` and then needs the process to exit cleanly rather than sit in
    /// the on-demand event loop forever.
    fn should_exit(&self) -> bool { false }

    /// Whether the window takes keyboard focus when it opens. A bench run
    /// that feeds itself [`Ui2dApp::scripted_input`] returns `false`, so it
    /// can run while someone keeps using the machine.
    fn takes_focus(&self) -> bool { true }

    /// Scripted pointer input (e.g. a latency bench): every event due at or
    /// before `now`, plus when the next one falls due. Each event is
    /// delivered exactly like real input (`pointer_event`, then an immediate
    /// redraw), so its latency covers the same path without moving the OS
    /// cursor. Polled directly by `super::render_thread` on its own
    /// thread — this is an application-level test-harness hook, not an OS
    /// input conduit, so it never goes through the input channel the render
    /// thread otherwise reads (see that module's doc comment).
    fn scripted_input(&mut self, _now: Instant) -> (Vec<PointerEvent>, Option<Instant>) { (Vec::new(), None) }

    /// Asked when an idle wait ends at a [`Ui2dApp::scripted_input`]
    /// deadline with no other message: `false` skips the frame and goes
    /// back to waiting. Lets that deadline serve as a cheap poll of outside
    /// state (redraw only when it changed) rather than a frame every time.
    fn wants_frame(&mut self) -> bool { true }
}

/// Woken on the winit thread when the render thread decides to exit on its
/// own (`Ui2dApp::should_exit`, a one-shot `--bench`/`--screenshot` run) —
/// nothing else would otherwise tell the winit event loop to stop, since
/// that only happens today via a real `WindowEvent::CloseRequested`.
enum UserMsg {
    RenderThreadDone,
}

struct Handler<A: Ui2dApp> {
    /// Taken (moved onto the render thread) the first time `resumed` runs.
    app: Option<A>,
    window: Option<Arc<Window>>,
    render_tx: Option<mpsc::Sender<RenderThreadMsg>>,
    render_thread: Option<std::thread::JoinHandle<()>>,
    feed_dims: (u32, u32, u32),
    /// The mouse position last reported by `CursorMoved`. Tracked here
    /// because winit's `MouseInput` event carries no position of its own,
    /// and `PointerEvent` needs one for a Down/Up.
    cursor_pos: Vec2,
    process_start: Instant,
    proxy: EventLoopProxy<UserMsg>,
}

impl<A: Ui2dApp> Handler<A> {
    fn new(app: A, feed_dims: (u32, u32, u32), process_start: Instant, proxy: EventLoopProxy<UserMsg>) -> Self {
        Handler {
            app: Some(app), window: None, render_tx: None, render_thread: None, feed_dims,
            cursor_pos: Vec2::ZERO, process_start, proxy,
        }
    }

    /// Send `msg` to the render thread, dropping it quietly if that thread
    /// has already exited (e.g. a `--bench`/`--screenshot` run finishing on
    /// its own right as a stray input event was in flight).
    fn send(&self, msg: RenderThreadMsg) {
        if let Some(tx) = &self.render_tx { let _ = tx.send(msg); }
    }

    /// `WindowEvent::CloseRequested`, or the render thread finishing on its
    /// own: ask the render thread to stop (a no-op if it already has) and
    /// join it before exiting the event loop, so the window never outlives
    /// the `GpuContext`/`Renderer` using it.
    fn shut_down(&mut self, event_loop: &ActiveEventLoop) {
        self.send(RenderThreadMsg::Shutdown);
        if let Some(handle) = self.render_thread.take() { let _ = handle.join(); }
        event_loop.exit();
    }
}

impl<A: Ui2dApp> ApplicationHandler<UserMsg> for Handler<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() { return; }
        let Some(app) = self.app.take() else { return };
        let (w, h) = app.window_size();
        let mut attrs = WindowAttributes::default()
            .with_title(app.window_title())
            .with_inner_size(winit::dpi::PhysicalSize::new(w, h))
            .with_decorations(app.decorated())
            .with_active(app.takes_focus());
        if let Some((x, y)) = app.window_position() {
            attrs = attrs.with_position(winit::dpi::PhysicalPosition::new(x, y));
        }
        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        self.window = Some(window.clone());

        // The surface is created here, on the event-loop thread: on Windows
        // winit only hands out the window's raw handle on the thread that
        // owns the window (`CreateSurfaceError { RawHandle(Unavailable) }`
        // otherwise). The finished `GpuContext` then moves to the render
        // thread, which owns it from here on.
        let mut app = app;
        let gpu = GpuContext::new_with_backends(window.clone(), super::preferred_backends());
        app.stage_gpu_ready(Instant::now().duration_since(self.process_start));

        let (tx, rx) = mpsc::channel();
        self.render_tx = Some(tx);
        let feed_dims = self.feed_dims;
        let process_start = self.process_start;
        let proxy = self.proxy.clone();
        self.render_thread = Some(std::thread::spawn(move || {
            let mut app = app;
            let mut gpu = gpu;
            // `GpuContext` defaults to `Mailbox` when the adapter offers it
            // (see its own doc comment: "GPU handles vsync internally"). On
            // at least this Windows/DX12 setup that does not hold in
            // practice — `get_current_texture`/`present` return immediately
            // with no vblank wait, so a loop that happens to be animating
            // (e.g. a looping gauge) would redraw as fast as the CPU/GPU can
            // go (sub-millisecond "frames", a full core pinned) instead of
            // at the display's refresh rate. `ui2d` always wants real vsync
            // pacing — frame-time percentiles (spec 3.2 M1/M2) are only
            // meaningful relative to a fixed cadence, and idle power draw
            // depends on not spinning the loop — so force `Fifo` here via
            // the existing `set_vsync` toggle rather than changing
            // `GpuContext`'s shared default (which other, non-`ui2d`
            // consumers of this engine may be relying on).
            gpu.set_vsync(true);
            let renderer = Renderer::new(gpu, feed_dims.0, feed_dims.1, feed_dims.2);
            app.stage_renderer_ready(Instant::now().duration_since(process_start));
            render_thread::drive(
                app,
                renderer,
                rx,
                (w, h),
                process_start,
                // No pacing wait of our own: the real swapchain's `Fifo`
                // acquire, inside `gpu_step` below, already blocks for it.
                || {},
                |renderer, canvas| renderer.render(canvas, wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                move || { let _ = proxy.send_event(UserMsg::RenderThreadDone); },
            );
        }));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => self.shut_down(event_loop),
            WindowEvent::Resized(size) => self.send(RenderThreadMsg::Resize(size.width, size.height)),
            // Phase 2 (P1-B): these only forward a timestamped event to the
            // render thread — never touch GPU state and are never blocked
            // by a GPU present, so the render thread learns about new input
            // the instant the OS delivers it, however busy that thread's
            // own present currently is. `record_press`/M2's `t0` is
            // unaffected: it's stamped on the event itself (`time: Instant::
            // now()` below) at the moment it's received here, same as
            // before this split.
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = Vec2::new(position.x as f32, position.y as f32);
                self.send(RenderThreadMsg::Pointer(PointerEvent {
                    id: MOUSE_POINTER_ID,
                    phase: PointerPhase::Move,
                    pos: self.cursor_pos,
                    time: Instant::now(),
                }));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button != MouseButton::Left { return; }
                let phase = if state == ElementState::Pressed { PointerPhase::Down } else { PointerPhase::Up };
                self.send(RenderThreadMsg::Pointer(PointerEvent { id: MOUSE_POINTER_ID, phase, pos: self.cursor_pos, time: Instant::now() }));
            }
            WindowEvent::Touch(t) => {
                let phase = match t.phase {
                    TouchPhase::Started => PointerPhase::Down,
                    TouchPhase::Moved => PointerPhase::Move,
                    TouchPhase::Ended => PointerPhase::Up,
                    TouchPhase::Cancelled => PointerPhase::Cancel,
                };
                self.send(RenderThreadMsg::Pointer(PointerEvent {
                    id: t.id,
                    phase,
                    pos: Vec2::new(t.location.x as f32, t.location.y as f32),
                    time: Instant::now(),
                }));
            }
            _ => {}
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserMsg) {
        match event {
            UserMsg::RenderThreadDone => self.shut_down(event_loop),
        }
    }
}

/// Open a window and run `app` under `ui2d`'s on-demand event loop. Blocks
/// until the window closes (or [`Ui2dApp::should_exit`] returns `true`).
/// `feed_dims` is `(width, height, layers)` for the camera-feed texture
/// array (see [`super::texture::FeedArray`]) — fixed at creation because
/// every array layer must share one size. `process_start` is the instant
/// cold-start timing (M3) should be measured from — ordinarily
/// `Instant::now()` taken at the top of `main`, so it covers arg parsing
/// and any pre-window setup too; [`Ui2dApp::after_first_present`] reports
/// the elapsed time once the first frame is on screen.
///
/// Phase 2: tick/render/present run on a dedicated render thread (see
/// `super::render_thread`), spawned from `resumed` right after the window
/// is created; this function's own thread (winit's) only pumps the event
/// loop and forwards input.
pub fn run<A: Ui2dApp>(app: A, feed_dims: (u32, u32, u32), process_start: Instant) {
    let _ = env_logger::try_init();
    let event_loop = EventLoop::<UserMsg>::with_user_event().build().unwrap();
    event_loop.set_control_flow(ControlFlow::Wait);
    let proxy = event_loop.create_proxy();
    let mut handler = Handler::new(app, feed_dims, process_start, proxy);
    event_loop.run_app(&mut handler).unwrap();
}
