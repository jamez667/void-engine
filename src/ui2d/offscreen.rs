//! A headless, window-less analogue of [`super::window::run`](crate::ui2d::window::run) for
//! bench/screenshot tooling that must never open a window, move the OS
//! cursor, or take focus. Same per-frame semantics as the windowed path —
//! tick -> render -> "present", on a dedicated render thread
//! (`super::render_thread`) — but with no winit `EventLoop`/`Window`
//! anywhere: this module imports nothing from `winit`.
//!
//! **How this maps to the windowed path (Phase 2, P1-B,
//! `docs/specs/03-ui2d-performance.md`):** [`run_offscreen`] spawns the
//! exact same `super::render_thread::drive` loop [`super::window::run`](crate::ui2d::window::run)
//! does, through the same `super::render_thread::RenderThreadMsg`
//! channel, so the thread-spawn/drain/shutdown-and-join machinery under
//! test is bug-for-bug identical code, not a reimplementation that merely
//! resembles it. Two things differ, both because there is no OS and no
//! window here, by this crate's own hard rule against ever opening one in
//! offscreen mode:
//!
//! 1. **No real input thread.** A window has a winit thread forwarding
//!    timestamped `WindowEvent`s the moment the OS delivers them, decoupled
//!    from the render thread's GPU blocking — that decoupling is Phase 2's
//!    actual latency win for real input. Headlessly there is no OS input to
//!    decouple anything from: the render thread polls
//!    [`super::window::Ui2dApp::scripted_input`](crate::ui2d::window::Ui2dApp::scripted_input) itself, exactly as it
//!    already did pre-Phase-2 and exactly as the windowed render thread
//!    also does for `--bench --inject` (scripted input was always
//!    application-level, same-thread-as-tick, never an OS event — see
//!    `render_thread`'s module doc comment). So `run_offscreen`'s
//!    `RenderThreadMsg` sender is kept alive by this function but never
//!    sent on: offscreen's M2 numbers reflect late-latching's "drain right
//!    before `tick`" change faithfully, but *not* the specific win of
//!    "winit is never blocked by a GPU present", because that scenario
//!    doesn't exist without a window. **Only a windowed run exercises that
//!    part**, which is why the plan calls for a separate, user-approved
//!    windowed/Jetson verification pass.
//! 2. **No real swapchain.** [`Renderer::render_offscreen`] plus a fixed
//!    60 Hz deadline grid (`vblank_pace`) stand in for `Renderer::
//!    render`'s real `Fifo`-paced acquire/present, as before Phase 2 — see
//!    `vblank_pace`'s doc comment for exactly where that wait sits in
//!    `render_thread::drive`'s per-frame order and why.

use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use super::render_thread::{self, RenderThreadMsg};
use super::renderer::Renderer;
use super::window::Ui2dApp;
use crate::renderer::context::GpuContext;

/// Simulated display refresh — matches the windowed path's forced `Fifo`
/// vsync (see `window::run`'s `resumed` doc comment for why `ui2d` always
/// wants real pacing rather than whatever a `Mailbox`-capable adapter
/// would otherwise allow).
const FRAME_PERIOD: Duration = Duration::from_nanos(1_000_000_000 / 60);

/// `render_thread::drive`'s `pace` for `offscreen`: block until the next
/// simulated vblank deadline — the stand-in for a windowed Fifo acquire
/// blocking on the previous present.
///
/// Called *before* `drive`'s latch step (drain the input channel, poll
/// `scripted_input`) and *before* `tick`, deliberately: a scripted/real
/// event whose due time lands partway through this wait is still caught by
/// the latch immediately once the wait releases, so it's drawn by the very
/// frame that wait was gating rather than the next one. The pre-Phase-2
/// single-threaded loop did this backwards — apply the input, *then* wait
/// out a full simulated vblank — which is most of where its ~24 ms M2 came
/// from; `drive`'s doc comment has the full per-iteration order.
///
/// A frame that runs long doesn't reset this grid's phase — the next
/// deadline is still the next multiple of the frame period, so a slow frame
/// "catches up" rather than permanently drifting, matching real Fifo +
/// `desired_maximum_frame_latency: 1` semantics.
fn vblank_pace(start: Instant) -> impl FnMut() {
    let mut vblank: u64 = 0;
    move || {
        vblank += 1;
        let deadline = start + FRAME_PERIOD * vblank as u32;
        let now = Instant::now();
        if deadline > now {
            thread::sleep(deadline - now);
        }
    }
}

/// Run `app` with no window, no winit `EventLoop`, and no OS input at all:
/// a headless [`GpuContext`] (via [`GpuContext::new_headless_with_backends`])
/// and [`Renderer::render_offscreen`] stand in for the swapchain/present,
/// and a fixed 60 Hz deadline grid (`vblank_pace`) stands in for Fifo
/// vsync pacing — so bench/screenshot numbers stay comparable to a
/// windowed run. `feed_dims` and `process_start` match
/// [`super::window::run`](crate::ui2d::window::run)'s. See this module's doc comment for exactly how
/// (and how far) this stands in for the windowed path.
pub fn run_offscreen<A: Ui2dApp>(mut app: A, feed_dims: (u32, u32, u32), process_start: Instant) {
    let _ = env_logger::try_init();
    let (w, h) = app.window_size();
    let mut gpu = GpuContext::new_headless_with_backends(w, h, super::preferred_backends());
    app.stage_gpu_ready(Instant::now().duration_since(process_start));
    gpu.set_vsync(true); // No surface to configure; kept for parity with `window::run`.
    let renderer = Renderer::new(gpu, feed_dims.0, feed_dims.1, feed_dims.2);
    app.stage_renderer_ready(Instant::now().duration_since(process_start));

    // Spawned purely for parity with `window::run` (see this module's doc
    // comment): nothing is ever sent on `_tx`, since there is no OS input
    // thread to forward from headlessly. Keeping it alive for the render
    // thread's whole lifetime (rather than dropping it immediately) avoids
    // a spurious `Wake::Disconnected` exit before `should_exit` says so.
    let (_tx, rx) = mpsc::channel::<RenderThreadMsg>();
    let pace = vblank_pace(Instant::now());
    let gpu_step = |renderer: &mut Renderer, canvas: &super::canvas::Canvas| {
        renderer.render_offscreen(canvas, wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 });
    };
    let handle = thread::spawn(move || {
        render_thread::drive(app, renderer, rx, (w, h), process_start, pace, gpu_step, || {});
    });
    handle.join().expect("ui2d render thread panicked");
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;
    use crate::ui2d::canvas::{Canvas, Color};
    use crate::ui2d::pointer::PointerEvent;

    /// A `Ui2dApp` that paints one flat colour and exits after its first
    /// frame — enough to exercise `run_offscreen`'s whole loop (headless
    /// `GpuContext`, `render_offscreen`, first-present reporting, exit)
    /// without ever touching a window.
    struct SolidColorApp {
        color: Color,
        size: (u32, u32),
        exited: bool,
    }

    impl Ui2dApp for SolidColorApp {
        fn pointer_event(&mut self, _ev: PointerEvent) {}
        fn tick(&mut self, _dt: f32, canvas: &mut Canvas, _renderer: &mut Renderer) -> bool {
            canvas.rect(Vec2::ZERO, Vec2::new(self.size.0 as f32, self.size.1 as f32), self.color);
            false
        }
        fn window_size(&self) -> (u32, u32) { self.size }
        fn should_exit(&self) -> bool { self.exited }
        fn after_first_present(&mut self, _elapsed: Duration) { self.exited = true; }
    }

    /// CI runners have no GPU; like the engine's other GPU suites, these
    /// tests skip rather than fail there.
    fn no_gpu() -> bool {
        let adapter = pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()));
        if adapter.is_none() { eprintln!("no GPU adapter; skipping"); }
        adapter.is_none()
    }

    /// Renders a solid `#0B0C0D` (GROUND, the app's real background
    /// colour) canvas through a headless `GpuContext` + `Renderer`
    /// directly (bypassing the vsync-paced loop, which would make this
    /// test take a frame period) and asserts the CPU readback is the
    /// exact byte value: no colour-management surprises on the headless
    /// path, matching the windowed path's own "no colour management"
    /// contract (see `Renderer::new`'s doc comment).
    #[test]
    fn headless_render_reads_back_exact_color() {
        if no_gpu() { return; }
        let (w, h) = (64u32, 48u32);
        let gpu = GpuContext::new_headless(w, h);
        let mut renderer = Renderer::new(gpu, 4, 4, 1);
        let mut canvas = Canvas::new(Vec2::new(w as f32, h as f32));
        canvas.rect(Vec2::ZERO, Vec2::new(w as f32, h as f32), Color::hex("#0B0C0D"));
        let (out_w, out_h, rgba) = renderer.render_to_rgba(&canvas, wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 });
        assert_eq!((out_w, out_h), (w, h));
        for px in rgba.as_chunks::<4>().0 {
            assert_eq!(px, &[11, 12, 13, 255]);
        }
    }

    /// `run_offscreen` itself: one frame through the full simulated-vsync
    /// loop, exiting via `after_first_present` — proves the loop's spawn ->
    /// acquire -> tick -> render -> present -> exit -> join sequence
    /// actually runs end to end with no window.
    #[test]
    fn run_offscreen_completes_one_frame_and_exits() {
        if no_gpu() { return; }
        let app = SolidColorApp { color: Color::hex("#0B0C0D"), size: (32, 32), exited: false };
        run_offscreen(app, (4, 4, 1), Instant::now());
    }

    /// An app that keeps `tick` returning `true` (so the render thread
    /// never blocks waiting for input) for a handful of frames, to exercise
    /// the `keep_animating` back-to-back path — and the thread actually
    /// stopping and being joined — rather than only ever covering the
    /// single-frame exit above.
    struct AnimatingApp {
        size: (u32, u32),
        frames_left: u32,
        exited: bool,
    }

    impl Ui2dApp for AnimatingApp {
        fn pointer_event(&mut self, _ev: PointerEvent) {}
        fn tick(&mut self, _dt: f32, _canvas: &mut Canvas, _renderer: &mut Renderer) -> bool {
            self.frames_left = self.frames_left.saturating_sub(1);
            self.frames_left > 0
        }
        fn window_size(&self) -> (u32, u32) { self.size }
        fn should_exit(&self) -> bool { self.exited }
        fn after_first_present(&mut self, _elapsed: Duration) {}
        fn frame_work(&mut self, _dur: Duration) {
            if self.frames_left == 0 { self.exited = true; }
        }
    }

    #[test]
    fn run_offscreen_drains_keep_animating_frames_and_exits() {
        if no_gpu() { return; }
        let app = AnimatingApp { size: (16, 16), frames_left: 3, exited: false };
        run_offscreen(app, (4, 4, 1), Instant::now());
    }
}
