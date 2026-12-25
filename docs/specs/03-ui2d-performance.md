# 03 — ui2d performance: input latency, frame jitter, RSS, cold start

Status: Phase 1 and Phase 2 done, 2026-12-23 (measured results below;
Phase 2's windowed/Jetson confirmation and Phase 3 still open)

## Goal

Close the gap to the Qt/QML baseline (same 1920×1080 window) and hit R1
(`4runner-screen/docs/specs/01-ui-bakeoff.md`): frame p99 ≤16.7ms, input→
present ≤50ms (want ≪, Qt ~17ms p95), cold start ≤2s, RSS headroom for
4-camera dashcam recording on Jetson Orin Nano 8GB. Measured today: M1
p99 27.06ms (Qt 17.28), M2 p50/p95 23.9/33.1ms (Qt 11.3/17.0), cold start
1.0s (Qt 0.37s), RSS 263–270MB (Qt ~95MB).

## Phase 1 — measured results (offscreen bench, this PC, 2026-12-23)

All runs: `ui-void.exe --offscreen --bench out.json --inject` (headless
GPU context, simulated 60Hz vblank grid, in-process scripted clicks — no
window, no OS input). "Before" is the pre-Phase-1 baseline
(`4runner-screen/reports/bench_void_offscreen_base.json`), captured
before `m1_frame_work_ms`/stage-timer/RSS instrumentation existed, so
those columns have no "before" entry. "After" is two runs
(`bench_void_offscreen_p1_after_run{1,2}.json`) to show run-to-run noise;
RSS sampled via PowerShell `Get-Process` once a second through each run.

| Metric | Before | After (run 1) | After (run 2) |
|---|---|---|---|
| M1 frame interval p50/p95/p99 (ms) | 16.62 / 17.08 / 17.20 | 16.60 / 17.07 / 17.14 | 16.61 / 17.08 / 17.19 |
| M1 frame *work* time p50/p95/p99/max (ms) — new metric | n/a | 1.14 / 4.97 / 9.20 / 11.25 | 1.18 / 3.74 / 4.54 / 9.28 |
| M2 input latency p50/p95/p99 (ms) | 24.74 / 32.21 / 33.34 | 25.03 / 33.21 / 35.87 | 24.46 / 32.44 / 32.96 |
| M3 cold start (ms) | 720.8 | 458.9 | 470.2 |
| M3 stage: app_new / gpu_ready / renderer_ready / feed_upload (ms) — new | n/a | 16.4 / 412.9 / 432.0 / 4.8 | 16.5 / 424.8 / 444.1 / 4.6 |
| RSS: working set / private bytes (MB) — new | n/a (spec's prior figure: 263–270MB WS, method unrecorded) | 162.7 / 469.9 | 162.7 / 469.6 |

**Reading this:** M1's frame *interval* is pinned near the 16.7ms vblank
period either way (expected — that's what the simulated display grid
enforces); the new `m1_frame_work_ms` metric is what actually shows the
P2 cuts' headroom, and it's small and noisy in absolute terms (~1-10ms)
because there was already plenty of slack before Phase 1. M2 is flat
within noise (run 1 vs run 2 disagree by more than either does with
"before" — `--inject`'s one-at-a-time 250ms-spaced clicks don't exercise
P1-A's coalescing, which targets input *bursts* the windowed real-mouse
path can see but this scripted workload doesn't produce). M3 and RSS
both improved substantially and consistently across both runs — both
trace to the same change (opt-in backend narrowing), not to the feed-
upload deferral the plan originally expected to dominate (see P4's
"Phase 1 result" note above).

**Not re-captured with new instrumentation before Phase 1's functional
changes:** this work resumed from an interrupted session with
measurement additions and functional changes already interleaved across
the same files, and re-isolating them would have meant reverting and
redoing substantial hand-written code under this task's no-git-operations
constraint (stashing would also touch unrelated uncommitted files in this
repo that aren't mine to touch). The existing pre-Phase-1 baseline file
(`bench_void_offscreen_base.json`, M1/M2/M3 only) is used as "before"
above instead; `m1_frame_work_ms`, the M3 stage breakdown, and RSS are
Phase-1-only metrics with no instrumented "before" counterpart, but
their "after" values are self-consistent across two independent runs.

## Problems, ordered by impact/effort

### P1 — Input latency: single-threaded input+render, blocking Fifo acquire
**Cause (evidenced):** `window.rs:181-211` — every `CursorMoved`/
`MouseInput`/`Touch` calls `pointer_event` then immediately `redraw_now`
inline, same thread; no render thread exists in `window.rs`. `redraw_now`
(`window.rs:112-129`) ticks+renders+presents synchronously. `window.rs:160`
forces `PresentMode::Fifo` (`context.rs:108-119`),
`desired_maximum_frame_latency: 1` (`context.rs:83`). A click landing
while the prior frame is queued for vblank stalls in that blocking
present, then its own frame waits for the *next* vblank — ~1 extra frame,
matching the measured ~12-16ms gap over Qt.
**New finding:** `CursorMoved` fires per OS move event, uncoalesced, each
doing a full redraw — a move burst (drag) drains serially at ~1
event/vblank, adding latency and M1 jitter.
**Fix:** Phase A (cheap) — decouple dispatch from redraw: `window_event`
only updates state and calls `request_redraw()` once; tick+render+present
runs only on `RedrawRequested`, coalescing N events/vblank into one
redraw. Phase B (architectural) — move tick+render+present to a render
thread; `window_event` just writes latest input state, render thread
samples it right before `get_current_texture()` (late-latching, per
Meta's VR writeup and the Vulkan "sample input late" pattern), removing
GPU-present blocking from the event thread entirely.
**Expected gain:** Phase A kills move-pile-up jitter cheaply; Phase B
should bring M2 p50/p95 toward Qt's 11-17ms (Qt's win is also a separate
render thread).
**Verify:** offscreen bench (`ui-void.exe --offscreen --bench out.json
--inject`) M2 p50/p95 before/after each phase; later on Jetson.
**Phase 1 result:** Phase A done — `window.rs`'s `CursorMoved`/
`MouseInput`/`Touch` arms now only update state and call
`request_redraw()`; the scripted-input loop (`about_to_wait`) batches all
events due in one pass behind a single `request_redraw()` instead of one
redraw per event. Mirrored in `offscreen.rs`'s scripted-input loop (batch
`pointer_event`s, one `redraw_now()`). M2 p50/p95/p99 (offscreen,
`--inject`, see results table below) land within run-to-run noise of the
pre-change baseline — no regression, and no measurable win either on this
PC, since `--inject`'s clicks already land one at a time (250ms apart),
so there was no move-pile-up for this workload to coalesce. The
coalescing is still correct and in place for a real drag burst, which
this bench doesn't exercise. Phase B (render thread) is still open —
Phase 2.

### P2 — M1 tail jitter (p95/p99 above 16.7ms)
**Cause (evidenced):** steady-state per-frame work is *not* the problem —
glyphs/icons cache by (font/size/char) (`text.rs:57-103`,
`svg.rs:130-175`); the gauge atlas (2° buckets) only rasterizes on a miss
and Trail's pitch/roll range hits ~17 buckets then goes cold
(`gauge.rs:33-68`); feeds rasterize once at startup (`app.rs:75-77,
195-198`); `Canvas`'s instance `Vec` keeps capacity (`canvas.rs:65-70`).
Jitter instead comes from P1's move pile-up, the instance buffer's
one-time doubling reallocation (`renderer.rs:231-249`), and avoidable
per-frame app allocation: header clock/title text is re-shaped character-
by-character every animating frame via `tracked()` (`draw.rs:51-62`) plus
several `format!()`/`.to_string()` calls (`ui.rs:396,429,438,446,580,
600-603,710,766`) even when unchanged.
**Fix:** P1 Phase A first. Cache shaped glyph runs for header/clock/stat
text, re-shape only on content change. Pre-grow the instance buffer past
Trail's steady-state count to avoid the mid-run doubling spike.
**Expected gain:** p95/p99 down near p50; matters more on Jetson's weaker
Cortex-A78AE than on this PC.
**Verify:** offscreen M1 bench, 60s Trail, before/after; check spikes
align with buffer-growth events.
**Phase 1 result:** done. `renderer.rs`'s `INITIAL_INSTANCE_CAPACITY`
raised 4096→16384 (still <1.5MiB) to avoid the mid-run doubling spike.
Header/clock/stat text caching added as `draw::Memo`/`TextCache`
(`draw.rs`), keyed on a cheap quantisation of the displayed value (whole
minutes for the clock, tenths of a volt for battery, whole degrees for
pitch/roll, etc.) so `format!`/`.to_string()` only runs when the
*displayed* text actually changes — wired into `draw_header`,
`draw_incline`, `draw_climate_tile`. `Ctx::tracked`/`tracked_width`
(letter-spaced header/label text, drawn every animating frame) no longer
allocates at all for the uppercase path either — char-by-char iteration
now maps through `char::to_uppercase` directly instead of calling
`str::to_uppercase()` into a throwaway `String`. New `m1_frame_work_ms`
metric (tick+render wall time, separate from the vblank-paced frame
*interval* `m1_frame_ms` already reported) added to the bench to make
this kind of win visible at all — see results table.

### P3 — RSS ~263–270MB
**Evidenced:** shared glyph/icon atlas 2048×2048 RGBA8 = 16MB
(`renderer.rs:18`); `FeedArray` 844×608×4×6 layers ≈ 11.7MB
(`app.rs:24-26`); fonts ~0.6MB raw, ~1.5–2.5MB parsed (`theme.rs:52-57`).
App-side total ≈28–30MB.
**Estimated:** `context.rs:19-22`'s `Backends::all()` enumerates/loads
DX12+Vulkan+GL on Windows though only one is used — adds loader/HAL
overhead, not precisely measured.
**Unexplained:** ≈230MB+ gap between known content and measured RSS —
likely wgpu/DX12 overhead (DXC compiler, descriptor heaps, debug layers);
inference, not measurement.
**Fix:** narrow `Backends::all()` to the needed backend (`DX12` Windows,
`VULKAN` Jetson) — cheap, also helps P4. Then profile the remainder with
a real tool (PIX/RenderDoc GPU memory view, Resource Monitor private
bytes) instead of guessing further.
**Expected gain:** backend-narrowing unknown-but-free; full picture needs
the profiling step.
**Verify:** RSS before/after narrowing; profiler pass to attribute the
remaining ~230MB before further cuts.
**Phase 1 result:** done. `GpuContext::new_with_backends`/
`new_headless_with_backends` (new, opt-in — `new`/`new_headless` keep
`Backends::all()` unchanged for the engine's other `GpuContext` consumer,
`src/renderer/init.rs`) take an explicit `wgpu::Backends`; `ui2d::
preferred_backends()` picks `DX12` on Windows, `VULKAN` elsewhere
(Jetson), used only by `window.rs`/`offscreen.rs`. Measured steady-state
working set (PowerShell `Get-Process`, see results table) is 162.7MB —
well under the spec's original 263–270MB figure, directionally
supporting the enumerate-every-backend hypothesis. That original figure's
measurement tool/method isn't recorded in this doc, so this isn't a
precise method-matched before/after (private bytes measured alongside
working set this time, ~470MB, is a different quantity again) — treat
the drop as supportive, not conclusive, until Phase 3's profiler pass
(PIX/RenderDoc/Resource Monitor) pins down both the methodology and
which subsystem the remainder belongs to.

### P4 — Cold start ~1.0s (Qt 0.37s)
**Cause (evidenced):** fully serial, nothing lazy/parallel: `window.rs:
144-168` — window→`GpuContext::new` (`PowerPreference::HighPerformance`,
`context.rs:28`, can wake a discrete GPU on hybrid laptops)→`Renderer::new`
(shader compile+pipeline, `renderer.rs:148-176`)→first `redraw_now`. Per
`window.rs:60-66`'s own comment, the expensive part — font/icon/feed
uploads into the fresh GPU context — happens lazily inside that first
tick, not before it: 6× `resvg` rasterizations of 844×608 feeds run
synchronously around the first tick (`app.rs:75-77,195-198`) before
`after_first_present` fires (not directly timed yet — flagged for the
offscreen bench).
**Fix:** rasterize only the default/first-visible screen's feed(s) before
first present; defer the other 5 to a background thread or lazy
on-navigation. Narrow `Backends::all()` (also P3) to cut adapter
enumeration time.
**Expected gain:** likely several hundred ms if feed rasterization
dominates as suspected — confirm with stage timers.
**Verify:** add `Instant` stage timers around `App::new()`'s sub-steps and
the feed-upload call, surfaced in the bench JSON (`bench.rs` reports
`m3_cold_start_ms` via `after_first_present` but no stage breakdown yet)
— add that first, then re-run M3.
**Phase 1 result:** done. `App` now uploads only `vehicle.cam`'s feed
before the first present (`feed_uploaded: [bool; 6]` tracks per-camera
upload state); the other five rasterize lazily the first time the user
actually switches to them (still synchronous within that `tick()`, so
camera-switching and `--screenshot` — which visits all six — never show
a stale/blank feed). New `Ui2dApp::stage_gpu_ready`/`stage_renderer_ready`
hooks (default no-ops, wired in both `window.rs` and `offscreen.rs`) plus
`App`'s own `app_new_ms`/`feed_upload_ms` give the stage breakdown this
item asked for — see results table. **Finding:** feed upload was never
the dominant cost (4.7–4.8ms for one feed; the old eager path's 6 uploads
would have been ~29ms, not the "likely several hundred ms" this item
guessed) — `stage_gpu_ready_ms` (`GpuContext::new_headless_with_backends`
returning) is ~85–90% of cold start by itself. Backend-narrowing (shared
with P3) is what actually moved M3: 721ms → ~459–470ms, not the feed
deferral. Remaining cold-start work (adapter/device request inside
`new_headless_with_backends`, still ~410–425ms) is unexplained by app
code and is a better Phase 2/3 target than further feed-upload work.

## External research notes (wgpu 22, DX12/Vulkan)

- `desired_maximum_frame_latency: 1` + Mailbox-preference are already
  right (`context.rs:67-83`); `ui2d` overrides to Fifo only because
  Mailbox + `ControlFlow::Wait`'s on-demand loop otherwise spins a core
  (`window.rs:146-160`). Thread separation (P1) is the real latency fix,
  independent of present mode.
- wgpu exposes DX12's `GetFrameLatencyWaitableObject` via
  `Dx12UseFrameLatencyWaitableObject` (env
  `WGPU_DX12_USE_FRAME_LATENCY_WAITABLE_OBJECT`) — Windows/DX12-only, no
  Vulkan equivalent. Worth trying on PC once P1 lands; irrelevant for
  Jetson.
- Vulkan's `VK_KHR_present_wait` is the closest analog; NVIDIA
  Jetson/Tegra driver support is unconfirmed — don't depend on it, thread
  separation works regardless.
- wgpu 26 fixed a known Fifo/FifoRelaxed pacing bug on AMD/NVIDIA+Windows
  (vs our pinned `wgpu = "22"`, `Cargo.toml:13`) — upgrade may help PC
  numbers for free but risks regressions in `character`/`cloth`/`xr`;
  treat as a late, isolated experiment, not a prerequisite.
- Sources: wgpu `SurfaceConfiguration`/`PresentMode` docs (docs.rs);
  Meta, "Optimizing VR Graphics with Late Latching"; the Vulkan "fixing
  input lag" writeup (capati.github.io odin-vk-guide); gfx-rs/wgpu
  discussion #5525 (single queue, resource-creation lock contention —
  relevant if P1's render thread also uploads textures).

## Phases / done-when

1. **Phase 1 (cheap, first) — done, 2026-12-23:** P1-A (coalesce
   redraw/vblank), narrow `Backends::all()` (P3+P4), cache header text
   shaping (P2), defer non-default feed rasterization (P4), add bench.rs
   stage timers. See the results table and each P1–P4 item's "Phase 1
   result" note above. M3 improved substantially (backend narrowing);
   RSS improved substantially (same cause); M1/M2 did not regress but
   didn't move much either, since steady-state per-frame work was
   already well under budget before Phase 1 (`m1_frame_work_ms` p50
   ~1.1–1.2ms against a 16.7ms frame budget) — stage timers now
   attribute cold start as asked, and point at adapter/device request
   (not feed upload) as the next cold-start target.
2. **Phase 2:** P1-B render-thread split with late-latched input. Done
   when M2 p50/p95 are within ~5ms of Qt's 11.3/17.0. See the Phase 2
   design section below for the design and measured results.
3. **Phase 3 (exploratory):** RSS profiling pass for the ~230MB gap;
   DX12 frame-latency-waitable experiment; wgpu upgrade experiment
   (isolated branch, full engine tests). Done when RSS is attributed to
   within ~90%, or a documented decision the remainder is acceptable
   given the Jetson's 8GB budget and camera-recording headroom.

All phases re-verified on the Jetson Orin Nano once reachable — its
weaker Cortex-A78AE makes per-frame CPU cost (P2, P4) matter more there
even where GPU-side PC numbers look fine.

## Phase 2 design — render thread with late-latched input (P1-B)

**Public API change:** exactly one — `Ui2dApp: Send + 'static` (was just
`'static`). Grepped both `void-engine/src/ui2d` and `4runner-screen/ui-void/
src` for `Rc`/`Cell`/`RefCell`/raw pointers: none outside `bench.rs`'s
`Cell`/`RefCell` of already-`Send` inner types, so `App` satisfies the new
bound with no code changes in `ui-void`.

**Shape:** a new private module, `src/ui2d/render_thread.rs`
(`RenderThreadMsg` enum, `drive()`), shared verbatim by `window.rs` and
`offscreen.rs` — not `pub`, not re-exported (`mod.rs`), pure implementation
detail.

- `window::run`/`Handler::resumed` now only creates the window and an
  `mpsc::channel`, then spawns a thread that builds the `GpuContext`/
  `Renderer` and calls `render_thread::drive`. The winit thread goes back
  to `ControlFlow::Wait` and never touches the GPU again: `window_event`'s
  `CursorMoved`/`MouseInput`/`Touch`/`Resized` arms just stamp a
  `RenderThreadMsg` (`time: Instant::now()`, same place M2's `t0` was
  always stamped) and send it — never blocked by a GPU present, however
  long one takes. An `EventLoopProxy<UserMsg>` lets the render thread wake
  the winit thread to call `event_loop.exit()` when `Ui2dApp::should_exit`
  fires (one-shot `--bench`/`--screenshot` runs); `CloseRequested` joins
  the render thread via a `Shutdown` message before exiting normally.
- `offscreen::run_offscreen` spawns the same `render_thread::drive` on the
  same `RenderThreadMsg` plumbing, for lifecycle/shutdown-join parity, but
  the channel's sender is never used to send real input — see the
  "offscreen mapping" note below.
- `drive()`'s per-iteration order (the actual late-latch): if idle, block
  for the next message or `scripted_input` deadline → `pace()` (no-op for
  a window — the real `Fifo` acquire inside `gpu_step` already blocks for
  it; the simulated-vblank sleep for `offscreen`) → **late latch**: drain
  every already-queued `RenderThreadMsg` and poll `scripted_input` once
  more → build the frame's `Canvas` and `tick` → `gpu_step()` (acquire +
  render + present). `pace`'s wait is excluded from the `frame_work`
  timing window (`work_start` is taken after it returns), so `frame_work`
  keeps measuring only actual tick+render CPU/GPU cost, not time spent
  waiting for this frame's turn.
- `Ui2dApp::scripted_input` (ui-void's `BenchJob`, used by `--inject`)
  stays same-thread-as-tick, same as before Phase 2: it's an
  application-level test-harness hook, not an OS input conduit, so `drive`
  polls it directly on the render thread rather than routing it through
  the channel.

**Offscreen-to-windowed mapping, stated plainly:** `offscreen.rs` reuses
`render_thread::drive`/`RenderThreadMsg` bug-for-bug identically (same
thread-spawn, same drain/apply, same shutdown-join), so the late-latch
ordering itself — the actual fix — is exercised identically in both paths.
What it cannot model headlessly: (1) a real winit input thread — there is
no OS input source without a window, so `scripted_input`'s same-thread
polling was never decoupled from `tick` in either path, meaning the
offscreen bench cannot show the winit-thread-never-blocks half of the win
(an OS click landing mid-present) at all, only the pacing-order half (a
scripted click's due time landing mid-`pace()`); and (2) a real swapchain
— `vblank_pace` (a 60Hz deadline sleep, phase-locked to start so a slow
frame catches up rather than drifting) plus `Renderer::render_offscreen`
stand in for a real `Fifo` acquire/present. Point (1) is why a windowed/
Jetson run is still needed to confirm the full real-world win; point (2)
is unchanged from Phase 1 and the rest of this doc.

**Bug caught during implementation, before measuring:** the first working
version put the `pace()` sleep *inside* the same closure measured as
`frame_work`, called *after* `tick` rather than before the latch step —
reproducing the exact pre-Phase-2 ordering bug (input latched, then a
fresh vblank wait happens, rather than input being caught by a wait
already in progress) and inflating `m1_frame_work_ms` to ~16.6ms (should
be ~1ms). Caught by the measurement itself (M2 came back statistically
identical to the Phase 1 baseline, which should not happen for a from-
scratch render-thread split) before any numbers were recorded in this
doc. Fixed by splitting `drive`'s single GPU-step closure into `pace`
(called before the latch, excluded from `frame_work`) and `gpu_step`
(called after `tick`, included in `frame_work`, as before) — see
`render_thread.rs`'s `drive` doc comment for the full per-iteration
rationale.

**Measured results (offscreen bench, this PC, 2026-12-23), two runs
— `bench_void_offscreen_p2_run{1,2}.json`:**

| Metric | Phase 1 (after) | Phase 2 run 1 | Phase 2 run 2 |
|---|---|---|---|
| M1 frame interval p50/p95/p99 (ms) | 16.60/17.07/17.14 | 16.61/17.07/17.16 | 16.61/17.08/17.21 |
| M1 frame *work* p50/p95/p99/max (ms) | 1.14/4.97/9.20/11.25 | 1.05/3.95/6.78/11.85 | 1.00/3.41/5.90/10.53 |
| M2 input latency p50/p95/p99 (ms) | 25.03/33.21/35.87 | **9.60/18.04/19.93** | **9.30/17.59/19.07** |
| M3 cold start (ms) | 458.9 | 451.1 | 454.4 |
| RSS working set (MB) | 162.7 | 163.3 (stable, PowerShell `Get-Process` polling every 3s through run 1) | — |

**Reading this:** M2 p50 dropped from ~25ms to ~9.3–9.6ms, p95 from ~33ms
to ~17.6–18.0ms — both runs land inside the ~5ms-of-Qt done-when bar (Qt
11.3/17.0) for this offscreen stand-in, a consistent ~2.5x cut, not noise
(Phase 1 run-to-run M2 noise was ≤1ms; this is a ~15ms move, reproduced
twice). M1 interval and frame_work are flat within Phase 1 noise, as
expected — `pace`/`gpu_step` don't change steady-state per-frame cost,
only when input gets latched. M3/RSS unaffected, as expected (no change
to cold-start or allocation paths). **Caveat restated:** this is the
offscreen stand-in; per the mapping note above, it only proves the
late-latch *ordering* win, not the OS-input-thread-decoupling win a real
window's `CursorMoved` burst would also produce — a windowed/Jetson run is
the only way to measure that half, and needs separate approval per this
task's hard rules (never run `ui-void.exe` without `--offscreen`).

**Verification run alongside these numbers:** `cargo clippy
--no-default-features --features ui2d,window --lib -- -D warnings` clean
(one `#[allow(clippy::too_many_arguments)]` added to `drive`, matching
existing precedent in `src/ai3d/{jobs,steer,task}.rs` for a function that
is one subsystem's whole configuration passed in by its two callers);
`cargo test --no-default-features --features ui2d,window --lib` 480/480
passed (479 Phase 1 baseline + 1 new: `offscreen`'s
`run_offscreen_drains_keep_animating_frames_and_exits`, exercising the
back-to-back-animating-frames path through the thread split); `cargo
check --no-default-features --features ui2d` clean; `ui-void`'s `cargo
build --release` clean (0 errors, only pre-existing dead-code warnings in
`vehicle.rs`); `--offscreen --screenshot` pixel-diff against
`4runner-screen/reports/ui-void-screenshots/` showed only the two
pre-existing expected diffs (animated Home progress bar, Trail
inclinometer) — no regression; clean shutdown (no hang, no panic, exit 0)
confirmed for both `--bench --inject` and `--screenshot` runs.
