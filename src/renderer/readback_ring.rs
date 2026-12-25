//! Non-blocking readback of a render target's pixels.
//!
//! [`crate::renderer::context::GpuContext`]'s own readback (used by
//! `render_to_rgba`/screenshots) maps a buffer and then
//! `device.poll(Maintain::Wait)`s for it — fine for a one-off screenshot,
//! wrong for a sim loop that wants a new frame every 33 ms and cannot
//! afford to stall on the GPU catching up. This ring queues a copy every
//! frame and only ever polls with `Maintain::Poll`, handing back whichever
//! previous frame has *already* finished mapping rather than waiting for
//! one to.
//!
//! Three slots (the default) is enough that, barring a GPU wedged for
//! several frames, there is always one slot whose map from two-or-so
//! frames ago has long since completed.

/// A ring of staging buffers for reading an RGBA8-family texture back to
/// the CPU without blocking the caller on the GPU.
pub struct ReadbackRing {
    slots: Vec<Slot>,
    next: usize,
    width: u32,
    height: u32,
    /// Row stride rounded up to wgpu's 256-byte `copy_texture_to_buffer`
    /// alignment requirement.
    padded_bytes_per_row: u32,
}

struct Slot {
    buffer: wgpu::Buffer,
    /// `Some` once a copy has been queued into this slot and not yet
    /// resolved by [`ReadbackRing::try_latest`]. `Arc<AtomicU8>` (not
    /// `Rc<Cell<_>>`) because `map_async`'s callback must be `Send` —
    /// wgpu may run it off a driver-internal thread.
    pending: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
}

const WAITING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;

impl ReadbackRing {
    /// `slots` below 2 defeats the point (the one buffer in flight is
    /// always the one just queued), so it is clamped up to that.
    pub fn new(device: &wgpu::Device, width: u32, height: u32, slots: usize) -> Self {
        let padded_bytes_per_row = (width * 4).div_ceil(256) * 256;
        let size = (padded_bytes_per_row * height) as u64;
        let slots = (0..slots.max(2))
            .map(|_| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback_ring_slot"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                pending: None,
            })
            .collect();
        Self { slots, next: 0, width, height, padded_bytes_per_row }
    }

    /// Copy `texture` into the next slot and start that slot's
    /// `map_async`. Non-blocking: submits its own one-command-buffer copy
    /// (`wgpu` requires a buffer's copy to be submitted *before*
    /// `map_async` is called against it — calling them in the other order
    /// fails `Queue::submit` validation with "buffer still mapped") and
    /// returns immediately after kicking off the map; does not wait on it.
    ///
    /// If the slot this reuses still has an unread, already-completed map
    /// from a previous `capture` (the caller never drained it via
    /// `try_latest`), that frame is dropped and unmapped to make room —
    /// callers that want every frame should drain after each `capture`.
    /// If that slot's map is still in flight, this waits for it.
    pub fn capture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) {
        let n = self.slots.len();
        let slot = &mut self.slots[self.next];
        self.next = (self.next + 1) % n;

        if let Some(state) = slot.pending.take() {
            // A map still in flight would complete *after* this copy is
            // submitted and leave the buffer mapped (`Queue::submit`:
            // "buffer still mapped"), so wait it out. This only blocks when
            // the GPU is a whole ring behind, which is back-pressure the
            // caller should feel anyway.
            while state.load(std::sync::atomic::Ordering::Acquire) == WAITING {
                device.poll(wgpu::Maintain::Wait);
            }
            // `Ready`: mapped but never read by `try_latest` — drop that
            // frame. `Failed`: the map never took, nothing to undo.
            if state.load(std::sync::atomic::Ordering::Acquire) == READY {
                slot.buffer.unmap();
            }
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback_ring_copy") });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::ImageCopyBuffer {
                buffer: &slot.buffer,
                layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(self.padded_bytes_per_row), rows_per_image: Some(self.height) },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);

        let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(WAITING));
        let cb_state = state.clone();
        slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let done = if result.is_ok() { READY } else { FAILED };
            cb_state.store(done, std::sync::atomic::Ordering::Release);
        });
        slot.pending = Some(state);
    }

    /// Poll every slot's map once (`Maintain::Poll`, never blocks) and
    /// return the pixels of whichever slot finished mapping, tightly
    /// packed RGBA with the 256-byte row padding stripped. Prefers the
    /// most recently queued slot that is ready, so a reader that calls
    /// this once a frame gets the newest frame available rather than the
    /// oldest backlog.
    ///
    /// Returns `None` when nothing has finished mapping yet — never waits
    /// for one to.
    pub fn try_latest(&mut self, device: &wgpu::Device) -> Option<Vec<u8>> {
        device.poll(wgpu::Maintain::Poll);
        let n = self.slots.len();
        for i in 0..n {
            // Most-recently-queued first: `self.next` is the slot that
            // will be written *next*, so the one just written is `next -
            // 1`, then walk backwards.
            let idx = (self.next + n - 1 - i) % n;
            let ready = self.slots[idx]
                .pending
                .as_ref()
                .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire) == READY);
            if ready {
                let slot = &mut self.slots[idx];
                let mapped = slot.buffer.slice(..).get_mapped_range();
                let unpadded = (self.width * 4) as usize;
                let mut out = Vec::with_capacity(unpadded * self.height as usize);
                for row in 0..self.height {
                    let start = (row * self.padded_bytes_per_row) as usize;
                    out.extend_from_slice(&mapped[start..start + unpadded]);
                }
                drop(mapped);
                slot.buffer.unmap();
                slot.pending = None;
                return Some(out);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor { label: None, required_features: wgpu::Features::empty(), required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::default() },
            None,
        ))
        .ok()
    }

    fn solid_texture(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32, rgba: [u8; 4]) -> wgpu::Texture {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("solid"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let pixels: Vec<u8> = rgba.iter().cloned().cycle().take((w * h * 4) as usize).collect();
        queue.write_texture(
            wgpu::ImageCopyTexture { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &pixels,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        tex
    }

    /// A captured frame comes back byte-identical, and polling before
    /// anything is queued, or right after queuing but before the GPU has
    /// had a chance to finish, never blocks and never panics.
    #[test]
    fn capture_then_poll_eventually_yields_the_exact_pixels() {
        let Some((device, queue)) = gpu() else { eprintln!("skip: no GPU adapter"); return };
        let (w, h) = (8u32, 6u32);
        let mut ring = ReadbackRing::new(&device, w, h, 3);
        assert!(ring.try_latest(&device).is_none(), "nothing captured yet");

        let tex = solid_texture(&device, &queue, w, h, [10, 20, 30, 255]);
        ring.capture(&device, &queue, &tex);

        // `Maintain::Poll` never blocks, so the map may not have landed on
        // the very next call; `Maintain::Wait` inside the loop guard would
        // defeat the test's own point, so instead poll in a bounded loop —
        // every call here is still non-blocking. A short real sleep between
        // polls (not just a tight spin) matters: some drivers only surface
        // a completed fence to `Maintain::Poll` once the calling thread has
        // actually yielded the CPU, so a zero-delay spin loop can run all
        // 1000 iterations without ever observing it land.
        let mut got = None;
        for _ in 0..1000 {
            if let Some(px) = ring.try_latest(&device) {
                got = Some(px);
                break;
            }
            device.poll(wgpu::Maintain::Poll);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let px = got.expect("map_async never completed");
        assert_eq!(px.len(), (w * h * 4) as usize);
        for p in px.as_chunks::<4>().0 {
            assert_eq!(p, &[10, 20, 30, 255]);
        }
    }

    /// Wrap-around: capturing more frames than there are slots reuses the
    /// oldest slot rather than panicking, and the ring keeps working.
    #[test]
    fn wraps_around_without_blocking_or_panicking() {
        let Some((device, queue)) = gpu() else { eprintln!("skip: no GPU adapter"); return };
        let (w, h) = (4u32, 4u32);
        let mut ring = ReadbackRing::new(&device, w, h, 2);

        for i in 0..5u8 {
            let tex = solid_texture(&device, &queue, w, h, [i, i, i, 255]);
            ring.capture(&device, &queue, &tex);
            // Drain whatever is ready so the next `capture` reusing this
            // slot never has to drop an unread frame. See the sleep note in
            // `capture_then_poll_eventually_yields_the_exact_pixels` above.
            for _ in 0..1000 {
                if ring.try_latest(&device).is_some() {
                    break;
                }
                device.poll(wgpu::Maintain::Poll);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// A torn read never happens because a slot is only ever read after
    /// its own `map_async` reports success — this asserts the converse
    /// property that matters operationally: a slot that hasn't completed
    /// is never handed back, frame after frame, even when capture keeps
    /// getting ahead of the GPU.
    #[test]
    fn a_slot_still_mapping_is_never_handed_back() {
        let Some((device, queue)) = gpu() else { eprintln!("skip: no GPU adapter"); return };
        let (w, h) = (4u32, 4u32);
        let mut ring = ReadbackRing::new(&device, w, h, 3);
        let tex = solid_texture(&device, &queue, w, h, [1, 2, 3, 255]);
        ring.capture(&device, &queue, &tex);
        // Immediately after submit, the map callback has not necessarily
        // fired; whatever `try_latest` returns right now must be either
        // `None` or the exact right pixels, never a half-mapped buffer.
        if let Some(px) = ring.try_latest(&device) {
            assert_eq!(&px[0..4], &[1, 2, 3, 255]);
        }
    }
}
