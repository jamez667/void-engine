//! The ui2d renderer: a single render pipeline, a single instanced draw
//! call, one shared atlas texture (glyphs + icons) and one camera-feed
//! texture array. No postprocess, shadows, lights or godrays, and no ECS
//! — see `docs/specs/01-ui2d.md`. Reuses
//! [`crate::renderer::context::GpuContext`] for device/surface/present-mode
//! setup rather than duplicating it.

use crate::renderer::context::GpuContext;
use super::atlas::ShelfPacker;
use super::canvas::Canvas;
use super::shapes::Instance;
use super::texture::FeedArray;

/// Side length (pixels) of the shared glyph/icon atlas. Generous enough
/// for every size of Barlow text plus every icon this app uses without
/// ever needing to grow mid-session (growing would mean re-uploading
/// every previously packed glyph at a new offset).
pub const ATLAS_SIZE: u32 = 2048;

/// Sized comfortably above a typical app's steady-state per-frame instance
/// count (every glyph, icon and shape is one `Instance`; a busy HUD screen
/// with several text-heavy widgets is still well under a thousand), so
/// [`Renderer::ensure_instance_capacity`]'s one-time doubling-and-rebuild
/// cost is paid at most once per app, not triggered by ordinary steady-
/// state drawing — see `docs/specs/03-ui2d-performance.md` P2. The buffer
/// this backs is tiny either way (`Instance::SIZE` × capacity is under 1.5
/// MiB here), so there's no real cost to starting larger.
const INITIAL_INSTANCE_CAPACITY: u64 = 16384;

/// Owns the GPU context, the one render pipeline, and ui2d's two textures
/// (the shared atlas, and the camera-feed array). Call [`Renderer::render`]
/// once per on-demand frame with a filled [`Canvas`].
pub struct Renderer {
    pub gpu: GpuContext,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    globals_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    instance_cap: u64,
    atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_packer: ShelfPacker,
    feed_array: FeedArray,
    /// Reusable colour target for [`Renderer::render_offscreen`] — created
    /// on first use and only ever recreated if asked to render at a
    /// different size, which an offscreen app never does (`Ui2dApp::
    /// window_size` is fixed and offscreen apps don't resize). Stays
    /// `None` for the lifetime of a windowed `Renderer`, which never calls
    /// `render_offscreen`.
    offscreen_target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
}

impl Renderer {
    pub fn new(mut gpu: GpuContext, feed_width: u32, feed_height: u32, feed_layers: u32) -> Self {
        // Colour-space rule for this whole renderer (documented once,
        // here, rather than at every colour/texture call site): ui2d does
        // **no** colour management at all. `Canvas::Color` is authored as
        // plain sRGB-encoded hex (`Color::hex`, and the raw-byte constants
        // in an app's theme), the glyph/icon atlas and the camera-feed
        // array are both `Rgba8Unorm` with their stored bytes sampled back
        // unchanged (see `shader.wgsl`'s `fs_main` — it does not touch
        // `color` or the texture sample at all), and nothing here ever
        // performs an sRGB decode.
        //
        // `GpuContext` prefers an `*Srgb`-suffixed swapchain format (for
        // consumers that *do* want colour management, e.g. 3D rendering
        // elsewhere in the engine). Presenting through that format would
        // make the GPU apply an automatic linear->sRGB *encode* on every
        // write — on top of values that are already sRGB-encoded, which
        // is a double gamma: dark colours wash out towards mid-grey and
        // saturated colours go pale (exactly the symptom this fixes).
        //
        // Rather than inserting a decode at every colour and texture-read
        // site, drop the sRGB suffix from *this* `GpuContext`'s own
        // swapchain format so the surface is plain `Unorm`: the GPU then
        // writes the exact bytes the shader computes, with no implicit
        // curve applied. This only touches the `GpuContext` instance ui2d
        // itself owns (each window gets its own), so it can't affect any
        // other consumer of the shared `context` module.
        let non_srgb_format = gpu.surface_config.format.remove_srgb_suffix();
        if non_srgb_format != gpu.surface_config.format {
            gpu.surface_config.format = non_srgb_format;
            // No-op for a headless `GpuContext` (`surface` is `None`) —
            // `new_headless` already picks a plain, non-sRGB format, so
            // this branch never actually runs for one, but the guard is
            // here regardless since there's no surface to configure.
            if let Some(surface) = &gpu.surface {
                surface.configure(&gpu.device, &gpu.surface_config);
            }
        }

        let device = &gpu.device;

        let atlas_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui2d-atlas"),
            size: wgpu::Extent3d { width: ATLAS_SIZE, height: ATLAS_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let atlas_view = atlas_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_packer = ShelfPacker::new(ATLAS_SIZE, ATLAS_SIZE);

        let feed_array = FeedArray::new(device, feed_width, feed_height, feed_layers);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui2d-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui2d-globals"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_cap = INITIAL_INSTANCE_CAPACITY;
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui2d-instances"),
            size: instance_cap * Instance::SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui2d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1, visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = Self::make_bind_group(device, &bind_group_layout, &globals_buf, &instance_buf, &atlas_view, &feed_array, &linear_sampler);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui2d-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui2d-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui2d-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: "vs_main", buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: gpu.surface_config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Renderer {
            gpu, pipeline, bind_group_layout, bind_group, globals_buf,
            instance_buf, instance_cap, atlas_texture, atlas_view, atlas_packer, feed_array,
            offscreen_target: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        globals_buf: &wgpu::Buffer,
        instance_buf: &wgpu::Buffer,
        atlas_view: &wgpu::TextureView,
        feed_array: &FeedArray,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui2d-bind-group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(atlas_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(feed_array.view()) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    }

    pub fn device(&self) -> &wgpu::Device { &self.gpu.device }
    pub fn queue(&self) -> &wgpu::Queue { &self.gpu.queue }
    pub fn atlas_texture(&self) -> &wgpu::Texture { &self.atlas_texture }
    pub fn atlas_packer_mut(&mut self) -> &mut ShelfPacker { &mut self.atlas_packer }
    pub fn feed_array(&self) -> &FeedArray { &self.feed_array }
    pub fn resize(&mut self, width: u32, height: u32) { self.gpu.resize(width, height); }

    /// The three pieces [`super::text::TextSystem::layout`] and
    /// [`super::svg::IconSystem::get_or_rasterize`]/`get_or_rasterize_stroked`
    /// need, borrowed disjointly in one call. Taking them one at a time
    /// through [`Renderer::atlas_packer_mut`] (`&mut self`) alongside
    /// [`Renderer::queue`]/[`Renderer::atlas_texture`] (`&self`) doesn't
    /// borrow-check — the accessors all tie their reference to the whole
    /// `Renderer`, not to the individual field, even though the fields
    /// themselves never alias — so an app drawing text or icons needs this
    /// instead.
    pub fn atlas_parts(&mut self) -> (&mut ShelfPacker, &wgpu::Queue, &wgpu::Texture) {
        (&mut self.atlas_packer, &self.gpu.queue, &self.atlas_texture)
    }

    /// Grow the instance storage buffer (and rebuild the bind group that
    /// points at it) if `needed` instances no longer fit. Doubling avoids
    /// re-allocating every frame while a scene is slowly growing.
    fn ensure_instance_capacity(&mut self, needed: u64) {
        if needed <= self.instance_cap { return; }
        let mut cap = self.instance_cap;
        while cap < needed { cap *= 2; }
        self.instance_cap = cap;
        self.instance_buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui2d-instances"),
            size: cap * Instance::SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_sampler = self.gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui2d-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        self.bind_group = Self::make_bind_group(&self.gpu.device, &self.bind_group_layout, &self.globals_buf, &self.instance_buf, &self.atlas_view, &self.feed_array, &linear_sampler);
    }

    /// Render one frame: upload `canvas`'s instances and draw them in a
    /// single pass over the current surface texture, then present. Call
    /// this only when something actually needs to be redrawn — ui2d has
    /// no fixed-rate loop, idle frames cost nothing by simply not calling
    /// this.
    pub fn render(&mut self, canvas: &Canvas, clear_color: wgpu::Color) {
        let n = canvas.instances.len() as u64;
        if n > 0 { self.ensure_instance_capacity(n); }

        let viewport = canvas.viewport();
        self.gpu.queue.write_buffer(&self.globals_buf, 0, bytemuck::cast_slice(&[viewport.x, viewport.y, 0.0f32, 0.0f32]));
        if n > 0 {
            self.gpu.queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&canvas.instances));
        }

        let surface = self.gpu.surface.as_ref()
            .expect("ui2d: Renderer::render called on a headless GpuContext — use render_offscreen instead");
        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.gpu.resize(self.gpu.surface_config.width, self.gpu.surface_config.height);
                return;
            }
            Err(e) => { log::error!("ui2d: surface error: {e}"); return; }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui2d-encoder") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui2d-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_color), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if n > 0 {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.draw(0..6, 0..n as u32);
            }
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        frame.present();
    }

    /// Render one frame the same way [`Renderer::render`] does, but read
    /// the finished surface texture back to CPU-side straight-alpha RGBA8
    /// instead of presenting it. Used by `--screenshot` mode — this is a
    /// blocking GPU readback (`device.poll`), not something to call every
    /// frame.
    pub fn render_to_rgba(&mut self, canvas: &Canvas, clear_color: wgpu::Color) -> (u32, u32, Vec<u8>) {
        let n = canvas.instances.len() as u64;
        if n > 0 { self.ensure_instance_capacity(n); }
        let viewport = canvas.viewport();
        self.gpu.queue.write_buffer(&self.globals_buf, 0, bytemuck::cast_slice(&[viewport.x, viewport.y, 0.0f32, 0.0f32]));
        if n > 0 {
            self.gpu.queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&canvas.instances));
        }

        let width = self.gpu.surface_config.width;
        let height = self.gpu.surface_config.height;
        let target = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui2d-screenshot-target"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.gpu.surface_config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui2d-screenshot-encoder") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui2d-screenshot-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_color), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if n > 0 {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.draw(0..6, 0..n as u32);
            }
        }

        // Row pitch for a buffer copy must be a multiple of 256 bytes.
        let unpadded = width * 4;
        let padded = unpadded.div_ceil(256) * 256;
        let buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui2d-screenshot-readback"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::ImageCopyBuffer { buffer: &buf, layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(height) } },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.gpu.queue.submit(Some(encoder.finish()));

        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map_async callback never fired").expect("buffer map failed");

        let data = slice.get_mapped_range();
        let is_bgra = self.gpu.surface_config.format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm;
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded) as usize;
            let row_bytes = &data[start..start + unpadded as usize];
            if is_bgra {
                for px4 in row_bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&[px4[2], px4[1], px4[0], px4[3]]);
                }
            } else {
                out.extend_from_slice(row_bytes);
            }
        }
        drop(data);
        buf.unmap();
        (width, height, out)
    }

    /// The offscreen counterpart of [`Renderer::render`]: draws `canvas`
    /// into a reusable colour target instead of a swapchain, then submits
    /// and blocks until the GPU has actually finished the frame
    /// (`device.poll(Maintain::Wait)`) — the headless run loop's analogue
    /// of "present", since there is no swapchain to hand frame pacing to.
    /// Used by `ui2d::offscreen::run_offscreen` for every frame, including
    /// bench frames that don't call `render_to_rgba` and so would
    /// otherwise do no GPU work at all to time.
    ///
    /// Never does a CPU readback itself — call `render_to_rgba` instead
    /// (as `--screenshot` does) when you actually need pixels back; mixing
    /// the two per frame would double the GPU work and skew timings.
    pub fn render_offscreen(&mut self, canvas: &Canvas, clear_color: wgpu::Color) {
        let n = canvas.instances.len() as u64;
        if n > 0 { self.ensure_instance_capacity(n); }

        let viewport = canvas.viewport();
        self.gpu.queue.write_buffer(&self.globals_buf, 0, bytemuck::cast_slice(&[viewport.x, viewport.y, 0.0f32, 0.0f32]));
        if n > 0 {
            self.gpu.queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&canvas.instances));
        }

        let (width, height) = (self.gpu.surface_config.width, self.gpu.surface_config.height);
        let needs_new = match &self.offscreen_target {
            Some((_, _, w, h)) => *w != width || *h != height,
            None => true,
        };
        if needs_new {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ui2d-offscreen-target"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.gpu.surface_config.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.offscreen_target = Some((texture, view, width, height));
        }
        let (_, view, _, _) = self.offscreen_target.as_ref().unwrap();

        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui2d-offscreen-encoder") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui2d-offscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_color), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if n > 0 {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.draw(0..6, 0..n as u32);
            }
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        // The headless analogue of a windowed present: block until the GPU
        // has actually retired this frame's work before returning control
        // to the run loop's vsync pacing, matching Fifo + frame-latency-1
        // (the windowed path gets this for free from `get_current_texture`
        // / the swapchain's present queue; here we ask for it explicitly).
        self.gpu.device.poll(wgpu::Maintain::Wait);
    }
}
