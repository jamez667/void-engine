use wgpu::SurfaceTarget;
use winit::window::Window;

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// `None` for a headless context built by [`GpuContext::new_headless`]
    /// — there is no window to own a swapchain for. Every other field
    /// still holds a real size/format, since `ui2d::Renderer` sizes and
    /// formats its own offscreen target from them regardless of whether a
    /// live surface backs this context.
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_config: wgpu::SurfaceConfiguration,
    pub format: wgpu::TextureFormat,
}

impl GpuContext {
    pub fn new(window: std::sync::Arc<Window>) -> Self {
        pollster::block_on(Self::new_async(window, wgpu::Backends::all()))
    }

    /// Like [`GpuContext::new`], but probes only `backends` rather than
    /// every backend `wgpu` knows about. `GpuContext` is shared with the
    /// engine's game renderer, so `new` keeps probing everything — this is
    /// an opt-in for callers (currently just `ui2d`'s window/offscreen run
    /// loops) that know their one target backend up front and want to skip
    /// enumerating/discarding the others (each probed backend pulls in its
    /// own loader and adapter enumeration, which is most of cold start's
    /// `GpuContext::new` cost — see `docs/specs/03-ui2d-performance.md` P3).
    pub fn new_with_backends(window: std::sync::Arc<Window>, backends: wgpu::Backends) -> Self {
        pollster::block_on(Self::new_async(window, backends))
    }

    async fn new_async(window: std::sync::Arc<Window>, backends: wgpu::Backends) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let surface = instance
            .create_surface(SurfaceTarget::Window(Box::new(window.clone())))
            .unwrap();
        let adapter = match chosen_adapter(&instance, backends, Some(&surface)) {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .expect("no GPU adapter found"),
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits { max_storage_buffers_per_shader_stage: adapter.limits().max_storage_buffers_per_shader_stage.min(16), ..wgpu::Limits::default() },
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .expect("device request failed");
        // Custom uncaptured-error handler — wgpu's default just panics
        // with "Handling wgpu errors as fatal by default" and swallows
        // the actual validation / OOM message. Log the full error text
        // via the crate logger before letting the default kick in, so
        // logs/client.log captures what actually died.
        device.on_uncaptured_error(Box::new(|err| {
            log::error!("[wgpu] uncaptured error: {err}");
            // Fall through to the default (panic) — we still want the
            // process to stop rather than continue rendering garbage.
            panic!("wgpu fatal: {err}");
        }));

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);

        // Prefer Mailbox (triple-buffer): get_current_texture() never blocks,
        // GPU handles vsync internally. Fifo (vsync) as fallback.
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &surface_config);

        Self {
            device,
            queue,
            surface: Some(surface),
            surface_config,
            format,
        }
    }

    /// A headless counterpart of [`GpuContext::new`]: a device/queue pair
    /// with no window and no swapchain, for `ui2d`'s offscreen run loop
    /// (`ui2d::offscreen::run_offscreen`) — bench/screenshot modes that
    /// must never open a window. `width`/`height` seed `surface_config`
    /// purely as "what size to render", matching `Ui2dApp::window_size`;
    /// nothing here ever calls `configure` on a real surface, since there
    /// is none.
    ///
    /// Picks a plain `Rgba8Unorm` target rather than an `*Srgb` one and
    /// skips the windowed path's format-capability probe (there is no
    /// surface to ask `get_capabilities`) — `Rgba8Unorm` is universally
    /// renderable and matches what `ui2d::Renderer::new` already strips a
    /// windowed swapchain down to (see its own doc comment on why ui2d
    /// never wants an sRGB-encoding target), so colours read back
    /// identically to a windowed run.
    pub fn new_headless(width: u32, height: u32) -> Self {
        pollster::block_on(Self::new_headless_async(width, height, wgpu::Backends::all()))
    }

    /// Like [`GpuContext::new_headless`], but probes only `backends` — see
    /// [`GpuContext::new_with_backends`]'s doc comment for why this is a
    /// separate opt-in rather than a change to `new_headless` itself.
    pub fn new_headless_with_backends(width: u32, height: u32, backends: wgpu::Backends) -> Self {
        pollster::block_on(Self::new_headless_async(width, height, backends))
    }

    async fn new_headless_async(width: u32, height: u32, backends: wgpu::Backends) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = match chosen_adapter(&instance, backends, None) {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .expect("no GPU adapter found"),
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits { max_storage_buffers_per_shader_stage: adapter.limits().max_storage_buffers_per_shader_stage.min(16), ..wgpu::Limits::default() },
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .expect("device request failed");
        device.on_uncaptured_error(Box::new(|err| {
            log::error!("[wgpu] uncaptured error: {err}");
            panic!("wgpu fatal: {err}");
        }));

        let format = wgpu::TextureFormat::Rgba8Unorm;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            width: width.max(1),
            height: height.max(1),
            // Unused without a real surface to configure — kept `Fifo` so
            // it reads the same as the windowed path's forced value.
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };

        Self {
            device,
            queue,
            surface: None,
            surface_config,
            format,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.surface_config);
        }
    }

    /// Swap the present mode (Fifo = vsync on, Mailbox/Immediate = vsync off)
    /// and reconfigure the surface. Falls back to Fifo if the requested mode
    /// isn't supported by this adapter.
    pub fn set_vsync(&mut self, enabled: bool) {
        let target = if enabled {
            wgpu::PresentMode::Fifo
        } else {
            // Prefer Mailbox over Immediate so we still get triple buffering
            // when the driver supports it.
            wgpu::PresentMode::Mailbox
        };
        if self.surface_config.present_mode == target { return; }
        self.surface_config.present_mode = target;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.surface_config);
        }
    }
}

/// The adapter named by `VOID_GPU`, if set: the first whose name ends with
/// it, ignoring case, that can draw to `surface`. On a machine with two
/// cards, `VOID_GPU="RTX 3080"` keeps a game off the "RTX 3080 Ti" that
/// something else is busy on. `None` (and a warning, when nothing
/// matches) falls back to the usual high-performance pick.
fn chosen_adapter(instance: &wgpu::Instance, backends: wgpu::Backends, surface: Option<&wgpu::Surface>) -> Option<wgpu::Adapter> {
    let want = std::env::var("VOID_GPU").ok()?.to_lowercase();
    let adapters = instance.enumerate_adapters(backends);
    let names: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
    let found = adapters
        .into_iter()
        .find(|a| a.get_info().name.to_lowercase().ends_with(&want) && surface.map_or(true, |s| a.is_surface_supported(s)));
    match &found {
        Some(a) => log::info!("VOID_GPU: using {:?} ({:?})", a.get_info().name, a.get_info().backend),
        None => log::warn!("VOID_GPU={want:?} matches none of {names:?}"),
    }
    found
}
