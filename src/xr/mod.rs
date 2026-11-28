//! OpenXR on wgpu (Vulkan): the runtime picks the GPU the headset is on, wgpu
//! renders into the runtime's stereo swapchain (one image, two array
//! layers), and both controllers come back as a grip pose plus a handful of
//! inputs. Deliberately small: one projection layer, no multiview, no
//! hand tracking.
//!
//! ```ignore
//! let mut xr = Xr::new("app", CharacterGpu::required_features())?;
//! loop {
//!     match xr.begin_frame()? {
//!         Step::Exit => break,
//!         Step::Idle => continue,
//!         Step::Render(f) => {
//!             // draw f.views[i] into xr.target(&f, i), queue.submit(..)
//!             xr.end_frame(f)?;
//!         }
//!     }
//! }
//! ```

use std::time::Duration;

use ash::vk::{self, Handle};
use glam::{Mat4, Quat, Vec2, Vec3};
use openxr as xr;

const VIEW_TYPE: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;
pub const NEAR: f32 = 0.05;
pub const FAR: f32 = 100.0;

pub type Error = Box<dyn std::error::Error>;

/// One controller, in stage space (y up, metres, floor at y = 0).
#[derive(Clone, Copy, Debug, Default)]
pub struct Hand {
    /// Grip pose, when tracked.
    pub pose: Option<Mat4>,
    /// Squeeze 0..1.
    pub grip: f32,
    pub trigger: f32,
    pub stick: Vec2,
    /// A on the right / X on the left (A on Index); held.
    pub primary: bool,
    /// B on the right / Y on the left (B on Index); held.
    pub secondary: bool,
    /// Thumbstick pressed in (trackpad click on Vive); held.
    pub stick_click: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct EyeView {
    pub view_proj: Mat4,
    pub eye: Vec3,
}

/// One frame to render: per-eye matrices, controllers, and which
/// swapchain image to draw into ([`Xr::target`]).
pub struct Frame {
    pub views: [EyeView; 2],
    /// `[left, right]`.
    pub hands: [Hand; 2],
    /// Head pose in stage space (between the eyes).
    pub head: Mat4,
    /// Seconds since the previous rendered frame.
    pub dt: f32,
    image: usize,
    state: xr::FrameState,
    xr_views: Vec<xr::View>,
}

pub enum Step {
    Render(Frame),
    /// Nothing to draw this time round (session not visible yet, etc.).
    Idle,
    Exit,
}

struct Swap {
    handle: xr::Swapchain<xr::Vulkan>,
    /// Per image, one view per eye layer.
    views: Vec<[wgpu::TextureView; 2]>,
    _textures: Vec<wgpu::Texture>,
}

struct Input {
    set: xr::ActionSet,
    grip: xr::Action<f32>,
    trigger: xr::Action<f32>,
    stick: xr::Action<xr::Vector2f>,
    primary: xr::Action<bool>,
    secondary: xr::Action<bool>,
    stick_click: xr::Action<bool>,
    spaces: [xr::Space; 2],
    paths: [xr::Path; 2],
}

/// The OpenXR session and the wgpu device it renders with. Fields drop in
/// order: OpenXR handles go before the device they reference.
pub struct Xr {
    swap: Swap,
    input: Input,
    stage: xr::Space,
    frame_stream: xr::FrameStream<xr::Vulkan>,
    frame_wait: xr::FrameWaiter,
    session: xr::Session<xr::Vulkan>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Swapchain format — build pipelines with this.
    pub color_format: wgpu::TextureFormat,
    /// Per-eye render size.
    pub size: (u32, u32),
    pub adapter_name: String,
    /// Render even when the runtime says the app isn't visible (headset
    /// off the face) — for testing and snapshots.
    pub always_render: bool,
    blend: xr::EnvironmentBlendMode,
    events: xr::EventDataBuffer,
    running: bool,
    exit: bool,
    last_time: Option<xr::Time>,
    instance: xr::Instance,
    _wgpu: wgpu::Instance,
}

fn vk_err(r: vk::Result) -> Error { format!("vulkan: {r:?}").into() }

impl Xr {
    /// Start an OpenXR session. `features` are the wgpu features the
    /// renderer needs (e.g. `CharacterGpu::required_features()`).
    pub fn new(app: &str, features: wgpu::Features) -> Result<Self, Error> {
        let entry = load_entry()?;
        if !entry.enumerate_extensions()?.khr_vulkan_enable2 {
            return Err("OpenXR runtime has no XR_KHR_vulkan_enable2".into());
        }
        let mut exts = xr::ExtensionSet::default();
        exts.khr_vulkan_enable2 = true;
        let instance = entry.create_instance(
            &xr::ApplicationInfo { application_name: app, application_version: 0, engine_name: "void-engine", engine_version: 0, api_version: xr::Version::new(1, 0, 0) },
            &exts,
            &[],
        )?;
        let props = instance.properties()?;
        log::info!("OpenXR runtime: {} {}", props.runtime_name, props.runtime_version);
        let system = instance.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)?;
        let blend = instance.enumerate_environment_blend_modes(system, VIEW_TYPE)?[0];
        let reqs = instance.graphics_requirements::<xr::Vulkan>(system)?;
        let want = xr::Version::new(1, 2, 0);
        if want < reqs.min_api_version_supported {
            return Err(format!("runtime needs Vulkan >= {}", reqs.min_api_version_supported).into());
        }
        let api_version = vk::make_api_version(0, 1, 2, 0);

        unsafe {
            // Vulkan instance, created through the runtime so it can add what
            // it needs, with wgpu's extensions on top.
            let vk_entry = ash::Entry::load()?;
            let flags = wgpu::InstanceFlags::empty();
            let inst_exts = wgpu_hal::vulkan::Instance::desired_extensions(&vk_entry, api_version, flags)?;
            let inst_ext_ptrs: Vec<*const i8> = inst_exts.iter().map(|e| e.as_ptr()).collect();
            let app_info = vk::ApplicationInfo::default().api_version(api_version);
            let ici = vk::InstanceCreateInfo::default().application_info(&app_info).enabled_extension_names(&inst_ext_ptrs);
            let raw = instance
                .create_vulkan_instance(system, std::mem::transmute(vk_entry.static_fn().get_instance_proc_addr), &ici as *const _ as *const _)?
                .map_err(vk::Result::from_raw)
                .map_err(vk_err)?;
            let vk_instance = ash::Instance::load(vk_entry.static_fn(), vk::Instance::from_raw(raw as _));
            let hal_instance = wgpu_hal::vulkan::Instance::from_raw(
                vk_entry.clone(),
                vk_instance.clone(),
                api_version,
                0,
                None,
                inst_exts,
                flags,
                false,
                Some(Box::new(())), // leaked on exit; the session may outlive wgpu's handle
            )?;

            // The GPU the headset is attached to.
            let phd = vk::PhysicalDevice::from_raw(instance.vulkan_graphics_device(system, vk_instance.handle().as_raw() as _)? as _);
            let exposed = hal_instance.expose_adapter(phd).ok_or("wgpu can't use the headset's GPU")?;
            if !exposed.features.contains(features) {
                return Err(format!("GPU lacks {:?}", features - exposed.features).into());
            }
            let adapter_name = exposed.info.name.clone();
            log::info!("XR GPU: {adapter_name}");
            let family = vk_instance
                .get_physical_device_queue_family_properties(phd)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or("no graphics queue")? as u32;

            // Device, again through the runtime, with what wgpu would enable.
            let dev_exts = exposed.adapter.required_device_extensions(features);
            let dev_ext_ptrs: Vec<*const i8> = dev_exts.iter().map(|e| e.as_ptr()).collect();
            let mut phd_features = exposed.adapter.physical_device_features(&dev_exts, features);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
            let dci = phd_features.add_to_device_create(vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&dev_ext_ptrs));
            let raw_dev = instance
                .create_vulkan_device(system, std::mem::transmute(vk_entry.static_fn().get_instance_proc_addr), phd.as_raw() as _, &dci as *const _ as *const _)?
                .map_err(vk::Result::from_raw)
                .map_err(vk_err)?;
            let vk_device = ash::Device::load(vk_instance.fp_v1_0(), vk::Device::from_raw(raw_dev as _));
            let open = exposed.adapter.device_from_raw(vk_device.clone(), false, &dev_exts, features, &wgpu::MemoryHints::MemoryUsage, family, 0)?;

            let wgpu_instance = wgpu::Instance::from_hal::<wgpu_hal::api::Vulkan>(hal_instance);
            let adapter = wgpu_instance.create_adapter_from_hal(exposed);
            let (device, queue) = adapter.create_device_from_hal(
                open,
                &wgpu::DeviceDescriptor { label: Some("xr"), required_features: features, required_limits: wgpu::Limits::default(), memory_hints: wgpu::MemoryHints::MemoryUsage },
                None,
            )?;

            let (session, frame_wait, frame_stream) = instance.create_session::<xr::Vulkan>(
                system,
                &xr::vulkan::SessionCreateInfo {
                    instance: vk_instance.handle().as_raw() as _,
                    physical_device: phd.as_raw() as _,
                    device: vk_device.handle().as_raw() as _,
                    queue_family_index: family,
                    queue_index: 0,
                },
            )?;

            let stage = session
                .create_reference_space(xr::ReferenceSpaceType::STAGE, xr::Posef::IDENTITY)
                .or_else(|_| session.create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY))?;

            // Swapchain: sRGB, both eyes as layers of one image.
            let formats = session.enumerate_swapchain_formats()?;
            let (vk_fmt, color_format) = [(vk::Format::R8G8B8A8_SRGB, wgpu::TextureFormat::Rgba8UnormSrgb), (vk::Format::B8G8R8A8_SRGB, wgpu::TextureFormat::Bgra8UnormSrgb)]
                .into_iter()
                .find(|(f, _)| formats.contains(&(f.as_raw() as u32)))
                .ok_or("no sRGB swapchain format")?;
            let vcv = instance.enumerate_view_configuration_views(system, VIEW_TYPE)?;
            let size = (vcv[0].recommended_image_rect_width, vcv[0].recommended_image_rect_height);
            log::info!("XR eye size {}x{} {:?}", size.0, size.1, color_format);
            let handle = session.create_swapchain(&xr::SwapchainCreateInfo {
                create_flags: xr::SwapchainCreateFlags::EMPTY,
                usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::SAMPLED,
                format: vk_fmt.as_raw() as _,
                sample_count: 1,
                width: size.0,
                height: size.1,
                face_count: 1,
                array_size: 2,
                mip_count: 1,
            })?;
            let extent = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 2 };
            let mut textures = Vec::new();
            let mut views = Vec::new();
            for img in handle.enumerate_images()? {
                let hal_tex = wgpu_hal::vulkan::Device::texture_from_raw(
                    vk::Image::from_raw(img),
                    &wgpu_hal::TextureDescriptor {
                        label: Some("xr swapchain"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: color_format,
                        usage: wgpu_hal::TextureUses::COLOR_TARGET,
                        memory_flags: wgpu_hal::MemoryFlags::empty(),
                        view_formats: vec![],
                    },
                    Some(Box::new(())), // the runtime owns the image
                );
                let tex = device.create_texture_from_hal::<wgpu_hal::api::Vulkan>(
                    hal_tex,
                    &wgpu::TextureDescriptor {
                        label: Some("xr swapchain"),
                        size: extent,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: color_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    },
                );
                let layer = |i| {
                    tex.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: i,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                };
                views.push([layer(0), layer(1)]);
                textures.push(tex);
            }

            let input = Input::new(&instance, &session)?;
            Ok(Xr {
                swap: Swap { handle, views, _textures: textures },
                input,
                stage,
                frame_stream,
                frame_wait,
                session,
                device,
                queue,
                color_format,
                size,
                adapter_name,
                always_render: false,
                blend,
                events: xr::EventDataBuffer::new(),
                running: false,
                exit: false,
                last_time: None,
                instance,
                _wgpu: wgpu_instance,
            })
        }
    }

    /// Pump runtime events and, when the headset wants a frame, wait for it.
    pub fn begin_frame(&mut self) -> Result<Step, Error> {
        while let Some(ev) = self.instance.poll_event(&mut self.events)? {
            match ev {
                xr::Event::SessionStateChanged(e) => {
                    log::info!("XR session {:?}", e.state());
                    match e.state() {
                        xr::SessionState::READY => { self.session.begin(VIEW_TYPE)?; self.running = true; }
                        xr::SessionState::STOPPING => { self.session.end()?; self.running = false; }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => self.exit = true,
                        _ => {}
                    }
                }
                xr::Event::InstanceLossPending(_) => self.exit = true,
                _ => {}
            }
        }
        if self.exit { return Ok(Step::Exit); }
        if !self.running {
            std::thread::sleep(Duration::from_millis(50));
            return Ok(Step::Idle);
        }
        let state = self.frame_wait.wait()?;
        self.frame_stream.begin()?;
        if !state.should_render && !self.always_render {
            self.frame_stream.end(state.predicted_display_time, self.blend, &[])?;
            return Ok(Step::Idle);
        }
        let t = state.predicted_display_time;
        let dt = self.last_time.map(|p| (t.as_nanos() - p.as_nanos()) as f32 * 1e-9).unwrap_or(1.0 / 90.0).clamp(0.0, 0.1);
        self.last_time = Some(t);

        let hands = self.input.read(&self.session, &self.stage, t)?;
        let (_, xr_views) = self.session.locate_views(VIEW_TYPE, t, &self.stage)?;
        let eye = |v: &xr::View| EyeView { view_proj: projection(&v.fov) * pose_mat(&v.pose).inverse(), eye: pose_mat(&v.pose).w_axis.truncate() };
        let views = [eye(&xr_views[0]), eye(&xr_views[1])];
        let mut head = pose_mat(&xr_views[0].pose);
        head.w_axis = ((views[0].eye + views[1].eye) * 0.5).extend(1.0);
        let image = self.swap.handle.acquire_image()? as usize;
        self.swap.handle.wait_image(xr::Duration::INFINITE)?;
        Ok(Step::Render(Frame { views, hands, head, dt, image, state, xr_views }))
    }

    /// Where eye `i` (0 left, 1 right) of this frame is drawn.
    pub fn target(&self, f: &Frame, eye: usize) -> &wgpu::TextureView { &self.swap.views[f.image][eye] }

    /// Hand the frame back. Submit its GPU work first.
    pub fn end_frame(&mut self, f: Frame) -> Result<(), Error> {
        self.swap.handle.release_image()?;
        let rect = xr::Rect2Di { offset: xr::Offset2Di { x: 0, y: 0 }, extent: xr::Extent2Di { width: self.size.0 as _, height: self.size.1 as _ } };
        let views: Vec<_> = (0..2)
            .map(|i| {
                xr::CompositionLayerProjectionView::new()
                    .pose(f.xr_views[i].pose)
                    .fov(f.xr_views[i].fov)
                    .sub_image(xr::SwapchainSubImage::new().swapchain(&self.swap.handle).image_array_index(i as u32).image_rect(rect))
            })
            .collect();
        self.frame_stream.end(f.state.predicted_display_time, self.blend, &[&xr::CompositionLayerProjection::new().space(&self.stage).views(&views)])?;
        Ok(())
    }

    /// Ask the runtime to end the session; `begin_frame` returns `Exit` once it has.
    pub fn request_exit(&mut self) {
        if self.session.request_exit().is_err() { self.exit = true; }
    }
}

impl Input {
    fn new(instance: &xr::Instance, session: &xr::Session<xr::Vulkan>) -> Result<Self, Error> {
        let paths = [instance.string_to_path("/user/hand/left")?, instance.string_to_path("/user/hand/right")?];
        let set = instance.create_action_set("main", "Main", 0)?;
        let pose = set.create_action::<xr::Posef>("grip_pose", "Grip pose", &paths)?;
        let grip = set.create_action::<f32>("grip", "Grip", &paths)?;
        let trigger = set.create_action::<f32>("trigger", "Trigger", &paths)?;
        let stick = set.create_action::<xr::Vector2f>("stick", "Thumbstick", &paths)?;
        let primary = set.create_action::<bool>("primary", "Primary button", &paths)?;
        let secondary = set.create_action::<bool>("secondary", "Secondary button", &paths)?;
        let stick_click = set.create_action::<bool>("stick_click", "Thumbstick click", &paths)?;

        // (profile, [(action, path)]) — a profile whose paths a runtime
        // rejects is skipped, not fatal.
        let p = |s: &str| instance.string_to_path(s);
        let both = |suffix: &str| -> xr::Result<[xr::Path; 2]> { Ok([p(&format!("/user/hand/left/input/{suffix}"))?, p(&format!("/user/hand/right/input/{suffix}"))?]) };
        let suggest = |profile: &str, b: Vec<xr::Binding>| {
            match p(profile).and_then(|pp| instance.suggest_interaction_profile_bindings(pp, &b)) {
                Ok(()) => {}
                Err(e) => log::warn!("bindings for {profile}: {e}"),
            }
        };
        {
            let gp = both("grip/pose")?;
            let sq = both("squeeze/value")?;
            let tr = both("trigger/value")?;
            let ts = both("thumbstick")?;
            let tsc = both("thumbstick/click")?;
            let (x, a) = (p("/user/hand/left/input/x/click")?, p("/user/hand/right/input/a/click")?);
            let (y, b) = (p("/user/hand/left/input/y/click")?, p("/user/hand/right/input/b/click")?);
            let mut v = vec![];
            for i in 0..2 {
                v.push(xr::Binding::new(&pose, gp[i]));
                v.push(xr::Binding::new(&grip, sq[i]));
                v.push(xr::Binding::new(&trigger, tr[i]));
                v.push(xr::Binding::new(&stick, ts[i]));
                v.push(xr::Binding::new(&stick_click, tsc[i]));
            }
            v.extend([xr::Binding::new(&primary, x), xr::Binding::new(&primary, a), xr::Binding::new(&secondary, y), xr::Binding::new(&secondary, b)]);
            suggest("/interaction_profiles/oculus/touch_controller", v);

            let (a2, b2) = (both("a/click")?, both("b/click")?);
            let mut v = vec![];
            for i in 0..2 {
                v.push(xr::Binding::new(&pose, gp[i]));
                v.push(xr::Binding::new(&grip, sq[i]));
                v.push(xr::Binding::new(&trigger, tr[i]));
                v.push(xr::Binding::new(&stick, ts[i]));
                v.push(xr::Binding::new(&stick_click, tsc[i]));
                v.push(xr::Binding::new(&primary, a2[i]));
                v.push(xr::Binding::new(&secondary, b2[i]));
            }
            suggest("/interaction_profiles/valve/index_controller", v);

            let (sqc, menu, pad, padc) = (both("squeeze/click")?, both("menu/click")?, both("trackpad")?, both("trackpad/click")?);
            let mut v = vec![];
            for i in 0..2 {
                v.push(xr::Binding::new(&pose, gp[i]));
                v.push(xr::Binding::new(&grip, sqc[i]));
                v.push(xr::Binding::new(&trigger, tr[i]));
                v.push(xr::Binding::new(&stick, pad[i]));
                v.push(xr::Binding::new(&primary, menu[i]));
                v.push(xr::Binding::new(&secondary, padc[i]));
                v.push(xr::Binding::new(&stick_click, padc[i]));
            }
            suggest("/interaction_profiles/htc/vive_controller", v);

            let sel = both("select/click")?;
            let mut v = vec![];
            for i in 0..2 {
                v.push(xr::Binding::new(&pose, gp[i]));
                v.push(xr::Binding::new(&grip, sel[i]));
                v.push(xr::Binding::new(&primary, menu[i]));
            }
            suggest("/interaction_profiles/khr/simple_controller", v);
        }
        session.attach_action_sets(&[&set])?;
        let spaces = [
            pose.create_space(session.clone(), paths[0], xr::Posef::IDENTITY)?,
            pose.create_space(session.clone(), paths[1], xr::Posef::IDENTITY)?,
        ];
        Ok(Input { set, grip, trigger, stick, primary, secondary, stick_click, spaces, paths })
    }

    fn read(&self, session: &xr::Session<xr::Vulkan>, stage: &xr::Space, t: xr::Time) -> Result<[Hand; 2], Error> {
        session.sync_actions(&[(&self.set).into()])?;
        let mut out = [Hand::default(); 2];
        for (i, h) in out.iter_mut().enumerate() {
            let p = self.paths[i];
            let loc = self.spaces[i].locate(stage, t)?;
            let ok = xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID;
            h.pose = loc.location_flags.contains(ok).then(|| pose_mat(&loc.pose));
            h.grip = self.grip.state(session, p)?.current_state;
            h.trigger = self.trigger.state(session, p)?.current_state;
            let s = self.stick.state(session, p)?.current_state;
            h.stick = Vec2::new(s.x, s.y);
            h.primary = self.primary.state(session, p)?.current_state;
            h.secondary = self.secondary.state(session, p)?.current_state;
            h.stick_click = self.stick_click.state(session, p)?.current_state;
        }
        Ok(out)
    }
}

/// `openxr_loader.dll` from `OPENXR_LOADER`, the exe's folder / PATH, or
/// SteamVR's copy.
fn load_entry() -> Result<xr::Entry, Error> {
    unsafe {
        if let Ok(p) = std::env::var("OPENXR_LOADER") { return Ok(xr::Entry::load_from(std::path::Path::new(&p))?); }
        if let Ok(e) = xr::Entry::load() { return Ok(e); }
        let steam = r"C:\Program Files (x86)\Steam\steamapps\common\SteamVR\bin\win64\openxr_loader.dll";
        Ok(xr::Entry::load_from(std::path::Path::new(steam)).map_err(|e| format!("no openxr_loader.dll (set OPENXR_LOADER): {e}"))?)
    }
}

pub fn pose_mat(p: &xr::Posef) -> Mat4 {
    let (o, t) = (p.orientation, p.position);
    Mat4::from_rotation_translation(Quat::from_xyzw(o.x, o.y, o.z, o.w), Vec3::new(t.x, t.y, t.z))
}

/// Off-axis right-handed projection, depth 0..1 (matches `perspective_rh`).
pub fn projection(fov: &xr::Fovf) -> Mat4 {
    let (l, r) = (fov.angle_left.tan(), fov.angle_right.tan());
    let (d, u) = (fov.angle_down.tan(), fov.angle_up.tan());
    let (n, f) = (NEAR, FAR);
    Mat4::from_cols(
        glam::Vec4::new(2.0 / (r - l), 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 2.0 / (u - d), 0.0, 0.0),
        glam::Vec4::new((r + l) / (r - l), (u + d) / (u - d), f / (n - f), -1.0),
        glam::Vec4::new(0.0, 0.0, n * f / (n - f), 0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_projection_matches_glam() {
        let a = 0.6f32;
        let fov = xr::Fovf { angle_left: -a, angle_right: a, angle_up: a, angle_down: -a };
        let g = Mat4::perspective_rh(2.0 * a, 1.0, NEAR, FAR);
        assert!(projection(&fov).abs_diff_eq(g, 1e-4));
    }
}
