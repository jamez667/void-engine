//! Render a 3D scene from a given [`Camera3D`](crate::renderer::camera::Camera3D) into an offscreen texture,
//! headlessly: no window, no surface, no winit anywhere in this file.
//!
//! For `cam-sim` (`4runner-screen/cam-sim`), which needs to render the same
//! scene through many virtual cameras a frame (cube faces for a fisheye,
//! a crawl cam, and so on) with no window ever opened. Reuses the real 3D
//! path — `super::render3d::Render3D`, `super::shadow3d::Shadow3D`,
//! [`super::sky3d::SkyPass`](crate::renderer::sky3d::SkyPass) — rather than a stand-in, so what this draws is
//! the same geometry, shading and shadows a windowed `Renderer` would draw,
//! not an approximation of it.
//!
//! Deliberately excludes [`super::scene3d::Scene3D`](crate::renderer::scene3d::Scene3D): that adds HDR,
//! bloom and god rays, none of which `cam-sim` wants (its spec turns them
//! off), and skipping it means no resolve pass and one colour target
//! instead of two.
//!
//! Solid meshes only — no transparent pass. `cam-sim`'s scene (terrain,
//! rocks, a boxy truck) has nothing see-through; a caller that grows one
//! can add `Render3D::transparent_pipeline` support here when it does.

use glam::{Mat4, Vec3};

use super::camera::{Camera3D, CameraUniform};
use super::depth::DEPTH_FORMAT;
use super::render3d::{GpuMesh3D, InstanceUniform, PointLight3D, PointLightGpu, PointLightsUniform, Render3D};
use super::shadow3d::{light_view_proj, Fog, Light3D, Shadow3D, ShadowUniform, MAX_PUSHERS};
use super::sky3d::{Sky, SkyPass, SkyUniform};

/// One mesh instance to draw this frame. `model` and the camera itself
/// follow the engine-wide camera-relative convention — see [`Camera3D`].
pub struct Draw3D<'a> {
    pub mesh: &'a GpuMesh3D,
    pub model: Mat4,
    pub tint: [f32; 4],
    /// Surface detail strength; `0.0` for none (see `MeshStore::set_detail`).
    pub detail: f32,
}

/// The frame's lighting: a directional sun (with shadows), ambient, an
/// optional sky and fog, and point lights. `None` sky/fog renders no sky
/// pass and no fog term, matching `Light3D::plain`'s "ambient-only" look.
pub struct SceneLighting<'a> {
    pub sun_dir: Vec3,
    /// Half-extent of the world the shadow map covers, centred on the
    /// origin of camera-relative space — see [`Self::shadow_center`].
    pub shadow_radius: f32,
    /// Camera-relative point the shadow frustum is centred on. For a
    /// camera mounted on a vehicle this is close to [`Vec3::ZERO`] already
    /// (the eye *is* on the vehicle); pass the vehicle's camera-relative
    /// offset explicitly when a camera sits far enough from what it should
    /// shadow for that gap to matter.
    pub shadow_center: Vec3,
    pub light: Light3D,
    pub ambient: f32,
    pub sky: Option<&'a Sky>,
    pub fog: Option<Fog>,
    pub point_lights: &'a [PointLight3D],
}

/// Owns the GPU pipelines for the headless 3D path. Built once per device;
/// `render` is called every frame, for every virtual camera.
pub struct Headless3D {
    render3d: Render3D,
    shadow3d: Shadow3D,
    sky_pass: SkyPass,
    camera_bgl: wgpu::BindGroupLayout,
    camera_buffer: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    color_format: wgpu::TextureFormat,
}

impl Headless3D {
    /// `color_format` is the format `render` will target — callers that
    /// read pixels back on this device's adapter want one `copy_texture_to_
    /// buffer` can read from directly, e.g. `Rgba8UnormSrgb`.
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> Self {
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("headless3d_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless3d_camera_buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("headless3d_camera_bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() }],
        });
        let (render3d, shadow3d) = Render3D::new(device, &camera_bgl, color_format);
        let sky_pass = SkyPass::new(device, color_format);
        Self { render3d, shadow3d, sky_pass, camera_bgl, camera_buffer, camera_bg, color_format }
    }

    /// The camera bind group layout `render` fills, in case a caller wants
    /// to build further headless pipelines sharing it (none do yet).
    pub fn camera_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.camera_bgl
    }

    pub fn color_format(&self) -> wgpu::TextureFormat {
        self.color_format
    }

    /// Render `draws` as seen by `camera` into `color_view`, with its own
    /// depth test against `depth_view` (format [`DEPTH_FORMAT`], usage
    /// `RENDER_ATTACHMENT`). Submits its own command buffer and returns
    /// once queued — the caller reads `color_view`'s texture back on its
    /// own schedule (see `ReadbackRing` for doing that without blocking).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
        camera: &Camera3D,
        lighting: &SceneLighting,
        draws: &[Draw3D],
    ) {
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera.build_uniform()));

        for (slot, d) in draws.iter().enumerate() {
            let u = InstanceUniform { model: d.model.to_cols_array_2d(), tint: d.tint, detail: [d.detail, 0.0, 0.0, 0.0] };
            queue.write_buffer(&self.render3d.instance_buffer, slot as u64 * self.render3d.instance_stride, bytemuck::bytes_of(&u));
        }

        let light_m = light_view_proj(lighting.sun_dir, lighting.shadow_center, lighting.shadow_radius.max(1.0));
        queue.write_buffer(
            &self.shadow3d.light_camera_buffer,
            0,
            bytemuck::bytes_of(&CameraUniform { view_proj: light_m.to_cols_array_2d() }),
        );
        let dir = lighting.sun_dir.normalize_or_zero();
        let light_blocks = lighting.light.blocks();
        let air = match (lighting.fog, lighting.sky) {
            (Some(f), Some(s)) => {
                let sd = s.sun_dir.normalize_or_zero();
                [
                    [s.zenith[0], s.zenith[1], s.zenith[2], f.density],
                    [s.horizon[0], s.horizon[1], s.horizon[2], f.start],
                    [sd.x, sd.y, sd.z, f.max],
                    [s.sun_colour[0], s.sun_colour[1], s.sun_colour[2], f.falloff],
                    [f.floor, 0.0, 0.0, 0.0],
                ]
            }
            _ => [[0.0; 4]; 5],
        };
        let shadow_u = ShadowUniform {
            light_view_proj: light_m.to_cols_array_2d(),
            light_dir_ambient: [dir.x, dir.y, dir.z, lighting.ambient],
            eye: [lighting.shadow_center.x, lighting.shadow_center.y, lighting.shadow_center.z, 0.0],
            wind: [0.0; 4],
            pushers: [[0.0; 4]; MAX_PUSHERS],
            sun_colour: light_blocks[0],
            sky_ambient: light_blocks[1],
            ground_wrap: light_blocks[2],
            shadow_tint: light_blocks[3],
            air_zenith: air[0],
            air_horizon: air[1],
            air_sun_dir: air[2],
            air_sun_colour: air[3],
            fog_floor: air[4],
        };
        queue.write_buffer(&self.shadow3d.uniform_buffer, 0, bytemuck::bytes_of(&shadow_u));

        if let Some(sky) = lighting.sky {
            let vp = Mat4::from_cols_array_2d(&camera.build_uniform().view_proj);
            queue.write_buffer(&self.sky_pass.uniform, 0, bytemuck::bytes_of(&SkyUniform::new(sky, vp)));
        }

        let mut lights = PointLightsUniform::default();
        lights.count[0] = lighting.point_lights.len() as u32;
        for (i, l) in lighting.point_lights.iter().enumerate() {
            lights.lights[i] = PointLightGpu { pos_radius: [l.position.x, l.position.y, l.position.z, l.radius], color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity] };
        }
        queue.write_buffer(&self.render3d.lights_buffer, 0, bytemuck::bytes_of(&lights));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("headless3d_encoder") });

        if !draws.is_empty() {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("headless3d_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(self.shadow3d.attachment()),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            spass.set_pipeline(&self.shadow3d.pipeline);
            spass.set_bind_group(0, &self.shadow3d.light_camera_bg, &[]);
            for (slot, d) in draws.iter().enumerate() {
                spass.set_vertex_buffer(0, d.mesh.vertex_buffer.slice(..));
                spass.set_index_buffer(d.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                spass.set_bind_group(1, &self.render3d.instance_bg, &[(slot as u64 * self.render3d.instance_stride) as wgpu::DynamicOffset]);
                spass.draw_indexed(0..d.mesh.index_count(), 0, 0..1);
            }
        }

        {
            let mut mpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("headless3d_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear_color), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if lighting.sky.is_some() {
                mpass.set_pipeline(&self.sky_pass.pipeline);
                mpass.set_bind_group(0, &self.sky_pass.bg, &[]);
                mpass.draw(0..3, 0..1);
            }

            if !draws.is_empty() {
                mpass.set_pipeline(&self.render3d.pipeline);
                mpass.set_bind_group(0, &self.camera_bg, &[]);
                mpass.set_bind_group(2, &self.shadow3d.sample_bg, &[]);
                mpass.set_bind_group(3, &self.render3d.lights_bg, &[]);
                for (slot, d) in draws.iter().enumerate() {
                    mpass.set_vertex_buffer(0, d.mesh.vertex_buffer.slice(..));
                    mpass.set_index_buffer(d.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    mpass.set_bind_group(1, &self.render3d.instance_bg, &[(slot as u64 * self.render3d.instance_stride) as wgpu::DynamicOffset]);
                    mpass.draw_indexed(0..d.mesh.index_count(), 0, 0..1);
                }
            }
        }

        queue.submit([encoder.finish()]);
    }
}

/// A colour + depth texture pair sized for one virtual camera, built
/// against [`Headless3D::color_format`]. One of these per camera (or per
/// cube face) is enough; reuse it across frames rather than reallocating.
pub struct RenderTarget {
    pub color: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

impl RenderTarget {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, color_format: wgpu::TextureFormat) -> Self {
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless3d_color"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless3d_depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        Self { color, color_view, depth_view, width, height }
    }
}
