//! Encoding her into a frame: the shadow pass, the morph/hair compute pass,
//! and the opaque/cutout/soft draw calls themselves. Also [`Targets`], the
//! colour+depth attachments a caller renders her into.

use crate::character::format::{MAT_CUTOUT, MAT_DOUBLE_SIDED};

use super::{CharacterGpu, SceneU, CAM_STRIDE, DEPTH_FORMAT, FLESH_AT, MAX_SPOTS, MORPH_STRIDE};

impl CharacterGpu {
    /// Begin this frame's shadow pass (cleared): draw her into it with
    /// [`CharacterGpu::draw_shadow`], then any other casters. Encode it
    /// after the morphs and `set_lights`, before the passes that sample it.
    pub fn shadow_pass<'e>(&'e self, enc: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("char shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None, occlusion_query_set: None,
        })
    }

    /// Her opaque materials into the shadow pass (cutouts like hair don't cast).
    /// A no-op when built with `CharacterGpuOpts { shadows: false, .. }`
    /// (the shadow pipelines are skipped entirely at setup, not just unused).
    pub fn draw_shadow<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let Some(shadow_pipe) = &self.shadow_pipe else { return };
        pass.set_pipeline(shadow_pipe);
        pass.set_bind_group(0, &self.shadow_bg, &[]);
        pass.set_vertex_buffer(0, self.pos_work.slice(..));
        pass.set_vertex_buffer(1, self.attrs.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        for s in &self.submeshes {
            let m = s.material as usize;
            if self.mats[m].1 & MAT_CUTOUT != 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.draw_indexed(s.first..s.first + s.count, 0, 0..1);
        }
        let Some(shadow_cut_pipe) = &self.shadow_cut_pipe else { return };
        pass.set_pipeline(shadow_cut_pipe);
        for s in &self.submeshes {
            let m = s.material as usize;
            let (bg, flags) = &self.mats[m];
            if flags & MAT_CUTOUT == 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(s.first..s.first + s.count, 0, 0..1);
        }
    }

    /// Reset positions and apply morph `weights` (index = morph order in
    /// the file), and step her hair ([`crate::character::hair_sim::HairSim`])
    /// and cloth ([`crate::character::cloth_sim::ClothSim`]).
    /// Must be encoded after [`CharacterGpu::upload`] and before any pass
    /// that draws.
    pub fn encode_morphs(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, weights: &[f32]) {
        enc.copy_buffer_to_buffer(&self.pos_base, 0, &self.pos_work, 0, self.pos_bytes);
        self.encode_deltas(queue, enc, weights);
        self.hair.encode(queue, enc, self.hair_dt);
        if let Some(cloth) = &self.cloth { cloth.encode(queue, enc, self.hair_dt, &self.hidden); }
        if let Some(flesh) = &self.flesh {
            flesh.encode(queue, enc, self.hair_dt);
            let at = (std::mem::size_of::<SceneU>() + FLESH_AT + MAX_SPOTS * 48) as u64;
            enc.copy_buffer_to_buffer(&flesh.out, 0, &self.scene, at, flesh.out.size());
        }
    }

    fn encode_deltas(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, weights: &[f32]) {
        let Some(bg) = &self.morph_bg else { return };
        let active: Vec<usize> = (0..self.morph_ranges.len()).filter(|&i| weights.get(i).is_some_and(|w| w.abs() > 1e-3)).collect();
        if active.is_empty() { return; }
        for &i in &active {
            let (first, count) = self.morph_ranges[i];
            let p: [u32; 4] = [first, count, weights[i].to_bits(), 0];
            queue.write_buffer(&self.morph_params, i as u64 * MORPH_STRIDE, bytemuck::bytes_of(&p));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("char morph"), timestamp_writes: None });
        pass.set_pipeline(&self.morph_pipe);
        for &i in &active {
            pass.set_bind_group(0, bg, &[(i as u64 * MORPH_STRIDE) as u32]);
            pass.dispatch_workgroups(self.morph_ranges[i].1.div_ceil(64), 1, 1);
        }
    }

    /// Draw into an open pass using view slot `view`.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, view: u32) {
        pass.set_bind_group(0, &self.frame_bg, &[(view as u64 * CAM_STRIDE) as u32]);
        pass.set_vertex_buffer(0, self.pos_work.slice(..));
        pass.set_vertex_buffer(1, self.attrs.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        let masked = self.cutout_masked.as_ref().filter(|_| self.premultiply_cutout);
        let cut_pipes: Vec<&wgpu::RenderPipeline> = match &self.cutout_prepass {
            Some((depth, equal)) => vec![depth, equal],
            None => vec![masked.unwrap_or(&self.cutout)],
        };
        for (cut, pipe) in std::iter::once((false, &self.opaque)).chain(cut_pipes.into_iter().map(|p| (true, p))) {
            pass.set_pipeline(pipe);
            for s in &self.submeshes {
                let m = s.material as usize;
                let (bg, flags) = &self.mats[m];
                if ((flags & (MAT_CUTOUT | MAT_DOUBLE_SIDED)) != 0) != cut || self.hidden.get(m) == Some(&true) { continue; }
                let plain = self.untextured && flags & MAT_CUTOUT == 0;
                pass.set_bind_group(1, if plain { &self.plain[m] } else { bg }, &[]);
                // Instance 1 tells the vertex shader it's rigid.
                let r = (self.rigid.get(m) == Some(&true)) as u32;
                pass.draw_indexed(s.first..s.first + s.count, 0, r..r + 1);
            }
        }
        if !self.soft_on.load(std::sync::atomic::Ordering::Relaxed) { return; }
        pass.set_pipeline(&self.soft);
        for s in &self.submeshes {
            let m = s.material as usize;
            let (bg, flags) = &self.mats[m];
            if flags & MAT_CUTOUT == 0 || self.hidden.get(m) == Some(&true) { continue; }
            pass.set_bind_group(1, bg, &[]);
            let r = (self.rigid.get(m) == Some(&true)) as u32;
            pass.draw_indexed(s.first..s.first + s.count, 0, r..r + 1);
        }
    }
}

/// Colour (MSAA) + depth attachments for one view size.
pub struct Targets {
    pub msaa: Option<wgpu::TextureView>,
    pub depth: wgpu::TextureView,
    pub size: (u32, u32),
}

impl Targets {
    pub fn new(device: &wgpu::Device, size: (u32, u32), color: wgpu::TextureFormat, samples: u32) -> Self {
        let mk = |format, label| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label), size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        }).create_view(&Default::default());
        Targets { msaa: (samples > 1).then(|| mk(color, "char msaa")), depth: mk(DEPTH_FORMAT, "char depth"), size }
    }

    /// Begin a pass that renders here and resolves into `out`.
    pub fn pass<'e>(&'e self, enc: &'e mut wgpu::CommandEncoder, out: &'e wgpu::TextureView, clear: wgpu::Color) -> wgpu::RenderPass<'e> {
        self.pass_with(enc, out, clear, None)
    }

    /// `pass`, with GPU timestamp queries at the pass boundary (`Features::TIMESTAMP_QUERY`) for a
    /// caller measuring its own frame time -- `None` is exactly `pass`'s own behaviour.
    pub fn pass_with<'e>(
        &'e self, enc: &'e mut wgpu::CommandEncoder, out: &'e wgpu::TextureView, clear: wgpu::Color,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'e>>,
    ) -> wgpu::RenderPass<'e> {
        let (view, resolve) = match &self.msaa { Some(m) => (m, Some(out)), None => (out, None) };
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("char"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view, resolve_target: resolve,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store } },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes, occlusion_query_set: None,
        })
    }
}
