//! RGBA texture upload and the camera-feed texture array.
//!
//! The six camera feeds (360/front/crawl/rear/left/right) share one
//! `texture_2d_array` so a single draw call can sample any of them by
//! layer index — wgpu requires every layer of an array texture to share
//! one size, so feed art is rasterised (or resized) to one fixed
//! `(width, height)` decided when the array is created.

/// A fixed-layer-count RGBA8 texture array holding the camera-feed
/// backgrounds, plus a plain RGBA upload path for anything else the app
/// wants to stream per frame (e.g. a future live camera or Android Auto
/// frame) without going through the atlas.
pub struct FeedArray {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    layers: u32,
}

impl FeedArray {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, layers: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui2d-feed-array"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        FeedArray { texture, view, width, height, layers }
    }

    pub fn view(&self) -> &wgpu::TextureView { &self.view }
    pub fn size(&self) -> (u32, u32) { (self.width, self.height) }
    pub fn layers(&self) -> u32 { self.layers }

    /// Upload a full frame of straight-alpha RGBA8 (`width * height * 4`
    /// bytes) into `layer`. Safe to call every frame — this is the
    /// "per-frame streaming update" path for a future live camera or
    /// Android Auto video source, as well as how feed art is loaded once
    /// at startup.
    pub fn update_layer(&self, queue: &wgpu::Queue, layer: u32, rgba: &[u8]) {
        assert!(layer < self.layers, "ui2d: feed layer {layer} out of range ({} layers)", self.layers);
        assert_eq!(rgba.len() as u32, self.width * self.height * 4, "ui2d: feed frame is the wrong size");
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(self.width * 4), rows_per_image: Some(self.height) },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
    }
}
