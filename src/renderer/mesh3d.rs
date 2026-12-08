//! The 3D vertex format and CPU-side mesh (feature `render3d`).
//!
//! # Why a separate vertex from `Vertex`
//!
//! [`crate::renderer::batch::Vertex`] is 84 bytes across 9 attributes, and
//! several of them encode assumptions that only hold on a flat plane:
//! `pattern` is a world-metre coordinate for procedural materials locked to
//! the ground, `local` is a position within a tile for intra-tile blending,
//! and `scale` is the metres-per-pixel used to fade hatching before it
//! aliases. Under perspective there is no single metres-per-pixel per frame,
//! so `scale` stops being a per-vertex quantity at all.
//!
//! Widening that type would also move two buffer caps derived from
//! `size_of::<Vertex>()` (`frame.rs`), which the repo has already been bitten
//! by twice — once producing a guard that passed and then panicked, once
//! letting a frame draw from never-uploaded contents. So: a separate,
//! smaller vertex, and the 2D path untouched.
//!
//! # Why a retained mesh rather than a `Batch`
//!
//! [`crate::renderer::batch::Batch`] is immediate-mode: it accumulates
//! vertices every frame and uploads them once per frame. That is right for
//! 2D, where what is drawn changes constantly and the geometry is cheap to
//! rebuild. It is wrong for static 3D geometry, which is the same every
//! frame and wants to live on the GPU. [`crate::renderer::mesh3d::Mesh3D`]
//! is the CPU-side data;
//! `GpuMesh3D` (in `render3d.rs`) is what it becomes once uploaded.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, IVec3, Vec2, Vec3};

use crate::terrain::{Heightfield, SampleRect};
use crate::voxel::{Voxel, VoxelVolume};

/// A single 3D vertex: position, normal, uv, colour.
///
/// 48 bytes, against the 2D `Vertex`'s 84. Position is **camera-relative**,
/// matching [`crate::renderer::camera::Camera3D`] — see that type on why the
/// eye sits at the origin.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    /// Surface normal, expected normalised. The shader renormalises after
    /// interpolation anyway, but an unnormalised normal here scales the
    /// lighting rather than only its direction.
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex3D {
    pub fn new(pos: Vec3, normal: Vec3, uv: Vec2, color: [f32; 4]) -> Self {
        Self {
            pos: pos.to_array(),
            normal: normal.to_array(),
            uv: uv.to_array(),
            color,
        }
    }

    /// The vertex buffer layout.
    ///
    /// Offsets are **derived** via `offset_of!`, not written as literals.
    /// The 2D `Vertex::desc` hand-writes nine of them, and `frame.rs`
    /// records two separate incidents caused by a hardcoded stride drifting
    /// from the real one. Deriving them means a field reorder cannot
    /// silently produce a layout that compiles and renders garbage.
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        use std::mem::offset_of;
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex3D>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: offset_of!(Vertex3D, pos) as wgpu::BufferAddress,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: offset_of!(Vertex3D, normal) as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: offset_of!(Vertex3D, uv) as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: offset_of!(Vertex3D, color) as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// CPU-side triangle mesh, ready to upload.
///
/// Indices are `u32` to match the 2D path's index buffer format, so both
/// can share `wgpu::IndexFormat::Uint32` at the draw site.
#[derive(Clone, Debug, Default)]
pub struct Mesh3D {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
}

impl Mesh3D {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Triangle count. `indices.len() / 3` — the shape every pipeline here
    /// uses is a triangle list.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Append a triangle, computing its face normal.
    ///
    /// Winding is counter-clockwise when viewed from the side the normal
    /// points toward, matching `FrontFace::Ccw`. A degenerate triangle
    /// (zero-area, so no defined normal) is dropped rather than admitted
    /// with a NaN normal, which would propagate through the shader's
    /// `normalize` and blacken every fragment it touches.
    pub fn push_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
        let cross = (b - a).cross(c - a);
        if cross.length_squared() <= 0.0 || !cross.is_finite() {
            return;
        }
        let n = cross.normalize();
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex3D::new(a, n, Vec2::ZERO, color));
        self.vertices.push(Vertex3D::new(b, n, Vec2::ZERO, color));
        self.vertices.push(Vertex3D::new(c, n, Vec2::ZERO, color));
        self.indices.extend([base, base + 1, base + 2]);
    }

    /// Append a quad as two triangles, wound so both share a face normal.
    pub fn push_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [f32; 4]) {
        self.push_triangle(a, b, c, color);
        self.push_triangle(a, c, d, color);
    }

    /// An axis-aligned box centred on `center` with the given full extents.
    ///
    /// Here because a 3D path with no geometry at all cannot be seen to
    /// work, and a box is the smallest thing that shows perspective,
    /// depth ordering and per-face lighting at once. Faces are wound
    /// outward, so back-face culling keeps the interior hidden.
    pub fn push_box(&mut self, center: Vec3, size: Vec3, color: [f32; 4]) {
        let h = size * 0.5;
        let (x0, y0, z0) = (center.x - h.x, center.y - h.y, center.z - h.z);
        let (x1, y1, z1) = (center.x + h.x, center.y + h.y, center.z + h.z);

        let p = [
            Vec3::new(x0, y0, z0), // 0
            Vec3::new(x1, y0, z0), // 1
            Vec3::new(x1, y1, z0), // 2
            Vec3::new(x0, y1, z0), // 3
            Vec3::new(x0, y0, z1), // 4
            Vec3::new(x1, y0, z1), // 5
            Vec3::new(x1, y1, z1), // 6
            Vec3::new(x0, y1, z1), // 7
        ];

        self.push_quad(p[4], p[5], p[6], p[7], color); // +Z (up)
        self.push_quad(p[1], p[0], p[3], p[2], color); // -Z (down)
        self.push_quad(p[0], p[1], p[5], p[4], color); // -Y
        self.push_quad(p[2], p[3], p[7], p[6], color); // +Y
        self.push_quad(p[3], p[0], p[4], p[7], color); // -X
        self.push_quad(p[1], p[2], p[6], p[5], color); // +X
    }

    /// A UV sphere centred on `center`, flat-shaded like everything else.
    ///
    /// Sixteen slices by eight stacks: round enough at the distances this
    /// engine's cameras sit at, and small enough that a handful of them
    /// on one body is not the mesh's whole vertex budget.
    ///
    /// Every latitude band is emitted as quads, poles included. At the
    /// poles one edge of each quad has zero length, so its second
    /// triangle is degenerate — and [`Mesh3D::push_triangle`] drops
    /// degenerates rather than admitting a NaN normal. That is what lets
    /// this loop stay uniform instead of special-casing the caps.
    pub fn push_sphere(&mut self, center: Vec3, radius: f32, color: [f32; 4]) {
        const SLICES: usize = 16;
        const STACKS: usize = 8;
        use std::f32::consts::PI;

        let at = |i: usize, j: usize| {
            let phi = PI * i as f32 / STACKS as f32;
            let theta = 2.0 * PI * j as f32 / SLICES as f32;
            center
                + radius
                    * Vec3::new(phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos())
        };

        for i in 0..STACKS {
            for j in 0..SLICES {
                // Wound so the face normal points outward: down the
                // stack first, then round the slice, which is
                // counter-clockwise seen from outside the sphere.
                self.push_quad(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1), color);
            }
        }
    }

    /// Append the part of a heightfield covering `samples`, as the same
    /// triangles [`Heightfield::height`] interpolates across, so what is
    /// drawn is exactly what a body rests on.
    ///
    /// Positions are relative to `origin` and computed in `f64` before the
    /// cast, so a chunk far from the world origin keeps its precision:
    /// place the mesh with a model matrix at `origin - camera`, the same
    /// camera-relative contract every other mesh follows.
    ///
    /// Vertices are shared between the triangles around them and carry the
    /// ground's *smoothed* normal, so hills shade as hills rather than as
    /// facets. `colour` picks each vertex's colour from its world position
    /// and that normal — height bands, slope, whatever the game wants.
    ///
    /// Wound counter-clockwise seen from above, the side back-face culling
    /// keeps.
    pub fn push_heightfield(
        &mut self,
        field: &Heightfield,
        samples: SampleRect,
        origin: DVec3,
        colour: impl Fn(DVec3, DVec3) -> [f32; 4],
    ) {
        self.push_heightfield_masked(field, samples, origin, colour, |_, _| true);
    }

    /// [`Self::push_heightfield`], leaving out every cell for which `keep`
    /// is false. A cell is named by its minimum sample, `(i, j)`.
    ///
    /// A heightfield is one surface with no holes in it, and sometimes the
    /// ground has to have one: where a tunnel mouth leaves the surface for
    /// a voxel volume behind it, the cell drawn across the mouth would wall
    /// it off. The game leaves those cells out and covers the edge with a
    /// structure. This changes only what is drawn; the field underneath,
    /// and so what a body rests on, is untouched.
    pub fn push_heightfield_masked(
        &mut self,
        field: &Heightfield,
        samples: SampleRect,
        origin: DVec3,
        colour: impl Fn(DVec3, DVec3) -> [f32; 4],
        keep: impl Fn(u32, u32) -> bool,
    ) {
        let (nx, ny) = field.dims();
        let (i0, j0) = (samples.min.0.min(nx - 1), samples.min.1.min(ny - 1));
        let (i1, j1) = (samples.max.0.min(nx - 1), samples.max.1.min(ny - 1));
        if i1 <= i0 || j1 <= j0 {
            return;
        }
        let w = i1 - i0 + 1;
        let base = self.vertices.len() as u32;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let xy = field.sample_pos(i, j);
                let world = DVec3::new(xy.x, xy.y, field.sample(i, j));
                let n = field.smooth_normal(xy, field.spacing());
                self.vertices.push(Vertex3D::new(
                    (world - origin).as_vec3(),
                    n.as_vec3(),
                    Vec2::new((i - i0) as f32, (j - j0) as f32),
                    colour(world, n),
                ));
            }
        }
        let at = |i: u32, j: u32| base + (i - i0) + (j - j0) * w;
        for j in j0..j1 {
            for i in i0..i1 {
                if !keep(i, j) {
                    continue;
                }
                // Split along (0,0)-(1,1), matching `Heightfield`.
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                self.indices.extend([a, b, c, a, c, d]);
            }
        }
    }

    /// Append the rock faces of one chunk of a voxel volume: every face of a
    /// solid voxel that borders air.
    ///
    /// Each face is wound to face **into the air**, which is where anyone
    /// looking at it stands. A face against another solid voxel, or against
    /// the outside of the volume, is never drawn, so rock nobody has dug
    /// into costs nothing. That also means that from outside a tunnel, back-
    /// face culling hides the near walls, and the tunnel shows as a
    /// cutaway.
    ///
    /// Positions are relative to `origin`, computed in `f64` before the
    /// cast, the same camera-relative contract as [`Self::push_heightfield`].
    /// `colour` picks each face's colour from its voxel's coordinate and
    /// contents, or returns `None` to leave that voxel undrawn: rock a game
    /// knows is hidden, such as what lies under a heightfield it draws
    /// instead.
    ///
    /// Faces only, one quad each. Greedy merging of neighbouring faces is
    /// the obvious next step if a chunk's triangle count starts to matter.
    pub fn push_voxel_chunk(
        &mut self,
        volume: &VoxelVolume,
        chunk: IVec3,
        origin: DVec3,
        colour: impl Fn(IVec3, Voxel) -> Option<[f32; 4]>,
    ) {
        let Some((min, max)) = volume.chunk_bounds(chunk) else { return };
        let s = volume.voxel_size();
        // The corners of a unit cube, and each face as four of them, in
        // the order `push_box` uses: counter-clockwise seen from outside.
        const FACES: [(IVec3, [usize; 4]); 6] = [
            (IVec3::Z, [4, 5, 6, 7]),
            (IVec3::NEG_Z, [1, 0, 3, 2]),
            (IVec3::NEG_Y, [0, 1, 5, 4]),
            (IVec3::Y, [2, 3, 7, 6]),
            (IVec3::NEG_X, [3, 0, 4, 7]),
            (IVec3::X, [1, 2, 6, 5]),
        ];
        for z in min.z..max.z {
            for y in min.y..max.y {
                for x in min.x..max.x {
                    let p = IVec3::new(x, y, z);
                    let Some(v) = volume.get(p).filter(|v| !v.is_air()) else { continue };
                    let Some(c) = colour(p, v) else { continue };
                    let lo = volume.voxel_min(p) - origin;
                    let corner = |k: usize| {
                        // `push_box`'s numbering: 1 and 2 are +x, 2 and 3
                        // are +y, 4 to 7 are the top.
                        let (bx, by) = ((k & 1) ^ ((k >> 1) & 1), (k >> 1) & 1);
                        let o = DVec3::new(bx as f64, by as f64, (k >> 2) as f64);
                        (lo + o * s).as_vec3()
                    };
                    for (dir, q) in FACES {
                        if volume.get(p + dir) != Some(Voxel::AIR) {
                            continue;
                        }
                        // Wound outward from the voxel, which is into the
                        // air beside it.
                        self.push_quad(corner(q[0]), corner(q[1]), corner(q[2]), corner(q[3]), c);
                    }
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout must describe the struct it claims to. A mismatch here
    /// is not a compile error — it renders garbage, or reads past the
    /// buffer.
    #[test]
    fn the_vertex_layout_matches_the_struct() {
        let d = Vertex3D::desc();
        assert_eq!(
            d.array_stride,
            std::mem::size_of::<Vertex3D>() as wgpu::BufferAddress,
        );

        // Every attribute must sit inside the stride, and the formats must
        // sum to no more than it.
        let mut covered = 0u64;
        for a in d.attributes {
            let size = match a.format {
                wgpu::VertexFormat::Float32x2 => 8,
                wgpu::VertexFormat::Float32x3 => 12,
                wgpu::VertexFormat::Float32x4 => 16,
                f => panic!("unexpected format {f:?}"),
            };
            assert!(
                a.offset + size <= d.array_stride,
                "attribute at offset {} ({} bytes) runs past the {}-byte stride",
                a.offset,
                size,
                d.array_stride,
            );
            covered += size;
        }
        assert!(covered <= d.array_stride);
    }

    /// Shader locations must match `shader3d.wgsl`'s `@location` values, in
    /// order. Nothing else checks this: a mismatch binds normals to the uv
    /// slot and draws nonsense.
    #[test]
    fn shader_locations_are_sequential_from_zero() {
        let d = Vertex3D::desc();
        let locs: Vec<u32> = d.attributes.iter().map(|a| a.shader_location).collect();
        assert_eq!(locs, vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_triangle_gets_an_outward_normal() {
        let mut m = Mesh3D::new();
        // CCW seen from +Z, so the normal should point +Z.
        m.push_triangle(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            [1.0; 4],
        );
        assert_eq!(m.triangle_count(), 1);
        for v in &m.vertices {
            assert!(
                (Vec3::from(v.normal) - Vec3::Z).length() < 1e-5,
                "expected +Z normal, got {:?}",
                v.normal,
            );
        }
    }

    /// A zero-area triangle has no normal. Admitting one would put NaN in
    /// the buffer, and the shader's `normalize` turns that into black
    /// fragments rather than an error anyone can trace.
    #[test]
    fn a_degenerate_triangle_is_dropped_rather_than_given_a_nan_normal() {
        let mut m = Mesh3D::new();
        m.push_triangle(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, [1.0; 4]);
        m.push_triangle(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0), // collinear
            [1.0; 4],
        );
        assert!(m.is_empty(), "degenerate triangles should not be admitted");
        assert!(m.vertices.iter().all(|v| Vec3::from(v.normal).is_finite()));
    }

    #[test]
    fn a_box_has_twelve_triangles_and_finite_normals() {
        let mut m = Mesh3D::new();
        m.push_box(Vec3::ZERO, Vec3::splat(2.0), [1.0; 4]);
        assert_eq!(m.triangle_count(), 12, "6 faces x 2 triangles");
        assert!(m.vertices.iter().all(|v| Vec3::from(v.normal).is_finite()));
    }

    /// Each face should point away from the centre. If a face is wound the
    /// wrong way its normal points inward, and with back-face culling on
    /// it vanishes — a bug that looks like a hole in the geometry.
    #[test]
    fn every_box_face_is_wound_outward() {
        let mut m = Mesh3D::new();
        m.push_box(Vec3::ZERO, Vec3::splat(2.0), [1.0; 4]);
        for v in &m.vertices {
            let pos = Vec3::from(v.pos);
            let n = Vec3::from(v.normal);
            assert!(
                pos.dot(n) > 0.0,
                "face at {pos:?} has inward normal {n:?} — it would be culled",
            );
        }
    }

    /// The drawn surface is the collision surface: every triangle's
    /// vertices sit on the field, the split matches `Heightfield::height`,
    /// and every face points up, so culling keeps it.
    #[test]
    fn a_heightfield_mesh_is_the_surface_bodies_rest_on() {
        let mut f = Heightfield::from_fn(glam::DVec2::new(10.0, -4.0), 0.5, (6, 5), |p| (p.x * 0.7).sin() + 0.2 * p.y);
        f.set(2, 2, 3.0); // a spike, so the diagonal choice matters
        let origin = DVec3::new(10.0, -4.0, 0.0);
        let mut m = Mesh3D::new();
        m.push_heightfield(&f, SampleRect { min: (0, 0), max: (5, 4) }, origin, |_, _| [1.0; 4]);
        assert_eq!(m.vertices.len(), 30);
        assert_eq!(m.triangle_count(), 5 * 4 * 2);
        for tri in m.indices.chunks(3) {
            let p: Vec<Vec3> = tri.iter().map(|&k| m.vertices[k as usize].pos.into()).collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            assert!(n.z > 0.0, "triangle {tri:?} faces down and would be culled");
            // The centroid lies on the field's own interpolated surface.
            let c = (p[0] + p[1] + p[2]) / 3.0;
            let world = origin + c.as_dvec3();
            let want = f.height(glam::DVec2::new(world.x, world.y));
            assert!((world.z - want).abs() < 1e-4, "centroid {world:?} off the surface by {}", world.z - want);
        }
        for v in &m.vertices {
            let n: Vec3 = v.normal.into();
            assert!((n.length() - 1.0).abs() < 1e-5 && n.z > 0.0);
        }
    }

    /// Two chunks sharing an edge share its samples exactly, so there is
    /// no crack between them.
    #[test]
    fn neighbouring_heightfield_chunks_meet_without_a_crack() {
        let f = Heightfield::from_fn(glam::DVec2::ZERO, 1.0, (9, 5), |p| p.x * p.y * 0.1);
        let (mut a, mut b) = (Mesh3D::new(), Mesh3D::new());
        a.push_heightfield(&f, SampleRect { min: (0, 0), max: (4, 4) }, DVec3::ZERO, |_, _| [1.0; 4]);
        b.push_heightfield(&f, SampleRect { min: (4, 0), max: (8, 4) }, DVec3::ZERO, |_, _| [1.0; 4]);
        let edge = |m: &Mesh3D| -> Vec<[f32; 3]> {
            let mut e: Vec<[f32; 3]> = m.vertices.iter().map(|v| v.pos).filter(|p| p[0] == 4.0).collect();
            e.sort_by(|x, y| x[1].total_cmp(&y[1]));
            e
        };
        assert_eq!(edge(&a), edge(&b));
        assert_eq!(edge(&a).len(), 5);
    }

    /// A masked cell loses its two triangles and nothing else.
    #[test]
    fn a_masked_heightfield_cell_is_left_out() {
        let f = Heightfield::from_fn(glam::DVec2::ZERO, 1.0, (4, 4), |_| 0.0);
        let mut m = Mesh3D::new();
        m.push_heightfield_masked(&f, SampleRect { min: (0, 0), max: (3, 3) }, DVec3::ZERO, |_, _| [1.0; 4], |i, j| (i, j) != (1, 2));
        assert_eq!(m.triangle_count(), 3 * 3 * 2 - 2);
        // No triangle covers the missing cell's centre.
        for tri in m.indices.chunks(3) {
            let c: Vec3 = tri.iter().map(|&k| Vec3::from(m.vertices[k as usize].pos)).sum::<Vec3>() / 3.0;
            assert!(!(c.x > 1.0 && c.x < 2.0 && c.y > 2.0 && c.y < 3.0), "a triangle is still drawn in the masked cell");
        }
    }

    fn rock_with_holes(holes: &[IVec3]) -> VoxelVolume {
        let mut v = VoxelVolume::new(DVec3::ZERO, 0.5, IVec3::splat(8), Box::new(|_| Voxel::new(1, 0)));
        for &p in holes {
            v.set(p, Voxel::AIR);
        }
        v
    }

    /// Rock nobody has dug into draws nothing, the volume's own boundary
    /// included.
    #[test]
    fn solid_rock_draws_nothing() {
        let v = rock_with_holes(&[]);
        let mut m = Mesh3D::new();
        m.push_voxel_chunk(&v, IVec3::ZERO, DVec3::ZERO, |_, _| Some([1.0; 4]));
        assert!(m.is_empty());
    }

    /// One hollow voxel shows the six faces around it, each facing into
    /// the hole, on the hole's own faces.
    #[test]
    fn a_hole_is_lined_by_six_inward_faces() {
        let hole = IVec3::new(3, 4, 5);
        let v = rock_with_holes(&[hole]);
        let mut m = Mesh3D::new();
        m.push_voxel_chunk(&v, IVec3::ZERO, DVec3::ZERO, |_, _| Some([1.0; 4]));
        assert_eq!(m.triangle_count(), 12);
        let centre = v.voxel_centre(hole).as_vec3();
        for tri in m.indices.chunks(3) {
            let p: Vec<Vec3> = tri.iter().map(|&k| m.vertices[k as usize].pos.into()).collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            let c = (p[0] + p[1] + p[2]) / 3.0;
            // On the hole's surface, a quarter metre from its centre...
            assert!(((c - centre).abs().max_element() - 0.25).abs() < 1e-5, "face at {c:?} is not on the hole");
            // ...and facing toward the centre, so culling keeps it for an
            // eye inside the hole.
            assert!(n.dot(centre - c) > 0.0, "face at {c:?} faces away from the hole");
        }
    }

    /// Two holes side by side share no face between them.
    #[test]
    fn neighbouring_holes_open_into_each_other() {
        let v = rock_with_holes(&[IVec3::new(2, 2, 2), IVec3::new(3, 2, 2)]);
        let mut m = Mesh3D::new();
        m.push_voxel_chunk(&v, IVec3::ZERO, DVec3::ZERO, |_, _| Some([1.0; 4]));
        assert_eq!(m.triangle_count(), 10 * 2);
    }

    /// A voxel the game declines to colour draws nothing, though it is rock
    /// beside air.
    #[test]
    fn an_uncoloured_voxel_is_not_drawn() {
        let hole = IVec3::new(3, 4, 5);
        let v = rock_with_holes(&[hole]);
        let mut m = Mesh3D::new();
        m.push_voxel_chunk(&v, IVec3::ZERO, DVec3::ZERO, |p, _| (p != hole + IVec3::Z).then_some([1.0; 4]));
        assert_eq!(m.triangle_count(), 10);
    }
}
