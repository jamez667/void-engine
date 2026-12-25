# 02 — Cloth: loose garments that hang and swing on a skinned character

Status: Partial — all sections built and tested headless (GPU test: tube skirt swung past a capsule); first garment (Dancing Dress skirt) in, on voxels; painted cloth (§Painted cloth) built but unused: at 1 cm the two-iteration Jacobi solve doesn't converge (it tore and crumpled), so nothing is painted
Updated: 2026-12-25

Governs `src/character/cloth_sim/` (build, sim, `cloth.wgsl`), the swing
buffers shared with `src/character/hair_sim/`, `swung()` in
`src/character/character.wgsl`, and `CharacterGpuOpts::cloth` in
`src/character/gpu/setup.rs`.

## Principle

Cloth only ever adds to skinning; it never replaces it. Every garment is
skinned to the body as exported, and the sim moves its loose parts off that
skinned place. Where a garment hugs the body it stays exactly skinned; where
it leaves the body (a skirt below the hips, a hanging sleeve) it hangs under
gravity, swings with momentum and keeps out of the legs. Turn the sim off —
no compute, a device that can't run it, the phone — and the garment is what
it was before: skinned, rigid, correct at rest.

## Shared swing

Hair and cloth are two sims writing one result. Each sim owns particles in
one index space (hair `[0, nh)`, cloth `[nh, nh + nc)`, at most 65 535 in all:
the bind words hold u16 indices). Each particle has a world-space
displacement in one `disp` buffer: where the sim put it, minus where its
skin carries its rest position. Each vertex has one bind entry (three words:
four u16 particle indices and four unorm8 weights; zero weights for a vertex
no sim moves). The vertex shaders — the main pass and both shadow passes —
add `swung(vertex)`, the weighted sum of its particles' displacements, after
skinning. So a garment's shadow swings with it, and a new sim needs no new
vertex bindings (the phone's storage-buffer budget is tight).

Both sims step at a fixed 60 Hz (cloth splits each step into 16 substeps:
many short steps hold a hanging weight far stiffer than more iterations of
one long step). Each frame steps the whole steps owed and
carries the remainder, so a 90 Hz display runs 60 steps a second, not 90; a
frame may take no step, and then the displacements stand. A frame over a
quarter second (or the first) starts the sim at rest.

Both need more than wgpu's default 8 storage buffers per shader stage. A
wgpu device reports the limits it was created with, not the adapter's, so
devices for a character are made with `CharacterGpu::required_limits`
(the adapter's count, up to 16). A device under the need runs without the
sim — the garment stays skinned.

## Which garments

The caller names them: `CharacterGpuOpts::cloth` is a function from
material name to a role.

- `Sim(strength)` — the material's vertices are cloth. `strength` (0–1) is
  DAZ's "Dynamics Strength": how far its loose parts may stray.
- `Follow` — linings and underlayers: no particles of their own; each vertex
  binds to the nearest particles of the `Sim` cloth around it, so a lining
  moves with its shell and can't poke through it.
- `Skinned` — skinned as exported (everything else, including tight garments).

A garment is its materials' names up to the second ` | ` (`Outfit X |
Piece`); its outfit, up to the first. A garment whose `Sim` materials are
all hidden isn't stepped, and starts at rest when shown again: only what
she's wearing costs anything.

Cloth is laid out first, up to half the particle space; hair takes what's
left. A garment set too big for its share is laid out in coarser cells (the
voxel grows until it fits).

## Painted cloth

Which of a `Sim` garment's vertices hang free is painted on it: a vertex
group named `cloth` in Blender, 0 (skinned) to 1 (as loose as its
material's strength allows). The exporter writes it as a per-vertex stream
(`cloth`, beside `pos`/`nrm`/...) when any mesh has the group; the packer
puts it in the `.vchar` as a trailing per-vertex byte array, which any
reader without it skips and a file without it reads as empty.

A garment with a painted vertex is simulated on its own mesh, not on
voxel cells: the part that moves gets every vertex the garment was modelled
with (the Dancing Dress skirt: some 13 700, about 1 cm apart), and the rest
gets none. A garment nobody painted falls back to the voxel layout below.

## Building (once, at load, CPU)

- **Particles, painted.** Each painted vertex is a particle (vertices split
  only by a UV seam or a hard normal are welded into one), with its own skin
  weights; so is each unpainted vertex sharing a triangle with one, pinned:
  the seam where free cloth meets skinned. Every other vertex of the
  garment has no particle and stays skinned. Its strength is its material's
  times its paint. Self-collision thickness follows the painted mesh's
  median edge instead of the voxel. A painted garment over budget falls
  back to voxels.
- **Particles, voxel.** Each unpainted `Sim` garment's vertices are binned
  into 2.5 cm cells (hair's voxel); a particle sits at each cell's centroid,
  with the averaged skin weights of its vertices (top four).
- **Edges.** Two particles are joined if a triangle of the garment joins
  their cells (stretch), or if they share a neighbour (bend). Panels that
  share no triangle share no edge. A stretch edge keeps its rest length. A
  bend edge only stops a crease: it pushes, never pulls, from 0.7 of the
  cloth laid flat between its ends (through their nearest shared
  neighbour; about a right angle). Kept at its modelled length, it held the
  skirt in its exported shape; at laid flat, it stood the skirt out like
  card.
- **Pins and reach.** A painted particle within 1.5 cm of the body's skin
  at rest is pinned: skin anywhere but the legs, which part under a skirt,
  and the hips (the `pelvis` bone's skin): a skirt pinned there only hung
  from below them, standing off her waist as modelled; nor the arms (from
  `upper_arm` on), which hang beside a skirt at rest: pinned to her hands,
  its sides stuck out below her waist. A voxel garment is pinned all along
  its waist seam, on her skin or not (a waistband is sewn on): of the loops
  of open edges round its mesh (vertices split only for their texture
  counted as one), the one highest on average (the other is its hem): every
  vertex of that loop, by its edges alone (picked by height round it, the
  row dropped out where a ruffle at her waist hung lower, and sank into
  her there). Pinned by height instead
  (each spot's top), a skirt modelled flaring out from her hip was pinned
  down that flare too and stood out there.
  Pinned wherever a skirt touched her belly, a hand's breadth below her
  waist, it stood stiff down to there and creased where it began to hang;
  pinned only where its pleats touched her, it hung loose from its waist
  between them and creased there; below its top the body's shapes keep it
  off her. A pinned particle stays exactly skinned, as is any particle of
  strength 0. Every other particle keeps its path distance `d` through the
  edges to its nearest pin, and may be no further than that from the pin's
  current place (a long-range tether, so the skirt can't stretch however
  many iterations it gets); and gets a *reach*, how far it may stray from
  its own skinned place: `d² / (d + 25 cm)` times its material's strength,
  little just below the pins and about `d` further down, so the cloth turns
  from its pinned top into its swing over a hand's breadth (allowed `d` at
  once, it bent all of it at the pins' edge: a crease; easing in over 10 cm,
  its top few cm sagged down her hips, which widen under it, and her hips
  showed through just under its waist). A waistband is
  pinned; a skirt's hem may swing nearly as far as the skirt is long; a
  lace with strength 0.5 only half that.
- **Binding.** A painted garment's vertex binds wholly to its own particle,
  as does a voxel garment's waist seam vertex (sewn to the waistband: bound
  with the swing below it, it pulled off the band and her skin showed).
  A voxel garment's vertex binds to the triangle of particles (its cell's
  and its neighbours', joined each to each by edges) it lies over, by its
  barycentric coordinates in that triangle's plane, the smallest such
  triangle; past the sheet's edge, the one it's least outside, its weights
  clamped. Those follow an offset that changes steadily across the cloth
  exactly; distance weights (inverse distance, as hair's) left each vertex
  a few millimetres off a hanging skirt's smooth surface, every vertex
  differently, and the garment's triangles showed as crumples. Only the
  cloth's own triangles, so neighbouring vertices pick alike: any three of
  the neighbours let them pick different, overlapping ones, and where a
  skirt's pinned waist met its swing the offsets jumped vertex to vertex.
  A vertex near no triangle falls back to its four nearest by inverse
  distance; `Follow` vertices too, to the nearest `Sim` particles.

## A step

Each substep:

0. **Clear** (`cs_clear`): empty the self-collision hash.
1. **Target** (`cs_target`): skin each particle's rest position with its
   weights, interpolated across the step's substeps. Carry it with its
   skin's move, keep its own swing (damped, and across the cloth damped
   more: air, so a flat sheet falls about 1.2 m/s at most while one edge on
   falls freely; how much of each, and the friction below, is the
   sim's `Fabric`, `Fabric::NYLON` unless set), add gravity; then insert the
   particle in the hash (cells the cloth's thickness wide). A particle whose target moved further than 0.3 m in a step (a
   teleport), or whose garment was just put on, starts at its target.
2. **Solve** (`cs_solve`, two Jacobi iterations reading one position
   buffer and writing the other): edges back toward their rest lengths
   (stretch stiff, but a tenth as stiff squashed: a flared skirt hanging
   gathers its hem in smoothly rather than buckling into crumples; bend soft, its `Fabric` share given per step and split
   over every solve, so more substeps don't stiffen it; corrections averaged, over-relaxed ×1.5, all
   of it against a pinned end); then apart from any particle of the cloth
   within its thickness (0.8 of a cell), or for near neighbours 0.4 of how
   far apart they sit at rest (so they can gather); then within its reach of
   its target; then out of the body shapes; then inside the tether to its pin
   (after the body shapes: a padded shape bulging past the waist shoved the
   skirt's top ring off its pins, its edges 7× their length); then the caller's capsules (hands: always out
   on her body's side, toward the middle of her nearest body shape, so a
   hand that dips into the skirt is never caught inside it) and boxes (a
   seat, kept a cloth thickness off, so a triangle over a box's edge doesn't
   cut the corner), and above the floor. A held particle
   (`ClothSim::grab`: a hand, a mouse) and the cloth within 1.5 thicknesses
   of it at rest go where it's held, keeping their rest offsets. Pinned particles sit on
   their targets.
3. **Her skin** (`cs_mesh`, when on): out of her skin (§Colliders).
4. **Finish** (`cs_finish`): friction where it rests on the floor or a box.
   A particle that went non-finite is put back on its target.

After a step's last substep:

5. **Smooth** (`cs_smooth`, then `cs_smooth_disp`/`cs_smooth_ys` back
   and forth, three passes in all): where each particle is shown: its offset
   from its target averaged with its neighbours' (stretch and bend edges,
   two rings round) each pass, so the garment takes the cloth's swing and folds but not
   its particles' own crinkle, finer than the garment's modelled detail.
   No more: each pass also shrinks the offsets toward none, and at thirteen
   the skirt was shown holding its exported shape however the cloth hung.
   Pinned particles stay on their targets. The sim keeps the unsmoothed
   positions.
6. **Show** (`cs_show`): out of her skin again (§Colliders; smoothing eases
   a free particle toward its target, which just under a pin, a belt, can be
   inside her), then `disp = shown − target`, `disp.w` 1 (0 for none,
   as hair writes), and in `disp`'s second half its turn since rest: the
   shortest rotation (a quaternion) from the way the cloth faces at its
   targets to the way it faces as shown. The facing's sign follows the
   mesh's winding however the cloth folds: the build puts first each
   particle's two stretch edges that turn the way its triangles faced at
   rest, and the facing is every edge's turn summed that way.
7. **Smooth the turns** (`cs_turn_ys`/`cs_turn_disp` back and forth, six
   passes): each turn averaged with its neighbours' (two rings round, signs
   matched). A facing is the cloth's slope, rougher than its place: each
   particle's own turn lit a smoothly hanging skirt in blotches.

Each pass is one dispatch over all particles, so the step scales across the
GPU (hair's step is a single workgroup; cloth can't settle a tree like hair).

## Seeing it

`CharacterGpu::debug_view` replaces her shading with one of seven views
(character.wgsl `debug_view`; `scene.look.w`), to tell what makes a
surface look wrong: clay (plain grey by its smooth normals, no texture or
shadow), facets (grey by each triangle's own normal: the geometry's dents,
which smooth normals hide), the shaded normal as colour, the key light's
shadow alone, how far the sims swung it (a heat map), its main particle (a
colour each), and the swing's contours (a band per 5 mm on each axis:
ragged bands are a ragged offset field, smooth ones a smooth field whatever
the mesh). `ClothSim::set_off` shows the garments as exported, skinned and
never swung (`cs_rest` zeroes their offsets each frame; back on, the cloth
starts at rest), to compare against. memosy's viewer has both (Debug view,
V; Cloth → Off).

## Colliders

Cloth keeps out of her skin itself (`ClothSim::set_body`, on by default):
her own skin below the head, to her feet (`hair_sim::mesh_points` with
legs; hair's stops at her hips), thinned to a point per 1.5 cm cell with the
cell's mean normal. Her own skin is a skin material that isn't a garment's
(`her_skin`: no `" | "` in its name before any `" under "`, so her skin
masked under a garment is still hers): some bodysuits carry the skin flag,
and counted as her, colliders fitted to a top stood a couple of cm off her.
Once a frame `cs_mesh_clear`/`cs_mesh_skin` skin the points and hash them
(3 cm cells, after the cloth's own hash in `grid`, so no binding more);
each substep, after the solves, `cs_mesh` pushes every free particle out
along the normal of the nearest point in the 27 cells round it, to the skin
gap off (`SKIN_GAP`, 1.5 cm, or `ClothSim::set_skin_gap`). Where two surfaces nearly meet (between her thighs) the nearest point
can be the wrong one.

Body shapes, fitted to the skin of their bones at load the same way as
hair's, are still built and can be switched on beside it or instead: pelvis
and spine as ellipsoids, thighs and shins as capsules along the bone, each
2 cm wider all round than her skin (the pelvis 3.5 cm), and each breast a
ball fitted to her skin within 5 cm of its most forward point, plus a 4 mm
ball at that point (her nipple), both padded 5 mm. Capsules and ellipsoids
never fit her closely, which is why the skin is the default. Hair's list
stays as it is (head to upper arms). The caller adds up to 16 capsules
(hands), 8 boxes (the seat she's on) and the floor's height
(`ClothSim::set_colliders`; with no floor given, her model's origin).

## Consequences

- A garment can be authored, exported and worn with no sim at all; cloth is
  only ever an improvement on that.
- Shading turns each vertex's own skinned normal by its particles' turns
  since rest (blended by its weights), never replaces it: at rest it's lit
  exactly as exported, the garment's modelled folds and detail (finer than
  the particles) keep their shading, and a garment modelled flared (the
  dress, mid-twirl) is lit as it hangs. Normal maps still use the derivative
  tangents.
- Simulated materials are drawn two sided: a fold shows the cloth's back.
- Cloth collides with itself particle to particle, not triangle to
  triangle: a fold settles a thickness apart, but a fast thin edge can still
  pass between two particles. `Follow` linings avoid the common case of two
  layers of one skirt.
- Furniture is boxes the caller gives; anything else in the scene doesn't
  touch the cloth.
