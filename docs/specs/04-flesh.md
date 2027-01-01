# 04 — Flesh: soft bodies for a character's breasts, bottom and thighs

Status: Built — GPU lattice sim, contact, droop, give
Updated: 2027-01-01

Governs `src/character/flesh_sim/` (build, sim), `src/character/flesh.wgsl`,
`fleshed()` in `src/character/character.wgsl`, and `CharacterGpu::add_flesh`
/ `CharacterGpu::flesh` (`src/character/gpu/`). When a character has flesh,
it replaces the point springs (`set_jiggles`, the Gaussian bulge) and the arm
press (`set_arms`) for the spots it covers. The caller picks one or the other
each frame. `CharacterGpuOpts::lite` leaves all of them out.

## Principle

Like cloth, flesh only adds to skinning. Each soft spot (a breast, a
buttock, a thigh) is a small elastic block of particles riding a bone. The
sim moves the block's nodes off where the bone carries them: they lag as she
moves, sag with gravity and give way where something presses in. The vertex
shader then moves every vertex inside the block by the block's displacement
at that vertex's rest position. Skin, bra, shirt and trousers all read the
same smooth field, so a layer that starts outside another stays outside it.
With the sim off, every vertex is where skinning puts it.

## The block

- One lattice per spot, in the spot's bone's bind space: a box centred on the
  spot's middle, `SIZE` (3.2) × reach on a side, `NODES` (6) nodes a side.
  That is 216 nodes a spot (one workgroup), `MAX_SPOTS` (8) spots at most.
- The field fades to zero over the box's outer node spacing (a smoothstep
  window, the same in the sim and the vertex shader), so the box blends into
  plain skinning with no seam.
- A node is pinned when it is inside her body, found at build from the skin
  mesh. Inside means behind its nearest skin vertex (against that vertex's
  normal) and farther than `core` × reach from it.
  - Breasts use 0.9, so the breast moves whole while her ribs stay put.
  - A bottom or thigh uses a `core` too deep to pin anything. The smoothing
    below spreads a pin's zero displacement across the whole block, so any
    pins would freeze it.
- Each free node springs back to rest (`stiff`, `damp`). Each substep the
  block then runs `ITERS` (4) Jacobi passes: each node's displacement moves
  `HOLD` (0.6) of the way towards its 26 neighbours' average, so the block
  moves as one piece of flesh.
- The caller names each spot (`FleshSpot`): its bone, middle, reach, `stiff`,
  `damp`, `core`, `max` (most swing), `push` (most push by a collider),
  `droop` and `limbs`. The engine knows no names.

## Contact

Lattice nodes are centimetres apart, too coarse to collide. Each spot also
keeps up to `MAX_SAMPLES` (1024) of its skin vertices, one per voxel, with
the voxel grown until they fit.
- Each is stored as u32s: bind position (f32 bits), joints and weights. Small
  integers read as f32 are denormals a GPU may flush to zero.
- Each substep, every sample is skinned and moved by the lattice, then pushed
  `CLEAR` (6 mm) clear of the colliders. The push is spread back onto its
  eight nodes by their trilinear weights, summed with fixed-point atomics.
  The result is clamped to `push`.

Colliders come from the caller, in world space, through
`set_colliders(caps, boxes)`: up to `MAX_CAPS` capsules and `MAX_BOXES`
oriented boxes (three half axes, then the centre).
- Capsules: her arms, his hands.
- Boxes: the seat she sits on, which squashes her bottom and thighs up.

Each spot's `limbs` bones, and every bone below them, take none of its field,
and their skin isn't sampled. An arm lying on a breast isn't moved by the
breast, and a thigh block doesn't drag the other leg. The rule is an ancestor
check at build, packed as one bit per bone for the first `LIMB_BONES` (256).
Index ranges won't do, because a limb's twist bones come last.

## Motion

Nodes are stepped in the caller's stable frame (`set_frame`: the room, not
the player walking through it), every substep of a frame in one dispatch.
Substeps run at `RATE` (480 Hz), at most `MAX_SUB` (16) a frame.
- Pinned nodes go where the bone carries them.
- Free nodes keep their momentum, so a bounce lags and wobbles back.
- Damping is taken against the bone's own velocity and applied implicitly,
  so a long frame (a hitch) can't make it flutter.
- A node's speed against its bone is capped at `SLIP` (0.4 m/s). A kink in a
  clip then starts a wobble, not a snap.
- A node strays at most `max` from rest.
- A bone that jumps more than `JUMP` (10 cm) in a frame (a cut, a new clip)
  restarts its block at rest. `restart()` does the same for every block.

Droop: gravity turned from where it pulled in her rest pose sags the free
nodes by up to `droop` (at a 90° lean or more). The sag is added to the output
only, not stepped or collided. The pinned deep part stays put.

Give: `set_give(per spot)` scales a spot for clothing. Stiffness and damping
are divided by it; `max` and `droop` are multiplied by it. Clothes hold
flesh firmer. `set_off(true)` zeroes every block's swing, push and droop.

## Vertex shader

`fleshed(v.pos)` in `vs_main`, after the cloth swing and before dents: for
each spot whose box holds `v.pos` (bind space, morphed), it trilinearly
blends the nodes' displacements and adds them. Vertices mostly weighted to
that spot's limb bones are skipped. The spots' boxes, limb masks and nodes
live in a storage buffer of their own (binding 10), not the scene uniform:
8 spots' nodes are 27 KiB, over a downlevel GPU's 16 KiB uniforms (the Pi).
The sim's output is copied into it each frame after the boxes and limb masks.
Rigid materials skip it.

## Tests

- `flesh_sim` (engine, GPU headless): a block samples its skin, with no node
  of a ball pinned. A capsule into a ball block dents it and springs back.
  A bounce of the bone swings the free nodes, and they settle.
- Memosy (her repo, `soft_flesh_on_her`, ignored): she stands still with no
  flutter. An arm pushes a breast aside. A clip (with a hitch) is run bare
  and clothed. A pin-up bend measures the droop. Sitting on a seat measures
  the squash. Then there are stills, front and side, clothed only.
