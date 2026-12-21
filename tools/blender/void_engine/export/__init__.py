"""void_engine's Blender exporter: a rigged character to the packer's input
(manifest.json + data.bin, see docs/character-spec.md), and clips to .vclip.

A library: `character.run` drives it from a config; a script can too:

    bones, bidx, bone_json = skeleton(rig)
    geo = geometry(rig, meshes, bidx, out)        # with the armatures at REST
    write(out, geo, bone_json, morphs)

Everything is world space converted from Blender's Z-up to Y-up as (x, z, -y),
so the character faces +Z. Rest = the armatures in REST position. Clips are
per-bone local (to the parent) TRS, sampled with `sample` and written with
`write_vclip`; the engine adds them by bone name (Character::add_clip_file).

Parts: common (space), skeleton (bones, clips), materials, geometry, cull, write."""
from .common import C, CI, conv, dg, flat, updater, yup
from .geometry import Geometry, drop_unused, geometry, morph, positions
from .materials import daz_budget, daz_cutout, mat_info, rules
from .skeleton import sample, skeleton, weight_bones, write_vclip
from .write import write
