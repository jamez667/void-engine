"""Texture bakes before export, from the config's [bake] section; in memory only (the blend on
disk is untouched), each PNG written to <work>/baked/.

- `colour` ([bake.colour]): each matching material's final base colour, after the node graph's
  multiplies, tints and mixes, baked to one image and wired in as its only colour image, so
  the exporter (which follows a single image per material) ships what Blender shows.
- `ao` ([[bake.ao]]): ambient occlusion over one mesh, posed by rig props (a mouth with its jaw
  open), multiplied into its materials' colour with a per-material floor and tint. The engine
  has no occlusion of its own, so a cavity otherwise lights like the cheek.
- `overlay` ([[bake.overlay]]): an image painted over a baked one inside a mask (a painted
  buzzcut on the scalp), written to its own <bake><suffix>.png.

A bake whose inputs haven't changed loads its last PNG instead (`Fingerprint`): it hashes
everything the result reads (this module, its config, the material graphs with their images'
files, the mesh data) and keeps the hash as <png>.key. An unchanged PNG keeps its mtime, so
the packer's texture cache hits on it too."""
import bpy

from .cache import Fingerprint, load   # noqa: F401
from .colour import colour
from .ao import ao
from .overlay import overlay


def run(cfg, out):
    """Every bake in the config, in order: colour, ao, overlay."""
    b = cfg.get("bake", {})
    if "colour" in b: colour(b["colour"], out)
    rig = bpy.data.objects.get(cfg.get("export", {}).get("rig", ""))
    for c in b.get("ao", []): ao(c, rig, out)
    for c in b.get("overlay", []): overlay(c, cfg)
