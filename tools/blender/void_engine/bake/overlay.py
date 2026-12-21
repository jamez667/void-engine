"""[[bake.overlay]]: an image painted over a baked one inside a mask."""
import os

import bpy
import numpy as np


def _pixels(path):
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "Non-Color"   # raw stored values, like the baked byte image's
    px = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
    size = tuple(im.size)
    bpy.data.images.remove(im)
    return size, px.reshape(-1, 4)


def overlay(c, cfg_path):
    """[[bake.overlay]]: `image` (a baked image's name), `overlay` and `mask` (paths; the mask's
    red channel blends), `suffix` for the output file, and `env`: a variable that skips it
    when "0". Re-written only when older than the bake, the overlay, the mask or this module."""
    from .. import config
    if c.get("env") and os.environ.get(c["env"], "1") == "0":
        print("VOID overlay: skipped by", c["env"])
        return
    top, mask = config.path(cfg_path, c["overlay"]), config.path(cfg_path, c["mask"])
    head = bpy.data.images.get(c["image"])
    assert head and head.filepath_raw, f"overlay: {c['image']} isn't baked"
    src = bpy.path.abspath(head.filepath_raw)
    out = os.path.splitext(src)[0] + c.get("suffix", "_overlay") + ".png"
    newest = max(os.path.getmtime(f) for f in (src, top, mask, __file__))
    if os.path.exists(out) and os.path.getmtime(out) >= newest:
        print("VOID overlay: unchanged, reusing", out)
    else:
        size = tuple(head.size)
        px = np.empty(size[0] * size[1] * 4, np.float32); head.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        zsize, zpx = _pixels(top)
        msize, mpx = _pixels(mask)
        assert size == zsize == msize, (size, zsize, msize)
        m = mpx[:, :1]
        px[:, :3] = px[:, :3] * (1 - m) + zpx[:, :3] * m
        head.pixels.foreach_set(px.ravel())
        head.filepath_raw = out; head.file_format = "PNG"
        head.save()
        print("VOID overlay: blended", os.path.basename(top), "into", out)
    # The exporter takes the colour from this image's file.
    head.filepath_raw = out
