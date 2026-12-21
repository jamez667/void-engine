"""Materials: each one's base / normal / alpha images found by walking its node links, its
mode, texture budget and colour, as the manifest wants them. The rules a config can set
([export]): `budgets`, `cutout`, `colors` (`rules`)."""
import os

import bpy

BASE_SOCKS = ("Base Color", "Diffuse", "Color", "Diffuse Color", "Base Color Map")
ALPHA_SOCKS = ("Alpha", "Cutout", "Opacity", "Cutout Opacity", "Fac")

def trace(sock, depth=0, via_normal=False, out=None):
    out = out if out is not None else []
    for l in sock.links:
        n, s = l.to_node, l.to_socket
        if s.name in ("Factor", "Fac") or n.type in ("MATH", "SEPARATE_COLOR", "SEPARATE_RGB", "VALTORGB"):
            # DAZ's "Transparent" group mixes the surface away by its Fac: an opacity map.
            transparent = n.type == "GROUP" and n.node_tree and "Transparent" in n.node_tree.name
            if s.name in ALPHA_SOCKS and (n.type == "BSDF_PRINCIPLED" or transparent): out.append(("sock", s.name))
            continue
        if n.type == "NORMAL_MAP": out.append(("normal", s.name)); continue
        if n.type in ("BUMP", "DISPLACEMENT"): out.append(("bump", s.name)); continue
        if n.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "GROUP", "OUTPUT_MATERIAL", "BSDF_TRANSPARENT", "MIX_SHADER"):
            out.append(("sock", s.name))
            if n.type != "GROUP" or depth > 6: continue
        if depth < 8:
            for o2 in n.outputs: trace(o2, depth + 1, via_normal, out)
    return out

def img_path(im, out):
    """The image's file; else its packed bytes as they are (the extension following their
    format), or a PNG of it, written to `out`."""
    p = bpy.path.abspath(im.filepath_raw or im.filepath)
    if os.path.exists(p): return p
    if im.packed_file:
        data = bytes(im.packed_file.data)
        ext = ".jpg" if data[:2] == b"\xff\xd8" else ".png" if data[1:4] == b"PNG" else None
        if ext:
            alt = os.path.join(out, "img_" + bpy.path.clean_name(im.name) + ext)
            if not os.path.exists(alt): open(alt, "wb").write(data)
            return alt
    alt = os.path.join(out, "img_" + bpy.path.clean_name(im.name) + ".png")
    if not os.path.exists(alt):
        im2 = im.copy(); im2.filepath_raw = alt; im2.file_format = "PNG"
        try: im2.save()
        except RuntimeError:   # its file is gone and nothing's packed: no texture rather than no export
            print("VCX image missing, left out:", im.name, p)
            return None
        finally: bpy.data.images.remove(im2)
    return alt

def find_upstream_image(sock, depth=0):
    # Some hair materials route their texture through luminance/contrast math (a HUE_SAT
    # recolour fed by a MIX multiplying a tint by a MATH-derived brightness curve) before
    # reaching Base Color, instead of a direct link - trace() treats MATH/RGBTOBW nodes as
    # a dead end (they're normally factor/mask extraction), so that path never finds a base
    # texture. Walk backward instead, but only while each node has exactly one plausible
    # linked (non-factor) input - with more than one, we can't safely guess which carries
    # the real colour, so we give up rather than pick the wrong branch.
    if depth > 10 or not sock.is_linked: return None
    n = sock.links[0].from_node
    if n.type == "TEX_IMAGE": return n.image
    linked = [i for i in n.inputs if i.is_linked and i.name not in ("Factor", "Fac")]
    return find_upstream_image(linked[0], depth + 1) if len(linked) == 1 else None

def find_alpha(sock, depth=0):
    # The opacity texture behind Alpha and any constant gain on the way - Blender's
    # BrowAlphaBoost multiplies OpacityCutout01_Thin by 4. At a math node with several
    # linked inputs (BrowCutMul, LashInMul: texture x a geometry mask) follow the one
    # branch that reaches an image; the masks are position-based cuts we don't carry.
    if depth > 10 or not sock.is_linked: return None
    n = sock.links[0].from_node
    if n.type == "TEX_IMAGE": return n.image, 1.0
    ins = n.inputs[:2] if n.type == "MATH" else [i for i in n.inputs if i.name not in ("Factor", "Fac")]
    hits = [h for h in (find_alpha(i, depth + 1) for i in ins if i.is_linked) if h]
    if len(hits) != 1: return None
    img, gain = hits[0]
    if n.type == "MATH" and n.operation == "MULTIPLY":
        free = [i for i in n.inputs[:2] if not i.is_linked]
        if free: gain *= free[0].default_value
    return img, gain

def daz_cutout(name):
    """Hair, lashes and brows are alpha-tested cards."""
    return any(k in name for k in ("Hair", "Eyelash", "Eyebrow", "Lashes", "Brow"))

def daz_budget(name):
    """Texture budget (long side, texels): eyes get the high-res iris photo, then head/body/hair."""
    return 4096 if name.startswith("Eye ") else 2048 if any(k in name for k in ("Head", "Body", "Hair")) else 1024

def base_color(m, bsdf):
    if bsdf:
        bc = bsdf.inputs["Base Color"]
        # default_value is only meaningful when the socket is unconnected - when Base Color
        # is fed by a node graph (vertex colour, procedural tint, the hair case above), it's
        # just whatever stale value was last left there, not the real rendered colour. Prefer
        # an honest "no tint" over a misleading leftover.
        return [1.0, 1.0, 1.0, 1.0] if bc.is_linked else list(bc.default_value)
    return list(m.diffuse_color) if m else [0.8, 0.8, 0.8, 1]

def no_color(name): return None

def mat_info(m, out, cutout=daz_cutout, budget=daz_budget, color=no_color):
    """One manifest material: its base/normal/alpha image paths, mode, budget and colour."""
    base = normal = alpha = bsdf = None
    alpha_scale = 1.0
    if m and m.use_nodes:
        cands = []
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED": bsdf = n
            if n.type != "TEX_IMAGE" or not n.image: continue
            hits = trace(n.outputs[0]); ahits = trace(n.outputs[1]) if len(n.outputs) > 1 else []
            nm = n.image.name.lower()
            if any(h[0] == "normal" for h in hits) or (n.image.colorspace_settings.name == "Non-Color" and any(h == ("sock", "Normal") for h in hits)):
                normal = normal or n.image
            elif any(h[0] == "sock" and h[1] in BASE_SOCKS for h in hits) and not any(t in nm for t in ("_n.", "_n_", "rough", "spec", "_r.", "_s.", "trans", "sss", "bump", "_h.")):
                cands.append(n.image)
            direct_alpha = any(l.to_socket.name == "Alpha" for o_ in n.outputs for l in o_.links)
            if direct_alpha or (any(h[0] == "sock" and h[1] in ALPHA_SOCKS for h in hits + ahits) and ("alpha" in nm or "opac" in nm or "cutout" in nm)):
                alpha = n.image
        # A bake of the whole colour graph (images named baked_*), when there is one; else the
        # biggest. Only sized when there's a choice: reading .size loads the whole image.
        pool = [c for c in cands if c.name.startswith("baked_")] or cands
        if pool: base = pool[0] if len(pool) == 1 else max(pool, key=lambda im: im.size[0] * im.size[1])
        if base is None and bsdf and bsdf.inputs["Base Color"].is_linked:
            base = find_upstream_image(bsdf.inputs["Base Color"])
        # An opacity texture reaching Alpha through math (BrowAlphaBoost, BrowCutMul, LashInMul).
        if bsdf and bsdf.inputs["Alpha"].is_linked:
            hit = find_alpha(bsdf.inputs["Alpha"])
            if hit: alpha, alpha_scale = hit
    name = m.name if m else "none"
    return {"name": name, "base": img_path(base, out) if base else None, "normal": img_path(normal, out) if normal else None,
            "alpha": img_path(alpha, out) if alpha else None, "alpha_scale": alpha_scale, "mode": "cutout" if cutout(name) else "opaque",
            "budget": budget(name), "color": color(name) or base_color(m, bsdf)}


def borrow_alpha(mats):
    """A cutout layer without its own opacity map borrows one from a layer with the same
    colour map (DAZ brows: a primary layer and a secondary over it)."""
    for m in mats:
        if m["mode"] == "cutout" and not m["alpha"] and m["base"]:
            m["alpha"] = next((o["alpha"] for o in mats if o["alpha"] and o["base"] == m["base"]), None)


def rules(e):
    """(cutout, budget, color) for mat_info from an [export] section:

        cutout = ["Hair", "Lashes"]               names containing any: alpha-tested cards
        budgets = [{ size = 2048, match = ["Head", "Body"] }]   first match wins
        budget = 1024                             no match
        colors = { "Tiny Iris" = [0.23, 0.13, 0.06, 1] }       flat colour by name prefix

    Each left out keeps the DAZ default (daz_cutout, daz_budget, the BSDF's colour)."""
    cutout, budget, color = daz_cutout, daz_budget, no_color
    if "cutout" in e:
        keys = tuple(e["cutout"])
        cutout = lambda n: any(k in n for k in keys)
    if "budgets" in e or "budget" in e:
        table = [(b["size"], tuple(b["match"])) for b in e.get("budgets", [])]
        default = e.get("budget", 1024)
        budget = lambda n: next((s for s, keys in table if any(k in n for k in keys)), default)
    if "colors" in e:
        flat = e["colors"]
        color = lambda n: next((list(c) for k, c in flat.items() if n.startswith(k)), None)
    return cutout, budget, color
