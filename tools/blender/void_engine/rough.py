"""Roughness side output: for every material, where its roughness comes from, written to
<rough>/rough.json {material name: {...}} with the images it points at (the packer's rough
stage turns those into per-texel maps). Per material one of
    {"image": path, "channel": "r|g|b|a|lum", "srgb": bool, "a": A, "b": B}   roughness = clamp(A * texel + B)
    {"value": v}                                                               an unlinked scalar
and no entry when it can't be told. Only reads the blend. Glossiness (DAZ) arrives as the
same affine with A < 0. The walk goes through Invert, Math, Map Range, Color Ramp, Separate
Color, Reroute and node groups (DAZ / Unreal wrappers). Run after prep, so tagged materials
carry the names the .vchar knows them by; unused materials are skipped unless their name
starts with one of prep's tags ([rough] keep_unused overrides)."""
import bpy, os, json

ROUGH = ("Roughness", "Glossy Roughness", "Specular Roughness", "Base Roughness", "Gloss Roughness")
GLOSS = ("Glossiness", "Glossy Layered Weight", "Gloss", "Glossy Gloss")
_IMG = [None]


class Give(Exception): pass


def img_path(im, IMG):
    p = bpy.path.abspath(im.filepath_raw or im.filepath)
    if im.source == "FILE" and not im.packed_file and os.path.isfile(p): return p
    alt = os.path.join(IMG, bpy.path.clean_name(im.name) + ".png")
    if not os.path.exists(alt):
        im2 = im.copy(); im2.filepath_raw = alt; im2.file_format = "PNG"
        try: im2.save()
        except RuntimeError: raise Give("image has no file")
        finally: bpy.data.images.remove(im2)
    return alt


def const(sock):
    v = getattr(sock, "default_value", None)
    if v is None: raise Give("no default")
    try: return float(v)
    except TypeError: return float(sum(v[:3]) / 3)


def walk(sock, a, b, stack):
    """roughness = a * (what `sock` carries) + b. Returns a result dict."""
    if not sock.is_linked:
        return {"value": a * const(sock) + b}
    n = sock.links[0].from_node
    out = sock.links[0].from_socket
    t = n.type
    def inp(name_or_i): return n.inputs[name_or_i]
    if t == "REROUTE": return walk(n.inputs[0], a, b, stack)
    if t == "TEX_IMAGE":
        if not n.image: raise Give("empty image node")
        ch = "a" if out.name == "Alpha" else "lum"
        return {"image": img_path(n.image, _IMG[0]), "channel": ch, "srgb": n.image.colorspace_settings.name.lower().startswith("srgb"), "a": a, "b": b,
                "vector": n.inputs["Vector"].links[0].from_node.type if n.inputs["Vector"].is_linked else None}
    if t in ("SEPARATE_COLOR", "SEPARATE_RGB"):
        if getattr(n, "mode", "RGB") != "RGB": raise Give("separate " + n.mode)
        r = walk(n.inputs[0], a, b, stack)
        if "image" not in r or r["channel"] != "lum": raise Give("separate of non-image")
        r["channel"] = {"red": "r", "r": "r", "green": "g", "g": "g", "blue": "b", "b": "b"}[out.name.lower()]
        return r
    if t == "VALUE": return {"value": a * float(out.default_value) + b}
    if t == "RGB": return {"value": a * sum(out.default_value[:3]) / 3 + b}
    if t in ("MIX", "MIX_RGB") and (getattr(n, "blend_type", "MIX") == "MIX") and getattr(n, "data_type", "RGBA") in ("RGBA", "FLOAT"):
        # a switch (DAZ/Unreal "default / variant" looks): the factor must come out a constant 0 or 1
        names = ("Factor", "A", "B") if "Factor" in n.inputs else ("Fac", "Color1", "Color2")
        f = walk(n.inputs[names[0]], 1.0, 0.0, stack)
        if "value" not in f or not (f["value"] < 1e-3 or f["value"] > 1 - 1e-3): raise Give("mix with varying factor")
        pick = [i for i in n.inputs if i.name == names[2 if f["value"] > 0.5 else 1] and i.enabled]
        return walk(pick[0], a, b, stack)
    if t == "INVERT": return walk(n.inputs["Color"], -a, a + b, stack)
    if t == "MATH":
        op = n.operation
        x, y = n.inputs[0], n.inputs[1]
        if op in ("MULTIPLY", "ADD", "SUBTRACT", "DIVIDE"):
            if x.is_linked and not y.is_linked:
                c = const(y)
                if op == "MULTIPLY": return walk(x, a * c, b, stack)
                if op == "DIVIDE" and c: return walk(x, a / c, b, stack)
                if op == "ADD": return walk(x, a, b + a * c, stack)
                if op == "SUBTRACT": return walk(x, a, b - a * c, stack)
            if y.is_linked and not x.is_linked:
                c = const(x)
                if op == "MULTIPLY": return walk(y, a * c, b, stack)
                if op == "ADD": return walk(y, a, b + a * c, stack)
                if op == "SUBTRACT": return walk(y, -a, b + a * c, stack)
        raise Give("math " + op)
    if t == "MAP_RANGE":
        if n.interpolation_type != "LINEAR": raise Give("map range " + n.interpolation_type)
        fl, fh, tl, th = (const(n.inputs[k]) for k in ("From Min", "From Max", "To Min", "To Max"))
        if any(n.inputs[k].is_linked for k in ("From Min", "From Max", "To Min", "To Max")) or fh == fl: raise Give("map range links")
        k = (th - tl) / (fh - fl)           # y = tl + (x - fl) * k
        return walk(n.inputs["Value"], a * k, b + a * (tl - fl * k), stack)
    if t == "VALTORGB":
        cr = n.color_ramp
        lo = sum(cr.evaluate(0.0)[:3]) / 3; hi = sum(cr.evaluate(1.0)[:3]) / 3
        if len(cr.elements) > 2 or cr.interpolation not in ("LINEAR", "EASE"):   # only a plain two-stop ramp
            raise Give("colour ramp with %d stops" % len(cr.elements))
        e0, e1 = cr.elements[0], cr.elements[1]
        lo = sum(e0.color[:3]) / 3; hi = sum(e1.color[:3]) / 3
        if e0.position != 0.0 or e1.position != 1.0:
            p0, p1 = e0.position, e1.position
            k = (hi - lo) / (p1 - p0) if p1 != p0 else 0.0
            return walk(n.inputs["Fac"], a * k, b + a * (lo - p0 * k), stack)
        return walk(n.inputs["Fac"], a * (hi - lo), b + a * lo, stack)
    if t == "GROUP":
        if not n.node_tree or len(stack) > 6: raise Give("group")
        go = next((x for x in n.node_tree.nodes if x.type == "GROUP_OUTPUT" and x.is_active_output), None) or next((x for x in n.node_tree.nodes if x.type == "GROUP_OUTPUT"), None)
        if not go: raise Give("group without output")
        ins = go.inputs[out.identifier] if out.identifier in go.inputs else None
        if ins is None: raise Give("group output socket")
        return walk(ins, a, b, stack + [n])
    if t == "GROUP_INPUT":
        if not stack: raise Give("group input at top")
        g = stack[-1]
        return walk(g.inputs[out.identifier] if out.identifier in g.inputs else g.inputs[out.name], a, b, stack[:-1])
    raise Give("node " + t)


def principled(m):
    ps = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
    # the one the output is fed by, when we can tell: any with a linked Roughness, else first
    ps.sort(key=lambda n: not n.inputs["Roughness"].is_linked)
    return ps[0] if ps else None


def find(m):
    """The roughness source of material `m`, or (None, why)."""
    if not m.use_nodes or not m.node_tree: return None, "no nodes"
    p = principled(m)
    if p:
        try: return walk(p.inputs["Roughness"], 1.0, 0.0, []), "principled"
        except Give as e: return None, "principled: %s" % e
    why = "no principled"
    for n in m.node_tree.nodes:
        if n.type != "GROUP": continue
        for name in ROUGH + GLOSS:
            s = n.inputs.get(name)
            if s is None: continue
            gloss = name in GLOSS
            try: return walk(s, -1.0 if gloss else 1.0, 1.0 if gloss else 0.0, []), "group %s.%s" % (n.node_tree.name if n.node_tree else "?", name)
            except Give as e: why = "group %s: %s" % (name, e)
    return None, why


def run(cfg, out):
    from . import config
    os.makedirs(out, exist_ok=True)
    _IMG[0] = os.path.join(out, "img")
    os.makedirs(_IMG[0], exist_ok=True)
    keep = tuple(cfg.get("rough", {}).get("keep_unused", config.tag_prefixes(cfg)))
    res, report = {}, {}
    for m in bpy.data.materials:
        if m.users == 0 and not (keep and m.name.startswith(keep)): continue
        try: r, why = find(m)
        except Exception as e: r, why = None, "error %r" % e
        report[m.name] = why
        if r is not None: res[m.name] = r
        print("ROUGH", m.name, "->", why, json.dumps(r) if r else "")
    json.dump(res, open(os.path.join(out, "rough.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    print("ROUGH done:", len(res), "of", len(report))
