"""[bake.colour]: each matching material's final base colour baked to one image and wired in
as its only colour image."""
import glob
import os

import bpy
import numpy as np

from .cache import Fingerprint, load


COLOR_SOCKS = ("Base Color", "Color", "Diffuse", "Diffuse Color")
SHADER_TYPES = ("GROUP", "BSDF_PRINCIPLED", "BSDF_DIFFUSE")


def loadable(i):
    p = bpy.path.abspath(i.filepath)
    if i.source == "TILED": return bool(glob.glob(p.replace("<UDIM>", "[0-9]" * 4)))
    return i.packed_file is not None or os.path.exists(p)


def upstream(sock, seen=None):
    """Every node feeding `sock`, transitively."""
    seen = set() if seen is None else seen
    for l in sock.links:
        n = l.from_node
        if n.name in seen: continue
        seen.add(n.name)
        for i in n.inputs: upstream(i, seen)
    return seen


def final_colour(m):
    """The output socket carrying the material's finished albedo: of every non-image link into
    a shader's colour input, the one with the most nodes behind it (a skin's freckle multiply,
    not the DAZ group's own pre-mix). None when the colour comes straight from an image."""
    nt, best = m.node_tree, None
    for l in nt.links:
        if l.to_node.type not in SHADER_TYPES or l.to_socket.name not in COLOR_SOCKS: continue
        if l.from_node.type == "TEX_IMAGE": continue
        ups = upstream(l.to_socket)
        if not any(nt.nodes[n].type == "TEX_IMAGE" for n in ups): continue
        if best is None or len(ups) > best[1]: best = (l.from_socket, len(ups), ups)
    return best


def source_image(m, ups):
    """The largest colour (sRGB) image in the graph: sets the bake size."""
    ims = [m.node_tree.nodes[n].image for n in ups if m.node_tree.nodes[n].type == "TEX_IMAGE"]
    ims = [i for i in ims if i and i.colorspace_settings.name == "sRGB"]
    return max(ims, key=lambda i: i.size[0] * i.size[1]) if ims else None


def wire(m, tex, sock, ups):
    """The baked image (in `tex`) becomes the material's only colour image."""
    nt = m.node_tree
    for l in list(sock.links): nt.links.new(tex.outputs["Color"], l.to_socket)
    # The exporter picks the largest colour image reaching a colour input; unlink the graph's
    # own colour images so only the baked one does. Any node using one of those images counts
    # (an eye can have a second copy of its iris chain feeding another shader).
    srcs = {nt.nodes[n].image for n in ups if nt.nodes[n].type == "TEX_IMAGE" and nt.nodes[n].image
            and nt.nodes[n].image.colorspace_settings.name == "sRGB"}
    for node in nt.nodes:
        if node.type == "TEX_IMAGE" and node is not tex and node.image in srcs:
            for o_ in node.outputs:
                for l in list(o_.links): nt.links.remove(l)


def colour(c, out):
    """[bake.colour]: `materials` (name prefixes), `active` (the object made active for the
    bake: some meshes fail its poll as the active one), `size` without a source image,
    `samples`, `margin`, `device`."""
    out = os.path.join(out, "baked")
    os.makedirs(out, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = c.get("samples", 1)
    scene.cycles.device = c.get("device", "GPU")
    scene.render.bake.margin = c.get("margin", 16)
    scene.render.bake.use_selected_to_active = False
    prefixes = tuple(c["materials"])
    size = c.get("size", 2048)

    plan = {}     # material name -> (final socket, upstream names, baked image, source image)
    cached = {}   # material name -> (final socket, upstream names, baked image), unchanged since last time
    keys = {}     # material name -> its fingerprint
    meshes = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]
    for m in bpy.data.materials:
        if not (m.use_nodes and m.name.startswith(prefixes)): continue
        fc = final_colour(m)
        if not fc: print("VOID bake: nothing to bake for", m.name); continue
        sock, _, ups = fc
        gone = [m.node_tree.nodes[n].image.name for n in ups if m.node_tree.nodes[n].type == "TEX_IMAGE"
                and m.node_tree.nodes[n].image and not loadable(m.node_tree.nodes[n].image)]
        if gone: print("VOID bake: skipped", m.name, "- textures missing on disk:", gone); continue
        src = source_image(m, ups)
        name = "baked_" + bpy.path.clean_name(m.name)
        key = keys[m.name] = Fingerprint("colour", c)
        key.material(m)
        key.add(sock.node.name, sock.identifier)
        for o in meshes:
            if any(s.material == m for s in o.material_slots): key.mesh(o)
        png = os.path.join(out, name + ".png")
        if key.cached(png):
            cached[m.name] = (sock, ups, load(png, name))
            print("VOID bake: unchanged, reusing", png)
            continue
        if key.cached_empty(png):
            print("VOID bake: unchanged, still nothing to write for", m.name)
            continue
        w, h = (src.size[0], src.size[1]) if src else (size, size)
        im = bpy.data.images.new(name, w, h, alpha=True)
        im.generated_color = (0, 0, 0, 0)   # transparent until baked: tells an unbaked image apart
        im.colorspace_settings.name = "sRGB"
        plan[m.name] = (sock, ups, im, src)
        print("VOID bake plan:", m.name, "from", sock.node.name, f"{w}x{h}")

    # Temporarily route each planned material's final colour through an emission shader into
    # its output, with the bake target as the active image node. Every other material on a
    # baked object gets a throwaway 1x1 target: Cycles refuses an object while any of its
    # slots has no active image.
    saved, dummy = [], bpy.data.images.new("bake_dummy", 1, 1)
    objs = [o for o in meshes if any(s.material and s.material.name in plan for s in o.material_slots)]
    for m in {s.material for o in objs for s in o.material_slots if s.material and s.material.use_nodes}:
        nt = m.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = plan[m.name][2] if m.name in plan else dummy
        nt.nodes.active = tex
        if m.name in plan:
            o_ = nt.get_output_node("CYCLES")
            old = o_.inputs["Surface"].links[0].from_socket if o_.inputs["Surface"].is_linked else None
            emit = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(plan[m.name][0], emit.inputs["Color"])
            nt.links.new(emit.outputs["Emission"], o_.inputs["Surface"])
            saved.append((m, tex, emit, o_, old))
        else:
            saved.append((m, tex, None, None, None))

    # Bakes into each mesh's active UV map: the one the exporter ships. Genesis-style UDIM
    # layouts put each material on its own tile (u 1-2, 2-3, ...); Cycles only writes UVs in
    # 0-1, so while baking each face sits in tile 0 (its own image is the only target).
    visible = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get()]
    uv_saved = []
    for o in objs:
        uv = o.data.uv_layers.active
        if not uv: continue
        co = np.empty(len(uv.data) * 2, np.float32); uv.data.foreach_get("uv", co)
        uv_saved.append((uv, co.copy()))
        co = co.reshape(-1, 2)
        for p in o.data.polygons:
            s = slice(p.loop_start, p.loop_start + p.loop_total)
            co[s] -= np.floor(co[s].mean(axis=0))
        uv.data.foreach_set("uv", co.ravel())
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.hide_select = False; o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = next((o for o in objs if o.name == c.get("active")), objs[0])
        print("VOID baking", [o.name for o in objs])
        # Some meshes fail the bake's poll when nothing else is selected (a run where only
        # they changed); their targets then stay empty and are left unbaked like below.
        try: bpy.ops.object.bake(type="EMIT")
        except RuntimeError as e: print("VOID bake failed:", e)
    for uv, co in uv_saved: uv.data.foreach_set("uv", co); uv.id_data.update()
    bpy.ops.object.select_all(action="DESELECT")
    for o in visible:
        if not o.visible_get():
            o.hide_set(False)
            print("VOID bake: re-showed", o.name, "visible_get", o.visible_get())

    # Undo the temporary wiring; wire each baked image in as the material's colour.
    for m, tex, emit, o_, old in saved:
        nt = m.node_tree
        if emit:
            nt.nodes.remove(emit)
            if old: nt.links.new(old, o_.inputs["Surface"])
        if m.name not in plan:
            nt.nodes.remove(tex)
            continue
        sock, ups, im, src = plan[m.name]
        px = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
        if px[3::4].max() == 0:   # the bake never reached it (its mesh didn't render): keep its graph
            nt.nodes.remove(tex)
            print("VOID bake: nothing written for", m.name, "- left unbaked")
            keys[m.name].store_empty(os.path.join(out, im.name + ".png"))
            continue
        # Keep the source's alpha (an eye texture's iris mask, for mood colours).
        if src and tuple(src.size) == tuple(im.size) and src.channels == 4:
            sp = np.empty_like(px); src.pixels.foreach_get(sp)
            px[3::4] = sp[3::4]; im.pixels.foreach_set(px)
        else:
            px[3::4] = 1.0; im.pixels.foreach_set(px)
        path = os.path.join(out, im.name + ".png")
        im.filepath_raw = path; im.file_format = "PNG"; im.save()
        keys[m.name].store(path)
        wire(m, tex, sock, ups)
        print("VOID baked", m.name, "->", path)
    for name, (sock, ups, im) in cached.items():
        m = bpy.data.materials[name]
        tex = m.node_tree.nodes.new("ShaderNodeTexImage"); tex.image = im
        wire(m, tex, sock, ups)
    bpy.data.images.remove(dummy)
