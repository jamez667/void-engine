"""[[bake.ao]]: ambient occlusion over one posed mesh, multiplied into its materials' colour."""
import os

import bpy
import numpy as np

from .cache import Fingerprint, load


def ao(c, rig, out):
    """[[bake.ao]]: `mesh`, `name` (of the baked image), `pose` {rig prop: value} while baking,
    `distance`, `samples`, `floor` {material: darkest}, `tint` {material: [r, g, b]}. The colour
    source is the first sRGB image of the first `floor` material, replaced in all of them."""
    out = os.path.join(out, "baked")
    os.makedirs(out, exist_ok=True)
    scene = bpy.context.scene
    mouth = bpy.data.objects[c["mesh"]]
    floor, tint = c["floor"], c.get("tint", {})
    mats = [bpy.data.materials[n] for n in floor]
    src = next(n.image for n in mats[0].node_tree.nodes if n.type == "TEX_IMAGE" and n.image
               and n.image.colorspace_settings.name == "sRGB")
    w, h = src.size
    name = c.get("name", "baked_AO")
    path = os.path.join(out, name + ".png")
    pose = c.get("pose", {})
    before = {k: rig.get(k, 0.0) for k in pose}

    def posed(on):
        for k, v in pose.items(): rig[k] = v if on else before[k]
        bpy.context.view_layer.update()

    # Occlusion reaches across meshes (lips, cheeks), so every visible one counts.
    key = Fingerprint("ao", c)
    for m in mats: key.material(m)
    posed(True)
    for o in scene.objects:
        if o.type == "MESH" and (o.visible_get() or o is mouth): key.mesh(o, evaluated=True, uv=o is mouth)
    posed(False)
    im = load(path, name) if key.cached(path) else None
    if im: print("VOID ao unchanged, reusing", path)

    targets = []
    for m in mats:
        t = m.node_tree.nodes.new("ShaderNodeTexImage"); targets.append((m, t))
        if im: t.image = im; continue
        a = bpy.data.images.new("ao_" + m.name, w, h, alpha=True, float_buffer=True)
        a.colorspace_settings.name = "Non-Color"
        a.generated_color = (0, 0, 0, 0)   # alpha 0 where this material isn't
        t.image = a; m.node_tree.nodes.active = t

    if im is None:
        scene.render.engine = "CYCLES"; scene.cycles.device = c.get("device", "GPU")
        samples = scene.cycles.samples
        scene.cycles.samples = c.get("samples", 64)
        scene.world.light_settings.distance = c.get("distance", 0.025)
        posed(True)
        bpy.ops.object.select_all(action="DESELECT")
        mouth.hide_select = False; mouth.hide_set(False); mouth.select_set(True)
        bpy.context.view_layer.objects.active = mouth
        bpy.ops.object.bake(type="AO")
        scene.cycles.samples = samples
        posed(False)

        d = np.empty(w * h * 4, np.float32); src.pixels.foreach_get(d)
        occ = np.ones((3, w * h), np.float32)
        for m, t in targets:
            a = np.empty(w * h * 4, np.float32); t.image.pixels.foreach_get(a)
            on = a[3::4] > 0
            for ch, k in enumerate(tint.get(m.name, (1.0, 1.0, 1.0))):
                occ[ch, on] = k * (floor[m.name] + (1.0 - floor[m.name]) * a[0::4][on])
        for ch in range(3): d[ch::4] *= occ[ch]
        d[3::4] = 1.0
        im = bpy.data.images.new(name, w, h, alpha=True)
        im.colorspace_settings.name = "sRGB"
        im.pixels.foreach_set(d)
        im.filepath_raw = path; im.file_format = "PNG"; im.save()
        key.store(path)

    # The baked image replaces the raw one as each material's colour.
    for m, t in targets:
        nt = m.node_tree
        if t.image is not im:
            a, t.image = t.image, im
            bpy.data.images.remove(a)
        for n in nt.nodes:
            if n.type == "TEX_IMAGE" and n.image == src:
                for l in list(n.outputs["Color"].links):
                    to = l.to_socket; nt.links.remove(l); nt.links.new(t.outputs["Color"], to)
    print("VOID ao baked ->", path)
