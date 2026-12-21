"""Scene fixes before export, from the config's [prep] section; in memory only, and safe to
run twice (the build runs it before the bakes and again after, since baking loses visibility).

- `exclude`: view-layer collections left out (rig widgets).
- `[[prep.wardrobe]]`: each child collection of `collection` is an item. Its meshes are shown
  and the materials they use tagged with `tag` (fields {item}, {piece}, {outer}), or, when
  any texture they use is missing on disk, all hidden so the item stays out rather than going
  out untextured. {piece} is the deepest collection under the item (or the object), cleaned
  by [prep.names]; {outer} is `outer_tag` under a collection ending in `outer_suffix`.
- `[[prep.carry_keys]]`: a body shape key (`key` on `from`) given to every visible mesh in
  `collections`, each vertex following its nearest skin and fading out from `near` to `far`
  (fractions of the body's height), so clothes ride a breathing morph.
- `[[prep.hair]]`: every mesh in `collection` shown; with `tag`, its materials tagged with
  their style ({style}: the mesh's collection named `style_prefix`..., else `default_style`).
- `[[prep.alpha_link]]`: a material's Alpha re-linked to its image's Color.

A material whose tag is already another item's is copied for this one."""
import os
import re

import bpy

from . import config


def find_lc(lc, name):
    if lc.name == name: return lc
    for c in lc.children:
        r = find_lc(c, name)
        if r: return r
    return None


def show(o):
    o.hide_viewport = False
    o.hide_render = False
    o.hide_set(False)
    # Saved per-view-layer visibility can be stale (hidden) even though every hide flag
    # above reads False and no collection excludes the object; linking it into the
    # scene's top collection too gives it an unambiguous visible path.
    if o.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(o)
    print("VOID unhid for export:", o.name, "visible_get", o.visible_get())


def hide(o):
    o.hide_viewport = True
    o.hide_set(True)


def meshes(coll):
    yield from (o for o in coll.objects if o.type == "MESH")
    for c in coll.children: yield from meshes(c)


def used_materials(o):
    """The materials some face of `o` actually uses (slot index, material)."""
    used = {p.material_index for p in o.data.polygons}
    return [(i, s.material) for i, s in enumerate(o.material_slots) if s.material and i in used]


def missing_images(objs):
    """Image files the used materials of `objs` point at that aren't on disk."""
    out = set()
    for o in objs:
        for _, m in used_materials(o):
            if not m.node_tree: continue
            for n in m.node_tree.nodes:
                im = n.image if n.type == "TEX_IMAGE" else None
                if not im or im.packed_file or im.source != "FILE": continue
                path = bpy.path.abspath(im.filepath, library=im.library)
                if not os.path.isfile(path): out.add(path)
    return out


def present(coll, what):
    """Shows every mesh in `coll`, or hides them all when any texture they use is missing."""
    objs = list(meshes(coll))
    gone = missing_images(objs)
    if gone:
        for o in objs: hide(o)
        print(f"VOID skipped {what} '{coll.name}': {len(gone)} texture(s) missing, e.g. {sorted(gone)[0]}")
        return []
    for o in objs: show(o)
    return objs


def tag(o, prefix, tags):
    """Names each material `o` uses "<prefix> | <material>"; one already tagged for something
    else (any of `tags`) is copied for this one."""
    for i, m in used_materials(o):
        if m.name.startswith(prefix + " | "): continue
        base = m.name.rsplit(" | ", 1)[-1].removesuffix(".001")
        if m.name.startswith(tags):
            m = m.copy()
            o.material_slots[i].material = m
        m.name = f"{prefix} | {base}"
        print("VOID wardrobe material:", m.name)


def piece_name(name, rules):
    """A collection's or object's name as an app shows it, e.g. with the defaults
    "Cloth Miranda - Shirt (Baked)" -> "Shirt", "Stockings G9 Mesh" -> "Stockings"."""
    for p in rules.get("strip_prefix", []): name = name.removeprefix(p)
    if rules.get("split"): name = name.rsplit(rules["split"], 1)[-1]
    name = re.sub(r"\s*\([^)]*\)", "", name)
    name = re.sub(r"\.\d+$", "", name)
    for s in rules.get("strip_suffix", []): name = name.removesuffix(s)
    return name.strip() or "Piece"


def pieces(item, rules, outer_suffix):
    """(object, piece, outer) for every mesh under a wardrobe item."""
    def walk(coll, piece, outer):
        for o in coll.objects:
            if o.type == "MESH": yield o, piece or piece_name(o.name, rules), outer
        for c in coll.children:
            is_outer = bool(outer_suffix) and c.name.endswith(outer_suffix)
            yield from walk(c, piece if is_outer else piece_name(c.name, rules), outer or is_outer)
    yield from walk(item, None, False)


def carry_key(objs, name, body_name, near_f, far_f):
    """Gives each of `objs` the body's shape key `name`: every vertex follows its nearest skin,
    fading out for cloth hanging well off it. Objects that already have the key keep theirs."""
    import numpy as np
    from mathutils import kdtree
    body = bpy.data.objects.get(body_name)
    keys = body and body.data.shape_keys
    if not keys or name not in keys.key_blocks:
        print("VOID carry key: body has no", name)
        return

    def coords(data):
        a = np.empty(len(data) * 3, np.float32)
        data.foreach_get("co", a)
        return a.reshape(-1, 3)

    m = np.array(body.matrix_world)
    base = coords(keys.reference_key.data)
    skin = base @ m[:3, :3].T + m[:3, 3]
    push = (coords(keys.key_blocks[name].data) - base) @ m[:3, :3].T
    tall = float(np.ptp(skin[:, 2]))
    near, far = near_f * tall, far_f * tall
    tree = kdtree.KDTree(len(skin))
    for i, p in enumerate(skin): tree.insert(p, i)
    tree.balance()
    for o in objs:
        sk = o.data.shape_keys
        if sk and name in sk.key_blocks: continue
        rest = coords(sk.reference_key.data if sk else o.data.vertices)
        w = np.array(o.matrix_world)
        out = np.zeros_like(rest)
        for v, p in enumerate(rest @ w[:3, :3].T + w[:3, 3]):
            hits = tree.find_n(p, 4)
            gap = hits[0][2]
            if gap >= far: continue
            wt = np.array([1.0 / (d + 1e-4) for _, _, d in hits])
            d = (push[[i for _, i, _ in hits]] * wt[:, None]).sum(0) / wt.sum()
            out[v] = d * min(1.0, (far - gap) / (far - near))
        if np.abs(out).max() < 1e-6: continue
        out = out @ np.linalg.inv(w[:3, :3]).T
        if not sk: o.shape_key_add(name="Basis", from_mix=False)
        k = o.shape_key_add(name=name, from_mix=False)
        k.data.foreach_set("co", (rest + out).ravel())
        k.value = 0.0   # a new key starts fully on; the exporter diffs it against off
        print("VOID carry key:", o.name, name, "max", float(np.abs(out).max()))


def run(cfg):
    p = cfg.get("prep", {})
    for name in p.get("exclude", []):
        lc = find_lc(bpy.context.view_layer.layer_collection, name)
        if lc and not lc.exclude:
            lc.exclude = True
            print(f"VOID excluded '{name}' collection from view layer")

    tags = config.tag_prefixes(cfg)
    rules = p.get("names", {})
    for w in p.get("wardrobe", []):
        root = bpy.data.collections.get(w["collection"])
        if not root:
            print("VOID prep: collection not found:", w["collection"])
            continue
        for item in root.children:
            if not present(item, w["collection"]): continue
            if "{piece}" in w["tag"]:
                for o, piece, outer in pieces(item, rules, w.get("outer_suffix")):
                    tag(o, w["tag"].format(item=item.name, piece=piece, outer=w.get("outer_tag", "") if outer else ""), tags)
            else:
                for o in meshes(item):
                    tag(o, w["tag"].format(item=item.name), tags)

    for c in p.get("carry_keys", []):
        objs = [o for top in c["collections"] if (coll := bpy.data.collections.get(top))
                for o in meshes(coll) if not o.hide_viewport]
        carry_key(objs, c["key"], c["from"], c.get("near", 0.018), c.get("far", 0.06))

    for h in p.get("hair", []):
        coll = bpy.data.collections.get(h["collection"])
        if not coll:
            print("VOID prep: collection not found:", h["collection"])
            continue
        # With `tag`, each child collection is a style; one with missing textures stays out.
        styles = list(coll.children) if "tag" in h else []
        skipped = {id(o) for c in styles if not present(c, "hairstyle") for o in meshes(c)}
        sp = h.get("style_prefix", "")
        for o in meshes(coll):
            if id(o) in skipped: continue
            show(o)
            if "tag" not in h: continue
            style = next((c.name[len(sp):] for c in o.users_collection if c.name.startswith(sp)), h.get("default_style", "Default"))
            for slot in o.material_slots:
                m = slot.material
                if not m or " | " in m.name or m.name.startswith(tuple(h.get("keep", []))): continue
                m.name = h["tag"].format(style=style, material=m.name.removesuffix(".001"))
                print("VOID hair material:", m.name)

    for a in p.get("alpha_link", []):
        mat = bpy.data.materials.get(a["material"])
        if not (mat and mat.node_tree): continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        img = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and a["image"] in n.image.name
                    and not (a.get("not") and a["not"] in n.image.name)), None)
        if bsdf and img:
            nt.links.new(img.outputs["Color"], bsdf.inputs["Alpha"])
            print("VOID linked", mat.name, "Alpha to", img.image.name)
