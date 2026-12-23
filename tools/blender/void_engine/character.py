"""A character to the packer's input (manifest.json + data.bin) from the config's [export]:

    rig = "Rig"                       the armature whose deform bones are exported
    skip_materials = [...]            material names containing any of these are left out
    zero_props = ["facs"]             rig props (by prefix) zeroed for the rest geometry
    morphs = [...]                    rig props, each baked at 1.0 as a morph
    strip = ["facs_ctrl_", ...]       removed from a prop's name for its morph's
    mixes = "faces.json"              { "<morph>": { "<rig prop>": weight, ... } }: each
                                      baked as one morph with all its props set at once
    shape_keys = { mesh = "Body", prefixes = ["try_", ...] }
                                      shape keys (on mesh, and the same name on any other
                                      exported mesh) baked as morphs too
    skip_objects = ["Tear"]           objects whose names contain any of these stay out
    remove_modifiers = ["MASK"]       modifier types removed first (the blend isn't saved)
    unweighted = { bone = "hip", objects = { Glasses = "head" } }
                                      where vertices with no weight go (by object name),
                                      the first bone by default
    drop_unused = true                vertices no triangle uses left out
    cutout, budget(s), colors         material rules (export.materials.rules)
    [export.skeleton]                 bones pruned / folded / re-parented (export.skeleton)
    [export.cull]                     skin always under clothes cut away (export.cull)

Every visible mesh goes out, with Subdivision off. Morphs are deltas from a base with every
pose bone at identity in POSE (so face bones driven by the props count).

[export.rest_face] bakes a resting expression into the rest geometry: rig `props`, and
`[[...keys]]` (shape keys, both sides; their drivers muted while set) and `[[...bones]]`
(driver bones' X rotation, with LIMIT_ROTATION on `unlimit` muted), each value read from the
blend as saved when it has one, the number in the config otherwise. Morphs stay relative to
the neutral face, except `blink`, which closes from the resting eyes: the rest face with only
the keys marked `blink = true` (so a resting smile doesn't twitch with every blink)."""
import json
import os

import bpy
import numpy as np

from . import config
from . import export as vx
from .export.cull import Cull


def run(cfg, out):
    e = cfg["export"]
    os.makedirs(out, exist_ok=True)
    rig = bpy.data.objects[e["rig"]]
    rf_cfg = e.get("rest_face", {})
    props = dict(rf_cfg.get("props", {}))
    keys = [dict(k) for k in rf_cfg.get("keys", [])]
    lids = [dict(b) for b in rf_cfg.get("bones", [])]
    face = bpy.data.objects.get(rf_cfg.get("mesh", ""))
    sk = face.data.shape_keys if face else None
    # The resting face is the blend's own, as saved (its rig props, and its drivers' last
    # values on the keys and bones), so the export wears the expression Blender shows.
    for k in props: props[k] = float(rig.get(k, props[k]))
    for k in keys:
        kb = sk.key_blocks.get(k["keys"][0]) if sk else None
        if kb: k["value"] = kb.value
    for b in lids:
        pb = rig.pose.bones.get(b["bones"][0])
        if pb: b["value"] = pb.rotation_euler[0]
    if rf_cfg:
        print("VCX rest face from blend", props, {k["keys"][0]: k["value"] for k in keys}, {b["bones"][0]: b["value"] for b in lids})
    upd = vx.updater(rig)
    bones, bidx, bone_json = vx.skeleton(rig, e.get("skeleton"))

    zero = tuple(e.get("zero_props", []))
    zero_keys = [k for k in rig.keys() if zero and k.startswith(zero)]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]

    def set_rest(on):
        for a in arms: a.data.pose_position = "REST" if on else "POSE"
        upd()

    skip_obj = tuple(e.get("skip_objects", ()))
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get() and not (skip_obj and any(k in o.name for k in skip_obj))]
    remove = set(e.get("remove_modifiers", ()))
    for o in meshes:
        for m in [m for m in o.modifiers if m.type in remove]: o.modifiers.remove(m)
        for m in o.modifiers:
            if m.type == "SUBSURF": m.show_viewport = False
            if m.type == "ARMATURE": m.show_viewport = True

    # ---- geometry at rest
    set_rest(True)
    for k in zero_keys: rig[k] = 0.0
    upd()
    cutout, budget, color = vx.rules(e)
    cull = Cull(e["cull"], meshes) if "cull" in e else None
    geo = vx.geometry(rig, meshes, bidx, out, tuple(e.get("skip_materials", ())), cutout, budget, color,
                      vx.weight_bones(rig, bidx), unweighted_rule(e, bidx), cull)

    # ---- morph base: every pose bone identity, POSE mode (identity == rest, but driven face bones apply)
    for b in rig.pose.bones:
        b.location = (0, 0, 0); b.rotation_quaternion = (1, 0, 0, 0); b.rotation_euler = (0, 0, 0); b.scale = (1, 1, 1)
    set_rest(False)
    for a in arms:
        if a is not rig: a.data.pose_position = "REST"
    upd()
    base = vx.positions(geo)
    print("VCX morph base drift", float(np.abs(base - geo.P).max()))

    def rest_face(on, blink_only=False):
        """Sets (or clears) the resting face; drivers on its keys and bones are muted while set."""
        for k, v in props.items(): rig[k] = v if on else 0.0
        for k in keys:
            v = 0.0 if blink_only and not k.get("blink") else k["value"]
            for name in k["keys"]:
                fc = sk.animation_data.drivers.find(f'key_blocks["{name}"].value') if sk.animation_data else None
                if fc: fc.mute = on
                kb = sk.key_blocks[name]
                kb.slider_max = max(kb.slider_max, v); kb.value = v if on else 0.0
        for b in lids:
            for name in b["bones"]:
                fc = rig.animation_data.drivers.find(f'pose.bones["{name}"].rotation_euler', index=0)
                if fc: fc.mute = on
                rig.pose.bones[name].rotation_euler[0] = b["value"] if on else 0.0
            for name in b.get("unlimit", []):
                for c in rig.pose.bones[name].constraints:
                    if c.type == "LIMIT_ROTATION": c.mute = on
        upd()

    rf = rf_eyes = base
    if rf_cfg:
        rest_face(True)
        rf = vx.positions(geo)
        rest_face(True, blink_only=True)
        rf_eyes = vx.positions(geo)
        rest_face(False)
        geo.P += rf - base
        print("VCX rest face max", float(np.abs(rf - base).max()))
        # Morphs are measured from here on with the resting face off (its keys at 0, drivers
        # live), so their base is that state too. `base` was the blend as saved, its muted
        # keys at their resting values: against it every morph also took the resting face
        # back off, so her resting smile fell whenever she spoke or made a face.
        base = vx.positions(geo)

    blink = rf_cfg.get("blink")
    strip = e.get("strip", [])
    morphs = []
    for name in e.get("morphs", []):
        if name not in rig.keys(): print("VCX missing morph", name); continue
        rig[name] = 1.0; upd()
        d = vx.positions(geo) - (rf_eyes if name == blink else base)
        rig[name] = 0.0
        short = name
        for s in strip: short = short.replace(s, "")
        morphs.append(vx.morph(short, d))
    mixes = e.get("mixes")
    if mixes:
        with open(config.path(cfg, mixes), encoding="utf-8") as f: mixes = json.load(f)
    for name, mix in (mixes or {}).items():
        missing = [k for k in mix if k not in rig.keys()]
        if missing: print("VCX missing mix prop", name, missing)
        mix = {k: v for k, v in mix.items() if k not in missing}
        for k, v in mix.items(): rig[k] = v
        upd(); d = vx.positions(geo) - base
        for k in mix: rig[k] = 0.0
        morphs.append(vx.morph(name, d))
    sks = e.get("shape_keys")
    src = bpy.data.objects.get(sks["mesh"]) if sks else None
    if src and src.data.shape_keys:
        for name in [k.name for k in src.data.shape_keys.key_blocks if k.name.startswith(tuple(sks["prefixes"]))]:
            kbs = [o.data.shape_keys.key_blocks[name] for o, *_ in geo.ranges if o.data.shape_keys and name in o.data.shape_keys.key_blocks]
            for k in kbs: k.value = 1.0
            upd(); d = vx.positions(geo) - base
            for k in kbs: k.value = 0.0
            morphs.append(vx.morph(name, d))
    upd()

    if e.get("drop_unused"): geo, morphs = vx.drop_unused(geo, morphs)
    vx.write(out, geo, bone_json, morphs)


def unweighted_rule(e, bidx):
    """Object -> the bone its unweighted vertices ride on ([export] unweighted)."""
    u = e.get("unweighted", {})
    default = bidx[u["bone"]] if "bone" in u else 0
    by_obj = [(k, bidx[b]) for k, b in u.get("objects", {}).items()]
    return lambda o: next((b for k, b in by_obj if k in o.name), default)
