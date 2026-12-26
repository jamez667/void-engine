"""Retarget an FBX animation (Mixamo-style) onto a character's rig and save it as a .vclip:

    void retarget <config.toml> <in.fbx | in.motion.npz> <out.vclip> <name> [preview dir]

A .motion.npz (see Motion) is a captured motion, e.g. from video, under the same source names.

The rig is the config's [export] rig, the bone map [retarget] preset: a name in presets/
("mhx") or a .json path relative to the config. Its limbs go to FK; each source bone's world
rotation drives the matching control, after lining the rig's rest pose up with the source's
bone by bone (so a pose reads the same on both). Then the rig's bones are sampled as the
exporter samples them (deform bones and their ancestors, local to parent, Y-up), so twist and
bend bones follow through the rig's own constraints.

VCX_INPLACE=1 (walks): the hips' steady travel over the clip comes out, so it loops on the
spot, and the header gets "speed", that travel in metres a second (rig units, before any model
scale); a last frame repeating the first (the cycle closed) is dropped.
VCX_PSTEP=n renders a preview every n frames instead of 60. VCX_DEBUG=n prints n frames' joints."""
import json
import os

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from . import config
from . import export as vx

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")


def load_preset(cfg):
    name = cfg.get("retarget", {}).get("preset", "mhx")
    path = config.path(cfg, name) if name.endswith(".json") else os.path.join(PRESETS, name + ".json")
    with open(path) as f:
        return json.load(f)


def bone_map(p):
    """(rig control, source bone, source bone it points to), the preset's templates expanded."""
    out = [tuple(e) for e in p["center"]]
    for s, side in p["sides"]:
        for e in p["limbs"]:
            for k in (e[3] if len(e) > 3 else [0]):
                f = lambda t: t and t.format(s=s, S=side, k=k, k1=k + 1)
                out.append((f(e[0]), f(e[1]), f(e[2])))
    return out


class Source:
    """The imported FBX armature: rest and posed world matrices of its bones by short name."""

    def __init__(self, path, root):
        bpy.ops.import_scene.fbx(filepath=path)
        S = self.S = next(o for o in bpy.context.selected_objects if o.type == "ARMATURE")
        # Some files come in with their root as the armature object itself (named
        # "mixamorig:Hips"), its animation on the object, rather than as a bone.
        self.root = root
        self.root_obj = S.name.endswith(":" + root) and not any(b.name.endswith(":" + root) for b in S.data.bones)
        # mixamorig:, mixamorig1:, ..., or HumanIK's Character1_ (same names after it).
        self.M = S.name[:-len(root)] if self.root_obj else next(b.name[:-len(root)] for b in S.data.bones if b.name.endswith(root))
        act = S.animation_data.action
        self.f0, self.f1 = int(act.frame_range[0]), int(act.frame_range[1])
        bpy.context.scene.frame_set(self.f0)
        # The rest frame. An animated root object has no rest of its own: the importer's
        # Y-up to Z-up turn (90 degrees about X) at its first frame's place and scale.
        self.W0 = S.matrix_world.copy()
        if self.root_obj:
            self.W0 = Matrix.LocRotScale(self.W0.translation, Euler((1.5707963, 0, 0)), self.W0.to_scale())
        for o in bpy.context.selected_objects:
            if o.type == "MESH": o.hide_viewport = True; o.hide_render = True

    def has(self, b): return (self.root_obj and b == self.root) or self.M + b in self.S.pose.bones
    def rest(self, b): return self.W0 if self.root_obj and b == self.root else self.W0 @ self.S.data.bones[self.M + b].matrix_local
    def pose(self, b): return self.S.matrix_world.copy() if self.root_obj and b == self.root else self.S.matrix_world @ self.S.pose.bones[self.M + b].matrix


class Motion:
    """A captured motion (.motion.npz, e.g. from video) in place of an FBX: joints under the
    source's short names, a T-pose `rest` (J x 3, Z-up metres) where every joint's rotation is
    the identity, and per frame world `pos` (F x J x 3) and `rot` (F x J x 4, w x y z) quaternions.
    No armature: a pose is read at the scene's current frame, the clip running from frame 0."""

    def __init__(self, path):
        import numpy as np
        d = np.load(path)
        self.idx = {str(n): i for i, n in enumerate(d["names"])}
        self.rest_p, self.pos, self.q = d["rest"], d["pos"], d["rot"]
        sc = bpy.context.scene
        sc.render.fps, sc.render.fps_base = int(round(float(d["fps"]))), 1.0
        self.f0, self.f1 = 0, len(self.pos) - 1

    def has(self, b): return b in self.idx
    def rest(self, b): return Matrix.Translation(Vector(self.rest_p[self.idx[b]].tolist()))

    def pose(self, b):
        f = min(max(bpy.context.scene.frame_current, self.f0), self.f1)
        j = self.idx[b]
        return Matrix.Translation(Vector(self.pos[f, j].tolist())) @ Quaternion(self.q[f, j].tolist()).to_matrix().to_4x4()


def rot(m): return m.to_3x3().normalized().to_quaternion()


def set_armature_mods(on):
    """Bones only while retargeting: skinning the meshes is skipped."""
    for o in bpy.data.objects:
        if o.type == "MESH":
            for m in o.modifiers:
                if m.type == "ARMATURE": m.show_viewport = on


def preview(path):
    set_armature_mods(True)
    sc = bpy.context.scene
    if "vcx_cam" not in bpy.data.objects:
        cam = bpy.data.objects.new("vcx_cam", bpy.data.cameras.new("vcx_cam"))
        sc.collection.objects.link(cam); sc.camera = cam
        cam.data.type = "ORTHO"; cam.data.ortho_scale = 2.0
        cam.location = (2.6, -2.6, 0.85); cam.rotation_euler = (1.5708, 0, 0.785)
    sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x = 500; sc.render.resolution_y = 500
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    set_armature_mods(False)


def retarget(rig, src, p, out, name, preview_dir=None):
    upd = vx.updater(rig)
    hip, root = p["hip"], p["source_root"]
    fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
    MAP = [m for m in bone_map(p) if src.has(m[1]) and m[0] in rig.pose.bones]
    f0, f1 = src.f0, src.f1
    print("VCX mapped", len(MAP), "frames", f0, f1, "fps", fps)

    # The rig: FK limbs, the posed controls free of their constraints.
    for k in p.get("fk_props", []): rig[k] = 0.0
    for n, _, _ in MAP:
        for c in rig.pose.bones[n].constraints:
            if c.type != "COPY_LOCATION": c.mute = True
    set_armature_mods(False)
    rig.data.pose_position = "POSE"
    upd()

    bpy.context.scene.frame_set(f0)
    # Line up: turn each source rest bone onto the rig bone's direction (a swing, no twist).
    off = {}
    for n, ms, mnext in MAP:
        rs = rot(src.rest(ms))
        rt = rot(rig.matrix_world @ rig.data.bones[n].matrix_local)
        if mnext and src.has(mnext):
            ds = src.rest(mnext).translation - src.rest(ms).translation
            dt = rig.matrix_world.to_3x3() @ rig.data.bones[n].matrix_local.col[1].to_3d()
            rs = ds.rotation_difference(dt) @ rs
        off[n] = rs.inverted() @ rt
    hip_s0 = src.rest(root).translation
    # Mocap re-exports often open on a frame or two of the bind T-pose: start after them.
    def t_posed():
        return all(rot(src.pose(b)).rotation_difference(rot(src.rest(b))).angle < 0.06
                   for b in p.get("t_pose_bones", []) if src.has(b))
    while f0 < f1:
        bpy.context.scene.frame_set(f0)
        if not t_posed(): break
        f0 += 1
    print("VCX starts at frame", f0)
    hip_t0 = rig.matrix_world @ rig.data.bones[hip].head_local
    scale = hip_t0.z / max(hip_s0.z, 1e-3)

    bones, _, bone_json = vx.skeleton(rig)
    RW = rig.matrix_world
    RWI = RW.inverted()
    pstep = int(os.environ.get("VCX_PSTEP", "60"))
    drift, speed = Vector((0, 0, 0)), None
    if os.environ.get("VCX_INPLACE"):
        bpy.context.scene.frame_set(f0); a0 = src.pose(root).translation.copy()
        q0 = {b: rot(src.pose(b)) for b in p.get("leg_bones", []) if src.has(b)}
        bpy.context.scene.frame_set(f1); a1 = src.pose(root).translation.copy()
        closed = all(rot(src.pose(b)).rotation_difference(q).angle < 0.05 for b, q in q0.items())
        drift = Vector((a1.x - a0.x, a1.y - a0.y, 0)) / max(f1 - f0, 1)
        speed = drift.length * scale * fps
        if closed: f1 -= 1
        print("VCX in place: speed", round(speed, 3), "m/s, cycle closed", closed)
    debug = int(os.environ.get("VCX_DEBUG", "0"))
    data = []
    for f in range(f0, f1 + 1):
        bpy.context.scene.frame_set(f)
        for n, ms, _ in MAP:
            pb = rig.pose.bones[n]
            q = rot(src.pose(ms)) @ off[n]
            if n == hip:
                hs = src.pose(root).translation - drift * (f - f0)
                head = hip_t0 + (hs - hip_s0) * scale
            else:
                head = RW @ pb.head
            pb.matrix = RWI @ (Matrix.Translation(head) @ q.to_matrix().to_4x4())
            upd()
        data += vx.sample(rig, bones, bone_json)
        if debug:
            w = lambda o, b: tuple(round(v, 3) for v in (o.matrix_world @ o.pose.bones[b].head))
            print("VCX f", f, "rig hip", w(rig, hip), "src root", tuple(round(v, 3) for v in src.pose(root).translation))
            if f - f0 >= debug: break
        if preview_dir and (f - f0) % pstep == 0:
            preview(os.path.join(preview_dir, f"{name}_{f:03d}.png"))
    vx.write_vclip(out, name, fps, [b.name for b in bones], data, speed)


def main(cfg, args):
    if len(args) < 3:
        print(__doc__)
        return 2
    rig = bpy.data.objects[cfg["export"]["rig"]]
    p = load_preset(cfg)
    src = Motion(args[0]) if args[0].endswith(".npz") else Source(args[0], p["source_root"])
    retarget(rig, src, p, args[1], args[2], args[3] if len(args) > 3 else None)
    return 0
