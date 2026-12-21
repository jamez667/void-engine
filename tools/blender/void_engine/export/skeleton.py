"""The exported skeleton, pose sampling and .vclip files.

Bones: every deform bone and its ancestors, pruned by the config's [export.skeleton]:

    drop = ["anus_01"]                 these and everything under them
    fold = ["head"]                    everything under these (face detail into the head)
    drop_prefix = ["big_toe"]          bones whose names start so
    parent = { "arm_parent.L" = "DEF-chest-1" }   re-parented (the rig drives them by constraints)

A vertex group of a bone left out weighs on its nearest exported ancestor (`weight_bones`)."""
import json
import os
import struct

import numpy as np

from .common import conv, flat


def _under(b, roots):
    while b:
        if b.name in roots: return True
        b = b.parent
    return False


def _keep(rig, opts):
    keep = set()
    for b in rig.data.bones:
        if b.use_deform:
            while b: keep.add(b.name); b = b.parent
    drop, fold = set(opts.get("drop", ())), set(opts.get("fold", ()))
    prefix = tuple(opts.get("drop_prefix", ()))
    for b in rig.data.bones:
        if b.name not in keep: continue
        if _under(b, drop) or (b.parent and _under(b.parent, fold)) or (prefix and b.name.startswith(prefix)):
            keep.discard(b.name)
    return keep


def _kept(b, keep):
    while b and b.name not in keep: b = b.parent
    return b


def skeleton(rig, opts=None):
    """The exported bones, parents before children: (bones, name -> index, manifest entries)."""
    opts = opts or {}
    keep = _keep(rig, opts)
    reparent = opts.get("parent", {})
    def parent(b):
        if b.name in reparent: return reparent[b.name]
        p = _kept(b.parent, keep)
        return p.name if p else None
    pending = [b for b in rig.data.bones if b.name in keep]     # data.bones order is parent-first
    bones, placed = [], set()
    while pending:                                               # re-parenting can break that: sort
        rest = []
        for b in pending:
            p = parent(b)
            if p is None or p in placed: bones.append(b); placed.add(b.name)
            else: rest.append(b)
        if len(rest) == len(pending): raise ValueError(f"bones re-parented in a loop: {[b.name for b in rest]}")
        pending = rest
    bidx = {b.name: i for i, b in enumerate(bones)}
    bone_json = [{"name": b.name, "parent": bidx[parent(b)] if parent(b) else -1,
                  "rest": flat(conv(rig.matrix_world @ b.matrix_local))} for b in bones]
    print("VCX bones", len(bones))
    return bones, bidx, bone_json


def weight_bones(rig, bidx):
    """Bone name -> the exported bone its vertex group's weights go to (itself, or its
    nearest exported ancestor)."""
    keep = set(bidx)
    out = {}
    for b in rig.data.bones:
        k = _kept(b, keep)
        if k: out[b.name] = bidx[k.name]
    return out


def sample(rig, bones, bone_json):
    """The current pose: one [t xyz, r xyzw, s xyz] row per bone, local to its parent."""
    W_ = [conv(rig.matrix_world @ rig.pose.bones[b.name].matrix) for b in bones]
    rows = []
    for i, b in enumerate(bones):
        p = bone_json[i]["parent"]
        loc = (W_[p].inverted() @ W_[i]) if p >= 0 else W_[i]
        t, r, s = loc.decompose()
        rows.append([t.x, t.y, t.z, r.x, r.y, r.z, r.w, s.x, s.y, s.z])
    return rows


def write_vclip(path, name, fps, bone_names, frames, speed=None):
    """A .vclip: u32 header length, JSON {name, fps, frames, bones[, speed]}, then
    `frames` (a list of per-bone rows, or a flat float list) as LE f32."""
    data = np.asarray(frames, np.float32).reshape(-1)
    n = len(data) // (len(bone_names) * 10)
    head = {"name": name, "fps": fps, "frames": n, "bones": list(bone_names)}
    if speed is not None: head["speed"] = speed
    hdr = json.dumps(head).encode()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(hdr))); fh.write(hdr)
        fh.write(data.astype("<f4").tobytes())
    print("VCX wrote", path, len(bone_names), "bones", n, "frames")
