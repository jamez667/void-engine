"""Helpers for procedural clips: a character script poses its rig frame by frame and these
sample, collect and write the result as .vclip files (export.write_vclip), with the bones the
exporter ships. Run such a script through the CLI (`void clips <config>`, its [clips] script),
or on its own with this package on sys.path.

    from void_engine import clips
    p = clips.Poser(bpy.data.objects["Rig"])
    p.save(["back", "head"])                 # their pose, to turn from and restore
    p.bake("nod", 30, lambda ph: p.turn(p.bone("head"), clips.R(10 * math.sin(clips.TAU * ph), "X")))
    p.write(out_dir)"""
import math
import os

import bpy
from mathutils import Matrix

from . import export as vx

TAU = 2 * math.pi


def R(deg, axis):
    """A rotation of `deg` degrees about a world axis ("X", "Y", "Z"), as a 4x4."""
    return Matrix.Rotation(math.radians(deg), 4, axis)


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def basis(pb):
    return (pb.location.copy(), pb.rotation_quaternion.copy(), pb.rotation_euler.copy())


def put_basis(pb, v):
    pb.location, pb.rotation_quaternion, pb.rotation_euler = v


class Poser:
    """A rig being posed: every armature in POSE, the exported skeleton, and the clips so far."""

    def __init__(self, rig, fps=30):
        self.rig = rig
        self.fps = fps
        self.upd = vx.updater(rig)
        self.bones, self.bidx, self.bone_json = vx.skeleton(rig)
        for a in bpy.data.objects:
            if a.type == "ARMATURE": a.data.pose_position = "POSE"
        self.upd()
        self.saved = {}
        self.clips = []

    def bone(self, name): return self.rig.pose.bones[name]

    def sample(self):
        """The current pose, one row per exported bone."""
        return vx.sample(self.rig, self.bones, self.bone_json)

    def save(self, names):
        """Remembers these bones' pose (`turn` starts from it, `restore` puts it back)."""
        for n in names:
            if n in self.rig.pose.bones: self.saved[n] = basis(self.rig.pose.bones[n])

    def restore(self, names=None):
        for n in (self.saved if names is None else names):
            put_basis(self.rig.pose.bones[n], self.saved[n])
        self.upd()

    def turn(self, pb, rot):
        """Rotates a pose bone about its own head by a world-space rotation (Blender axes),
        from its saved pose."""
        put_basis(pb, self.saved[pb.name]); self.upd()
        hd = pb.head.copy()
        pb.matrix = Matrix.Translation(hd) @ rot @ Matrix.Translation(-hd) @ pb.matrix.copy(); self.upd()

    def move_bone(self, name, off, rot=None):
        """Moves a pose bone by a world offset, turning it about its head by `rot` too."""
        pb = self.rig.pose.bones.get(name)
        if not pb: return
        hd = pb.head.copy()
        m = Matrix.Translation(off) @ pb.matrix.copy()
        if rot is not None: m = Matrix.Translation(off + hd) @ rot @ Matrix.Translation(-hd) @ pb.matrix.copy()
        pb.matrix = m; self.upd()

    def add(self, name, frames, fps=None):
        self.clips.append((name, fps or self.fps, frames))

    def bake(self, name, nf, fn, reps=1):
        """A loop of `nf` frames: fn(phase 0..1) poses each (repeating `reps` times)."""
        frames = []
        for f in range(nf):
            fn((f * reps / nf) % 1.0)
            frames.append(self.sample())
        self.add(name, frames)

    def write(self, out):
        os.makedirs(out, exist_ok=True)
        names = [b.name for b in self.bones]
        for name, fps, frames in self.clips:
            vx.write_vclip(os.path.join(out, name + ".vclip"), name, fps, names, frames)
