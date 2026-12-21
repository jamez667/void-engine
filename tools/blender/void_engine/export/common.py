"""Space conversion shared by the exporter's parts: Blender's Z-up world to the engine's Y-up
as (x, z, -y), so the character faces +Z."""
import bpy
import numpy as np
from mathutils import Matrix

C = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))   # z-up -> y-up
CI = C.inverted()
def dg(): return bpy.context.evaluated_depsgraph_get()
def conv(m): return C @ m @ CI
def flat(m): return [m[r][c] for c in range(4) for r in range(4)]   # column-major
def yup(a): return np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1).astype(np.float32)
def updater(rig):
    """A full re-evaluation after changing the rig (pose bones, props, drivers)."""
    def upd(): rig.update_tag(); bpy.context.view_layer.update()
    return upd
