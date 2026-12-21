"""Skin cut away where clothes always cover it, so bending can never push it through them
([export.cull]):

    mesh = "Body Mesh"                 the skin's object
    skin = ["Legs", "Arms", "Body"]    its materials (names containing any) to cut
    keep = ["Torso_Back"]              ... except these
    cover = ["Shirt", "Shoes"]         objects (names containing any) that cover it
    unless = ["Pants"]                 ... unless these cover it too: clothes that come off
                                       (the [masks] stage hides that skin only while worn)
    reach = 0.08                       how far out along the skin's normal cloth counts
    facing = 0.3                       the cloth's normal . the skin's at least this

A vertex is covered when a ray out along its normal meets `cover` (facing the same way)
within `reach`, and not `unless`; a triangle goes when all three corners are."""
import numpy as np
from mathutils.bvhtree import BVHTree

from .common import dg


def _tree(meshes, keys):
    cv, cf = [], []
    for o in meshes:
        if not any(k in o.name for k in keys): continue
        ev = o.evaluated_get(dg()); me = ev.to_mesh()
        base = len(cv)
        cv += [o.matrix_world @ v.co for v in me.vertices]
        cf += [[base + i for i in p.vertices] for p in me.polygons]
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(cv, cf) if cf else None


class Cull:
    def __init__(self, c, meshes):
        """`c`: the [export.cull] table; `meshes`: everything exported, as evaluated now."""
        self.mesh = c["mesh"]
        self.skin_keys, self.keep = tuple(c["skin"]), tuple(c.get("keep", ()))
        self.reach, self.facing = c.get("reach", 0.08), c.get("facing", 0.3)
        self.cover = _tree(meshes, c["cover"])
        self.unless = _tree(meshes, c["unless"]) if c.get("unless") else None

    def skin(self, mname):
        return any(k in mname for k in self.skin_keys) and not any(k in mname for k in self.keep)

    def _hits(self, t, p, n):
        if t is None: return False
        hit = t.ray_cast(p - n * 0.003, n, self.reach)
        return hit[0] is not None and hit[1].dot(n) > self.facing

    def hidden(self, o, me):
        """Per vertex of `me` (o's evaluated mesh): covered; None for other objects."""
        if o.name != self.mesh: return None
        nm = o.matrix_world.to_3x3().inverted().transposed()
        out = np.zeros(len(me.vertices), bool)
        for i, v in enumerate(me.vertices):
            p = o.matrix_world @ v.co; n = (nm @ v.normal).normalized()
            out[i] = self._hits(self.cover, p, n) and not self._hits(self.unless, p, n)
        return out
