"""All the meshes merged into one vertex stream and per-material index lists."""
import numpy as np

from .common import dg, yup
from .materials import borrow_alpha, daz_budget, daz_cutout, mat_info, no_color

# ---- geometry
class Geometry:
    """Every mesh merged: streams P/N/UV/J/W (Y-up, v down), C (each vertex's
    `cloth` vertex group weight, 0-255: where the cloth sim lets it hang free,
    docs/specs/02-cloth.md in void-engine), per-material index lists (`subs`), manifest materials, and `ranges` (object, first vertex,
    count, source vertex per vertex) for re-reading positions after a change."""

def geometry(rig, meshes, bidx, out, skip_mats=(), cutout=daz_cutout, budget=daz_budget, color=no_color,
             wbones=None, unweighted=lambda o: 0, cull=None):
    """Merge `meshes` as evaluated now (call with the armatures at REST). Vertices
    are split on (vertex, uv, normal); weights go to the exported bones (`wbones`: bone
    name -> exported bone, default `bidx`), a vertex with none to `unweighted(object)`, and
    a mesh bound to another armature (or none) rides rigidly on its parent bone. `cull`
    (cull.Cull) drops skin triangles hidden under clothes."""
    wbones = wbones or bidx
    g = Geometry()
    mats, mat_idx = [], {}
    P, N, UV, J, W, C = [], [], [], [], [], []
    subs = {}          # mat index -> list of index arrays
    ranges = []
    vbase = 0
    for o in meshes:
        ev = o.evaluated_get(dg()); me = ev.to_mesh()
        me.calc_loop_triangles()
        nv = len(me.vertices)
        co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        mw = np.array(o.matrix_world, np.float32)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        ncorner = len(me.loops)
        lv = np.empty(ncorner, np.int32); me.loops.foreach_get("vertex_index", lv)
        cn = np.empty(ncorner * 3, np.float32); me.corner_normals.foreach_get("vector", cn); cn = cn.reshape(-1, 3)
        nm3 = np.array(o.matrix_world.to_3x3().inverted().transposed(), np.float32)
        cn = cn @ nm3.T; cn /= np.linalg.norm(cn, axis=1, keepdims=True) + 1e-12
        if me.uv_layers:
            uv = np.empty(ncorner * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        else: uv = np.zeros((ncorner, 2), np.float32)
        # weights: groups -> exported bones; other armatures -> rigid to their parent bone
        src = o.data if len(o.data.vertices) == nv else me     # a modifier changed the topology
        arm_mod = next((m for m in o.modifiers if m.type == "ARMATURE"), None)
        arm_obj = arm_mod.object if arm_mod else None
        jw = np.zeros((nv, 4), np.int32); ww = np.zeros((nv, 4), np.float32)
        cloth = np.zeros(nv, np.uint8)
        cg = o.vertex_groups.get("cloth")
        if cg is not None:
            for i, v in enumerate(src.vertices):
                for g_ in v.groups:
                    if g_.group == cg.index: cloth[i] = round(min(max(g_.weight, 0.0), 1.0) * 255)
        if arm_obj is rig:
            gmap = {g_.index: wbones.get(g_.name) for g_ in o.vertex_groups}
            fallback, unweighted_n = unweighted(o), 0
            for i, v in enumerate(src.vertices):
                acc = {}                       # groups folded onto one bone add up
                for g_ in v.groups:
                    b = gmap.get(g_.group)
                    if b is not None and g_.weight > 0: acc[b] = acc.get(b, 0.0) + g_.weight
                gs = sorted(((w, b) for b, w in acc.items()), reverse=True)[:4]
                s = sum(w for w, _ in gs)
                if s <= 0: jw[i, 0] = fallback; ww[i, 0] = 1; unweighted_n += 1; continue
                for k, (w, b) in enumerate(gs): jw[i, k] = b; ww[i, k] = w / s
            if unweighted_n: print("VCX unweighted", o.name, unweighted_n)
        else:
            pb = arm_obj.parent_bone if arm_obj and arm_obj.parent_type == "BONE" else (o.parent_bone if o.parent_type == "BONE" else "")
            jw[:, 0] = bidx.get(pb, unweighted(o)); ww[:, 0] = 1
            print("VCX rigid", o.name, "->", pb)
        # split vertices on (vertex, uv, normal)
        key = np.concatenate([lv[:, None].astype(np.float64), np.round(uv * 4096), np.round(cn * 256)], axis=1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        vsrc = lv[first]
        P.append(co[vsrc]); N.append(cn[first]); UV.append(uv[first]); J.append(jw[vsrc]); W.append(ww[vsrc]); C.append(cloth[vsrc])
        tri_loops = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", tri_loops)
        tri_mat = np.empty(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get("material_index", tri_mat)
        tris = inv[tri_loops].reshape(-1, 3) + vbase
        hid = cull.hidden(o, me) if cull else None
        corner_v = lv[tri_loops.reshape(-1, 3)]
        for mi in np.unique(tri_mat):
            m = o.material_slots[mi].material if mi < len(o.material_slots) else None
            mname = m.name if m else "none"
            if any(s in mname for s in skip_mats): continue
            t = tri_mat == mi
            if hid is not None and cull.skin(mname):
                under = hid[corner_v].all(axis=1)
                print("VCX covered", mname, int((t & under).sum()), "of", int(t.sum()))
                t &= ~under
                if not t.any(): continue
            if mname not in mat_idx: mat_idx[mname] = len(mats); mats.append(mat_info(m, out, cutout, budget, color))
            subs.setdefault(mat_idx[mname], []).append(tris[t].reshape(-1))
        ranges.append((o, vbase, len(first), vsrc))
        print("VCX mesh", o.name, "verts", len(first), "tris", len(tris))
        vbase += len(first)
        ev.to_mesh_clear()
    g.P = yup(np.concatenate(P)); g.N = yup(np.concatenate(N))
    g.UV = np.concatenate(UV); g.J = np.concatenate(J); g.W = np.concatenate(W); g.C = np.concatenate(C)
    g.UV[:, 1] = 1.0 - g.UV[:, 1]          # GPU convention: v down
    borrow_alpha(mats)
    g.subs, g.mats, g.ranges = subs, mats, ranges
    return g

def positions(g):
    """Every vertex's position as the meshes evaluate now (after a pose, prop or shape key change)."""
    out = np.zeros_like(g.P)
    for o, vs, vc, vsrc in g.ranges:
        ev = o.evaluated_get(dg()); me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        mw = np.array(o.matrix_world, np.float32); co = co @ mw[:3, :3].T + mw[:3, 3]
        out[vs:vs + vc] = yup(co[vsrc]); ev.to_mesh_clear()
    return out

def morph(name, d, eps=2e-5):
    """A morph from per-vertex deltas `d`: only the vertices that move more than `eps`."""
    idx = np.nonzero(np.abs(d).max(axis=1) > eps)[0].astype(np.uint32)
    print("VCX morph", name, len(idx), "max", float(np.abs(d).max()) if len(idx) else 0)
    return name, idx, d[idx].astype(np.float32)

def drop_unused(g, morphs=()):
    """Drops the vertices no triangle uses (left behind by skipped materials and culled
    skin) and renumbers: (g, morphs), morphs keeping only the vertices that stay. `ranges`
    no longer apply after it, so call it last."""
    used = np.zeros(len(g.P), bool)
    for v in g.subs.values():
        for ix in v: used[ix] = True
    remap = np.cumsum(used) - 1
    g.P, g.N, g.UV, g.J, g.W, g.C = g.P[used], g.N[used], g.UV[used], g.J[used], g.W[used], g.C[used]
    g.subs = {k: [remap[ix] for ix in v] for k, v in g.subs.items()}
    g.ranges = None
    print("VCX dropped unused vertices", int((~used).sum()))
    out = []
    for name, idx, d in morphs:
        keep = used[idx]
        out.append((name, remap[idx[keep]].astype(np.uint32), d[keep]))
    return g, out
