"""Skip a bake whose inputs haven't changed: `Fingerprint` hashes everything the result
reads (the bake modules, its config section, the material graphs with their images' files,
the mesh data) and keeps the hash next to the PNG as <png>.key; when it matches next time the
PNG is loaded instead of baked. An unchanged PNG keeps its mtime, so the packer's texture
cache hits on it too."""
import glob
import hashlib
import os

import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

# Node layout and UI state, not what the node computes.
_NODE_BASE = {p.identifier for p in bpy.types.ShaderNode.bl_rna.properties} - {"mute"}
_SKIP = {"rna_type", "session_uid", "is_evaluated", "original", "users", "name_full",
         "is_runtime_data", "is_missing", "is_library_indirect", "library_weak_reference"}


def _stat(h, path):
    try: st = os.stat(path); h.update(f"{path}|{st.st_size}|{st.st_mtime_ns}".encode())
    except OSError: h.update(f"{path}|missing".encode())


class Fingerprint:
    """    h = Fingerprint(section); h.material(m); h.mesh(o)
    if h.cached(png): ...load png...
    else: ...bake, save png...; h.store(png)"""

    def __init__(self, *parts):
        self.h = hashlib.sha256()
        self.h.update(bpy.app.version_string.encode())
        for f in sorted(os.listdir(_HERE)):
            if f.endswith(".py"): self.h.update(open(os.path.join(_HERE, f), "rb").read())
        self.add(*parts)
        self.trees = set()

    def add(self, *xs):
        for x in xs: self.h.update(repr(x).encode() + b"\0")

    def array(self, coll, attr, n, dtype=np.float32):
        a = np.empty(len(coll) * n, dtype); coll.foreach_get(attr, a); self.h.update(a.tobytes())

    def image(self, im):
        p = bpy.path.abspath(im.filepath)
        self.add("image", p, im.source, im.colorspace_settings.name, im.alpha_mode, tuple(im.size))
        if im.packed_file: self.add("packed", im.packed_file.size)
        if im.source == "TILED":
            for t in sorted(glob.glob(p.replace("<UDIM>", "[0-9]" * 4))): _stat(self.h, t)
        elif im.source == "GENERATED": self.add(im.generated_type, tuple(im.generated_color), im.generated_width, im.generated_height)
        else: _stat(self.h, p)

    def _value(self, x, depth):
        if x is None or isinstance(x, (bool, int, float, str, tuple)): self.add(x)
        elif isinstance(x, bpy.types.Image): self.image(x)
        elif isinstance(x, bpy.types.NodeTree): self.tree(x)
        elif isinstance(x, bpy.types.ID): self.add("id", x.name)
        elif depth < 4: self.struct(x, depth + 1)

    def struct(self, x, depth=0, skip=()):
        """Every property of an RNA struct (a node's settings, a colour ramp), pointers followed."""
        for p in x.bl_rna.properties:
            k = p.identifier
            if k in _SKIP or k in skip: continue
            try: v = getattr(x, k)
            except Exception: continue   # a property that can't be read here
            self.add(k)
            if p.type == "POINTER": self._value(v, depth)
            elif p.type == "COLLECTION":
                for e in v: self._value(e, depth)
            elif isinstance(v, (set, frozenset)): self.add(sorted(v))
            else:
                try: v = tuple(v) if not isinstance(v, str) else v
                except TypeError: pass
                self.add(v)

    def tree(self, nt):
        """A node graph: each node's settings and unlinked input values, and every link."""
        self.add("tree", nt.name)
        if nt.name in self.trees: return
        self.trees.add(nt.name)
        for n in sorted(nt.nodes, key=lambda n: n.name):
            self.add(n.bl_idname, n.name)
            self.struct(n, skip=_NODE_BASE)
            for s in n.inputs:
                self.add(s.identifier, s.is_linked, s.enabled)
                if not s.is_linked and hasattr(s, "default_value"):
                    v = s.default_value
                    try: v = tuple(v) if not isinstance(v, str) else v
                    except TypeError: pass
                    self._value(v, 3)
        self.add(sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier, l.is_muted)
                        for l in nt.links))

    def material(self, m):
        self.add("material", m.name, m.use_nodes)
        if m.use_nodes: self.tree(m.node_tree)

    def mesh(self, o, evaluated=False, uv=True):
        """A mesh's faces, active UVs (unless not `uv`: an occluder's don't matter) and vertex
        positions (as evaluated now, if `evaluated`)."""
        me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh() if evaluated else o.data
        self.add("mesh", o.name, [s.material.name if s.material else None for s in o.material_slots], tuple(map(tuple, o.matrix_world)))
        self.array(me.vertices, "co", 3)
        self.array(me.loops, "vertex_index", 1, np.int32)
        self.array(me.polygons, "loop_start", 1, np.int32)
        self.array(me.polygons, "material_index", 1, np.int32)
        if uv and me.uv_layers.active: self.array(me.uv_layers.active.data, "uv", 2)
        if evaluated: o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()

    def hex(self):
        return self.h.hexdigest()

    def cached(self, png):
        try: return os.path.exists(png) and open(png + ".key").read().strip() == self.hex()
        except OSError: return False

    def store(self, png):
        open(png + ".key", "w").write(self.hex())

    # A bake that wrote nothing (its mesh never renders) is remembered too, as <png>.empty.
    def cached_empty(self, png):
        try: return open(png + ".empty").read().strip() == self.hex()
        except OSError: return False

    def store_empty(self, png):
        open(png + ".empty", "w").write(self.hex())


def load(png, name):
    """A cached bake as an sRGB image named like the one the bake makes."""
    im = bpy.data.images.load(png)
    im.name = name
    im.colorspace_settings.name = "sRGB"
    return im
