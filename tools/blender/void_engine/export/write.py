"""manifest.json + data.bin, the packer's input (docs/character-spec.md)."""
import json
import os

import numpy as np

def write(out, g, bone_json, morphs, clips=()):
    """manifest.json + data.bin into `out`. `morphs`: (name, index, delta) from
    `morph`; `clips`: (name, fps, frames) to embed, usually none (.vclip instead)."""
    blob = bytearray(); off = {}
    def put(key, arr):
        off[key] = [len(blob), arr.nbytes]; blob.extend(np.ascontiguousarray(arr).tobytes())
    put("pos", g.P); put("nrm", g.N); put("uv", g.UV.astype(np.float32)); put("joints", g.J.astype(np.uint16)); put("weights", g.W.astype(np.float32))
    painted = getattr(g, "C", None) is not None and g.C.any()
    if painted: put("cloth", g.C.astype(np.uint8))
    sub_json = []
    for mi in sorted(g.subs):
        ix = np.concatenate(g.subs[mi]).astype(np.uint32)
        put(f"idx{mi}", ix); sub_json.append({"material": mi, "indices": off[f"idx{mi}"], "count": int(len(ix))})
    morph_json = []
    for i, (name, idx, d) in enumerate(morphs):
        put(f"mi{i}", idx); put(f"md{i}", d)
        morph_json.append({"name": name, "count": int(len(idx)), "index": off[f"mi{i}"], "delta": off[f"md{i}"]})
    man = {"vertices": int(len(g.P)), "bones": bone_json, "materials": g.mats, "submeshes": sub_json, "morphs": morph_json}
    if clips:
        man["clips"] = []
        for name, fps, fr in clips:
            put("clip_" + name, np.array(fr, np.float32))
            man["clips"].append({"name": name, "fps": fps, "frames": len(fr), "data": off["clip_" + name]})
    man["streams"] = {k: off[k] for k in ("pos", "nrm", "uv", "joints", "weights") + (("cloth",) if painted else ())}
    if painted: print("VCX cloth painted", int((g.C > 0).sum()), "vertices")
    open(os.path.join(out, "data.bin"), "wb").write(blob)
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("VCX done verts", len(g.P), "tris", sum(s["count"] for s in sub_json) // 3, "bytes", len(blob))
    for m in g.mats: print("VCX mat", m["name"], m["mode"], "base", os.path.basename(m["base"] or "-"), "nrm", os.path.basename(m["normal"] or "-"), "a", os.path.basename(m["alpha"] or "-"))
