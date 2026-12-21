"""A character's `<name>.void.toml` (docs/character-pipeline.md). Paths in it are relative to
the file's own folder; `path(cfg, rel)` resolves one."""
import os
import tomllib


def load(file):
    file = os.path.abspath(file)
    with open(file, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_file"] = file
    cfg["_dir"] = os.path.dirname(file)
    return cfg


def path(cfg, rel):
    return rel if rel is None else os.path.normpath(os.path.join(cfg["_dir"], rel))


def work(cfg):
    """The export folder (manifest.json + data.bin + baked/)."""
    return path(cfg, cfg["blend"].get("work", "export"))


def rough_dir(cfg):
    """The roughness sources' folder; None when the character has no rough stage."""
    return path(cfg, cfg["blend"].get("rough"))


def tag_prefixes(cfg):
    """What prep's material tags start with ("Outfit ", "Hair ", ...): the part of each tag
    template before its first field."""
    p = cfg.get("prep", {})
    tags = [w["tag"] for w in p.get("wardrobe", [])] + [h["tag"] for h in p.get("hair", []) if "tag" in h]
    return tuple(dict.fromkeys(t.split("{", 1)[0] for t in tags))
