"""Install the void_engine extension into Blender's user_default repo, once per Blender version:
    blender -b -P tools/blender/install.py
What gets installed is a thin loader pointing back at this checkout's void_engine package, so
edits here take effect on the next Blender start (no reinstall). Afterwards
`blender -c void --help` lists the commands and the 3D view's sidebar has a "Void" tab."""
import bpy, os

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "void_engine")
ID = "void_engine"

INIT = f'''"""Loader for void_engine's extension in {HERE!r} (written by tools/blender/install.py)."""
import importlib, sys

ROOT = {HERE!r}


def _pkg():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return importlib.import_module("void_engine")


def register():
    _pkg().register()


def unregister():
    _pkg().unregister()
'''

repo = bpy.utils.user_resource("EXTENSIONS", path="user_default", create=True)
dst = os.path.join(repo, ID)
os.makedirs(dst, exist_ok=True)
with open(os.path.join(PKG, "blender_manifest.toml"), encoding="utf-8") as f: manifest = f.read()
with open(os.path.join(dst, "blender_manifest.toml"), "w", encoding="utf-8") as f: f.write(manifest)
with open(os.path.join(dst, "__init__.py"), "w", encoding="utf-8") as f: f.write(INIT)

bpy.ops.extensions.repo_refresh_all()
bpy.ops.preferences.addon_enable(module=f"bl_ext.user_default.{ID}")
bpy.ops.wm.save_userpref()
print(f"installed + enabled {ID} in {dst} (loads {PKG})")
