"""The 3D view's "Void" sidebar tab: pick the character's `.void.toml` (found beside the blend
when there's one for it) and run the pipeline on it in the background. The blend is saved
first and the work happens in a separate Blender, so prep never touches the open scene."""
import glob
import os
import tomllib

import bpy

from . import jobs

STAGES = [("AUTO", "Changed", "Redo only what changed"), ("export", "Export", "Everything, from the Blender export"),
          ("pack", "Pack", "From packing the export"), ("masks", "Masks", "From the masks"),
          ("rough", "Rough", "Just the roughness stage")]
COMMANDS = [("build", "Build", "void char build: export, pack, masks and rough, as needed"),
            ("export", "Export", "Prep, bakes and export to [blend] work"),
            ("rough", "Rough", "The roughness sources to [blend] rough"),
            ("clips", "Clips", "The [clips] script"),
            ("prep", "Check Prep", "Prep in the background, to read its log")]
LOG_LINES = 14

_found = {}   # blend path -> the config found for it


def _blend_of(cfg_file):
    try:
        with open(cfg_file, "rb") as f: rel = tomllib.load(f)["blend"]["file"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None
    return os.path.normcase(os.path.normpath(os.path.join(os.path.dirname(cfg_file), rel)))


def config_file(context):
    """The scene's config, else a `*.void.toml` beside the blend whose [blend] file is it."""
    p = bpy.path.abspath(context.scene.void_config) if context.scene.void_config else ""
    if p: return p
    blend = bpy.data.filepath
    if not blend: return ""
    if blend not in _found:
        me = os.path.normcase(os.path.normpath(blend))
        hits = [c for c in glob.glob(os.path.join(glob.escape(os.path.dirname(blend)), "*.void.toml")) if _blend_of(c) == me]
        _found[blend] = hits[0] if hits else ""
    return _found[blend]


class VOID_OT_run(bpy.types.Operator):
    bl_idname = "void.run"
    bl_label = "Run"
    bl_description = "Run a void_engine pipeline command on the character's config in the background"
    command: bpy.props.EnumProperty(items=COMMANDS)

    @classmethod
    def poll(cls, context):
        return not (jobs.current and jobs.current.running) and bool(config_file(context))

    def execute(self, context):
        cfg = config_file(context)
        blend = _blend_of(cfg)
        if not blend or not os.path.isfile(blend):
            self.report({"ERROR"}, f"{os.path.basename(cfg)}: its [blend] file isn't there")
            return {"CANCELLED"}
        if bpy.data.is_dirty and os.path.normcase(os.path.normpath(bpy.data.filepath)) == blend:
            bpy.ops.wm.save_mainfile()
        env = {"BLENDER": bpy.app.binary_path}
        if self.command == "build":
            exe = jobs.void_bin()
            if not exe:
                self.report({"ERROR"}, "No void binary: cargo build --release --features character-pack --bin void, or set VOID_BIN")
                return {"CANCELLED"}
            argv = [exe, "char", "build", cfg]
            stage = context.window_manager.void_from
            if stage != "AUTO": argv += ["--from", stage]
            name = "build" + ("" if stage == "AUTO" else f" from {stage}")
        else:
            argv = [bpy.app.binary_path, "-b", blend, "-P", jobs.CLI, "--", self.command, cfg]
            name = self.command
        jobs.start(name, argv, env)
        bpy.app.timers.register(_redraw, first_interval=0.5)
        return {"FINISHED"}


class VOID_OT_stop(bpy.types.Operator):
    bl_idname = "void.stop"
    bl_label = "Stop"
    bl_description = "Kill the running job"

    @classmethod
    def poll(cls, context): return bool(jobs.current and jobs.current.running)

    def execute(self, context):
        jobs.current.stop()
        return {"FINISHED"}


class VOID_OT_open_log(bpy.types.Operator):
    bl_idname = "void.open_log"
    bl_label = "Open Log"
    bl_description = "Open the last job's full log"

    @classmethod
    def poll(cls, context): return bool(jobs.current and os.path.isfile(jobs.current.log))

    def execute(self, context):
        bpy.ops.wm.url_open(url="file:///" + jobs.current.log.replace("\\", "/"))
        return {"FINISHED"}


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D": a.tag_redraw()
    return 0.5 if jobs.current and jobs.current.running else None


class VOID_PT_character(bpy.types.Panel):
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Void"
    bl_label = "Character"

    def draw(self, context):
        lay = self.layout
        lay.prop(context.scene, "void_config", text="")
        cfg = config_file(context)
        if not context.scene.void_config:
            lay.label(text=os.path.basename(cfg) if cfg else "No .void.toml beside this blend", icon="FILE")
        row = lay.row(align=True)
        row.operator("void.run", text="Build", icon="PLAY").command = "build"
        row.prop(context.window_manager, "void_from", text="")
        grid = lay.grid_flow(columns=2, align=True)
        for cmd, label, _ in COMMANDS[1:]:
            grid.operator("void.run", text=label).command = cmd
        j = jobs.current
        if not j: return
        box = lay.box()
        row = box.row()
        state = "running" if j.running else "done" if j.code == 0 else f"failed ({j.code})"
        row.label(text=f"{j.name}: {state}, {j.seconds():.0f} s", icon="TIME" if j.running else "CHECKMARK" if j.code == 0 else "ERROR")
        row.operator("void.stop", text="", icon="CANCEL")
        row.operator("void.open_log", text="", icon="TEXT")
        col = box.column(align=True)
        col.scale_y = 0.7
        for line in j.lines[-LOG_LINES:]:
            col.label(text=line[:120])


CLASSES = (VOID_OT_run, VOID_OT_stop, VOID_OT_open_log, VOID_PT_character)


def register():
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.Scene.void_config = bpy.props.StringProperty(
        name="Config", subtype="FILE_PATH", description="The character's .void.toml (empty: found beside the blend)")
    bpy.types.WindowManager.void_from = bpy.props.EnumProperty(name="From", items=STAGES, default="AUTO")


def unregister():
    del bpy.types.WindowManager.void_from
    del bpy.types.Scene.void_config
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
