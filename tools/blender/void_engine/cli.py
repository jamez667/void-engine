"""Command line entry, with the extension installed (tools/blender/install.py):

    blender -c void <command> <config.toml> [...]

or without it (what the `void` build tool runs):

    blender -b <file.blend> -P tools/blender/void_engine/cli.py -- <command> <config.toml> [...]

Commands (each opens the config's [blend] file unless it is already the one loaded):
    export <cfg>          prep, bakes, prep again, export -> [blend] work (manifest.json + data.bin)
    rough <cfg>           prep, roughness sources -> [blend] rough (rough.json + img/)
    clips <cfg> [out]     prep, then the [clips] script with `-- <out>` ([clips] out by default)
    prep <cfg>            just the scene fixes (to check them; nothing is written)
    retarget <cfg> <in.fbx> <out.vclip> <name> [preview dir]
                          a Mixamo-style FBX clip onto [export] rig ([retarget] preset)"""
import os
import runpy
import sys
import time

USAGE = __doc__


def _open(cfg):
    import bpy
    from . import config
    blend = config.path(cfg, cfg["blend"]["file"])
    if os.path.normcase(os.path.abspath(bpy.data.filepath or "")) != os.path.normcase(blend):
        print("VOID opening", blend)
        bpy.ops.wm.open_mainfile(filepath=blend)
    # A file saved mid-sculpt or mid-edit opens that way, and the bake's and
    # export's object operators then fail their polls.
    if bpy.context.mode != "OBJECT" and bpy.context.view_layer.objects.active:
        print("VOID leaving", bpy.context.mode, "for object mode")
        bpy.ops.object.mode_set(mode="OBJECT")


def _hooks(cfg):
    from . import config
    for h in cfg.get("hooks", []):
        print("VOID hook", h)
        runpy.run_path(config.path(cfg, h), run_name="__main__")


def _timed(name, f, *a):
    t = time.perf_counter()
    f(*a)
    print(f"VOID {name}: {time.perf_counter() - t:.1f} s")


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    cmd, args = argv[0], argv[1:]
    if not args:
        print(USAGE)
        return 2
    from . import config, prep
    cfg = config.load(args[0])
    _open(cfg)
    if cmd == "prep":
        prep.run(cfg)
    elif cmd == "export":
        from . import bake, character
        out = config.work(cfg)
        _timed("prep", prep.run, cfg)
        _hooks(cfg)
        _timed("bake", bake.run, cfg, out)
        _timed("prep", prep.run, cfg)
        _timed("export", character.run, cfg, out)
    elif cmd == "rough":
        from . import rough
        if not config.rough_dir(cfg):
            print("void: no [blend] rough in the config: nothing to export")
            return 2
        prep.run(cfg)
        rough.run(cfg, config.rough_dir(cfg))
    elif cmd == "retarget":
        from . import retarget
        return retarget.main(cfg, args[1:])
    elif cmd == "clips":
        c = cfg.get("clips")
        if not c:
            print("void: no [clips] in the config")
            return 2
        out = args[1] if len(args) > 1 else config.path(cfg, c["out"])
        prep.run(cfg)
        sys.argv = [config.path(cfg, c["script"]), "--", out]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        print(f"void: unknown command {cmd!r}\n{USAGE}")
        return 2
    return 0


if __name__ == "__main__":
    # Run as a script (-P): make the package importable and run as it.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from void_engine import cli
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    code = cli.main(argv)
    if code: sys.exit(code)
