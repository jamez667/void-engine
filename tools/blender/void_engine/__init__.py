"""void_engine's Blender extension: the character pipeline (prep, bakes, export, roughness,
retargeting, procedural clips) driven by a `<character>.void.toml`, a "Void" sidebar panel, and
a command line entry:

    blender -c void <command> <config.toml> [...]     (blender -c void --help)

The modules also import as a plain package (`import void_engine.export`) with tools/blender on
sys.path, which is what the background builds do."""

_cli = None


def register():
    global _cli
    import bpy
    from . import cli
    _cli = bpy.utils.register_cli_command("void", cli.main)
    try:
        from . import ui
        ui.register()
    except ImportError:
        pass


def unregister():
    global _cli
    import bpy
    if _cli is not None:
        bpy.utils.unregister_cli_command(_cli)
        _cli = None
    try:
        from . import ui
        ui.unregister()
    except ImportError:
        pass
