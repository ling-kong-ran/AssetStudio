"""Builds the scene of this project when it is opened for the first time. It can be deleted afterwards."""
import runpy
from pathlib import Path

import unreal

SCRIPT = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()), "<script>")


def build(_):
    """Once the editor has found its assets."""
    if not unreal.AssetRegistryHelpers.get_asset_registry().is_loading_assets():
        unreal.unregister_slate_post_tick_callback(waiting)
        runpy.run_path(str(SCRIPT), run_name="__main__")


if not (SCRIPT.parent / "built.json").is_file():
    waiting = unreal.register_slate_post_tick_callback(build)
