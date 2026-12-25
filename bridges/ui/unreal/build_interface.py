"""Runs in the Unreal editor for core_daemon/engine_place.py: has the plugin AssetStudioVfx make the assets of an interface.

ASSETSTUDIO_JOB names a file with {"destination": "/Game/...", "file": path of the .studioui file}. The answer goes to the
file named in ASSETSTUDIO_ANSWER: {"assets": [{"path", "class"}]} or {"error": text}.
"""
import json
import os
import traceback

import unreal


def main():
    with open(os.environ["ASSETSTUDIO_JOB"], encoding="utf-8") as stream:
        job = json.load(stream)
    try:
        problem, paths = unreal.StudioInterface.build(job["file"], job["destination"])
        if problem:
            raise RuntimeError(problem)
        answer = {"assets": [{"path": path, "class": unreal.load_asset(path).get_class().get_name()} for path in paths]}
    except Exception as exc:
        unreal.log_error(traceback.format_exc())
        answer = {"error": str(exc)}
    with open(os.environ["ASSETSTUDIO_ANSWER"], "w", encoding="utf-8") as stream:
        json.dump(answer, stream)


main()
