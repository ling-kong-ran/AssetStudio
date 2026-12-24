"""Runs in the Unreal editor for core_daemon/engine_place.py: imports files with the importers the editor has for them.

ASSETSTUDIO_JOB names a file with {"destination": "/Game/...", "files": {path of a file: name of its asset}}. The answer goes
to the file named in ASSETSTUDIO_ANSWER: {"assets": [{"path", "class"}]} or {"error": text}.
"""
import json
import os
import traceback
from pathlib import Path

import unreal


def bring(file, destination, name):
    """The asset the editor makes of a file, or makes anew where it is, so that what uses it keeps it."""
    content = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()))
    saved = content / (destination.removeprefix("/Game/") + f"/{name}.uasset")
    before = saved.stat().st_mtime_ns if saved.is_file() else None
    task = unreal.AssetImportTask()
    task.filename, task.destination_path, task.destination_name = file, destination, name
    task.automated = task.replace_existing = task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    # A task does not report that it failed, and the asset of before would look like a new one.
    if not saved.is_file() or saved.stat().st_mtime_ns == before:
        raise RuntimeError(f"Unreal could not import {Path(file).name}. The log of the project says why.")
    path = f"{destination}/{name}.{name}"
    return {"path": path, "class": unreal.load_asset(path).get_class().get_name()}


def main():
    with open(os.environ["ASSETSTUDIO_JOB"], encoding="utf-8") as stream:
        job = json.load(stream)
    try:
        answer = {"assets": [bring(file, job["destination"], name) for file, name in job["files"].items()]}
    except Exception as exc:
        unreal.log_error(traceback.format_exc())
        answer = {"error": str(exc)}
    with open(os.environ["ASSETSTUDIO_ANSWER"], "w", encoding="utf-8") as stream:
        json.dump(answer, stream)


main()
