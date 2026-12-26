"""Blender for the backend tests: whether there is one, and what takes its place."""
import json
import os
import shutil
import sys
from pathlib import Path

from core_daemon import blender


def has_blender() -> bool:
    """True when a local Blender is discoverable; never raises, so test modules still collect without it."""
    try:
        return bool(blender.executable())
    except blender.NotInstalled:
        return False


# What `core_daemon.blender` relies on: the script after --python runs with the whole command line in sys.argv, and an
# exception ends the program with the code of --python-exit-code and Blender's closing line.
_STAND_IN = """
import runpy, sys, traceback
sys.argv[0] = "blender"
print("Blender 5.2.2 LTS (hash d13f752e3b9c built 2026-09-15 01:34:58)", flush=True)
script = sys.argv[sys.argv.index("--python") + 1]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit:
    raise
except BaseException:
    traceback.print_exc()
    print(f"\\nError: script failed, file: '{script}', exiting.", file=sys.stderr)
    sys.exit(int(sys.argv[sys.argv.index("--python-exit-code") + 1]))
"""


def install_stand_in(folder: Path, monkeypatch) -> Path:
    """Make a program that runs Blender scripts with plain Python the Blender of this test."""
    source = folder / "stand_in.py"
    source.write_text(_STAND_IN, encoding="utf-8")
    if os.name == "nt":
        program = folder / "blender.cmd"
        program.write_text(f'@"{sys.executable}" -X utf8 "{source}" %*\n', encoding="utf-8")
    else:
        program = folder / "blender"
        program.write_text(f'#!/bin/sh\nexec "{sys.executable}" -X utf8 "{source}" "$@"\n', encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(program))
    return program


def install_session_stand_in(monkeypatch, captures: dict[str, str], preview: Path) -> list[dict]:
    """Answer the steps of `model_3d` Blender sessions with these pictures and this GLB; returns the requests, as they come."""
    requests: list[dict] = []

    def run(script, args, **_options) -> str:
        assert Path(script).name == "blender_session_runner.py"
        _blend, request, meta = args
        requests.append(json.loads(Path(request).read_text(encoding="utf-8")))
        shutil.copyfile(preview, requests[-1]["preview_glb_path"])
        Path(meta).write_text(json.dumps({
            "captures": captures, "scene": {}, "baseGlbImport": {"imported": True, "triangles": 1200},
            "isoCameraFit": {"ok": True, "isoAzimuthDeg": 35.0, "isoElevationDeg": 20.0},
        }), encoding="utf-8")
        return ""

    monkeypatch.setattr(blender, "run", run)
    return requests
