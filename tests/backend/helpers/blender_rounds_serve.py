"""The Blender side of blender_rounds.py: do the starts the tests left. Uses nothing but Blender's own Python.

Each script runs in this Blender after the factory settings are loaded, so the open file is lost.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import runpy
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import bpy

CRASHED = 0xC0000005 if os.name == "nt" else -11


class _WindowOperators:
    """`bpy.ops.wm` as a background Blender has it. Operators work on the active object of a window. A script of an open
    Blender has no window, and loses the one it was given with every file it loads."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        operator = getattr(self._real, name)
        if name not in ("read_factory_settings", "read_homefile", "open_mainfile"):
            return operator

        def load(*args, **options):
            done = operator(*args, **options)
            bpy.context.temp_override(window=bpy.data.window_managers[0].windows[0]).__enter__()
            return done
        return load


def _script(command: list[str], cwd: str) -> tuple[int, str, str]:
    """What `blender --background --factory-startup --python <script> -- ...` does: its exit code and what it printed."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    before, argv, path, folder = set(sys.modules), sys.argv, list(sys.path), os.getcwd()
    own_temp = tempfile.tempdir
    script, own = command[command.index("--python") + 1], (Path(sys.prefix), Path(bpy.app.binary_path).parent)
    sys.argv, bpy.ops.wm = command, _WindowOperators(bpy.ops.wm)
    os.chdir(cwd)
    try:
        with (tempfile.TemporaryDirectory(dir=cwd, prefix="as-t-", ignore_cleanup_errors=True) as scratch,
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
            tempfile.tempdir = scratch
            bpy.ops.wm.read_factory_settings()
            runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    except BaseException:
        err.write(traceback.format_exc())
        code = int(command[command.index("--python-exit-code") + 1])
    finally:
        tempfile.tempdir = own_temp
        os.chdir(folder)
        del bpy.ops.wm
        sys.argv, sys.path[:] = argv, path
        for name in set(sys.modules) - before:  # the next script reads its modules anew
            file = getattr(sys.modules[name], "__file__", None)
            if file and not any(Path(file).is_relative_to(place) for place in own):
                del sys.modules[name]
    return code, out.getvalue(), err.getvalue()


def _files(base: Path, folders: list[str]) -> dict[str, str]:
    return {file.relative_to(base).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for folder in folders for file in (base / folder).rglob("*") if file.is_file()}


def serve(folder: str, seconds: float = 6000) -> dict:
    """Do what is asked for in `folder`, starting nothing new after `seconds`. Returns the counts and what failed."""
    begun, done, failed = time.time(), 0, []
    asked = [place for place in sorted(Path(folder).iterdir()) if (place / "request.json").is_file() and not (place / "answer.json").exists()]
    for place in asked:
        if time.time() - begun > seconds:
            break
        request = json.loads((place / "request.json").read_text(encoding="utf-8"))
        base, folders = Path(request["base"]), request["folders"]
        code, out, err, changed, before = CRASHED, "", "", {}, {}
        if not (place / "started").exists():  # else the Blender that did it is gone
            (place / "started").touch()
            for name in folders:
                shutil.rmtree(base / name, ignore_errors=True)
                shutil.copytree(place / "before" / name, base / name)
            before = _files(base, folders)
            code, out, err = _script(request["command"], request["cwd"])
            changed = _files(base, folders)
        (place / "after").mkdir(exist_ok=True)
        for name, digest in changed.items():
            if before.get(name) != digest:
                (place / "after" / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / name, place / "after" / name)
        answer = place / "answer.part"
        answer.write_text(json.dumps({"code": code, "out": out, "err": err,
                                      "removed": [name for name in before if name not in changed]}), encoding="utf-8")
        answer.replace(place / "answer.json")
        done += 1
        if code:
            failed.append({"test": request["test"], "code": code, "err": err[-600:]})
    return {"asked": len(asked), "done": done, "failed": failed, "seconds": round(time.time() - begun)}
