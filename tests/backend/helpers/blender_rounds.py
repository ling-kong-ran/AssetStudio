"""Tests that need Blender, on a computer where pytest can start none and a Blender runs apart from it, one after the other.

They take turns on a folder both can reach (BLENDER_ROUNDS, or .cache/blender-rounds in the checkout):

1. pytest, with `-p blender_rounds` and tests/backend/helpers in its path. A test that comes to a Blender start leaves
   the command there with the files it works on, and is reported as skipped: "waits for Blender".
2. In that Blender: `runpy.run_path("tests/backend/helpers/blender_rounds_serve.py")["serve"](folder)` does all of them.
3. pytest again with the same `--basetemp`. The test starts anew, is given what Blender printed and wrote, and goes on
   to its end or to its next start.

Until no test waits. A test comes to the same command each time, because the random names of files are the same in every
round. A Blender start has no time limit here, and its environment variables are those of the other Blender.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import secrets
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from core_daemon import blender, run_program
from core_daemon.workflow import runtime
from places import ROOT

FOLDER = Path(os.environ.get("BLENDER_ROUNDS") or ROOT / ".cache" / "blender-rounds").resolve()
PROGRAM = FOLDER / "blender"
_real_run = run_program.run
_lock = threading.Lock()


class Waits(RuntimeError):
    """The other Blender has not done this yet."""


class _Now:
    test = ""
    base = Path()
    names = random.Random()
    ticks = itertools.count()
    seen: dict[str, int] = {}
    waits = False


def _run(command, *, cwd=None, **options):
    if Path(command[0]) != PROGRAM:
        return _real_run(command, cwd=cwd, **options)
    script = Path(command[command.index("--python") + 1])
    told = json.dumps([_Now.test, [str(part) for part in command], str(cwd)]).encode() + script.read_bytes()
    with _lock:
        key = hashlib.sha256(told).hexdigest()[:12]
        _Now.seen[key] = _Now.seen.get(key, 0) + 1
        place = FOLDER / f"{key}-{_Now.seen[key]}"
        answer = place / "answer.json"
        if answer.is_file():
            said = json.loads(answer.read_text(encoding="utf-8"))
            for name in said["removed"]:
                (_Now.base / name).unlink(missing_ok=True)
            shutil.copytree(place / "after", _Now.base, dirs_exist_ok=True)
            return said["code"], said["out"].encode(), said["err"].encode(), False
        _Now.waits = True
        if not place.exists():
            # The folders of the tests whose files the command names, itself or in a JSON file it is given. What a test
            # does after this must not change them.
            given = [Path(part) for part in map(str, command) if part.endswith(".json")]
            spoken = "\n".join([*map(str, command), str(cwd), *(file.read_text(encoding="utf-8") for file in given if file.is_file())])
            used = [folder for folder in _Now.base.iterdir()
                    if folder.is_dir() and (str(folder) in spoken or json.dumps(str(folder))[1:-1] in spoken)]
            place.mkdir()
            for folder in used:
                shutil.copytree(folder, place / "before" / folder.name)
            (place / "request.json").write_text(json.dumps({
                "test": _Now.test, "command": [str(part) for part in command], "cwd": str(cwd), "base": str(_Now.base),
                "folders": [folder.name for folder in used]}), encoding="utf-8")
    raise Waits(f"waits for Blender: {script.name}")


FOLDER.mkdir(parents=True, exist_ok=True)
blender.executable = lambda store=None: PROGRAM
run_program.run = _run
uuid.uuid4 = lambda: uuid.UUID(int=_Now.names.getrandbits(128), version=4)
secrets.token_hex = lambda size=32: _Now.names.randbytes(size).hex()
# A run of a workflow has the second it was started in and random bytes in the name of its folder.
os.urandom = lambda size: _Now.names.randbytes(size)
runtime.time = SimpleNamespace(time=lambda: 1_800_000_000 + next(_Now.ticks) / 1e6)


class _Names:
    def __iter__(self):
        return self

    def __next__(self) -> str:
        return _Now.names.randbytes(4).hex()


tempfile._get_candidate_names = _Names


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _Now.test, _Now.seen, _Now.waits = item.nodeid, {}, False
    _Now.base = Path(item.config._tmp_path_factory.getbasetemp())
    _Now.names.seed(item.nodeid)
    _Now.ticks = itertools.count()
    # What lies in the temporary folder of the computer would not be kept.
    temp = _Now.base / f"temp-{hashlib.sha256(item.nodeid.encode()).hexdigest()[:8]}"
    temp.mkdir(exist_ok=True)
    tempfile.tempdir = str(temp)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    # Whatever the test made of it, or a fixture it shares with one that waits.
    if report.when != "teardown" and (_Now.waits or report.failed and "waits for Blender" in str(report.longrepr)):
        report.outcome, report.longrepr = "skipped", (str(item.path), 0, "Skipped: waits for Blender")
