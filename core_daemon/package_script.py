"""Runs a script of a workflow package in a process of its own and brings back what `run(values, files, out)` returned.

The process is the Python of the app itself (`python -m core_daemon script`, the installed app has no other one) or Blender; both carry
out `scripts/run_package_script.py`. It gets no key, token or proxy of the app, has a time limit, and ends when the run is stopped. There
is no sandbox: a script may do what the user may do. Which modules it can import is checked when the package is read (`script_check.py`).

An error names the script, the line and the kind of error, never the words: they can hold the text or the data of the package.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal, Mapping

from . import blender, run_program
from .i18n import tr
from .store import Problem

CODE = "PACKAGE_SCRIPT"
_ROOT = Path(__file__).resolve().parents[1]
_CARRIES_OUT = _ROOT / "core_daemon" / "scripts" / "run_package_script.py"


def run(script: Path, values: Mapping[str, Any], files: Mapping[str, Any], *, folder: Path, inside: Literal["python", "blender"],
        minutes: float, what: str, store: Any = None) -> tuple[Any, Path]:
    """What the script returned, plain data, and the folder it could write its files into, which lies in `folder`.

    `files` are paths or lists of paths as texts, None for one that is missing. `what` names the script in the messages. Raises a
    `Problem` or, when Blender itself fails, a `blender.BlenderError`; `Cancelled` when the run is stopped."""
    work = Path(tempfile.mkdtemp(dir=folder, prefix="run-")).resolve()
    job, answer, out = work / "job.json", work / "answer.json", work / "out"
    job.write_text(json.dumps({
        "script": str(Path(script).resolve()), "values": values, "files": files, "out": str(out), "answer": str(answer)}), encoding="utf-8")
    if inside == "blender":
        blender.run(_CARRIES_OUT, [job], cwd=work, what=what, writes=[answer], timeout=minutes * 60, store=store, private=True)
    else:
        _in_python(job, work, minutes, what)
    if not answer.is_file():
        raise Problem(422, tr("{what}没有给出结果就结束了", what=what), code=CODE)
    said = json.loads(answer.read_text(encoding="utf-8"))
    if fault := said.get("fault"):
        raise Problem(422, tr("{what}出错：{file} 第 {line} 行，{kind}", what=what, **fault) if fault["line"] else
                      tr("{what}出错：{kind}", what=what, kind=fault["kind"]), code=CODE, extra=fault)
    return said["result"], out


def _in_python(job: Path, work: Path, minutes: float, what: str) -> None:
    itself = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "core_daemon"]
    scratch = work / "tmp"
    scratch.mkdir()
    try:
        code, _, _, timed_out = run_program.run(
            [*itself, "script", "--job", str(job)], cwd=_ROOT, timeout=minutes * 60, env=blender.environment(scratch=scratch), max_output_bytes=0)
    except OSError as exc:
        raise Problem(500, tr("{what}无法启动：{reason}", what=what, reason=exc), code=CODE) from None
    if timed_out:
        raise Problem(422, tr("{what}超过 {minutes} 分钟还没有做完，已经结束", what=what, minutes=f"{minutes:g}"), code=CODE)
    if code:
        raise Problem(422, tr("{what}意外退出（{code}）", what=what, code=code), code=CODE)
