"""Carries out one script of a workflow package, in a process of its own: the Python of the app (`core_daemon script`) or Blender.

It is given a JSON file, {"script", "values", "files", "out", "answer"}. It calls `run(values, files, out)` of the script and writes
into `answer` what came of it: {"result": ...}, or {"fault": {"kind", "file", "line"}}. What the script prints and the words of an error
stay in this process: they can hold the text or the data of the package, and whoever started it keeps a log.

Blender runs this as a file, so it imports nothing but Python itself.
"""

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path


def carry_out(job_file):
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    script, out = Path(job["script"]), Path(job["out"])
    shutil.rmtree(out, ignore_errors=True)  # Blender may have crashed in the middle of it, and is started once more
    out.mkdir(parents=True)
    os.chdir(out)
    sys.path.insert(0, str(script.parent))
    sys.dont_write_bytecode = True
    try:
        result = _loaded(script).run(job["values"], job["files"], out)
        try:
            said = json.dumps({"result": result}, allow_nan=False)
        except (TypeError, ValueError) as exc:
            said = _fault(f"{type(exc).__name__}, the result is no plain data", script.name, 0)
    except BaseException as exc:  # also `sys.exit`: whatever ends a script is told by its kind and place
        said = _fault(_kind(exc, script.parent), *_place(exc, script))
    half = Path(f"{job['answer']}.half")
    half.write_text(said, encoding="utf-8")
    os.replace(half, job["answer"])


def _loaded(script):
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = sys.modules[script.stem] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fault(kind, file, line):
    return json.dumps({"fault": {"kind": kind, "file": file, "line": line}})


def _kind(exc, scripts):
    """What the error is called. The name of one that a script defines itself is text of the package, so that is told as what it is of."""
    for one in type(exc).__mro__:
        if Path(getattr(sys.modules.get(one.__module__), "__file__", None) or "/").parent != scripts:
            return one.__name__


def _place(exc, script):
    """The innermost line of the package on the way to the error."""
    at, found = exc.__traceback__, (script.name, 0)
    while at is not None:
        file = Path(at.tb_frame.f_code.co_filename)
        if file.parent == script.parent:
            found = (file.name, at.tb_lineno)
        at = at.tb_next
    if isinstance(exc, SyntaxError) and exc.filename and Path(exc.filename).parent == script.parent:
        return Path(exc.filename).name, exc.lineno or 0
    return found


if __name__ == "__main__":
    carry_out(sys.argv[sys.argv.index("--") + 1])
