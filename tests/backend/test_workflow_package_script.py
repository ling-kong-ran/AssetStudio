"""The process a script of a workflow package runs in: what goes in and comes out, how it ends, and what nobody hears of it."""

from __future__ import annotations

import json
import logging
import os
import threading
import time

import pytest

from core_daemon import blender, package_script, run_program
from core_daemon.store import Problem
from core_daemon.workflow import procs
from core_daemon.workflow.types import Cancelled

HEAD = "import os, sys, time, threading\nfrom pathlib import Path\n\n\n"


@pytest.fixture
def run(tmp_path):
    def run(body, values=None, files=None, *, inside="python", minutes=1.0, beside=None, head=HEAD):
        scripts = tmp_path / "scripts"
        scripts.mkdir(exist_ok=True)
        (scripts / "work.py").write_text(head + "def run(values, files, out):\n" + "".join(f"    {line}\n" for line in body.splitlines()), encoding="utf-8")
        for name, text in (beside or {}).items():
            (scripts / name).write_text(text, encoding="utf-8")
        folder = tmp_path / "step"
        folder.mkdir(exist_ok=True)
        return package_script.run(scripts / "work.py", values or {}, files or {}, folder=folder, inside=inside, minutes=minutes, what="step count, script work.py")

    return run


def test_it_gets_values_files_and_a_folder_and_returns_plain_data(run, tmp_path):
    (tmp_path / "table.txt").write_text("7", encoding="utf-8")
    result, out = run(
        'Path(out, "sum.txt").write_text("written")\n'
        'return {"sum": values["a"] + int(Path(files["table"]).read_text()), "none": files["gone"], "many": len(files["many"]), "file": "sum.txt"}',
        {"a": 5}, {"table": str(tmp_path / "table.txt"), "gone": None, "many": [str(tmp_path / "table.txt")] * 2})
    assert result == {"sum": 12, "none": None, "many": 2, "file": "sum.txt"} and (out / "sum.txt").read_text() == "written"


def test_it_imports_the_scripts_beside_it_and_never_one_from_the_app(run):
    result, _ = run('import helper\nreturn [helper.NAME, "core_daemon.store" in sys.modules]', beside={"helper.py": "NAME = 'beside'\n"})
    assert result == ["beside", False]


@pytest.mark.parametrize("body, kind, line", [
    ('raise ValueError("SECRET " + values["word"])', "ValueError", 7),
    ('return {}["SECRET"]', "KeyError", 7),
    ('sys.exit("SECRET")', "SystemExit", 7),
    ('return {"file": Path("SECRET")}', "TypeError, the result is no plain data", 0),
    ('return float("nan")', "ValueError, the result is no plain data", 0),
    ('import helper\nhelper.fall()', "ValueError", 2),
    ('import broken', "SyntaxError", 1),
])
def test_an_error_tells_the_step_the_file_the_line_and_the_kind_and_no_word_of_the_package(run, caplog, capfd, body, kind, line):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(Problem) as failed:
        run('print("SECRET")\n' + body if "import" not in body else body, {"word": "SECRET"}, beside={
            "helper.py": "def fall():\n    raise SecretError('SECRET')\n\n\nclass SecretError(ValueError):\n    pass\n", "broken.py": "SECRET = = 1\n"})
    said, extra = str(failed.value), failed.value.extra
    where = "helper.py" if "helper" in body else "broken.py" if "broken" in body else "work.py"
    assert (extra["kind"], extra["line"], extra["file"]) == (kind, line, where)
    assert "step count" in said and kind in said and (not line or f"{line}" in said)
    everything = "\n".join([said, json.dumps(extra), caplog.text, *capfd.readouterr()])
    assert "SECRET" not in everything.upper() and failed.value.__context__ is None


def test_no_secret_of_the_app_is_in_its_environment(run, monkeypatch):
    for name in ("ASSET_STUDIO_TOKEN", "OPENAI_API_KEY", "HTTPS_PROXY", "SOMETHING_ELSE"):
        monkeypatch.setenv(name, "SECRET")
    result, _ = run("return dict(os.environ)")
    assert "SECRET" not in result.values() and not {name for name in result if "TOKEN" in name or "KEY" in name}


def test_a_script_that_takes_too_long_is_ended(run):
    started = time.monotonic()
    with pytest.raises(Problem, match="0.05"):
        run("time.sleep(60)", minutes=0.05)
    assert time.monotonic() - started < 30


def test_a_script_whose_process_dies_is_told_as_that(run):
    with pytest.raises(Problem) as failed:
        run("os._exit(7)")
    assert failed.value.code == package_script.CODE and "7" in str(failed.value)


def test_a_thread_it_leaves_behind_does_not_keep_it_alive(run):
    started = time.monotonic()
    assert run("threading.Thread(target=time.sleep, args=(60,)).start()\nreturn 1")[0] == 1
    assert time.monotonic() - started < 30


def test_a_stop_of_the_run_ends_it_with_everything_it_started(run, tmp_path):
    class Records:
        """What `procs.bind` writes down of a program."""

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    stop, told = threading.Event(), tmp_path / "child"
    failed: list[BaseException] = []

    def work():
        with procs.bind(Records(), "run", lambda: "step", stop=stop):
            try:
                run("import subprocess\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                    "Path(values['told']).write_text(str(child.pid))\nchild.wait()", {"told": str(told)}, minutes=5)
            except BaseException as exc:
                failed.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    end = time.monotonic() + 30
    while not (told.is_file() and told.read_text()) and time.monotonic() < end:
        time.sleep(0.05)
    child = int(told.read_text())
    started = procs.creation_time(child)
    stop.set()
    thread.join(20)
    assert not thread.is_alive() and isinstance(failed[0], Cancelled)
    assert not procs.same_process(child, started)


@pytest.mark.blender
def test_in_blender_it_is_the_same(run, caplog):
    result, out = run('import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nPath(out, "a.txt").write_text("x")\n'
                      'return [bpy.app.background, len(bpy.data.objects), values["n"]]', {"n": 3}, inside="blender", minutes=2)
    assert result == [True, 0, 3] and (out / "a.txt").is_file()
    with pytest.raises(Problem) as failed:
        run('print("SECRET")\nraise RuntimeError("SECRET")', inside="blender", minutes=2)
    assert failed.value.extra == {"kind": "RuntimeError", "file": "work.py", "line": 7} and "SECRET" not in str(failed.value) + caplog.text


def test_what_blender_prints_stays_out_of_the_log_when_it_is_private(tmp_path, monkeypatch, caplog):
    """Also when Blender itself fails. Without `private` the same is told, as every other caller needs it."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(blender, "executable", lambda store=None: tmp_path / "blender")
    asked = []

    def ended(cmd, *, max_output_bytes, **how):
        asked.append(max_output_bytes)
        said = b"SECRET of the package"[:max_output_bytes]
        return 1, said, said, False

    monkeypatch.setattr(run_program, "run", ended)
    (tmp_path / "work.py").touch()
    for private in (True, False):
        caplog.clear()
        with pytest.raises(blender.BlenderError) as failed:
            blender.run(tmp_path / "work.py", [], cwd=tmp_path, what="work", private=private)
        told = str(failed.value) + str(getattr(failed.value, "output", "")) + caplog.text
        assert ("SECRET" in told) is not private
    assert asked[0] == 0 and asked[-1] > 0


@pytest.mark.skipif(os.name == "nt", reason="a file that may be started is marked in its mode only elsewhere")
def test_it_can_start_a_program_of_the_package(run, tmp_path):
    program = tmp_path / "count"
    program.write_text("#!/bin/sh\necho $#\n")
    program.chmod(0o755)
    assert run("import subprocess\nreturn int(subprocess.run([files['count'], 'a', 'b'], check=True, capture_output=True).stdout)", files={"count": str(program)})[0] == 2
