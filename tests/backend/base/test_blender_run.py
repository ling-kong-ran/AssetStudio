"""`core_daemon.blender`: one command line, one environment and one kind of error for every background Blender."""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from blender_env import install_stand_in
from fastapi.testclient import TestClient
from glb_fixture import sample_glb
from limits_fixture import changed
from places import ROOT

from core_daemon import blender, mcp_compact, run_program
from core_daemon.api import create_app
from core_daemon.mcp_compact import _looks_like_gpu_crash, create_compact_mcp
from core_daemon.store import Problem, ProductionError, Store
from core_daemon.workflow import procs
from core_daemon.workflow.records import Records
from core_daemon.workflow.types import Cancelled

WHAT = "烘焙贴图"


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    folder = tmp_path / "program"
    folder.mkdir()
    return install_stand_in(folder, monkeypatch)


@pytest.fixture
def job(tmp_path):
    folder = tmp_path / "Größe 材质"
    folder.mkdir()
    return folder


def _script(folder: Path, source: str) -> Path:
    path = folder / "script.py"
    path.write_text(source, encoding="utf-8")
    return path


@pytest.fixture(params=["run", "run_source"])
def start(request, job):
    """Both ways to run a script, given its text."""
    def start(source: str, **options) -> str:
        if request.param == "run":
            return blender.run(_script(job, source), [], cwd=job, what=WHAT, **options)
        return blender.run_source(source, {}, cwd=job, what=WHAT, **options)
    return start


def _ends(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if os.name == "nt":
            # os.kill(pid, 0) can terminate a live child on Windows, invalidating this test.
            if procs.creation_time(pid) is None:
                return True
            time.sleep(0.05)
            continue
        try:
            if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                return True
        except OSError:
            pass
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------ command line and environment


def test_command_line_environment_and_scratch_folder(stand_in, job, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("ASSETSTUDIO_MCP_TOKEN", "secret")
    script = _script(job, "import json, os, sys\n"
                          "print('ASTUDIO_RESULT ' + json.dumps({'argv': sys.argv, 'env': dict(os.environ), 'cwd': os.getcwd(),"
                          " 'scratch': os.path.isdir(os.environ['TEMP'])}))")
    seen = blender.result(blender.run(script, ["模型.glb", job / "out.glb"], cwd=job, what=WHAT))
    assert seen["argv"][1:] == ["--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                                "--python", str(script), "--", "模型.glb", str(job / "out.glb")]
    assert "secret" not in seen["env"].values()
    assert seen["env"]["TEMP"] == seen["env"]["TMP"] == seen["env"]["TMPDIR"]
    assert Path(seen["env"]["TEMP"]).parent == job.resolve() == Path(seen["cwd"]) and seen["scratch"]
    assert [path.name for path in job.iterdir()] == ["script.py"]


def test_arguments_too_long_for_windows_arrive_unchanged(stand_in, job):
    script = _script(job, "import json, sys\nprint('ASTUDIO_RESULT ' + json.dumps({'args': sys.argv[sys.argv.index('--') + 1:],"
                          " 'line': sum(map(len, sys.argv[:sys.argv.index('--')])), 'file': __file__}))")
    for size in (10, 60_000):
        args = ["a", json.dumps({"名": "冰" * size}, ensure_ascii=False), "b"]
        seen = blender.result(blender.run(script, args, cwd=job, what=WHAT))
        assert seen["args"] == args and seen["line"] < 32_000 and seen["file"] == str(script)
    assert [path.name for path in job.iterdir()] == ["script.py"]


def test_a_script_held_as_text_gets_its_config_as_a_file(stand_in, job):
    source = ("import json, sys\nfrom pathlib import Path\n"
              "cfg = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text(encoding='utf-8'))\n"
              "print('材质')\nprint('ASTUDIO_RESULT ' + json.dumps(cfg, ensure_ascii=False))")
    config = {"name": "Größe 材质", "long": "x" * 60_000, "separator": "a\u2028b"}
    output = blender.run_source(source, config, cwd=job, what=WHAT)
    assert "材质\n" in output and blender.result(output) == config
    assert not list(job.iterdir())


def test_the_saved_path_of_the_library_is_used(stand_in, start, tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(tmp_path / "missing"))
    with pytest.raises(blender.NotInstalled):
        start("print('材质')")
    monkeypatch.delenv("ASSET_STUDIO_BLENDER")
    store = Store(tmp_path / "library")
    (store.root / "editors.json").write_text(json.dumps({"blender": str(stand_in)}), encoding="utf-8")
    assert blender.executable(store) == stand_in.resolve()
    asked = []
    lookup = blender.executable
    monkeypatch.setattr(blender, "executable", lambda given=None: asked.append(given) or lookup(given))
    assert "材质\n" in start("print('材质')", store=store)
    assert asked == [store]


def test_a_file_that_windows_still_holds_does_not_hide_the_result(stand_in, start, monkeypatch):
    unlink = os.unlink

    def held(path, **options):
        if Path(path).name in ("held.tmp", "config.json"):
            raise PermissionError(13, "used by another process", str(path))
        unlink(path, **options)

    monkeypatch.setattr(os, "unlink", held)
    source = "import os, pathlib\npathlib.Path(os.environ['TEMP'], 'held.tmp').write_text('x')\n"
    assert "材质\n" in start(source + "print('材质')")
    with pytest.raises(blender.BlenderError, match="坏文件"):
        start(source + "raise ValueError('坏文件')")


# ------------------------------------------------------------ results


def test_the_last_result_line_counts_and_a_missing_one_is_an_error():
    assert blender.result('ASTUDIO_RESULT {"n": 1}\nnoise\nASTUDIO_RESULT {"n": 2}\r\nBlender quit\n') == {"n": 2}
    for output in ("", '{"n": 1}\n', "ASTUDIO_RESULT {broken\n", "ASTUDIO_RESULT [1]\n"):
        with pytest.raises(blender.BlenderError, match="没有返回可用的结果") as caught:
            blender.result(output)
        assert caught.value.user_message == "Blender 脚本没有返回可用的结果"


def test_a_result_after_much_output_is_not_cut_off(stand_in, job):
    script = _script(job, "for _ in range(6000):\n    print('x' * 1000)\nprint('ASTUDIO_RESULT {\"n\": 1}')")
    assert blender.result(blender.run(script, [], cwd=job, what=WHAT)) == {"n": 1}


def test_a_script_that_prints_in_a_loop_does_not_fill_the_memory(stand_in, start, monkeypatch):
    monkeypatch.setattr(blender, "KEPT_OUTPUT_BYTES", 10_000)
    seen = []
    add = run_program._End.add
    monkeypatch.setattr(run_program._End, "add", lambda self, piece: (add(self, piece), seen.append(sum(map(len, self.pieces))))[0])
    output = start("import sys\nfor n in range(20_000):\n    print('材质', n)\n    print('材质', n, file=sys.stderr)\n"
                   "print('ASTUDIO_RESULT {\"n\": 1}')")
    assert blender.result(output) == {"n": 1} and "材质 19999\n" in output
    assert len(seen) > 20_000 and max(seen) <= 20_000


def test_a_file_the_script_did_not_write_is_an_error_with_what_blender_said(stand_in, start, job, caplog):
    out, meta = job / "out.glb", job / "meta.json"
    write = f"import pathlib, sys\npathlib.Path({str(out)!r}).write_bytes(b'glTF')\n"
    with pytest.raises(blender.BlenderError) as caught, caplog.at_level(logging.WARNING):
        start(write + "print('材质 empty')\nprint('nothing to export', file=sys.stderr)", writes=[out, meta])
    assert caught.value.user_message == "烘焙贴图失败：没有生成文件 meta.json (nothing to export)"
    for text in (caught.value.detail, caplog.text):
        assert "材质 empty" in text and "nothing to export" in text
    meta.write_bytes(b"")
    with pytest.raises(blender.BlenderError) as caught:
        start(write, writes=[out, meta])
    assert caught.value.user_message == "烘焙贴图失败：没有生成文件 meta.json"
    assert "done\n" in start(write + f"pathlib.Path({str(meta)!r}).write_text('1')\nprint('done')", writes=[out, meta])


# ------------------------------------------------------------ errors


@pytest.mark.parametrize("source, reason", [
    ("raise ValueError('Größe 材质')", "ValueError: Größe 材质"),
    ("raise RuntimeError('first\\nsecond')", "RuntimeError: first\nsecond"),
    ("try:\n    {}['a']\nexcept KeyError as e:\n    raise OSError('no file') from e", "OSError: no file"),
    ("x = (1,", "SyntaxError: '(' was never closed"),
    ("import sys\nprint('warning: no GPU', file=sys.stderr)\nraise SystemExit('Usage: script.py')", "Usage: script.py"),
    ("import traceback, sys\ntry:\n    1 / 0\nexcept Exception:\n    traceback.print_exc()\n    sys.exit(1)",
     "ZeroDivisionError: division by zero"),
])
def test_a_script_that_throws_is_an_error_with_its_message(stand_in, job, source, reason):
    with pytest.raises(blender.BlenderError) as caught:
        blender.run(_script(job, source), [], cwd=job, what=WHAT)
    exc = caught.value
    assert isinstance(exc, ProductionError) and type(exc) is blender.BlenderError and exc.code is None
    assert exc.user_message == f"烘焙贴图失败：{reason}"
    # Most callers show `str(exc)`. The text for agents starts with the reason and ends with the end of the log.
    assert str(exc) == exc.user_message
    assert exc.detail.startswith(reason) and exc.detail.rstrip().endswith(reason.splitlines()[-1])
    assert "script failed, file" not in exc.detail


def test_a_reported_error_keeps_its_code(stand_in, job):
    script = _script(job, "import sys\nprint('ASTUDIO_RESULT {\"ok\": false, \"error\": \"no quads\", \"code\": \"quad_solve_failed\"}')\n"
                          "print('ERROR [quad_retopo]: no quads', file=sys.stderr)\nsys.exit(1)")
    with pytest.raises(blender.BlenderError) as caught:
        blender.run(script, [], cwd=job, what=WHAT)
    assert (caught.value.user_message, caught.value.detail, caught.value.code) == \
        ("烘焙贴图失败：no quads", "no quads", "quad_solve_failed")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no signals")
@pytest.mark.parametrize("before", ["", "import traceback\ntry:\n    {}['optional']\nexcept KeyError:\n    traceback.print_exc()\n"])
def test_a_crash_names_its_signal(stand_in, job, before):
    """Also after an exception that the script printed and got over."""
    with pytest.raises(blender.BlenderError) as caught:
        blender.run(_script(job, before + "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)"), [], cwd=job, what=WHAT)
    assert caught.value.user_message.startswith("烘焙贴图失败：Blender 意外退出（SIGSEGV）")
    assert _looks_like_gpu_crash(caught.value)


def test_timeout_ends_blender_and_its_children(stand_in, start, job, caplog):
    source = ("import pathlib, subprocess, sys, time\n"
              "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              f"pathlib.Path({str(job / 'pid')!r}).write_text(str(child.pid))\nprint('材质 7 of 9', flush=True)\ntime.sleep(60)")
    began = time.monotonic()
    with pytest.raises(blender.TimedOut) as caught, caplog.at_level(logging.WARNING):
        start(source, timeout=3)
    assert time.monotonic() - began < 20 and caught.value.status == 504
    assert caught.value.user_message == "烘焙贴图超时：0.05 分钟内没有做完，请降低复杂度后重试"
    assert caught.value.detail.startswith(caught.value.user_message)
    assert "材质 7 of 9" in caught.value.detail and "材质 7 of 9" in caplog.text
    assert _ends(int((job / "pid").read_text()))


def test_a_stop_of_the_run_ends_blender(stand_in, start, job, tmp_path):
    """Stopped like this Blender looks as if it had crashed, and must not be started again."""
    stop, began = threading.Event(), time.monotonic()

    def once_it_runs() -> None:
        while not (job / "starts").exists() and time.monotonic() - began < 30:
            time.sleep(0.05)
        stop.set()

    threading.Thread(target=once_it_runs).start()
    with procs.bind(Records(Store(tmp_path / "library")), "run", lambda: "step", stop=stop), pytest.raises(Cancelled):
        start(_COUNTED.format(folder=str(job)) + "import time\ntime.sleep(120)", timeout=100)
    assert time.monotonic() - began < 60 and (job / "starts").read_text() in ("", "x")


# ------------------------------------------------------------ a crash


# How often a script ran is counted in a file, which outlives the process.
_COUNTED = ("import os, pathlib, sys\nstarts = pathlib.Path({folder!r}, 'starts')\n"
            "starts.write_text(starts.read_text() + 'x' if starts.exists() else 'x')\nfirst = starts.read_text() == 'x'\n")
_CRASH = "os.abort()\n" if os.name != "nt" else "os._exit(11)\n"


def _starts(folder: Path) -> int:
    return len((folder / "starts").read_text())


def test_a_crash_is_started_once_more(stand_in, start, job, tmp_path, caplog):
    out, lines = job / "out.glb", []
    source = _COUNTED.format(folder=str(job)) + f"out = pathlib.Path({str(out)!r})\nassert not out.exists()\n"
    with procs.bind(Records(Store(tmp_path / "library")), "run", lambda: "step", log=lines.append), caplog.at_level(logging.WARNING):
        assert "材质\n" in start(source + "out.write_text('half' if first else 'whole')\nif first:\n    " + _CRASH + "print('材质')", writes=[out])
    assert _starts(job) == 2 and out.read_text() == "whole"
    assert lines == ["烘焙贴图：Blender 意外退出，再启动一次"]
    assert "Blender failed (烘焙贴图, exit" in caplog.text and "Starting Blender once more (烘焙贴图)" in caplog.text


def test_a_crash_that_comes_again_is_the_error(stand_in, start, job):
    with pytest.raises(blender.Crashed) as caught:
        start(_COUNTED.format(folder=str(job)) + "print('start', len(starts.read_text()), flush=True)\n" + _CRASH)
    assert _starts(job) == 2 and "start 2" in caught.value.detail and "start 1" not in caught.value.detail
    assert caught.value.user_message.startswith("烘焙贴图失败：Blender 意外退出（") and caught.value.__context__ is None


@pytest.mark.parametrize("then, options", [
    ("raise ValueError('坏文件')", {}),
    ("sys.exit(1)", {}),
    ("print('ASTUDIO_RESULT {\"error\": \"no quads\"}', flush=True)\n" + _CRASH, {}),
    ("import time\ntime.sleep(60)", {"timeout": 6}),
    ("", {"writes": ["out.glb"]}),
], ids=["exception", "exit code", "reported error", "time limit", "no file"])
def test_only_a_crash_is_repeated(stand_in, start, job, then, options):
    if "writes" in options:
        options = {"writes": [job / name for name in options["writes"]]}
    with pytest.raises(blender.BlenderError) as caught:
        start(_COUNTED.format(folder=str(job)) + then, **options)
    assert _starts(job) == 1 and not isinstance(caught.value, blender.Crashed)


def test_what_counts_as_a_crash(subtests):
    for code, posix, windows in [
        (0, False, False), (1, False, False),  # done, an exception in the script
        (3, False, True), (11, False, True),  # no script of ours ends like this; Blender's own handler does on Windows
        (-11, True, True), (139, True, True),  # SIGSEGV, also behind a shell script that starts Blender
        (0xC0000005, False, True),  # access violation; no program ends like this elsewhere
    ]:
        with subtests.test(code=code):
            assert (blender._crashed(code, windows=False), blender._crashed(code, windows=True)) == (posix, windows)


@pytest.mark.parametrize("ending", ["crash", "crash twice", "exception", "time limit", "done"])
def test_a_file_changed_in_place_is_changed_once_or_not_at_all(stand_in, job, ending):
    """A script that adds to a scene and crashes after saving it would add everything twice at its second start."""
    scene, new = job / "scene.blend", job / "new.blend"
    scene.write_text("base")
    then = {"crash": "if first:\n    " + _CRASH, "crash twice": _CRASH, "exception": "raise ValueError('bad')",
            "time limit": "import time\ntime.sleep(60)", "done": ""}[ending]
    script = _script(job, _COUNTED.format(folder=str(job)) + f"for path in (r{str(scene)!r}, r{str(new)!r}):\n"
                          "    with open(path, 'a') as file:\n        file.write('+part')\n" + then)
    if ending in ("crash", "done"):
        blender.run(script, [], cwd=job, what=WHAT, changes=[scene, new])
        assert (scene.read_text(), new.read_text()) == ("base+part", "+part")
    else:
        with pytest.raises(blender.BlenderError):
            blender.run(script, [], cwd=job, what=WHAT, changes=[scene, new], timeout=3 if ending == "time limit" else 30)
        assert scene.read_text() == "base" and not new.exists()
    assert {path.name for path in job.iterdir()} <= {"script.py", "starts", "scene.blend", "new.blend"}


def test_an_agents_change_to_a_scene_is_made_once_when_blender_crashes(tmp_path, monkeypatch):
    """The session scene is saved before the pictures of it are made, which is where Blender crashes."""
    store, ends = Store(tmp_path / "library"), [0, -11, 0, -11, -11, 1]

    def adds_a_part(command, **_options):
        scene, _request, meta = map(Path, command[command.index("--") + 1:])
        scene.write_text((scene.read_text() if scene.exists() else "") + "+part")
        code = ends.pop(0)
        if code == 0:
            meta.write_text(json.dumps({"captures": {}, "scene": {}}), encoding="utf-8")
        return code, b"", b"", False

    monkeypatch.setattr(blender, "executable", lambda store=None: Path("blender"))
    monkeypatch.setattr(run_program, "run", adds_a_part)
    monkeypatch.setitem(mcp_compact._SAFE_RENDER, "on", False)
    server = create_compact_mcp(store)

    def ask(op):
        params = {"op": op, "session_id": "crate", "script": "import bpy"}
        answer = asyncio.run(server.call_tool("model_3d", {"action": "blender_session", "params": params}))
        return json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text)

    for op, parts, ok in (("init", 1, True), ("exec", 2, True), ("exec", 2, False)):
        answer = ask(op)
        assert answer["ok"] is ok, answer
        ((scene,)) = store.root.rglob("scene.blend")
        assert scene.read_text() == "+part" * parts
    assert ends == []


def test_a_leftover_file_is_not_taken_for_the_result(stand_in, start, job):
    out = job / "out.glb"
    out.write_text("from an earlier try")
    with pytest.raises(blender.BlenderError, match="没有生成文件 out.glb"):
        start("print('gave up')", writes=[out])
    assert not out.exists()


def test_a_program_that_outlives_blender_does_not_block(stand_in, job):
    """A crash reporter inherits Blender's output and keeps it open."""
    script = _script(job, "import pathlib, subprocess, sys\n"
                          "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                          f"pathlib.Path({str(job / 'pid')!r}).write_text(str(child.pid))\n"
                          "print('ASTUDIO_RESULT {\"n\": 1}', flush=True)\nprint('told', file=sys.stderr, flush=True)\n"
                          "sys.exit(int(sys.argv[-1]))")
    for code in (0, 1):
        began = time.monotonic()
        try:
            if code:
                with pytest.raises(blender.BlenderError, match="told"):
                    blender.run(script, [str(code)], cwd=job, what=WHAT)
            else:
                assert blender.result(blender.run(script, [str(code)], cwd=job, what=WHAT)) == {"n": 1}
            assert time.monotonic() - began < 15
        finally:
            os.kill(int((job / "pid").read_text()), 9)


def test_no_blender_and_no_script(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(tmp_path / "missing"))
    with pytest.raises(blender.NotInstalled) as caught:
        blender.run(_script(tmp_path, ""), [], cwd=tmp_path, what=WHAT)
    assert (caught.value.status, caught.value.code) == (503, "EDITOR_NOT_FOUND")
    assert "ASSET_STUDIO_BLENDER" in caught.value.user_message
    broken = tmp_path / "blender"
    broken.write_bytes(b"not a program")
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(broken))
    with pytest.raises(blender.NotInstalled, match="."):
        blender.run(_script(tmp_path, ""), [], cwd=tmp_path, what=WHAT)
    with pytest.raises(blender.BlenderError, match="gone.py"):
        blender.run(tmp_path / "gone.py", [], cwd=tmp_path, what=WHAT)


@pytest.mark.parametrize("module, function, route, body", [
    ("production", "inspect_model_asset", "inspect/some-asset", None),
    ("motion_export", "export_motion_package", "motion/export", {"motionId": "some-asset", "format": "fbx"}),
])
def test_an_endpoint_answers_with_the_users_message(tmp_path, monkeypatch, module, function, route, body):
    from core_daemon import production

    kinds = [(blender.TimedOut("太慢", "log"), (504, {"detail": "太慢"})),
             (blender.NotInstalled("没有找到 Blender"), (503, {"detail": "没有找到 Blender", "code": "EDITOR_NOT_FOUND"})),
             (blender.BlenderError("坏文件", "log"), (502, {"detail": "坏文件"}))]
    monkeypatch.setattr(production, "_check_existing_asset", lambda *a, **k: None)
    with TestClient(create_app(Store(tmp_path / "library"), "token")) as client:
        for error, expected in kinds:
            def fails(*_args, _error=error, **_kwargs):
                raise _error

            monkeypatch.setattr(f"core_daemon.{module}.{function}", fails)
            answer = client.post(f"/production/{route}", json=body, headers={"Authorization": "Bearer token"})
            assert (answer.status_code, answer.json()) == expected


def test_the_export_step_keeps_the_kind(monkeypatch):
    from core_daemon import motion_export
    from core_daemon.workflow.motion_steps import steps

    def fails(*_args, **_kwargs):
        raise blender.NotInstalled("没有找到 Blender")

    monkeypatch.setattr(motion_export, "export_motion_package", fails)
    monkeypatch.setattr(steps, "_ctx", lambda: SimpleNamespace(store=None))
    with pytest.raises(Problem) as caught:
        steps.export({"deliver": {"export": {"format": "fbx"}}, "clip": {"assetId": "a"}})
    assert (caught.value.status, str(caught.value), caught.value.code) == (503, "没有找到 Blender", "EDITOR_NOT_FOUND")


def test_a_compressed_model_without_blender_says_why_blender_is_needed(tmp_path, monkeypatch):
    from core_daemon import glb_codec

    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(tmp_path / "missing"))
    with pytest.raises(glb_codec.GlbCompressionError, match="压缩（KHR_draco_mesh_compression）.*不压缩.*ASSET_STUDIO_BLENDER"):
        glb_codec._decompress_via_blender(b"glTF", extensions=["KHR_draco_mesh_compression"])


def test_a_step_shows_the_reason_without_the_log(stand_in, job):
    from core_daemon.workflow.model3d import surface

    model = job / "part.glb"
    model.write_bytes(b"")
    failed = surface._run_blender(SimpleNamespace(store=None), "blender_unwrap.py", [model], cwd=job, what="UV 展开", writes=[], limit="wait.blender_unwrap")
    error = "UV 展开失败：ModuleNotFoundError: No module named 'bpy'"
    assert failed["error"] == error
    long = f"生成贴图失败：ValueError: layer 'rust' of material 'Hull' has no mask: {'x' * 300}"
    faults = surface._earlier_faults({"shape": {"error": "no model"}, "unwrapped": failed, "textured": {"error": long}})
    assert [f["text"] for f in faults] == ["建外形失败：no model", error, long]


@pytest.mark.parametrize("action, params, what, minutes, limit", [
    ("blender_build", {"name": "Crate", "category": "scene_prop", "script": "import bpy"}, "Blender build", 10, "One Blender step"),
    ("blender_session", {"op": "init", "session_id": "crate", "script": "import bpy"}, "Blender session (init)", 10, "One Blender step"),
    ("assemble_components", {"name": "Two", "category": "scene_prop", "components": [{"asset_id": "ID"}, {"asset_id": "ID"}]}, "Assembly", 10,
     "One Blender step"),
    ("refine", {"asset_id": "ID", "operation": "decimate", "targetTriangles": 200}, "Refining", 10, "One Blender step"),
    ("refine", {"asset_id": "ID", "operation": "quad_retopo", "targetFaces": 900}, "Refining", 30, "Retopology"),
])
def test_an_agent_reads_english(stand_in, tmp_path, monkeypatch, action, params, what, minutes, limit):
    store = Store(tmp_path / "library")
    model = tmp_path / "box.glb"
    model.write_bytes(sample_glb())
    ident = store.import_path(model, category="scene_prop")["id"]
    params = json.loads(json.dumps(params).replace('"ID"', json.dumps(ident)))
    top = {key: params.pop(key) for key in ("asset_id", "operation") if key in params}

    def slow(*_args, **_kwargs):
        return -15, b"part 7 of 9\n", b"", True

    monkeypatch.setattr(run_program, "run", slow)
    answer = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {"action": action, "params": params, **top}))
    answer = json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text)
    assert answer["ok"] is False
    assert answer["error"]["message"] == (
        f"{what} timed out: it did not finish within {minutes} min. Raise “{limit}” in Settings → Limits or reduce the complexity, then try again."
        "\npart 7 of 9")


@pytest.mark.parametrize("limit, name", [("wait.blender", "Blender 的一个步骤"), ("wait.blender_unwrap", "展开 UV"),
                                         ("wait.blender_retopo", "重新布线"), ("wait.blender_bake", "烘焙贴图，或没有显卡时出图")])
def test_a_time_changed_in_the_settings_counts_at_once_and_the_error_says_where_it_is(stand_in, tmp_path, monkeypatch, limit, name):
    from core_daemon import const, material_process, production
    from core_daemon.workflow.model3d import surface

    model, given = tmp_path / "box.glb", []
    model.write_bytes(sample_glb())

    def slow(*_args, timeout, **_kwargs):
        given.append(timeout)
        return -15, b"", b"", True

    monkeypatch.setattr(run_program, "run", slow)
    ctx = SimpleNamespace(store=None)
    layers = [{"type": "base", "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal", "color": "#8a5a32",
               "roughness": 0.6, "metallic": 0, "height_strength": 0.0}]

    def step() -> str:
        if limit == "wait.blender_unwrap":
            return surface._run_blender(ctx, "blender_unwrap.py", [model], cwd=tmp_path, what="这一步", writes=[], limit=limit)["error"]
        with pytest.raises(blender.TimedOut) as caught:
            if limit == "wait.blender_bake":
                material_process.bake_glb_materials_for_delivery(model, tmp_path / "out.glb", materials={"Crate": {"layers": layers}})
            else:
                op = "quad_retopo" if limit == "wait.blender_retopo" else "decimate"
                blender.run(ROOT / "bridges/blender_refine.py", [model], cwd=tmp_path, what="这一步", limit=production._refine_limit({"op": op}))
        return str(caught.value)

    def check(minutes):
        assert f"{minutes} 分钟内没有做完，可以在「设置 → 运行限制」里把「{name}」改长，或降低复杂度，再重试" in step()
        assert given.pop() == pytest.approx(60 * minutes, abs=1) and not given

    check(const.ENTRIES[limit]["value"])
    with changed(tmp_path, **{limit.replace(".", "__"): 42}):
        check(42)


def test_a_big_file_gets_more_time(stand_in, job, monkeypatch):
    from core_daemon import const

    big, given = job / "big.glb", []
    with big.open("wb") as file:
        file.truncate(100 << 20)
    monkeypatch.setattr(run_program, "run", lambda *_args, timeout, **_kwargs: given.append(timeout) or (0, b"", b"", False))
    for reads in ([], [big], [big, big], [job / "not there"]):
        blender.run(_script(job, ""), [], cwd=job, what=WHAT, reads=reads)
    assert [round(one - const.const("wait.blender")) for one in given] == [0, 300, 600, 0]


def test_nobody_gives_blender_a_time_of_its_own():
    """It is an entry of the limits, which a person can change. A workflow package says itself how long its scripts take, and the
    benchmark is started by hand."""
    own = {}
    for path in (ROOT / "core_daemon").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)) if "blender.run" in source or "_run_blender" in source else ():
            if (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("run", "run_source", "_run_blender")
                    and ast.unparse(node.func) in ("blender.run", "blender.run_source", "_run_blender")):
                own.setdefault(path.name, []).extend(key.arg for key in node.keywords if key.arg == "timeout")
    assert {name for name, given in own.items() if given} == {"package_script.py", "fidelity_benchmark.py"} and len(own) > 15


@pytest.mark.parametrize("site", ["decompress", "mocap", "variant", "audit", "diagnose", "repair", "materials", "project", "round_trip"])
def test_a_run_without_a_result_is_an_error_even_when_a_file_is_held(tmp_path, monkeypatch, site):
    """Blender's temporary folder lies in the folder of the job, and Windows may still hold a file of it."""
    from core_daemon import glb_codec, material_process, model_library, motion_library, motion_tools, rig_linter
    from core_daemon.workflow.model3d import deliver_steps, engineering

    store = Store(tmp_path / "library")
    model, clip = tmp_path / "box.glb", tmp_path / "walk.bvh"
    model.write_bytes(sample_glb())
    clip.write_text("HIERARCHY", encoding="utf-8")
    ident = store.import_path(ROOT / "bridges/mannequins/female_mannequin.glb", skeleton_standard="assetstudio_mannequin")["id"]
    held, unlink = [], os.unlink

    def fails(*_args, env, **_kwargs):
        held.append(Path(env["TEMP"], "held.tmp"))
        held[-1].write_text("x")
        return code, b"", b"", False

    def refuse(path, **options):
        if Path(path).name == "held.tmp":
            raise PermissionError(13, "used by another process", str(path))
        unlink(path, **options)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(blender, "executable", lambda store=None: Path("blender"))
    monkeypatch.setattr(run_program, "run", fails)
    monkeypatch.setattr(os, "unlink", refuse)
    layers = [{"type": "base", "mask": {"source": "all"}, "opacity": 1.0, "blend": "normal", "color": "#8a5a32",
               "roughness": 0.6, "metallic": 0, "height_strength": 0.0}]
    run = {
        "decompress": lambda: glb_codec._decompress_via_blender(b"glTF", extensions=["draco"], store=store),
        "mocap": lambda: motion_library.import_mocap_file(store, clip),
        "variant": lambda: model_library._invoke_pbr_variant_blender(model, tmp_path / "out.glb", {}, store=store),
        "audit": lambda: motion_tools.render_motion_audit(store, ident, include_hand_closeup=False),
        "diagnose": lambda: rig_linter.diagnose_asset(store, ident),
        "repair": lambda: rig_linter.repair_asset(store, ident),
        "materials": lambda: material_process.bake_glb_materials_for_delivery(
            model, tmp_path / "out.glb", materials={"Crate": {"layers": layers}}, store=store),
        "project": lambda: engineering.imported(store, tmp_path / "masters", model),
        "round_trip": lambda: deliver_steps._run_export_roundtrip_probe(model, tmp_path / "work", ["godot"], store=store),
    }[site]
    for code, reason in ((1, "Blender 意外退出（1）"), (0, "没有生成文件|没有返回可用的结果")):
        held.clear()
        with pytest.raises((blender.BlenderError, glb_codec.GlbCompressionError), match=reason):
            run()
        assert held and held[-1].exists()


@pytest.mark.parametrize("error, imported, published", [
    (blender.NotInstalled("没有找到 Blender"), (422, "需要本机安装 Blender"), (503, "没有找到 Blender")),
    (blender.TimedOut("太慢"), (504, "太慢"), (504, "太慢")),
    (blender.BlenderError("转换失败：坏文件"), (422, "坏文件"), (502, "坏文件")),
])
def test_import_and_publishing_keep_the_reason_and_the_kind(tmp_path, monkeypatch, error, imported, published):
    from core_daemon import model_import, publish

    def fails(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(blender, "run", fails)
    source = tmp_path / "model.fbx"
    source.write_bytes(b"fbx")
    with pytest.raises(Problem) as caught:
        model_import.convert_model_to_glb(source, tmp_path / "out.glb")
    assert caught.value.status == imported[0] and imported[1] in str(caught.value)
    with pytest.raises(Problem) as caught:
        publish.blender_worker(source, tmp_path / "out.blend", tmp_path / "report.json", "ident", store=None)
    assert caught.value.status == published[0] and published[1] in str(caught.value)
    assert caught.value.code == error.code


# ------------------------------------------------------------ real Blender


@pytest.mark.blender
def test_real_blender_returns_results_and_errors(job):
    output = blender.run_source(
        "import json, os, sys\nimport bpy\n"
        "cfg = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))\n"
        "bpy.ops.wm.save_as_mainfile(filepath=cfg['out'])\n"
        "print('ASTUDIO_RESULT ' + json.dumps({**cfg, 'background': bpy.app.background, 'temp': bpy.app.tempdir,"
        " 'autoexec': bpy.app.autoexec_fail or bpy.context.preferences.filepaths.use_scripts_auto_execute},"
        " ensure_ascii=False))",
        {"out": str(job / "场景.blend")}, cwd=job, what=WHAT)
    seen = blender.result(output)
    assert seen["background"] is True and seen["autoexec"] is False
    assert Path(seen["temp"]).resolve().is_relative_to(job.resolve())
    assert [path.name for path in job.iterdir()] == ["场景.blend"]
    with pytest.raises(blender.BlenderError) as caught:
        blender.run_source("raise RuntimeError('Größe 材质')", {}, cwd=job, what=WHAT)
    assert caught.value.user_message == "烘焙贴图失败：RuntimeError: Größe 材质"


@pytest.mark.blender
def test_real_blender_takes_long_arguments_and_ends_at_the_limit(job):
    script = _script(job, "import sys, time\nprint('ASTUDIO_RESULT {\"size\": %d}' % len(sys.argv[-1]))\n"
                          "time.sleep(60 if 'wait' in sys.argv else 0)")
    assert blender.result(blender.run(script, ["冰" * 60_000], cwd=job, what=WHAT)) == {"size": 60_000}
    with pytest.raises(blender.TimedOut):
        blender.run(script, ["wait"], cwd=job, what=WHAT, timeout=5)


@pytest.mark.blender
def test_real_blender_that_crashes_is_started_once_more(job):
    out = job / "scene.blend"
    crash = _COUNTED.format(folder=str(job)) + "import bpy, faulthandler\nif first:\n    faulthandler._read_null()\n"
    blender.run_source(crash + f"bpy.ops.wm.save_as_mainfile(filepath={str(out)!r})", {}, cwd=job, what=WHAT, writes=[out])
    assert _starts(job) == 2 and out.stat().st_size


# ------------------------------------------------------------ one place


def test_no_other_module_starts_blender():
    """Every background Blender goes through `core_daemon/blender.py`: write `blender.run(...)`.

    `bridges/blender_refine.py` is the exception. It starts a second Blender from inside the first, where nothing of
    core_daemon can be imported, to end a native solver that does not stop by itself. It inherits the environment and
    the process group of the first, so limits and cancelling reach it."""
    flag = re.compile(r"""(["'])(-b|-P|--background|--factory-startup|--python(-expr|-text|-exit-code)?)\1""")
    allowed = {"core_daemon/blender.py", "bridges/blender_refine.py"}
    found = {path.relative_to(ROOT).as_posix() for folder in ("core_daemon", "scripts", "bridges")
             for path in (ROOT / folder).rglob("*.py") if flag.search(path.read_text(encoding="utf-8"))}
    assert found == allowed
