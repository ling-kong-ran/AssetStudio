"""`core_daemon.blender`: one command line, one environment and one kind of error for every background Blender."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

import pytest
from blender_env import install_stand_in
from fastapi.testclient import TestClient

from core_daemon import blender
from core_daemon.api import create_app
from core_daemon.mcp_compact import _looks_like_gpu_crash
from core_daemon.store import Problem, ProductionError, Store

ROOT = Path(__file__).resolve().parents[2]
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


def _ends(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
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


def test_the_saved_path_of_the_library_is_used(stand_in, tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_BLENDER")
    store = Store(tmp_path / "library")
    (store.root / "editors.json").write_text(json.dumps({"blender": str(stand_in)}), encoding="utf-8")
    assert blender.executable(store) == stand_in.resolve()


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


def test_a_file_the_script_did_not_write_is_an_error(tmp_path):
    out = tmp_path / "out.glb"
    with pytest.raises(blender.BlenderError) as caught:
        blender.written(out, what=WHAT)
    assert caught.value.user_message == "烘焙贴图失败：没有生成文件 out.glb"
    out.write_bytes(b"")
    with pytest.raises(blender.BlenderError):
        blender.written(out, what=WHAT)
    out.write_bytes(b"glTF")
    assert blender.written(out, what=WHAT) == out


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
    # The text for logs and agents starts with the reason and ends with the end of the log.
    assert str(exc) == exc.detail and exc.detail.startswith(reason) and exc.detail.rstrip().endswith(reason.splitlines()[-1])
    assert "script failed, file" not in exc.detail


def test_a_reported_error_keeps_its_code(stand_in, job):
    script = _script(job, "import sys\nprint('ASTUDIO_RESULT {\"ok\": false, \"error\": \"no quads\", \"code\": \"quad_solve_failed\"}')\n"
                          "print('ERROR [quad_retopo]: no quads', file=sys.stderr)\nsys.exit(1)")
    with pytest.raises(blender.BlenderError) as caught:
        blender.run(script, [], cwd=job, what=WHAT)
    assert (caught.value.user_message, str(caught.value), caught.value.code) == \
        ("烘焙贴图失败：no quads", "no quads", "quad_solve_failed")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no signals")
def test_a_crash_names_its_signal(stand_in, job):
    with pytest.raises(blender.BlenderError) as caught:
        blender.run(_script(job, "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)"), [], cwd=job, what=WHAT)
    assert "SIGSEGV" in caught.value.user_message and _looks_like_gpu_crash(caught.value)


def test_timeout_ends_blender_and_its_children(stand_in, job):
    script = _script(job, "import pathlib, subprocess, sys, time\n"
                          "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                          f"pathlib.Path({str(job / 'pid')!r}).write_text(str(child.pid))\ntime.sleep(60)")
    began = time.monotonic()
    with pytest.raises(blender.TimedOut) as caught:
        blender.run(script, [], cwd=job, what=WHAT, timeout=3)
    assert time.monotonic() - began < 20 and caught.value.status == 504
    assert caught.value.user_message.startswith("烘焙贴图超时")
    assert _ends(int((job / "pid").read_text()))


def test_cancel_ends_blender(stand_in, job):
    cancel = threading.Event()
    threading.Timer(1, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(blender.Cancelled):
        blender.run(_script(job, "import time\ntime.sleep(60)"), [], cwd=job, what=WHAT, cancel_event=cancel)
    assert time.monotonic() - began < 20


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


def test_an_endpoint_answers_with_the_users_message(tmp_path, monkeypatch):
    from core_daemon import production, rig_linter

    def slow(*_args, **_kwargs):
        raise blender.TimedOut("骨架蒙皮体检超时")

    monkeypatch.setattr(rig_linter, "diagnose_asset", slow)
    monkeypatch.setattr(production, "_check_existing_asset", lambda *a, **k: None)
    with TestClient(create_app(Store(tmp_path / "library"), "token")) as client:
        answer = client.post("/production/rig/diagnose/some-asset", headers={"Authorization": "Bearer token"})
    assert (answer.status_code, answer.json()) == (504, {"detail": "骨架蒙皮体检超时"})


@pytest.mark.parametrize("error, imported, published", [
    (blender.NotInstalled("没有找到 Blender"), (422, "需要本机安装 Blender"), (503, "没有找到 Blender")),
    (blender.TimedOut("太慢"), (504, "模型格式转换超时"), (504, "太慢")),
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
        publish.blender_worker(source, tmp_path / "out.blend", tmp_path / "report.json", "ident")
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
