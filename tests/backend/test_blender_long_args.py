"""A recipe too long for a Windows command line still reaches the Blender script, unchanged."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from core_daemon import material_process


def _script(tmp_path, monkeypatch):
    """Stand in for Blender: run the script named after --python with the real Python."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "echo.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "args = sys.argv[sys.argv.index('--') + 1:]\n"
        "Path(args[0]).write_text(json.dumps(args[1:]), encoding='utf-8')\n", encoding="utf-8")
    wrapper = material_process.SCRIPTS_DIR / "blender_args_file.py"
    (scripts / wrapper.name).write_text(wrapper.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(material_process, "SCRIPTS_DIR", scripts)
    real, commands = material_process_popen(), []

    def popen(cmd, **kwargs):
        commands.append(cmd)
        scratch = kwargs["env"]["TEMP"]
        assert kwargs["env"]["TMP"] == kwargs["env"]["TMPDIR"] == scratch
        assert Path(scratch).parent == tmp_path.resolve() and Path(scratch).is_dir()
        at = cmd.index("--python")
        return real([sys.executable, cmd[at + 1], *cmd[at + 2:]], **kwargs)

    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", sys.executable)
    return commands


def material_process_popen():
    import subprocess
    return subprocess.Popen


def test_long_and_short_options_arrive_the_same(tmp_path, monkeypatch):
    commands = _script(tmp_path, monkeypatch)
    for size in (10, 60_000):
        out, options = tmp_path / f"{size}.json", json.dumps({"名": "冰" * size})
        material_process._run_local_blender_script("echo.py", [str(out), options], cwd=tmp_path, timeout=60)
        assert json.loads(out.read_text(encoding="utf-8")) == [options]
    assert len(commands) == 2 and all(sum(map(len, c)) < 32_000 for c in commands)
    assert not list(tmp_path.glob("as-mat-*"))
