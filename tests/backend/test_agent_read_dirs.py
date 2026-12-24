"""The tools show the agent previews and sheets they write into the app's export folder: restricted runs may read it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core_daemon import agent_cli, agent_files
from core_daemon.store import Store

MCP_URL = "http://127.0.0.1:4178/mcp?scope=model_3d"


def _build(cli: str, tmp_path: Path, read_dirs):
    work = tmp_path / "job"
    work.mkdir(parents=True, exist_ok=True)
    return agent_cli.build_mcp_command(Store(tmp_path / "data"), cli, f"/bin/{cli}", "x", work, MCP_URL, "tok", read_dirs=read_dirs)


def test_the_read_dir_is_the_export_folder(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    assert agent_files.read_dirs(store) == [store.exports.resolve()]


def test_claude_adds_the_folder_for_reading_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "none"))
    exports = tmp_path / "exports"
    cmd, _env, _cfg = _build("claude", tmp_path, [exports])
    assert cmd[cmd.index("--add-dir") + 1] == str(exports.resolve())
    allowed = cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")]
    edit, skills = allowed[1:]  # writes stay in the job directory; the other rule only reads the skills
    assert edit.startswith("Edit(") and skills.startswith("Read(") and "/claude_skills_" in skills
    assert "exports" not in edit + skills


def test_antigravity_allows_reading_the_folder_not_writing(tmp_path: Path) -> None:
    exports = tmp_path / "exports"
    cmd, _env, _cfg = _build("antigravity", tmp_path, [exports])
    allow = json.loads(cmd[cmd.index("--settings") + 1])["permissions"]["allow"]
    assert f"read_file({exports.resolve()})" in allow and f"write_file({exports.resolve()})" not in allow


@pytest.mark.parametrize("cli,flag", [("gemini", "--include-directories"), ("copilot", "--add-dir")])
def test_other_clis_get_the_folder_through_their_own_flag(tmp_path: Path, cli: str, flag: str) -> None:
    exports = tmp_path / "exports"
    cmd, _env, _cfg = _build(cli, tmp_path, [exports])
    assert cmd[cmd.index(flag) + 1] == str(exports.resolve())


def test_no_read_dirs_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "none"))
    for cli in ("claude", "gemini", "copilot"):
        cmd, _env, _cfg = _build(cli, tmp_path / cli, [])
        assert "--add-dir" not in cmd and "--include-directories" not in cmd
