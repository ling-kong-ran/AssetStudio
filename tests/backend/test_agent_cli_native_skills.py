"""Built-in skills are copied where each agent CLI looks for its own project skills."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from core_daemon import agent_cli, agent_skills

MCP_URL = "http://127.0.0.1:4178/mcp?scope=motion"

SUPPORTED = {
    "antigravity": ".agents/skills",
    "claude": ".claude/skills",
    "codex": ".agents/skills",
    "gemini": ".gemini/skills",
    "opencode": ".opencode/skills",
    "qwen": ".qwen/skills",
}
UNSUPPORTED = ("cursor", "copilot", "custom")


def _build(cli: str, work_dir: Path):
    return agent_cli.build_mcp_command(cli, cli, "do it", work_dir, MCP_URL, "tok")


@pytest.fixture()
def fake_root(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "skills_src"
    for name, extra in (("assetstudio-vfx", "layers.md"), ("assetstudio-sfx", None), ("provider-browser-3d", None)):
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n\n# {name}\n", encoding="utf-8")
        if extra:
            (d / extra).write_text("chapter\n", encoding="utf-8")
    # Not a built-in AssetStudio skill, must not be installed into the agent's skills.
    other = root / "impeccable"
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: impeccable\ndescription: x\n---\n", encoding="utf-8")
    monkeypatch.setattr(agent_skills, "skills_root", lambda: root)
    return root


def test_table_covers_only_verified_builtin_clis() -> None:
    assert agent_cli.NATIVE_SKILLS_DIR_BY_CLI == SUPPORTED
    assert set(SUPPORTED) <= set(agent_cli.BUILTIN_CLI_IDS)


@pytest.mark.parametrize("cli,rel", sorted(SUPPORTED.items()))
def test_supported_cli_gets_skills_in_its_directory(tmp_path: Path, fake_root: Path, cli: str, rel: str) -> None:
    work = tmp_path / "job"
    work.mkdir()
    _build(cli, work)
    dest = work / rel
    assert sorted(p.name for p in dest.iterdir()) == ["assetstudio-sfx", "assetstudio-vfx", "provider-browser-3d"]
    text = (dest / "assetstudio-vfx" / "SKILL.md").read_text(encoding="utf-8")
    assert text == (fake_root / "assetstudio-vfx" / "SKILL.md").read_text(encoding="utf-8")
    meta, _ = agent_skills.parse_frontmatter(text)
    assert meta == {"name": "assetstudio-vfx", "description": "Use when testing assetstudio-vfx."}
    assert (dest / "assetstudio-vfx" / "layers.md").read_text(encoding="utf-8") == "chapter\n"


def test_cli_aliases_are_rejected(tmp_path: Path, fake_root: Path) -> None:
    from core_daemon.store import Problem

    for alias in ("claude-code", "claude_code", "agy", "cursor-agent"):
        with pytest.raises(Problem):
            _build(alias, tmp_path)
    _build("claude", tmp_path)
    assert (tmp_path / ".claude" / "skills" / "assetstudio-vfx" / "SKILL.md").is_file()


@pytest.mark.parametrize("cli", UNSUPPORTED)
def test_unsupported_cli_gets_no_skills(tmp_path: Path, fake_root: Path, cli: str) -> None:
    assert agent_cli.install_native_skills(cli, tmp_path) is None
    _build(cli, tmp_path)
    for rel in set(SUPPORTED.values()):
        assert not (tmp_path / rel / "assetstudio-vfx").exists()


def test_real_skills_keep_front_matter_for_every_supported_cli(tmp_path: Path) -> None:
    src = agent_skills.skills_root()
    expected = {d.name for d in src.iterdir() if d.is_dir() and (d.name.startswith("assetstudio-") or d.name == "provider-browser-3d")}
    assert expected
    for cli, rel in SUPPORTED.items():
        work = tmp_path / cli
        work.mkdir()
        _build(cli, work)
        installed = {d.name for d in (work / rel).iterdir()}
        assert installed == expected
        for name in expected:
            meta, _ = agent_skills.parse_frontmatter((work / rel / name / "SKILL.md").read_text(encoding="utf-8"))
            assert meta.get("name") == name and meta.get("description")


def test_second_call_does_not_duplicate_or_corrupt(tmp_path: Path, fake_root: Path) -> None:
    _build("codex", tmp_path)
    first = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in (tmp_path / ".agents").rglob("*") if p.is_file()}
    skill_md = tmp_path / ".agents" / "skills" / "assetstudio-vfx" / "SKILL.md"
    mtime = skill_md.stat().st_mtime_ns
    _build("codex", tmp_path)
    second = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in (tmp_path / ".agents").rglob("*") if p.is_file()}
    assert first == second
    assert skill_md.stat().st_mtime_ns == mtime  # unchanged file is not rewritten
    # A damaged copy is repaired on the next launch.
    skill_md.write_text("broken", encoding="utf-8")
    _build("codex", tmp_path)
    assert skill_md.read_text(encoding="utf-8").startswith("---\nname: assetstudio-vfx")


def test_antigravity_keeps_its_mcp_config_next_to_skills(tmp_path: Path, fake_root: Path) -> None:
    _cmd, _env, cfg = _build("antigravity", tmp_path)
    assert cfg == tmp_path / ".agents" / "mcp_config.json" and cfg.is_file()
    assert (tmp_path / ".agents" / "skills" / "assetstudio-sfx" / "SKILL.md").is_file()


def test_gemini_keeps_its_settings_next_to_skills(tmp_path: Path, fake_root: Path) -> None:
    _cmd, _env, cfg = _build("gemini", tmp_path)
    assert cfg == tmp_path / ".gemini" / "settings.json" and cfg.is_file()
    assert (tmp_path / ".gemini" / "skills" / "assetstudio-sfx" / "SKILL.md").is_file()


def test_missing_skills_root_does_not_fail_the_build(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(agent_skills, "skills_root", lambda: tmp_path / "does_not_exist")
    for cli in SUPPORTED:
        work = tmp_path / cli
        work.mkdir()
        cmd, env, _cfg = _build(cli, work)
        assert cmd and env["ASSETSTUDIO_JOB_DIR"] == str(work)
        assert not (work / SUPPORTED[cli] / "assetstudio-vfx").exists()


def test_skills_root_lookup_failure_does_not_fail_the_build(tmp_path: Path, monkeypatch) -> None:
    def boom():
        raise RuntimeError("frozen layout")

    monkeypatch.setattr(agent_skills, "skills_root", boom)
    cmd, _env, _cfg = _build("claude", tmp_path)
    assert cmd


def test_unwritable_target_does_not_fail_the_build(tmp_path: Path, fake_root: Path, monkeypatch) -> None:
    # A plain file where the skills directory must go: mkdir fails on every platform, root or not.
    (tmp_path / ".claude").write_text("not a directory", encoding="utf-8")
    cmd, _env, cfg = _build("claude", tmp_path)
    assert cmd and cfg is not None and cfg.is_file()

    # A read-only directory (skipped where permissions are not enforced, e.g. running as root or on Windows).
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.name != "nt" and not (hasattr(os, "geteuid") and os.geteuid() == 0):
            assert agent_cli.install_native_skills("codex", ro) is None
    finally:
        ro.chmod(stat.S_IRWXU)


def test_copy_error_is_logged_not_raised(tmp_path: Path, fake_root: Path, monkeypatch, caplog) -> None:
    def fail(self, data):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", fail)
    with caplog.at_level("WARNING", logger=agent_cli.__name__):
        assert agent_cli.install_native_skills("qwen", tmp_path) is None
    assert "native skills not installed" in caplog.text
