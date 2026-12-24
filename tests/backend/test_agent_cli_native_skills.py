"""The skills are put where each agent CLI looks for its own skills, as they are in effect on this computer."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from core_daemon import (
    agent_cli, agent_files, agent_model_jobs, agent_skills, component_parallel, run_program, skill_store,
)
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store

from _skill_versions import install_version
from test_fidelity import _shape, _sheet, _views

MCP_URL = "http://127.0.0.1:4178/mcp?scope=motion"

IN_JOB = {
    "antigravity": ".agents/skills",
    "codex": ".agents/skills",
    "gemini": ".gemini/skills",
    "opencode": ".opencode/skills",
    "qwen": ".qwen/skills",
}
SUPPORTED = ("claude", *IN_JOB)  # Claude Code gets a plugin outside the job directory
UNSUPPORTED = ("cursor", "copilot", "custom")


def _build(cli: str, work_dir: Path):
    return agent_cli.build_mcp_command(Store(work_dir / "data"), cli, cli, "do it", work_dir, MCP_URL, "tok")


def _skills_of(cli: str, cmd: list[str], work_dir: Path) -> Path:
    """The folder in which the session that `cmd` starts finds its skills."""
    return Path(cmd[cmd.index("--plugin-dir") + 1]) / "skills" if cli == "claude" else work_dir / IN_JOB[cli]


@pytest.fixture()
def fake_root(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(preset_store, "BUNDLED", tmp_path / "shipped")
    root = agent_skills.skills_root()
    for name, extra in (("assetstudio-vfx", "layers.md"), ("assetstudio-sfx", None), ("provider-browser-3d", None)):
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n\n# {name}\n", encoding="utf-8")
        (d / "meta.json").write_text(
            json.dumps({"slug": name, "family": "skill", "tier": "free", "i18n": {}, "meta": {"version": 1}}), encoding="utf-8")
        if extra:
            (d / extra).write_text("chapter\n", encoding="utf-8")
    return root


def test_table_covers_only_verified_builtin_clis() -> None:
    assert agent_cli.NATIVE_SKILLS_DIR_BY_CLI == IN_JOB
    assert set(SUPPORTED) <= set(agent_cli.BUILTIN_CLI_IDS)


@pytest.mark.parametrize("cli", SUPPORTED)
def test_supported_cli_gets_skills_in_its_directory(tmp_path: Path, fake_root: Path, cli: str) -> None:
    work = tmp_path / "job"
    work.mkdir()
    dest = _skills_of(cli, _build(cli, work)[0], work)
    assert sorted(p.name for p in dest.iterdir()) == ["assetstudio-sfx", "assetstudio-vfx", "provider-browser-3d"]
    text = (dest / "assetstudio-vfx" / "SKILL.md").read_text(encoding="utf-8")
    assert text == (fake_root / "assetstudio-vfx" / "SKILL.md").read_text(encoding="utf-8")
    meta, _ = agent_skills.parse_frontmatter(text)
    assert meta == {"name": "assetstudio-vfx", "description": "Use when testing assetstudio-vfx."}
    assert (dest / "assetstudio-vfx" / "layers.md").read_text(encoding="utf-8") == "chapter\n"
    # What the asset store keeps of a skill is not part of it.
    assert sorted(p.name for p in (dest / "assetstudio-vfx").iterdir()) == ["SKILL.md", "layers.md"]


def test_cli_aliases_are_rejected(tmp_path: Path, fake_root: Path) -> None:
    for alias in ("claude-code", "claude_code", "agy", "cursor-agent"):
        with pytest.raises(Problem):
            _build(alias, tmp_path)
    _build("codex", tmp_path)
    assert (tmp_path / ".agents" / "skills" / "assetstudio-vfx" / "SKILL.md").is_file()


@pytest.mark.parametrize("cli", UNSUPPORTED)
def test_unsupported_cli_gets_no_skills(tmp_path: Path, fake_root: Path, cli: str) -> None:
    assert agent_cli.install_native_skills(Store(tmp_path / "data"), cli, tmp_path) is None
    _build(cli, tmp_path)
    for rel in set(IN_JOB.values()):
        assert not (tmp_path / rel / "assetstudio-vfx").exists()


def test_real_skills_keep_front_matter_for_every_supported_cli(tmp_path: Path) -> None:
    expected = {d.name for d in agent_skills.skills_root().iterdir() if d.is_dir()}
    assert len(expected) == 13
    for cli in SUPPORTED:
        work = tmp_path / cli
        work.mkdir()
        there = _skills_of(cli, _build(cli, work)[0], work)
        assert {d.name for d in there.iterdir()} == expected
        for name in expected:
            meta, _ = agent_skills.parse_frontmatter((there / name / "SKILL.md").read_text(encoding="utf-8"))
            assert meta.get("name") == name and meta.get("description")
            assert {p.suffix for p in (there / name).iterdir()} == {".md"}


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


def test_an_app_without_skills_raises(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(preset_store, "BUNDLED", tmp_path / "does_not_exist")
    for cli in SUPPORTED:
        work = tmp_path / cli
        work.mkdir()
        with pytest.raises(Problem) as exc_info:
            _build(cli, work)
        assert exc_info.value.status == 500


def test_a_damaged_skill_folder_propagates(tmp_path: Path, fake_root: Path) -> None:
    (fake_root / "assetstudio-sfx" / "meta.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError):
        _build("claude", tmp_path)


def test_unwritable_target_raises(tmp_path: Path, fake_root: Path, monkeypatch) -> None:
    # A plain file where the skills directory must go: mkdir fails on every platform, root or not.
    (tmp_path / ".agents").write_text("not a directory", encoding="utf-8")
    with pytest.raises(OSError):
        _build("codex", tmp_path)

    # A read-only directory (skipped where permissions are not enforced, e.g. running as root or on Windows).
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.name != "nt" and not (hasattr(os, "geteuid") and os.geteuid() == 0):
            with pytest.raises(OSError):
                agent_cli.install_native_skills(Store(tmp_path / "data"), "codex", ro)
    finally:
        ro.chmod(stat.S_IRWXU)


def test_copy_error_propagates(tmp_path: Path, fake_root: Path, monkeypatch) -> None:
    def fail(self, data):
        raise OSError("disk full")

    store = Store(tmp_path / "data")
    monkeypatch.setattr(Path, "write_bytes", fail)
    with pytest.raises(OSError, match="disk full"):
        agent_cli.install_native_skills(store, "qwen", tmp_path)


# --- the version in effect ---------------------------------------------------------------

SFX = "assetstudio-sfx"  # SKILL, layering-and-foley, reference-sound-classes; no workflow cuts a chapter out of it


def _bundled(skill: str = SFX) -> dict[str, str]:
    return {name: data.decode("utf-8") for name, data in preset_store.bundled_files(f"skill.{skill}").items()}


def _version(tag: str, **chapters: str) -> dict[str, str]:
    """The files of a published version of SFX: SKILL.md and `chapters`, whose names are written with _ for -."""
    return {"SKILL.md": f"---\nname: {SFX}\ndescription: Sounds, {tag}.\n---\n\n# Sounds, {tag}\n",
            **{name.replace("_", "-") + ".md": text for name, text in chapters.items()}}


def _read(folder: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in folder.iterdir()}


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def job(tmp_path: Path) -> Path:
    folder = tmp_path / "job"
    folder.mkdir()
    return folder


def _start(store: Store, job: Path, cli: str = "claude", skills: tuple[str, ...] | None = None) -> dict[str, str]:
    """Start a session in `job`; returns the sound skill its CLI finds there."""
    return _read(_folder(store, job, cli, skills) / SFX)


def _folder(store: Store, job: Path, cli: str = "claude", skills: tuple[str, ...] | None = None) -> Path:
    cmd, _env, _cfg = agent_cli.build_mcp_command(store, cli, cli, "do it", job, MCP_URL, "tok", skills=skills)
    return _skills_of(cli, cmd, job)


@pytest.mark.parametrize("cli", SUPPORTED)
def test_every_cli_gets_the_chapter_as_the_user_changed_it(store: Store, job: Path, cli: str) -> None:
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n\nThree at most.\n")
    there = _folder(store, job, cli)
    assert _read(there / SFX) == {**_bundled(), "layering-and-foley.md": "# My layers\n\nThree at most.\n"}
    # The other skills are as they ship.
    assert _read(there / "assetstudio-motion") == _bundled("assetstudio-motion")


def test_codex_is_told_how_to_read_the_skills_it_lists(store: Store, job: Path) -> None:
    """It lists them with the path of their files, and the tools that could open a file are switched off."""
    def told(cli: str, **kwargs) -> str:
        return " ".join(agent_cli.build_mcp_command(store, cli, cli, "do it", job, MCP_URL, "tok", **kwargs)[0])

    assert 'studio_info(action="skill"' in told("codex", skills=(SFX,))
    assert "studio_info" not in told("codex", workflow_stage="shape"), "no skill is installed for it"
    assert "studio_info" not in told("claude", skills=(SFX,)), "it reads the files itself"


def test_claude_reads_its_skills_from_a_plugin_no_agent_can_change(store: Store, job: Path) -> None:
    """Skills in the job directory stay unseen: no setting source is read. Checked with the program itself, see docs/AGENT_SKILLS.md 3a."""
    def flag(name: str) -> str:
        return cmd[cmd.index(name) + 1]

    def start(**kwargs) -> list[str]:
        return agent_cli.build_mcp_command(store, "claude", "claude", "do it", job, MCP_URL, "tok", **kwargs)[0]

    cmd = start()
    plugin = Path(flag("--plugin-dir"))
    assert json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")) == {"name": "assetstudio"}
    assert not plugin.is_relative_to(job) and not (job / ".claude").exists()
    assert flag("--setting-sources") == "" and flag("--tools").split(",") == ["Read", "Write", "Edit", "Glob", "Grep", "Skill"]
    assert json.loads(flag("--settings")) == {
        "disableBundledSkills": True, "skillOverrides": {"plugin-authoring": "off"}, "disableSkillShellExecution": True}
    # The chapters may be read there, and written nowhere but in the job directory.
    allowed = cmd[cmd.index("--allowedTools") + 1 : cmd.index("--output-format")]
    assert allowed == ["mcp__assetstudio__*", f"Edit({agent_cli._claude_path_rule(job)}/**)", f"Read({agent_cli._claude_path_rule(plugin)}/**)"]

    cmd = start(skills=(SFX,))
    assert [p.name for p in (Path(flag("--plugin-dir")) / "skills").iterdir()] == [SFX], "a step gets what it declares"
    for cmd in (start(skills=()), start(workflow_stage="shape")):
        assert "--plugin-dir" not in cmd and "Skill" not in flag("--tools") and not [a for a in cmd if a.startswith("Read(")]


def test_an_edit_does_not_change_the_plugin_of_a_running_claude_session(store: Store, job: Path) -> None:
    running = _folder(store, job)
    assert _folder(store, job) == running
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n")
    after = _folder(store, job)
    assert _read(running / SFX) == _bundled() and _read(after / SFX)["layering-and-foley.md"] == "# My layers\n"
    # What no session starts with any more goes with the other scratch folders, the one in use stays.
    for plugin in (running.parent, after.parent):
        for path in (*plugin.iterdir(), plugin):
            os.utime(path, (1, 1))
    assert _folder(store, job) == after
    agent_files.sweep_stale_scratch_dirs(store, agent_cli.session_folders())
    assert not running.exists() and after.is_dir()


def test_an_installed_newer_version_replaces_the_one_that_ships(store: Store, job: Path) -> None:
    published = _version("v2", layering_and_foley="# Layers, v2\n", mastering="# Mastering, new in v2\n")
    folder = install_version(store, SFX, 2, published)
    (folder / "left-over.md").write_text("not in the signed manifest", encoding="utf-8")
    assert _start(store, job) == published, "its signed files and nothing else, not its package.json either"
    # What tools answer is the same version, down to which chapters there are and how they are called.
    assert next(s for s in agent_skills.list_skills(store=store) if s["name"] == SFX)["chapters"] == ["layering-and-foley", "mastering"]
    with pytest.raises(Problem) as gone:
        agent_skills.read_skill(SFX, "left-over", store=store)
    assert gone.value.status == 404


def test_the_users_chapters_are_put_into_the_newer_version(store: Store, job: Path) -> None:
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n")
    skill_store.save_override(store, SFX, "reference-sound-classes", "# My classes\n")
    published = _version("v2", layering_and_foley="# Layers, v2\n", mastering="# Mastering\n")
    install_version(store, SFX, 2, published)
    # The edit of a chapter that v2 dropped has nothing to be put into, as when an agent reads it by name.
    assert _start(store, job) == {**published, "layering-and-foley.md": "# My layers\n"}
    assert agent_skills.read_skill(SFX, "layering-and-foley", store=store)[3] == "# My layers\n"
    with pytest.raises(Problem):
        agent_skills.read_skill(SFX, "reference-sound-classes", store=store)


@pytest.mark.parametrize("fault", ["withdrawn", "damaged"])
def test_a_version_that_may_not_be_used_leaves_the_next_one(store: Store, job: Path, fault: str) -> None:
    files = {n: _version(f"v{n}", layering_and_foley=f"# Layers, v{n}\n") for n in (2, 3)}
    folders = {n: install_version(store, SFX, n, files[n]) for n in (2, 3)}
    assert _start(store, job) == files[3]
    out = []
    for version, left in ((3, files[2]), (2, _bundled())):
        out.append(version)
        if fault == "withdrawn":
            skill_store.update_settings(store, {"withdrawnVersions": {SFX: out}})
        else:
            (folders[version] / "layering-and-foley.md").write_text("changed on disk", encoding="utf-8")
        assert _start(store, job) == left


def test_a_retry_finds_the_folder_as_the_version_in_effect_and_nothing_else_touched(store: Store, job: Path) -> None:
    v2 = _version("v2", layering_and_foley="# Layers, v2\n", mastering="# Mastering\n")
    install_version(store, SFX, 2, v2)
    _start(store, job, "codex")
    root = job / ".agents" / "skills"
    others = {root / "mine" / "SKILL.md": "the person's own skill", root / "notes.md": "lies next to the skills",
              job / ".agents" / "settings.json": "{}", job / "half.txt": "work"}
    for path, text in others.items():
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    same = root / SFX / "layering-and-foley.md"
    os.utime(same, (1, 1))
    v3 = {**_version("v3"), "layering-and-foley.md": v2["layering-and-foley.md"]}
    install_version(store, SFX, 3, v3)
    assert _start(store, job, "codex") == v3, "mastering is gone with the version that had it"
    assert same.stat().st_mtime == 1, "an unchanged file is not written again"
    assert {path: path.read_text(encoding="utf-8") for path in others} == others


def test_the_copied_files_and_the_tools_give_the_same_text_and_only_the_tools_bring_lessons(store: Store, job: Path) -> None:
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n")
    install_version(store, "assetstudio-motion", 2, {"SKILL.md": "---\nname: assetstudio-motion\ndescription: Motion.\n---\n\n# Motion, v2\n"})
    skill_store.add_lesson(store, skill=SFX, chapter="layering-and-foley", situation="A heavy door closes.", lesson="Add a low thud.",
                           author_kind="user")
    there = _folder(store, job)
    for skill in agent_skills.list_skills(store=store):
        files = _read(there / skill["name"])
        assert {f"{chapter}.md" for chapter in ("SKILL", *skill["chapters"])} == set(files) - {"INDEX.md"}
        for name, text in files.items():
            assert text == agent_skills.read_skill_layered(skill["name"], name, store=store)["baseContent"], (skill["name"], name)
    assert "low thud" in agent_skills.read_skill(SFX, "layering-and-foley", store=store)[3]
    row, = skill_store.list_lessons(store)
    assert row["deliveredCount"] == 0, "a copied file is no delivery"


@pytest.mark.parametrize("text", [
    "# My own way\n",
    f"---\nname: {SFX}\n---\n# My own way\n",
    f"---\nname: {SFX}\ndescription:\n---\n# My own way\n",
    "---\ndescription: Mine.\n---\n# My own way\n",
    "---\nname: my-sounds\ndescription: Mine.\n---\n# My own way\n",
    f"\n---\nname: {SFX}\ndescription: Mine.\n---\n# My own way\n",
])
def test_an_edit_by_which_no_agent_would_find_the_skill_is_not_saved(store: Store, job: Path, text: str) -> None:
    with pytest.raises(Problem) as refused:
        skill_store.save_override(store, SFX, "SKILL", text)
    assert (refused.value.status, refused.value.code) == (422, "SKILL_FRONT_MATTER") and f"name: {SFX}" in str(refused.value)
    assert skill_store.get_override(store, SFX, "SKILL") is None
    # Any other description is the person's to write, and other chapters need none.
    mine = f"---\nname: {SFX}\ndescription: Mine.\n---\n# My own way\n"
    skill_store.save_override(store, SFX, "SKILL", mine)
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n")
    assert _start(store, job)["SKILL.md"] == mine
    assert next(s for s in agent_skills.list_skills(store=store) if s["name"] == SFX)["description"] == "Mine."


def test_a_modelling_chapter_is_found_by_its_own_name_in_the_version_in_effect(store: Store) -> None:
    skill = "assetstudio-modeling"
    files = {name: text for name, text in _bundled(skill).items() if name != "materials.md"}
    install_version(store, skill, 2, {**files, "surfaces.md": "# Surfaces\n"})
    server = create_compact_mcp(store)
    assert list(asyncio.run(server.read_resource("assetstudio://skills/surfaces")))[0].content == "# Surfaces\n"
    with pytest.raises(Problem) as gone:
        agent_skills.read_skill("materials", store=store)
    assert gone.value.status == 404


# --- every way a session starts ----------------------------------------------------------

def test_the_general_assistant_gets_all_skills_as_they_are_at_every_message(store: Store, monkeypatch) -> None:
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda *_: ("codex", "codex"))
    seen = []

    def session(cmd, *, cwd, **_):
        seen.append({p.name: _read(p) for p in (Path(cwd) / ".agents" / "skills").iterdir()})
        return 0, b'{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}', b"", False

    monkeypatch.setattr(run_program, "run", session)
    skill_store.save_override(store, SFX, "layering-and-foley", "# My layers\n")
    try:
        agent_cli.run_mcp_turn(store, "one", session_id="sid_skills")
        skill_store.save_override(store, SFX, "layering-and-foley", "# My layers, again\n")
        install_version(store, "assetstudio-motion", 2, {"SKILL.md": "---\nname: assetstudio-motion\ndescription: M.\n---\n# v2\n"})
        agent_cli.run_mcp_turn(store, "two", session_id="sid_skills")
    finally:
        agent_cli.reset_session("sid_skills")
    first, second = seen
    assert set(first) == set(second) == {entry["slug"] for entry in preset_store.bundled("skill").values()}
    assert first[SFX]["layering-and-foley.md"] == "# My layers\n" and second[SFX]["layering-and-foley.md"] == "# My layers, again\n"
    assert first["assetstudio-motion"] == _bundled("assetstudio-motion")
    assert set(second["assetstudio-motion"]) == {"SKILL.md"} and "# v2" in second["assetstudio-motion"]["SKILL.md"]


def test_a_modelling_job_gets_the_skills_as_they_are_in_effect(store: Store, tmp_path: Path, monkeypatch) -> None:
    skill_store.save_override(store, "assetstudio-modeling", "materials", "# My materials\n")
    build, built = agent_model_jobs._build_cli_command, []

    def command(*args, **kwargs):
        cmd, env, cfg = build(*args, **kwargs)
        built.append(cmd)
        return [sys.executable, "-c", "pass"], env, cfg

    monkeypatch.setattr(agent_model_jobs, "_which_cli", lambda name: sys.executable if name == "claude" else None)
    monkeypatch.setattr(agent_model_jobs, "_build_cli_command", command)
    agent_model_jobs.start_job(store, ref_image_path=_sheet(_views(_shape()), tmp_path / "ref.png"), run_async=False)
    there = _skills_of("claude", built[0], tmp_path) / "assetstudio-modeling"
    assert _read(there) == {**_bundled("assetstudio-modeling"), "materials.md": "# My materials\n"}


def test_an_agent_that_builds_one_part_gets_the_skills_as_they_are_in_effect(store: Store, job: Path, tmp_path: Path) -> None:
    skill_store.save_override(store, "assetstudio-modeling", "materials", "# My materials\n")
    component_parallel._run_isolated_cli_process(
        store, job_id="job", proc_key="part", work_dir=job, instruction="build", cli_name="codex", cli_exe=sys.executable,
        mcp_port=None, timeout_s=60, cancel_event=threading.Event(), log_path=tmp_path / "part.log")
    assert _read(job / ".agents" / "skills" / "assetstudio-modeling")["materials.md"] == "# My materials\n"
