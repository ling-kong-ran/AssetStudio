"""A damaged local record of a skill stops only what needs it, and never the pane that repairs it."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import agent_cli, agent_skills, damaged_files, skill_store
from core_daemon.api import create_app
from core_daemon.store import Problem, Store

from _skill_versions import install_version

TOKEN = "t" * 43
UI, SFX = "assetstudio-ui", "assetstudio-sfx"
CHAPTER = "design"


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def pane(store: Store):
    """What Settings > Agent skills asks the daemon."""
    with TestClient(create_app(store, TOKEN), headers={"Authorization": "Bearer " + TOKEN}) as web:
        yield web


def _session(store: Store, tmp_path: Path) -> dict[str, dict[str, str]]:
    """Start a session of the assistant or of a modelling job, which get every skill as files."""
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    agent_cli.build_mcp_command(store, "codex", "codex", "do it", job, "http://127.0.0.1:1/mcp", "tok")
    return {d.name: {f.name: f.read_text(encoding="utf-8") for f in d.iterdir()} for d in (job / ".agents/skills").iterdir()}


def _step(store: Store, tmp_path: Path, *refs: str) -> str:
    """What a workflow step that declares these texts is told, in a run of its own."""
    return agent_skills.workflow_guidance(store, refs, refs, Path(tempfile.mkdtemp(dir=tmp_path)), project_id=None)


def _row(pane: TestClient, skill: str = SFX) -> dict:
    answer = pane.get("/production/skills")
    assert answer.status_code == 200, answer.text
    return next(s for s in answer.json()["skills"] if s["name"] == skill)


def _edit(store: Store, *, text: bytes | None = None, record: str | None = None) -> None:
    skill_store.save_override(store, SFX, CHAPTER, "# My layers\n")
    md, meta = skill_store._override_paths(store, SFX, CHAPTER)
    if text is not None:
        md.write_bytes(text)
    if record is not None:
        meta.write_text(record, encoding="utf-8")


@pytest.mark.parametrize("record", ["{bad", "[]", '{"baseVersion": "two"}'])
@pytest.mark.parametrize("repair", ["restore", "save"])
def test_the_record_beside_an_edit_stops_nobody_and_is_repaired_in_the_pane(store, pane, tmp_path, record, repair):
    _edit(store, record=record)
    assert _session(store, tmp_path)[SFX][f"{CHAPTER}.md"] == "# My layers\n", "the text is whole and is what counts"
    assert "# My layers" in _step(store, tmp_path, f"{SFX}/{CHAPTER}")
    assert agent_skills.read_skill(SFX, CHAPTER, store=store)[3] == "# My layers\n"

    row = _row(pane)
    chapter, = [c for c in row["chapters"] if c["damaged"]]
    assert (chapter["id"], chapter["modified"], chapter["overrideBaseVersion"], chapter["updateAvailable"]) == (CHAPTER, True, None, False)
    assert row["modified"] and not row["updateAvailable"] and row["damagedChapters"] == [CHAPTER]
    at = f"/production/skills/{SFX}/chapters/{CHAPTER}"
    assert pane.get(at).json()["content"] == "# My layers\n"
    done = pane.delete(at + "/override") if repair == "restore" else pane.post(at + "/override", json={"content": "# My layers, again\n"})
    assert done.status_code == 200, done.text
    row = _row(pane)
    assert not [c for c in row["chapters"] if c["damaged"]] and "damagedChapters" not in row
    assert next(c["overrideBaseVersion"] for c in row["chapters"] if c["id"] == CHAPTER) == (None if repair == "restore" else 1)


def test_an_edit_that_cannot_be_read_stops_only_the_sessions_that_get_it(store, pane, tmp_path):
    _edit(store, text=b"\xff\xfe\x00 not text")
    assert _step(store, tmp_path, UI), "a step that does not use the skill works"
    for wants in (lambda: _step(store, tmp_path, SFX), lambda: _step(store, tmp_path, f"{SFX}/{CHAPTER}"), lambda: _session(store, tmp_path),
                  lambda: agent_skills.read_skill(SFX, CHAPTER, store=store)):
        with pytest.raises(Problem) as stopped:
            wants()
        assert stopped.value.code == "SKILL_OVERRIDE_CORRUPT"
        assert all(part in str(stopped.value) for part in (SFX, CHAPTER, "设置 → Agent 技能", "恢复为官方版本"))
    assert agent_skills.read_skill(SFX, store=store)[1] == SFX, "nor is another chapter of it stopped"

    chapter, = [c for c in _row(pane)["chapters"] if c["damaged"]]
    assert chapter["id"] == CHAPTER and chapter["modified"]
    assert pane.delete(f"/production/skills/{SFX}/chapters/{CHAPTER}/override").status_code == 200
    assert _session(store, tmp_path)[SFX][f"{CHAPTER}.md"] != "# My layers\n"


def test_agents_still_get_the_list_of_skills_when_the_edit_of_one_is_damaged(store):
    folder = skill_store.overrides_root(store) / SFX
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_bytes(b"\xff\xfe")
    listed = {s["name"]: s for s in agent_skills.list_skills(store=store)}
    official = {s["name"]: s for s in agent_skills.list_skills()}
    assert listed[SFX] == {**official[SFX], "damagedChapters": ["SKILL"]}
    assert {k: v for k, v in listed.items() if k != SFX} == {k: v for k, v in official.items() if k != SFX}


def _damage_settings(store: Store) -> Path:
    path = skill_store._settings_file(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken", encoding="utf-8")
    return path


def test_damaged_settings_stop_no_session_while_nothing_is_installed(store, pane, tmp_path):
    path = _damage_settings(store)
    assert SFX in _session(store, tmp_path)
    shown = pane.get("/production/skills").json()["settings"]
    assert str(path) in shown["lastCheckError"] and "检查更新" in shown["lastCheckError"] and shown["telemetryEnabled"] is False
    assert path.read_text(encoding="utf-8") == "{broken", "looking at it changes nothing"


def test_damaged_settings_stop_only_the_skill_they_say_something_about(store, pane, tmp_path, monkeypatch):
    """They hold the withdrawn versions, so nobody can say whether the installed one may be used."""
    monkeypatch.delenv("ASSET_STUDIO_CLOUD_URL", raising=False)
    install_version(store, SFX, 2, {"SKILL.md": f"---\nname: {SFX}\ndescription: Sounds, v2.\n---\n# v2\n", f"{CHAPTER}.md": "# Design, v2\n"})
    path = _damage_settings(store)
    assert _step(store, tmp_path, UI)
    for wants in (lambda: _step(store, tmp_path, SFX), lambda: _session(store, tmp_path), lambda: agent_skills.read_skill(SFX, store=store)):
        with pytest.raises(Problem) as stopped:
            wants()
        assert stopped.value.code == "SKILL_SETTINGS_CORRUPT" and "检查更新" in str(stopped.value)
    assert _row(pane)["version"] == 2
    # The button the message names repairs it, whether or not the cloud can be reached.
    assert pane.post("/production/skills/check-updates").status_code == 200
    assert [p.read_text(encoding="utf-8") for p in path.parent.glob(path.name + ".damaged-*")] == ["{broken"]
    assert "# v2" in _step(store, tmp_path, SFX) and "# v2" in _session(store, tmp_path)[SFX]["SKILL.md"]


def test_damaged_settings_do_not_keep_the_app_from_starting(store, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", "http://127.0.0.1:9")
    path = _damage_settings(store)
    with TestClient(create_app(store, TOKEN), headers={"Authorization": "Bearer " + TOKEN}) as web:
        assert web.get("/production/skills").status_code == 200
    assert str(path) in {row["path"] for row in damaged_files.listed(store)}
