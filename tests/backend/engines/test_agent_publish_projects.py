"""An agent may publish only into engine project folders the user has chosen in the app."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from links import link_folder
from places import ROOT as CODE
from core_daemon import engine_projects, publish
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def test_nothing_is_approved_until_the_user_picks_a_folder(store: Store, tmp_path: Path) -> None:
    project = tmp_path / "MyGame"
    project.mkdir()
    assert engine_projects.approved(store) == []
    with pytest.raises(Problem) as err:
        engine_projects.require_approved(store, str(project))
    assert err.value.status == 422 and err.value.code == "PROJECT_NOT_APPROVED" and "bind that folder" in str(err.value)
    engine_projects.require_approved(store, None)  # no path: the app's own export folder
    engine_projects.require_approved(store, "")

    engine_projects.approve(store, project)
    engine_projects.require_approved(store, str(project))
    sub = project / "Assets" / "Models"
    sub.mkdir(parents=True)
    engine_projects.require_approved(store, str(sub))
    engine_projects.require_approved(store, str(project / ".." / "MyGame"))

    unreal = tmp_path / "Ue"  # an Unreal project may be picked by its project file
    unreal.mkdir()
    (unreal / "Game.uproject").write_text("{}", encoding="utf-8")
    engine_projects.approve(store, unreal / "Game.uproject")
    engine_projects.require_approved(store, str(unreal))
    engine_projects.require_approved(store, str(unreal / "Game.uproject"))


def test_a_folder_stays_approved_however_many_come_after_it(store: Store, tmp_path: Path) -> None:
    folders = [tmp_path / f"Game{n}" for n in range(70)]
    for folder in folders:
        folder.mkdir()
        engine_projects.approve(store, folder)
    engine_projects.require_approved(store, str(folders[0]))
    assert len(engine_projects.approved(store)) == 70


def test_two_daemons_that_bring_folders_at_the_same_time_lose_none(store: Store, tmp_path: Path) -> None:
    for name in ("a", "b"):
        for n in range(60):
            (tmp_path / f"{name}{n}").mkdir()
    script = """if True:
        import sys
        from pathlib import Path
        from core_daemon import engine_projects
        from core_daemon.store import Store
        store = Store(Path(sys.argv[1]))
        for n in range(60):
            engine_projects.approve(store, sys.argv[2] + str(n))"""
    both = [subprocess.Popen([sys.executable, "-c", script, str(store.root), str(tmp_path / name)], cwd=CODE, stderr=subprocess.PIPE) for name in ("a", "b")]
    assert [(p.communicate()[1].decode(errors="replace"), p.returncode) for p in both] == [("", 0)] * 2
    assert len(engine_projects.approved(store)) == 120


def test_other_folders_links_and_missing_paths_stay_refused(store: Store, tmp_path: Path) -> None:
    project, other = tmp_path / "MyGame", tmp_path / "Secrets"
    project.mkdir()
    other.mkdir()
    engine_projects.approve(store, project)
    link_folder(project / "escape", other)
    for bad in (other, project / "escape", tmp_path, tmp_path / "MyGameEvil", project / "nope", "/", str(Path.home())):
        with pytest.raises(Problem):
            engine_projects.require_approved(store, str(bad))
    engine_projects.approve(store, tmp_path / "does_not_exist")  # ignored, not remembered
    assert engine_projects.approved(store) == [project.resolve()]


def test_mcp_publish_refuses_an_unapproved_folder_before_doing_anything(store: Store, tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(publish, "publish", lambda *a, **k: calls.append((a, k)) or {"ok": True})
    monkeypatch.setattr(publish, "deliveries", lambda *a, **k: calls.append((a, k)) or {"updatable": []})
    project = tmp_path / "MyGame"
    project.mkdir()

    mcp = create_compact_mcp(store)

    def compact(**args):
        res = asyncio.run(mcp.call_tool("assets", args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)

    out = compact(action="publish", asset_id="a1", target="unity", project_path=str(project), open_engine=True)
    assert not out["ok"] and "PROJECT_NOT_APPROVED" in json.dumps(out) and calls == []

    # A refusal must say the folder is not an engine project folder, and must not have published anything.
    out = compact(action="publish", asset_id="a1", target="unity", project_path=str(project))
    assert not out["ok"] and "not an engine project folder" in json.dumps(out) and calls == []
    # Nor is what was delivered there told.
    out = compact(action="deliveries", asset_id="a1", target="unity", project_path=str(project))
    assert not out["ok"] and "PROJECT_NOT_APPROVED" in json.dumps(out) and calls == []

    engine_projects.approve(store, project)
    out = compact(action="publish", asset_id="a1", target="unity", project_path=str(project), open_engine=True)
    assert out["ok"] and calls and calls[0][1] == {"open_engine": True, "replaces": None}
    assert compact(action="publish", asset_id="a1", target="unity", project_path=str(project))["ok"]
    assert len(calls) == 2
    # Without a path the app's own export folder is used, as before.
    assert compact(action="publish", asset_id="a1", target="unity")["ok"]
    assert len(calls) == 3
    assert compact(action="publish", asset_id="a2", target="unity", project_path=str(project), replaces="a1")["ok"]
    assert calls[3][1]["replaces"] == "a1"
    assert compact(action="deliveries", asset_id="a2", target="unity", project_path=str(project))["data"] == {"updatable": []}
    assert calls[4][0][1:] == ("a2", "unity", str(project))


def test_the_app_remembers_lists_and_forgets_the_folders_it_publishes_to(store: Store, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(publish, "publish", lambda *a, **k: {"ok": True})
    client = TestClient(create_app(store, "test-token"), headers={"Authorization": "Bearer test-token"})
    first, second = tmp_path / "A", tmp_path / "B"
    for folder in (first, second):
        folder.mkdir()
        assert client.post("/assets/a1/publish/godot", json={"projectPath": str(folder)}).status_code == 200
        time.sleep(0.02)

    def folders() -> list[dict]:
        listed = client.get("/production/agent-model/engine-folders").json()
        assert listed["ok"] is True
        return listed["folders"]

    def remove(path: Path) -> bool:
        done = client.post("/production/agent-model/engine-folders/remove", json={"path": str(path)}).json()
        assert done["folders"] == folders()
        return done["removed"]

    rows = folders()
    assert [r["path"] for r in rows] == [str(second.resolve()), str(first.resolve())]
    assert rows[0]["lastUsed"] > rows[1]["lastUsed"] > 0
    # An MCP publish into a folder counts as using it.
    engine_projects.require_approved(store, str(first))
    assert folders()[0]["path"] == str(first.resolve())

    assert [remove(first.resolve()), remove(first.resolve())] == [True, False]
    with pytest.raises(Problem) as err:
        engine_projects.require_approved(store, str(first))
    assert err.value.code == "PROJECT_NOT_APPROVED"
    # A folder that is no longer on disk can still be taken off the list.
    second.rmdir()
    assert [r["path"] for r in folders()] == [str(second.resolve())]
    assert remove(second.resolve()) is True and folders() == []
