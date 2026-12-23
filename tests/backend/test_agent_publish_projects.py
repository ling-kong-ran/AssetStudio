"""An agent may publish only into engine project folders the user has chosen in the app."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from links import link_folder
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


def test_a_uproject_file_counts_for_its_folder(store: Store, tmp_path: Path) -> None:
    project = tmp_path / "Ue"
    project.mkdir()
    (project / "Game.uproject").write_text("{}", encoding="utf-8")
    engine_projects.approve(store, project / "Game.uproject")
    engine_projects.require_approved(store, str(project))
    engine_projects.require_approved(store, str(project / "Game.uproject"))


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


def test_the_ui_route_remembers_the_folder_it_publishes_to(store: Store, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(publish, "publish", lambda *a, **k: {"ok": True})
    project = tmp_path / "MyGame"
    project.mkdir()
    app = create_app(store, "test-token")
    client = TestClient(app)
    headers = {"Authorization": "Bearer test-token"}
    assert client.post("/assets/a1/publish/godot", json={"projectPath": str(project)}, headers=headers).status_code == 200
    assert engine_projects.approved(store) == [project.resolve()]


def test_entries_carry_the_last_use_and_removing_takes_effect_at_once(store: Store, tmp_path: Path) -> None:
    first, second = tmp_path / "A", tmp_path / "B"
    first.mkdir()
    second.mkdir()
    engine_projects.approve(store, first)
    time.sleep(0.02)
    engine_projects.approve(store, second)
    rows = engine_projects.entries(store)
    assert [r["path"] for r in rows] == [str(second.resolve()), str(first.resolve())]
    assert rows[0]["lastUsed"] > rows[1]["lastUsed"] > 0

    # An MCP publish into a folder counts as using it.
    time.sleep(0.02)
    engine_projects.require_approved(store, str(first))
    assert engine_projects.entries(store)[0]["path"] == str(first.resolve())

    assert engine_projects.remove(store, str(first.resolve())) is True
    assert engine_projects.remove(store, str(first.resolve())) is False
    with pytest.raises(Problem) as err:
        engine_projects.require_approved(store, str(first))
    assert err.value.code == "PROJECT_NOT_APPROVED"
    engine_projects.require_approved(store, str(second))

    # A folder that no longer exists on disk can still be removed from the list.
    gone = tmp_path / "Gone"
    gone.mkdir()
    engine_projects.approve(store, gone)
    gone.rmdir()
    assert str(gone.resolve()) in [r["path"] for r in engine_projects.entries(store)]
    assert engine_projects.remove(store, str(gone.resolve())) is True


def test_the_settings_routes_list_and_remove(store: Store, tmp_path: Path) -> None:
    project = tmp_path / "MyGame"
    project.mkdir()
    engine_projects.approve(store, project)
    client = TestClient(create_app(store, "test-token"))
    headers = {"Authorization": "Bearer test-token"}
    listed = client.get("/production/agent-model/engine-folders", headers=headers).json()
    assert listed["ok"] and [f["path"] for f in listed["folders"]] == [str(project.resolve())]
    assert listed["folders"][0]["lastUsed"] > 0
    miss = client.post("/production/agent-model/engine-folders/remove", json={"path": str(tmp_path / "nope")}, headers=headers).json()
    assert miss["removed"] is False and len(miss["folders"]) == 1
    done = client.post("/production/agent-model/engine-folders/remove", json={"path": str(project.resolve())}, headers=headers).json()
    assert done["removed"] is True and done["folders"] == []
    assert engine_projects.approved(store) == []
