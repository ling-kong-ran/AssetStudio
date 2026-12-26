"""Everything the user makes belongs to one project; lists show the current project's, and opening by id reaches them all."""
from __future__ import annotations

import asyncio
import io
import json
import struct
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scene_fixtures import scene

from core_daemon import assemblies, frame_notes, projects, scenes, single_asset, ui_vector
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.production import ProductionJobManager
from core_daemon.sound_design import library as sounds
from core_daemon.store import Store
from core_daemon.workflow.records import Records

TOKEN = "test-projects-token-1234567890abcdef"


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path)


@pytest.fixture()
def client(store: Store) -> TestClient:
    return TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"})


def _glb(marker: str, **content) -> bytes:
    """A small glTF binary; `marker` makes its bytes, and so its asset id, its own."""
    doc = {"asset": {"version": "2.0", "generator": f"test-{marker}"}, "scenes": [{"nodes": []}], "nodes": [], **content}
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(raw), len(raw), b"JSON") + raw


def _wav(level: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 22050, 0, "NONE", ""))
        out.writeframes(struct.pack("<hh", level, -level) * 1000)
    return buf.getvalue()


def _fill(store: Store, project: str, name: str) -> dict[str, str]:
    """One item of every kind in `project`: the id of each by kind."""
    n = len(name)
    with projects.use_project(project):
        asset = store.import_bytes(_glb(name), f"{name}.glb", source="local", category="scene_prop")["id"]
        picture = store.root / f"{name}.png"
        Image.new("RGBA", (160, 160), (20 * n, 80, 60, 255)).save(picture)
        jobs = {}
        for kind, folder, prefix in (("reference_job", "reference3d_jobs", "r3d"), ("model_job", "agent_model_jobs", "am")):
            jobs[kind] = f"{prefix}_{n:012x}"
            record = store.root / folder / jobs[kind] / "job.json"
            record.parent.mkdir(parents=True)
            record.write_text(json.dumps({"id": jobs[kind], "name": name, "stage": "done", "createdAt": time.time()}), encoding="utf-8")
            projects.record_item(store, kind, jobs[kind])
        return {
            **jobs,
            "asset": asset,
            "audio": sounds.add_file(store, data=_wav(1000 * n), name=name, category="sfx")["id"],
            "scene": scenes.save_scene(store, name=name, scene=scene())["id"],
            "ui": ui_vector.create_project(store, name=name, width=640, height=360)["document"]["projectId"],
            "assembly": assemblies.save_assembly(store, name=name, rig_asset_id=asset)["id"],
            "note": frame_notes.create_note(store, frame=n, comment=name, scope="scene")["id"],
            "concept": single_asset.create(store, {"reference": str(picture)}, name=name)["id"],
        }


def test_default_project_no_migration_and_locale(store: Store, client: TestClient):
    # An asset written before there were projects.
    with store.write() as db:
        db.execute(
            "INSERT INTO assets(id,name,sha256,size,source,createdAt,category,tags) VALUES(?,?,?,?,?,?,?,?)",
            ("glb-legacy001", "legacy.glb", "legacy001", 100, "local", time.time(), "scene_prop", "[]"),
        )
    default, = client.get("/projects", headers={"X-Studio-Locale": "en"}).json()["projects"]
    assert default["isDefault"] is True and default["active"] is True and default["name"] == "Default project"
    assert default["counts"]["asset"] == 1 and default["counts"]["total"] == 1
    asset, = client.get("/assets").json()["assets"]
    assert (asset["id"], asset["projectId"]) == ("glb-legacy001", default["id"])


def test_every_kind_is_listed_by_project_and_opened_from_any(store: Store, client: TestClient):
    first = client.get("/projects").json()["projects"][0]["id"]
    second = client.post("/projects", json={"name": "Game B"}).json()["project"]["id"]
    items = {first: _fill(store, first, "Hero"), second: _fill(store, second, "Mecha")}

    def ids(url: str, field: str, key: str, project: str) -> set[str]:
        by_header = [row[key] for row in client.get(url, headers={"X-Studio-Project": project}).json()[field]]
        by_query = [row[key] for row in client.get(f"{url}?project={project}", headers={"X-Studio-Project": first}).json()[field]]
        assert by_header == by_query and len(by_header) == len(set(by_header)), url
        return set(by_header)

    for url, field, key, kinds in (
        ("/assets", "assets", "id", ["asset"]),
        ("/production/sfx/library", "items", "id", ["audio"]),
        ("/scenes", "scenes", "id", ["scene"]),
        ("/ui/projects", "projects", "projectId", ["ui"]),
        ("/production/assemblies", "assemblies", "id", ["assembly"]),
        ("/notes", "notes", "id", ["note"]),
        ("/mcp/concepts", "jobs", "id", ["concept"]),
        ("/production/agent-model/jobs", "jobs", "id", ["model_job", "concept"]),
    ):
        for project, made in items.items():
            assert ids(url, field, key, project) == {made[kind] for kind in kinds}, (url, project)
        assert ids(url, field, key, "all") == {made[kind] for made in items.values() for kind in kinds}, url

    *_, belongs = projects.item_project_map(store, "reference_job")
    assert belongs == {made["reference_job"]: project for project, made in items.items()}

    from_second = {"X-Studio-Project": second}
    row, = client.get("/ui/projects", headers=from_second).json()["projects"]
    assert row["studioProjectId"] == second
    made = items[first]
    for url in (f"/assets/{made['asset']}/file", f"/production/sfx/file/{made['audio']}", f"/scenes/{made['scene']}"):
        assert client.get(url, headers=from_second).status_code == 200, url
    assert client.get(f"/ui/state?projectId={made['ui']}", headers=from_second).json()["document"]["projectId"] == made["ui"]


def test_the_project_of_a_request_wins_over_the_active_one_over_http_and_mcp(store: Store, client: TestClient):
    first = projects.get_default_project_id(store)
    projects.update_project(store, first, name="Chrono Blade", settings={"brief": "Stylized cel-shaded RPG", "targetEngine": "godot"})
    second = projects.create_project(store, name="Mecha Drift", settings={"brief": "Hard-surface sci-fi"})["id"]
    made = {}
    for project in (first, second):
        with projects.use_project(project):
            made[project] = store.import_bytes(_glb(project), "a.glb")["id"]
    server = create_compact_mcp(store)

    def mcp(tool: str, **args) -> dict:
        res = asyncio.run(server.call_tool(tool, args))
        return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)["data"]

    overview = mcp("studio_info", action="overview")
    active = overview["activeProject"]
    assert (active["id"], active["name"], active["brief"]) == (first, "Chrono Blade", "Stylized cel-shaded RPG")
    assert {p["id"] for p in overview["projects"]} == {first, second}

    assert client.post(f"/projects/{second}/activate").status_code == 200
    assert [x["id"] for x in client.get("/assets").json()["assets"]] == [made[second]]
    assert [x["id"] for x in client.get("/assets", headers={"X-Studio-Project": first}).json()["assets"]] == [made[first]]
    assert projects.get_active_project_id(store) == second
    assert [x["id"] for x in mcp("assets", action="list")["items"]] == [made[second]]
    assert {x["id"] for x in mcp("assets", action="list", project="all")["items"]} == set(made.values())


def test_background_job_started_under_a_lands_in_a_after_switch_to_b(store: Store):
    first = projects.get_default_project_id(store)
    second = projects.create_project(store, name="Project B")["id"]
    started, proceed = threading.Event(), threading.Event()

    def job() -> dict:
        started.set()
        proceed.wait(timeout=5.0)
        return store.import_bytes(_glb("async"), "from_a.glb", source="local")

    manager = ProductionJobManager(store)
    try:
        with projects.use_project(first):
            job_id = manager.submit("test_model", job)
        assert started.wait(timeout=5.0)
        projects.set_active_project(store, second)
        proceed.set()
        deadline = time.monotonic() + 5.0
        while (status := manager.get_status(job_id))["status"] not in ("succeeded", "failed") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert status["status"] == "succeeded"
        assert [x["id"] for x in store.list_assets(project=first)] == [status["asset"]["id"]]
        assert store.list_assets(project=second) == []
    finally:
        manager._stop_event.set()


def test_move_items_delete_with_and_without_move_to_and_archive(store: Store, client: TestClient):
    default = client.get("/projects").json()["projects"][0]["id"]
    game, empty = (client.post("/projects", json={"name": name}).json()["project"]["id"] for name in ("Game B", "Game C"))
    made = {store.import_bytes(_glb(name), f"{name}.glb")["id"] for name in ("m1", "m2")}

    def held(project: str) -> set[str]:
        return {x["id"] for x in store.list_assets(project=project)}

    moved = client.post(f"/projects/{game}/items", json={"kind": "asset", "ids": sorted(made)})
    assert moved.status_code == 200 and moved.json()["count"] == 2
    assert (held(default), held(game)) == (set(), made)

    refused = client.delete(f"/projects/{default}")
    assert (refused.status_code, refused.json()["code"]) == (400, "DEFAULT_PROJECT_PROTECTED")
    refused = client.delete(f"/projects/{game}")
    assert (refused.status_code, refused.json()["code"]) == (409, "PROJECT_NOT_EMPTY")
    assert client.delete(f"/projects/{empty}").json()["deleted"] == empty

    client.patch(f"/projects/{game}", json={"settings": {"brief": "A quiet harbour", "platform": "mobile"}})
    changed = client.patch(f"/projects/{game}", json={"name": "Game D", "settings": {"platform": "pc"}}).json()["project"]
    assert changed["name"] == "Game D" and changed["settings"] == {"brief": "A quiet harbour", "targetEngine": "", "platform": "pc"}
    assert client.patch(f"/projects/{game}", json={"title": "x"}).status_code == 422

    # An archived project keeps its items, is not listed with the others and cannot be made active.
    assert client.post(f"/projects/{game}/activate").status_code == 200
    archived = client.post(f"/projects/{game}/archive").json()
    assert archived["project"]["archived"] is True and archived["activeProjectId"] == default
    assert game not in [p["id"] for p in client.get("/projects?includeArchived=false").json()["projects"]]
    assert client.post(f"/projects/{game}/activate").status_code == 409
    assert held(game) == made
    assert client.post(f"/projects/{game}/restore").json()["project"]["archived"] is False

    assert client.delete(f"/projects/{game}?moveTo={default}").json()["movedTo"] == default
    assert held(default) == made


def test_the_runs_of_a_deleted_project_stay_listed(store: Store, client: TestClient):
    """They are nothing a project has to be emptied of, so nothing says that they are there."""
    default = client.get("/projects").json()["projects"][0]["id"]
    receiver, moved, dropped, kept = (client.post("/projects", json={"name": n}).json()["project"]["id"] for n in "ABCD")
    records = Records(store)
    for number, project in enumerate((moved, dropped, kept)):
        for ident, parent in ((f"r{number}", None), (f"r{number}-part", f"r{number}")):
            records.create_run(run_id=ident, root_run_id=f"r{number}", parent_run_id=parent, project_id=project, domain="vfx", graph="main",
                               workflow_id="vfx.standard", workflow_version=1, title=ident, status="completed", policy={}, input={})
    client.delete(f"/projects/{moved}?moveTo={receiver}")
    assert client.post(f"/projects/{receiver}/activate").status_code == 200
    client.delete(f"/projects/{dropped}")

    def listed(project: str) -> set[str]:
        return {run["id"] for run in client.get("/workflow/runs", headers={"X-Studio-Project": project}).json()["runs"]}

    assert (listed(receiver), listed(kept), listed(default)) == ({"r0", "r1"}, {"r2"}, set())
    assert {run["project_id"] for run in records.children("r0")} == {receiver}


@pytest.mark.parametrize("name, content, kind", [
    ("walk_cycle_motion_clip.glb", {"nodes": [{"name": "Mesh", "mesh": 0}], "meshes": [{"primitives": [{"attributes": {}}]}]}, "model"),
    ("stone_statue_prop.glb", {"nodes": [{"name": "Hips"}], "animations": [{"name": "Clip", "channels": [], "samplers": []}]}, "motion"),
])
def test_an_uncategorised_asset_is_told_by_its_contents_not_its_file_name(store: Store, name: str, content: dict, kind: str):
    asset = store.import_bytes(_glb(name, **content), name)
    assert asset["category"] == "uncategorized"
    row = {"id": asset["id"], "source": "local", "category": "uncategorized", "sha256": asset["sha256"]}
    assert projects._classify_asset(row, store) == kind
