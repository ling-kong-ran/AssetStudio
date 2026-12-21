from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import (
    assemblies,
    frame_notes,
    projects,
    reference_jobs,
    scenes,
    sfx_engine,
    single_asset,
    single_review,
    ui_vector,
)
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.production import ProductionJobManager
from core_daemon.store import Store


def _minimal_glb(marker: str = "a") -> bytes:
    """Minimal valid glTF 2.0 binary with distinct JSON marker so each call has a unique sha256."""
    doc = {"asset": {"version": "2.0", "generator": f"test-{marker}"}, "scenes": [{"nodes": []}], "nodes": []}
    raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw)) % 4
    chunk = raw + b" " * pad
    total = 12 + 8 + len(chunk)
    return struct.pack("<4sIII4s", b"glTF", 2, total, len(chunk), b"JSON") + chunk


def _minimal_wav(freq: float = 440.0) -> bytes:
    import io
    import math
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        samples = bytearray()
        for i in range(2205):
            val = int(12000 * math.sin(2 * math.pi * freq * i / 22050))
            samples.extend(struct.pack("<h", val))
        wf.writeframes(bytes(samples))
    return buf.getvalue()


def _minimal_png(path: Path, color=(200, 80, 60, 255)) -> Path:
    im = Image.new("RGBA", (160, 160), color)
    im.save(path, format="PNG")
    return path


def _make_client(tmp_path: Path):
    token = "test-projects-token-1234567890abcdef"
    store = Store(tmp_path)
    app = create_app(store, token)
    return store, TestClient(app), {"Authorization": f"Bearer {token}"}


def test_default_project_no_migration_and_locale(tmp_path: Path):
    store = Store(tmp_path)
    # Pre-existing asset written directly into SQLite before projects tables even exist.
    with store.write() as db:
        db.execute(
            "INSERT INTO assets(id,name,sha256,size,source,createdAt,category,tags) VALUES(?,?,?,?,?,?,?,?)",
            ("glb-legacy001", "legacy.glb", "legacy001", 100, "local", time.time(), "scene_prop", "[]"),
        )

    app = create_app(store, "token-1234567890abcdef1234567890")
    client = TestClient(app)
    auth = {"Authorization": "Bearer token-1234567890abcdef1234567890", "X-Studio-Locale": "en"}

    res = client.get("/projects", headers=auth)
    assert res.status_code == 200
    body = res.json()
    assert len(body["projects"]) == 1
    default_proj = body["projects"][0]
    assert default_proj["isDefault"] is True
    assert default_proj["active"] is True
    assert default_proj["name"] == "Default project"
    assert default_proj["counts"]["asset"] == 1
    assert default_proj["counts"]["total"] == 1

    assets_res = client.get("/assets", headers=auth).json()["assets"]
    assert len(assets_res) == 1
    assert assets_res[0]["id"] == "glb-legacy001"
    assert assets_res[0]["projectId"] == default_proj["id"]


def test_create_and_list_all_kinds_across_projects(tmp_path: Path):
    import base64

    store, client, auth = _make_client(tmp_path)
    proj_a = client.get("/projects", headers=auth).json()["projects"][0]["id"]
    proj_b = client.post("/projects", headers=auth, json={"name": "Game B"}).json()["project"]["id"]

    hdr_a = {**auth, "X-Studio-Project": proj_a}
    hdr_b = {**auth, "X-Studio-Project": proj_b}
    hdr_all = {**auth, "X-Studio-Project": "all"}

    # 1. asset (model + motion + vfx)
    with projects.use_project(proj_a):
        a_asset = store.import_bytes(_minimal_glb("model-a"), "hero_a.glb", source="local", category="scene_prop")
        a_audio = sfx_engine.import_sfx(store, wav_base64=base64.b64encode(_minimal_wav(440)).decode(), name="boom_a")
        a_scene = scenes.save_scene(store, name="Scene A", scene={"name": "Scene A", "actors": [], "items": [], "audioClips": []})
        a_ui = ui_vector.create_project(store, name="HUD A", template_id="combat_hud", theme_id="tactical_slate")["document"]["projectId"]
        a_asm = assemblies.save_assembly(store, name="Hero Rig A", rig_asset_id=a_asset["id"])
        a_note = frame_notes.create_note(store, frame=10, comment="Note A", scope="scene")
        png_a = _minimal_png(tmp_path / "concept_a.png")
        a_sa = single_asset.create(store, {"reference": str(png_a), "views": "off"}, name="Concept A")
        # reference_job created directly
        ref_b64 = base64.b64encode(png_a.read_bytes()).decode()
        r3d_dir = store.root / "reference3d_jobs" / "r3d_aaaaaaaaaaaa"
        r3d_dir.mkdir(parents=True, exist_ok=True)
        (r3d_dir / "job.json").write_text(json.dumps({"id": "r3d_aaaaaaaaaaaa", "name": "Ref A", "stage": "done", "createdAt": time.time()}))
        projects.record_item(store, "reference_job", "r3d_aaaaaaaaaaaa")
        # model_job created directly
        am_dir = store.root / "agent_model_jobs" / "am_aaaaaaaaaaaa"
        am_dir.mkdir(parents=True, exist_ok=True)
        (am_dir / "job.json").write_text(json.dumps({"id": "am_aaaaaaaaaaaa", "name": "Model Job A", "stage": "done", "createdAt": time.time()}))
        projects.record_item(store, "model_job", "am_aaaaaaaaaaaa")

    with projects.use_project(proj_b):
        b_asset = store.import_bytes(_minimal_glb("model-b"), "hero_b.glb", source="local", category="scene_prop")
        b_audio = sfx_engine.import_sfx(store, wav_base64=base64.b64encode(_minimal_wav(660)).decode(), name="boom_b")
        b_scene = scenes.save_scene(store, name="Scene B", scene={"name": "Scene B", "actors": [], "items": [], "audioClips": []})
        b_ui = ui_vector.create_project(store, name="HUD B", template_id="combat_hud", theme_id="tactical_slate")["document"]["projectId"]
        b_asm = assemblies.save_assembly(store, name="Hero Rig B", rig_asset_id=b_asset["id"])
        b_note = frame_notes.create_note(store, frame=20, comment="Note B", scope="scene")
        png_b = _minimal_png(tmp_path / "concept_b.png", (60, 120, 220, 255))
        b_sa = single_asset.create(store, {"reference": str(png_b), "views": "off"}, name="Concept B")
        r3d_dir_b = store.root / "reference3d_jobs" / "r3d_bbbbbbbbbbbb"
        r3d_dir_b.mkdir(parents=True, exist_ok=True)
        (r3d_dir_b / "job.json").write_text(json.dumps({"id": "r3d_bbbbbbbbbbbb", "name": "Ref B", "stage": "done", "createdAt": time.time()}))
        projects.record_item(store, "reference_job", "r3d_bbbbbbbbbbbb")
        am_dir_b = store.root / "agent_model_jobs" / "am_bbbbbbbbbbbb"
        am_dir_b.mkdir(parents=True, exist_ok=True)
        (am_dir_b / "job.json").write_text(json.dumps({"id": "am_bbbbbbbbbbbb", "name": "Model Job B", "stage": "done", "createdAt": time.time()}))
        projects.record_item(store, "model_job", "am_bbbbbbbbbbbb")

    _ = ref_b64

    # Verify list filtering in A, B, and all (via header AND ?project=all)
    assert [x["id"] for x in client.get("/assets", headers=hdr_a).json()["assets"]] == [a_asset["id"]]
    assert [x["id"] for x in client.get("/assets", headers=hdr_b).json()["assets"]] == [b_asset["id"]]
    assert {x["id"] for x in client.get("/assets", headers=hdr_all).json()["assets"]} == {a_asset["id"], b_asset["id"]}
    assert {x["id"] for x in client.get("/assets?project=all", headers=hdr_a).json()["assets"]} == {a_asset["id"], b_asset["id"]}

    assert [x["id"] for x in client.get("/audio", headers=hdr_a).json()["audio"]] == [a_audio["id"]]
    assert [x["id"] for x in client.get("/audio", headers=hdr_b).json()["audio"]] == [b_audio["id"]]
    assert {x["id"] for x in client.get("/audio?project=all", headers=hdr_a).json()["audio"]} == {a_audio["id"], b_audio["id"]}

    assert [x["id"] for x in client.get("/scenes", headers=hdr_a).json()["scenes"]] == [a_scene["id"]]
    assert [x["id"] for x in client.get("/scenes", headers=hdr_b).json()["scenes"]] == [b_scene["id"]]
    assert {x["id"] for x in client.get("/scenes", headers=hdr_all).json()["scenes"]} == {a_scene["id"], b_scene["id"]}

    ui_a = client.get("/ui/projects", headers=hdr_a).json()["projects"]
    ui_b = client.get("/ui/projects", headers=hdr_b).json()["projects"]
    ui_all = client.get("/ui/projects?project=all", headers=hdr_a).json()["projects"]
    assert a_ui in [x["projectId"] for x in ui_a] and b_ui not in [x["projectId"] for x in ui_a]
    assert [x["projectId"] for x in ui_b] == [b_ui]
    assert ui_b[0]["studioProjectId"] == proj_b
    assert {a_ui, b_ui}.issubset({x["projectId"] for x in ui_all})

    assert [x["id"] for x in client.get("/production/assemblies", headers=hdr_a).json()["assemblies"]] == [a_asm["id"]]
    assert [x["id"] for x in client.get("/production/assemblies", headers=hdr_b).json()["assemblies"]] == [b_asm["id"]]
    assert {x["id"] for x in client.get("/production/assemblies?project=all", headers=hdr_a).json()["assemblies"]} == {a_asm["id"], b_asm["id"]}

    assert [x["id"] for x in client.get("/notes", headers=hdr_a).json()["notes"]] == [a_note["id"]]
    assert [x["id"] for x in client.get("/notes", headers=hdr_b).json()["notes"]] == [b_note["id"]]
    assert {x["id"] for x in client.get("/notes", headers=hdr_all).json()["notes"]} == {a_note["id"], b_note["id"]}

    assert [x["id"] for x in client.get("/mcp/concepts", headers=hdr_a).json()["jobs"]] == [a_sa["id"]]
    assert [x["id"] for x in client.get("/mcp/concepts", headers=hdr_b).json()["jobs"]] == [b_sa["id"]]
    assert {x["id"] for x in client.get("/mcp/concepts?project=all", headers=hdr_a).json()["jobs"]} == {a_sa["id"], b_sa["id"]}

    assert [x["id"] for x in client.get("/production/reference3d/jobs", headers=hdr_a).json()["jobs"]] == ["r3d_aaaaaaaaaaaa"]
    assert [x["id"] for x in client.get("/production/reference3d/jobs", headers=hdr_b).json()["jobs"]] == ["r3d_bbbbbbbbbbbb"]
    assert {x["id"] for x in client.get("/production/reference3d/jobs", headers=hdr_all).json()["jobs"]} == {"r3d_aaaaaaaaaaaa", "r3d_bbbbbbbbbbbb"}

    am_a = {x["id"] for x in client.get("/production/agent-model/jobs", headers=hdr_a).json()["jobs"]}
    am_b = {x["id"] for x in client.get("/production/agent-model/jobs", headers=hdr_b).json()["jobs"]}
    assert "am_aaaaaaaaaaaa" in am_a and a_sa["id"] in am_a
    assert "am_bbbbbbbbbbbb" not in am_a and b_sa["id"] not in am_a
    assert "am_bbbbbbbbbbbb" in am_b and b_sa["id"] in am_b
    assert "am_aaaaaaaaaaaa" not in am_b

    # Reading / opening by id is NEVER restricted across projects
    assert client.get(f"/assets/{a_asset['id']}/file", headers=hdr_b).status_code == 200
    assert client.get(f"/audio/{a_audio['id']}/file", headers=hdr_b).status_code == 200
    assert client.get(f"/scenes/{a_scene['id']}", headers=hdr_b).status_code == 200
    assert client.get(f"/ui/state?projectId={a_ui}", headers=hdr_b).json()["document"]["projectId"] == a_ui


def test_header_vs_stored_active_project(tmp_path: Path):
    store, client, auth = _make_client(tmp_path)
    proj_a = client.get("/projects", headers=auth).json()["projects"][0]["id"]
    proj_b = client.post("/projects", headers=auth, json={"name": "Second"}).json()["project"]["id"]

    # Create asset in A, activate B as stored active project
    with projects.use_project(proj_a):
        a_asset = store.import_bytes(_minimal_glb("only-a"), "a.glb")
    assert client.post(f"/projects/{proj_b}/activate", headers=auth).status_code == 200

    # Without header -> stored active project (B) applies -> empty
    assert client.get("/assets", headers=auth).json()["assets"] == []
    # With header -> overrides stored active project -> sees A
    assert [x["id"] for x in client.get("/assets", headers={**auth, "X-Studio-Project": proj_a}).json()["assets"]] == [a_asset["id"]]
    # Stored active project is still B
    assert projects.get_active_project_id(store) == proj_b


def test_background_job_started_under_a_lands_in_a_after_switch_to_b(tmp_path: Path):
    store = Store(tmp_path)
    proj_a = projects.get_default_project_id(store)
    proj_b = projects.create_project(store, name="Project B")["id"]

    started = threading.Event()
    proceed = threading.Event()
    manager = ProductionJobManager(store)
    try:
        with projects.use_project(proj_a):
            def _job():
                started.set()
                proceed.wait(timeout=5.0)
                return store.import_bytes(_minimal_glb("async-a"), "from_a.glb", source="local")

            job_id = manager.submit("test_model", _job)

        assert started.wait(timeout=5.0)
        # Switch active project to B BEFORE the job creates its asset
        projects.set_active_project(store, proj_b)
        assert projects.get_active_project_id(store) == proj_b
        proceed.set()

        # Wait for job completion
        deadline = time.time() + 5.0
        status = None
        while time.time() < deadline:
            status = manager.get_status(job_id)
            if status and status["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert status and status["status"] == "succeeded"
        created_id = status["asset"]["id"]

        # Must land in A, NOT B!
        assert [x["id"] for x in store.list_assets(project=proj_a)] == [created_id]
        assert store.list_assets(project=proj_b) == []
    finally:
        manager._stop_event.set()


def test_move_items_delete_with_and_without_move_to_and_archive(tmp_path: Path):
    store, client, auth = _make_client(tmp_path)
    proj_default = client.get("/projects", headers=auth).json()["projects"][0]["id"]
    proj_b = client.post("/projects", headers=auth, json={"name": "Game B"}).json()["project"]["id"]
    proj_c = client.post("/projects", headers=auth, json={"name": "Game C"}).json()["project"]["id"]

    # Create two assets in default project
    a1 = store.import_bytes(_minimal_glb("m1"), "m1.glb")["id"]
    a2 = store.import_bytes(_minimal_glb("m2"), "m2.glb")["id"]

    # Move both at once to B
    mv = client.post(f"/projects/{proj_b}/items", headers=auth, json={"kind": "asset", "ids": [a1, a2]})
    assert mv.status_code == 200 and mv.json()["count"] == 2
    assert store.list_assets(project=proj_default) == []
    assert {x["id"] for x in store.list_assets(project=proj_b)} == {a1, a2}

    # Cannot delete default project
    del_def = client.delete(f"/projects/{proj_default}", headers=auth)
    assert del_def.status_code == 400 and del_def.json()["code"] == "DEFAULT_PROJECT_PROTECTED"

    # Cannot delete non-empty B without moveTo
    del_b_fail = client.delete(f"/projects/{proj_b}", headers=auth)
    assert del_b_fail.status_code == 409 and del_b_fail.json()["code"] == "PROJECT_NOT_EMPTY"

    # Delete empty C without moveTo succeeds
    del_c = client.delete(f"/projects/{proj_c}", headers=auth)
    assert del_c.status_code == 200 and del_c.json()["deleted"] == proj_c

    # Archive B: leaves includeArchived=false, items stay, cannot activate while archived
    assert client.post(f"/projects/{proj_b}/activate", headers=auth).status_code == 200
    arch = client.post(f"/projects/{proj_b}/archive", headers=auth)
    assert arch.status_code == 200
    assert arch.json()["project"]["archived"] is True
    assert arch.json()["activeProjectId"] == proj_default
    visible_ids = [p["id"] for p in client.get("/projects?includeArchived=false", headers=auth).json()["projects"]]
    assert proj_b not in visible_ids
    assert client.post(f"/projects/{proj_b}/activate", headers=auth).status_code == 409
    assert {x["id"] for x in store.list_assets(project=proj_b)} == {a1, a2}

    # Restore B
    rest = client.post(f"/projects/{proj_b}/restore", headers=auth)
    assert rest.status_code == 200 and rest.json()["project"]["archived"] is False

    # Delete non-empty B with moveTo=proj_default moves items back
    del_b = client.delete(f"/projects/{proj_b}?moveTo={proj_default}", headers=auth)
    assert del_b.status_code == 200 and del_b.json()["movedTo"] == proj_default
    assert {x["id"] for x in store.list_assets(project=proj_default)} == {a1, a2}


def test_mcp_listing_default_and_all_and_studio_info_overview(tmp_path: Path):
    store = Store(tmp_path)
    proj_a = projects.get_default_project_id(store)
    projects.update_project(store, proj_a, name="Chrono Blade", settings={"brief": "Stylized cel-shaded RPG", "targetEngine": "godot", "platform": "pc_console"})
    proj_b = projects.create_project(store, name="Mecha Drift", settings={"brief": "Hard-surface sci-fi"})["id"]

    with projects.use_project(proj_a):
        a_id = store.import_bytes(_minimal_glb("mcp-a"), "sword_a.glb")["id"]
    with projects.use_project(proj_b):
        b_id = store.import_bytes(_minimal_glb("mcp-b"), "mech_b.glb")["id"]

    server = create_compact_mcp(store)

    async def _run():
        # studio_info overview names active project, brief, and lists projects
        _, ov_raw = await server.call_tool("studio_info", {"action": "overview"})
        ov = ov_raw["result"] if isinstance(ov_raw, dict) and "result" in ov_raw else ov_raw
        data = ov["data"]
        assert data["activeProject"]["id"] == proj_a
        assert data["activeProject"]["name"] == "Chrono Blade"
        assert data["activeProject"]["brief"] == "Stylized cel-shaded RPG"
        assert {p["id"] for p in data["projects"]} == {proj_a, proj_b}

        # assets(action="list") returns only active project's items by default
        _, list_a_raw = await server.call_tool("assets", {"action": "list"})
        list_a = list_a_raw["result"] if isinstance(list_a_raw, dict) and "result" in list_a_raw else list_a_raw
        assert [x["id"] for x in list_a["data"]["items"]] == [a_id]

        # assets(action="list", project="all") returns both
        _, list_all_raw = await server.call_tool("assets", {"action": "list", "project": "all"})
        list_all = list_all_raw["result"] if isinstance(list_all_raw, dict) and "result" in list_all_raw else list_all_raw
        assert {x["id"] for x in list_all["data"]["items"]} == {a_id, b_id}

        # Switching active project to B changes default MCP listing
        projects.set_active_project(store, proj_b)
        _, list_b_raw = await server.call_tool("assets", {"action": "list"})
        list_b = list_b_raw["result"] if isinstance(list_b_raw, dict) and "result" in list_b_raw else list_b_raw
        assert [x["id"] for x in list_b["data"]["items"]] == [b_id]

    asyncio.run(_run())


def test_project_asset_classification_uses_glb_structure_not_filename(tmp_path: Path):
    """Uncategorized assets classify from GLB contents (animations vs meshes), never from filenames."""
    from core_daemon.motion_edit import _dump_glb, _GLBDocument

    store = Store(tmp_path)
    # 1. Static mesh named like a motion clip -> still classified as "model".
    mesh_doc = _GLBDocument(
        {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Mesh", "mesh": 0}],
            "meshes": [{"name": "Mesh", "primitives": [{"attributes": {}}]}],
        },
        b"",
        True,
        [],
    )
    a_mesh = store.import_bytes(_dump_glb(mesh_doc), "walk_cycle_motion_clip.glb")
    assert a_mesh["category"] == "uncategorized"
    assert projects._classify_asset({"id": a_mesh["id"], "source": "local", "category": "uncategorized", "sha256": a_mesh["sha256"]}, store) == "model"

    # 2. Pure animation GLB (no meshes) named like a statue -> classified as "motion".
    anim_doc = _GLBDocument(
        {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Hips"}],
            "animations": [{"name": "Clip", "channels": [], "samplers": []}],
        },
        b"",
        True,
        [],
    )
    a_anim = store.import_bytes(_dump_glb(anim_doc), "stone_statue_prop.glb")
    assert a_anim["category"] == "uncategorized"
    assert projects._classify_asset({"id": a_anim["id"], "source": "local", "category": "uncategorized", "sha256": a_anim["sha256"]}, store) == "motion"
