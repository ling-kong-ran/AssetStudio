"""Tests for library location pointer precedence, Store.resolve() after move, and storage API."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PIL import Image
import pytest

from links import link_folder
from core_daemon import (
    agent_cli,
    agent_model_jobs,
    component_build,
    component_sheets,
    editors,
    publish,
    reference_jobs,
    single_asset,
    single_review,
    storage,
)
from core_daemon.store import Store, default_root, file_digest, record_previous_root
from tests.backend.glb_fixture import sample_glb as make_glb


def _move_library(src: Path, dst: Path) -> Store:
    shutil.move(str(src), str(dst))
    record_previous_root(dst, src)
    return Store(dst)


def _save_png(path: Path, color: tuple[int, int, int, int] = (180, 120, 80, 255), size: tuple[int, int] = (64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, color).save(path)
    return path


def test_default_root_precedence_and_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_dir = tmp_path / "config"
    ptr_lib = tmp_path / "pointed-library"
    env_lib = tmp_path / "env-library"
    cfg_dir.mkdir()
    monkeypatch.setenv("ASSET_STUDIO_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("ASSET_STUDIO_DATA_DIR", raising=False)

    # Neither env nor pointer -> refuses with a message naming both.
    with pytest.raises(RuntimeError) as exc_info:
        default_root()
    msg = str(exc_info.value)
    assert "ASSET_STUDIO_DATA_DIR" in msg
    assert "library.json" in msg

    # CLI without --data-dir also refuses cleanly.
    env = {k: v for k, v in os.environ.items() if k != "ASSET_STUDIO_DATA_DIR"}
    env["ASSET_STUDIO_CONFIG_DIR"] = str(cfg_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "core_daemon", "serve"],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode != 0
    assert "ASSET_STUDIO_DATA_DIR" in proc.stderr

    # Pointer file works when ASSET_STUDIO_DATA_DIR is absent.
    (cfg_dir / "library.json").write_text(json.dumps({"path": str(ptr_lib)}), encoding="utf-8")
    assert default_root() == ptr_lib

    # ASSET_STUDIO_DATA_DIR takes priority over pointer file.
    monkeypatch.setenv("ASSET_STUDIO_DATA_DIR", str(env_lib))
    assert default_root() == env_lib


def test_resolve_leaves_external_paths_untouched(tmp_path: Path):
    root_a = tmp_path / "libA"
    root_b = tmp_path / "libB"
    Store(root_a)
    store_b = _move_library(root_a, root_b)

    external = tmp_path / "external_game_project" / "model.glb"
    assert store_b.resolve(external) == external
    # Sibling directory sharing a string prefix must not match.
    sibling = tmp_path / "libA_other" / "foo.glb"
    assert store_b.resolve(sibling) == sibling
    # Inside previous root maps cleanly.
    inside = root_a / "exports" / "game_assets" / "abc" / "model.glb"
    assert store_b.resolve(inside) == root_b / "exports" / "game_assets" / "abc" / "model.glb"


def test_single_asset_download_and_idempotent_deliver_survive_move(tmp_path: Path):
    root_a = tmp_path / "sa_a"
    root_b = tmp_path / "sa_b"
    store_a = Store(root_a)

    job_id = "sa_" + "a" * 20
    job_dir = store_a.exports / "single_assets" / job_id
    job_dir.mkdir(parents=True)
    concept_png = _save_png(job_dir / "concept.png", (120, 160, 210, 255))
    game_dir = store_a.exports / "game_assets" / "pkg1"
    (game_dir / "game").mkdir(parents=True)
    lod0 = game_dir / "game" / "lod0.glb"
    lod0.write_bytes(make_glb())
    bundle = game_dir / "godot.zip"
    bundle.write_bytes(b"PK\x03\x04fakezip")
    sha = file_digest(lod0)
    review_payload = {"body": "matches concept cleanly"}
    state = {
        "id": job_id,
        "stage": "completed",
        "createdAt": time.time() - 10,
        "finishedAt": time.time(),
        "timeBudget": 900,
        "maxPreviews": 6,
        "usage": {},
        "turnaround": {"status": "ready"},
        "sourceSha256": file_digest(concept_png),
        "selectedRevision": 1,
        "review": review_payload,
        "revisions": [],
        "delivery": {
            "path": str(lod0),
            "bundlePath": str(bundle),
            "lods": [{"level": 0, "sha256": sha}],
        },
    }
    (job_dir / "job.json").write_text(json.dumps(state), encoding="utf-8")

    store_b = _move_library(root_a, root_b)

    # 1. Downloading model.glb and godot.zip through single_review.media() works after move.
    glb_path, glb_mime = single_review.media(store_b, job_id, "model.glb", 0)
    assert glb_path == (root_b / "exports" / "game_assets" / "pkg1" / "game" / "lod0.glb").resolve()
    assert glb_mime == "model/gltf-binary"
    zip_path, _ = single_review.media(store_b, job_id, "godot.zip", 0)
    assert zip_path == (root_b / "exports" / "game_assets" / "pkg1" / "godot.zip").resolve()

    # 2. Idempotent asset_deliver verifies delivered file digest at the new root.
    out = single_asset.run(store_b, "asset_deliver", job_id, {"revision": 1, "review": review_payload})
    assert out["stage"] == "completed"


def test_component_manifest_verify_and_review_survive_move(tmp_path: Path):
    root_a = tmp_path / "cs_a"
    root_b = tmp_path / "cs_b"
    store_a = Store(root_a)

    cs_id = "cs_" + "1" * 20
    folder = store_a.exports / "component_views" / cs_id
    part_dir = folder / "parts" / "body"
    source_png = _save_png(folder / "source.png", (90, 140, 200, 255))
    sheet_png = _save_png(part_dir / "sheet.png", (180, 90, 60, 255))
    iso_png = _save_png(part_dir / "isolation.png", (120, 190, 80, 255))

    source_sha = file_digest(source_png)
    sheet_sha = file_digest(sheet_png)
    iso_sha = file_digest(iso_png)
    sig = component_sheets._sign_provenance(store_a, source_sha, sheet_sha, "channel_redraw", "test-model")

    item = {
        "id": "body",
        "label": "Main body",
        "source": "channel_redraw",
        "sheetPath": str(sheet_png),
        "sheetSha256": sheet_sha,
        "isolationPath": str(iso_png),
        "details": ["rim"],
        "sizeYUp": [1.0, 1.0, 1.0],
        "centerYUp": [0.0, 0.5, 0.0],
        "check": {"requiresRegeneration": False, "geometryCeiling": 95},
        "generation": {
            "model": "test-model",
            "seed": 42,
            "sourceSha256": source_sha,
            "sheetSha256": sheet_sha,
            "isolationSha256": iso_sha,
            "signature": sig,
        },
        "views": {v: {"source": "channel_redraw"} for v in component_sheets.VIEWS},
        "review": {
            "accept": True,
            "sheet_sha256": sheet_sha,
            "views": {v: "ok" for v in component_sheets.VIEWS},
            "details": ["verified rim"],
        },
    }
    manifest = {
        "id": cs_id,
        "workflow": component_sheets.WORKFLOW,
        "inputKind": "concept",
        "stage": "review",
        "count": 1,
        "sourcePath": str(source_png),
        "sourceSha256": source_sha,
        "manifestPath": str(folder / "manifest.json"),
        "components": [item],
        "errors": [],
        "specs": [],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    store_b = _move_library(root_a, root_b)

    # verify_origin, reviewed_inputs, and _review all succeed on the moved manifest!
    data, _masks = component_build.reviewed_inputs(store_b, cs_id)
    assert data["components"][0]["sheetPath"] == str(root_b / "exports" / "component_views" / cs_id / "parts" / "body" / "sheet.png")
    component_sheets._review(root_b / "exports" / "component_views" / cs_id, manifest, store=store_b)
    assert (root_b / "exports" / "component_views" / cs_id / "review.html").is_file()


def test_reference_concept_approve_survives_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root_a = tmp_path / "r3d_a"
    root_b = tmp_path / "r3d_b"
    store_a = Store(root_a)

    job_id = "r3d_" + "b" * 12
    jd = store_a.root / "reference3d_jobs" / job_id
    src_img = _save_png(jd / "concept_source.png", (100, 100, 200, 255))
    front = _save_png(jd / "front.png", (200, 100, 100, 255))
    right = _save_png(jd / "right.png", (100, 200, 100, 255))
    top = _save_png(jd / "top.png", (200, 200, 100, 255))
    sheet = _save_png(jd / "sheet.png", (150, 150, 150, 255))
    job = {
        "id": job_id,
        "name": "crate",
        "kind": "concept",
        "stage": "review",
        "method": "local",
        "createdAt": time.time(),
        "sourcePath": str(src_img),
        "referenceFile": sheet.name,
        "referencePath": str(sheet),
        "viewPaths": {"front": str(front), "right": str(right), "top": str(top)},
        "params": {"targetLength": 1.0, "method": "local"},
    }
    (jd / "job.json").write_text(json.dumps(job), encoding="utf-8")

    store_b = _move_library(root_a, root_b)

    seen_views: dict[str, str] = {}

    def fake_reconstruct(_store, *, name, target_length, views, concept, edited_views=None, material_plan=None):
        seen_views.update(views)
        for vpath in views.values():
            assert Path(vpath).is_file()
        glb = _store.root / "objects" / "dummy.glb"
        glb.write_bytes(make_glb())
        return {
            "asset": {"id": "glb-fake"},
            "path": glb,
            "stats": {"triangles": 100},
            "warnings": [],
            "audit": {},
            "parts": [],
        }

    from core_daemon import local_reconstruction
    monkeypatch.setattr(local_reconstruction, "reconstruct", fake_reconstruct)

    replacement_img = Image.new("RGBA", (64, 64), (255, 0, 128, 255))
    res = reference_jobs.approve_concept(store_b, job_id, {"front": replacement_img}, run_async=False)
    assert res["stage"] == "completed"
    assert str(root_b) in seen_views["right"]
    assert str(root_b) in seen_views["top"]


def test_publish_delivered_file_and_receipt_reuse_survive_move(tmp_path: Path):
    root_a = tmp_path / "pub_a"
    root_b = tmp_path / "pub_b"
    store_a = Store(root_a)

    # Create a delivered .blend inside library A and import an asset referencing it in operation.files.
    deliv_dir = store_a.root / "deliverables" / "crate_001"
    deliv_dir.mkdir(parents=True)
    blend_file = deliv_dir / "crate.blend"
    blend_file.write_bytes(b"BLENDER-fake-delivered-file")

    staged = store_a.stage / "crate.glb"
    staged.write_bytes(make_glb())
    asset = store_a.add_staged(
        staged,
        "crate.glb",
        "local",
        operation={
            "kind": "deliver",
            "deliverablesDir": str(deliv_dir),
            "files": [{"engine": "generic", "format": "blend", "path": str(blend_file)}],
        },
    )

    # Publish once in library A (using default internal exports/blender dir, open_engine=False).
    first = publish.publish(store_a, asset["id"], "blender", open_engine=False)
    assert first["reused"] is False
    assert first["source"] == "deliver"
    assert Path(first["path"]).is_file()

    # Move library A -> B.
    store_b = _move_library(root_a, root_b)

    # 1. _delivered_file_for_target resolves the moved deliverables .blend file.
    model_b = store_b.asset(asset["id"])
    resolved_blend = publish._delivered_file_for_target(store_b.operation(model_b["id"]), "blender", store=store_b)
    assert resolved_blend == root_b / "deliverables" / "crate_001" / "crate.blend"

    # 2. Re-publishing to default internal exports/blender reuses the previous receipt transparently!
    second = publish.publish(store_b, asset["id"], "blender", open_engine=False)
    assert second["reused"] is True
    assert Path(second["path"]).is_relative_to(root_b)
    assert Path(second["path"]).is_file()

    # 3. Publishing to a brand-new external folder uses the moved delivered file without Blender.
    ext_proj = tmp_path / "external_blender_proj"
    ext_proj.mkdir()
    third = publish.publish(store_b, asset["id"], "blender", project_path=str(ext_proj), open_engine=False)
    assert third["reused"] is False
    assert third["source"] == "deliver"
    assert Path(third["path"]).parent == ext_proj.resolve()


def test_agent_turn_retry_and_managed_editor_survive_move(tmp_path: Path):
    root_a = tmp_path / "turn_a"
    root_b = tmp_path / "turn_b"
    store_a = Store(root_a)

    snap, _ev = agent_cli.create_live_turn(
        "refine chair",
        store=store_a,
        scope="model_3d",
        cli="claude",
        retry_spec={"assetId": "glb-1", "instruction": "refine chair"},
        allocate_work_dir=True,
    )
    tid = snap["id"]
    work_a = root_a / "agent_turns" / tid / "work"
    (work_a / "draft.py").write_text("# draft", encoding="utf-8")
    agent_cli.finish_live_turn(tid, status="failed", error="interrupted", cleanup_work_on_success=False)

    # Also save a managed Blender path and an external Godot path in editors.json.
    managed_blender = root_a / "editors" / "blender" / "5.2.0" / "blender"
    managed_blender.parent.mkdir(parents=True)
    managed_blender.write_text("#!/bin/sh\necho Blender 5.2.0\n", encoding="utf-8")
    managed_blender.chmod(0o755)
    ext_godot = tmp_path / "external_godot" / "godot"
    ext_godot.parent.mkdir(parents=True)
    ext_godot.write_text("#!/bin/sh\necho 4.4.stable\n", encoding="utf-8")
    ext_godot.chmod(0o755)
    (root_a / "editors.json").write_text(
        json.dumps({"blender": str(managed_blender), "godot": str(ext_godot)}),
        encoding="utf-8",
    )

    # Also queue a provider command with an internal imagePath.
    ref_img_a = root_a / "captures" / "ref.png"
    _save_png(ref_img_a)
    store_a.submit("cmd-prov-1", {"type": "provider.automate", "provider": "tripo", "imagePath": str(ref_img_a)})

    # Clear in-memory turn cache to simulate daemon restart after library move.
    with agent_cli._LIVE_TURNS_LOCK:
        agent_cli._LIVE_TURNS.pop(tid, None)

    store_b = _move_library(root_a, root_b)

    # 1. Agent turn resolves workDir under root B and preserves hasContext + reopen_live_turn_for_retry.
    loaded = agent_cli.get_live_turn(tid, store=store_b)
    assert loaded is not None
    assert loaded["hasContext"] is True
    _reopened, raw_ctx, _cancel = agent_cli.reopen_live_turn_for_retry(store_b, tid)
    assert Path(raw_ctx["workDir"]) == root_b / "agent_turns" / tid / "work"
    assert (Path(raw_ctx["workDir"]) / "draft.py").is_file()
    agent_cli.finish_live_turn(tid, status="cancelled", cleanup_work_on_success=False)

    # 2. Managed editor resolves under root B; external editor is untouched!
    saved_eds = editors.load_saved_editors(store_b)
    assert Path(saved_eds["blender"]) == root_b / "editors" / "blender" / "5.2.0" / "blender"
    assert Path(saved_eds["godot"]) == ext_godot
    assert editors.is_managed_path(saved_eds["blender"], store_b) is True
    assert editors.is_managed_path(saved_eds["godot"], store_b) is False

    # 3. Queued provider command resolves imagePath under root B.
    claimed = store_b.claim("worker-1", consumer="provider")
    assert claimed is not None
    assert Path(claimed["command"]["imagePath"]) == root_b / "captures" / "ref.png"


def test_revision_report_and_storage_http_endpoints_survive_move(tmp_path: Path):
    from fastapi.testclient import TestClient
    from core_daemon.api import create_app

    root_a = tmp_path / "rev_a"
    root_b = tmp_path / "rev_b"
    store_a = Store(root_a)

    # Create a build_game_asset revision pointing to report.json under root A.
    ga_dir = store_a.exports / "game_assets" / "ga_1"
    (ga_dir / "game").mkdir(parents=True)
    lod0 = ga_dir / "game" / "lod0.glb"
    lod0.write_bytes(make_glb())
    master = ga_dir / "master.glb"
    master.write_bytes(make_glb())
    report_path = ga_dir / "report.json"
    report_path.write_text(
        json.dumps({"componentSetId": "cs_" + "2" * 20, "lods": [{"sha256": file_digest(lod0)}], "master": {"sha256": file_digest(master)}, "components": [], "componentModels": []}),
        encoding="utf-8",
    )
    staged = store_a.stage / "ga.glb"
    staged.write_bytes(make_glb())
    asset = store_a.add_staged(
        staged,
        "ga.glb",
        "local",
        operation={
            "kind": "build_game_asset",
            "componentSetId": "cs_" + "2" * 20,
            "report": str(report_path),
            "reportSha256": file_digest(report_path),
            "masterSha256": file_digest(master),
        },
    )

    store_b = _move_library(root_a, root_b)

    # Resolving operation["report"] points inside store_b's exports/game_assets/ and matches digest.
    op = store_b.history(asset["id"])[0]["operation"]
    resolved_report = store_b.resolve(op["report"]).resolve()
    assert resolved_report.parent.parent == (store_b.exports / "game_assets").resolve()
    assert file_digest(resolved_report) == op["reportSha256"]

    # Exercise /storage/info, /storage/tasks, /storage/clear-cache HTTP endpoints.
    token = "t" * 32
    app = create_app(store_b, token)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"}
    r_info = client.get("/storage/info", headers=headers)
    assert r_info.status_code == 200
    body = r_info.json()
    assert Path(body["path"]) == root_b.resolve()
    assert str(root_a.resolve()) in body["previousRoots"]
    r_tasks = client.get("/storage/tasks", headers=headers)
    assert r_tasks.status_code == 200
    assert r_tasks.json()["activeTasks"] == []
    r_clear = client.post("/storage/clear-cache", headers=headers)
    assert r_clear.status_code == 200
    assert r_clear.json()["ok"] is True


def test_storage_usage_active_tasks_and_safe_cache_cleanup(tmp_path: Path):
    store = Store(tmp_path / "lib_storage")

    # Populate real assets, exports, presets, managed editor, and safe caches.
    staged = store.stage / "temp_upload.glb"
    staged.write_bytes(make_glb())
    asset = store.add_staged(staged, "cube.glb", "local")
    # Leave an orphaned temp file in staging
    (store.stage / "orphan.tmp").write_bytes(b"x" * 2000)
    (store.exports / "blender").mkdir(parents=True, exist_ok=True)
    (store.exports / "blender" / "cube.blend").write_bytes(b"b" * 3000)
    (store.root / "presets" / "blobs").mkdir(parents=True, exist_ok=True)
    (store.root / "presets" / "blobs" / "p1.bin").write_bytes(b"p" * 4000)
    (store.root / "editors" / "blender" / "5.2").mkdir(parents=True, exist_ok=True)
    (store.root / "editors" / "blender" / "5.2" / "blender").write_bytes(b"e" * 5000)

    # Safe caches
    for rel, size in (
        ("production/mannequin_cache/v5_a.glb", 1100),
        ("browser_captures/tripo-1.png", 1200),
        ("ui_captures/ui-1.png", 1300),
        ("drop_previews/d1_preview.glb", 1400),
        ("editors/.downloads/blender.zip.part", 1500),
        ("editors/.staging/tmp/file.bin", 1600),
    ):
        p = store.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"c" * size)

    info = storage.storage_info(store)
    by_id = {c["id"]: c["bytes"] for c in info["consumers"]}
    assert by_id["assets"] >= asset["size"]
    assert by_id["exports"] == 3000
    assert by_id["presets"] == 4000
    assert by_id["editors"] == 5000
    assert by_id["caches"] == 2000 + 1100 + 1200 + 1300 + 1400 + 1500 + 1600

    # With a queued provider command, activeTasks reports it and staging is skipped during cache clear.
    store.submit("prov-busy-1", {"type": "provider.automate", "provider": "tripo"})
    busy_tasks = storage.list_active_tasks(store)
    assert any(t["kind"] == "provider_command" and t["id"] == "prov-busy-1" for t in busy_tasks)

    res_busy = storage.clear_caches(store)
    assert "staging" in res_busy["skipped"]
    assert (store.stage / "orphan.tmp").is_file()
    assert not (store.root / "production" / "mannequin_cache" / "v5_a.glb").exists()
    assert not (store.root / "browser_captures" / "tripo-1.png").exists()

    # Withdraw the command so no tasks remain; now staging is cleared too.
    store.withdraw("prov-busy-1", "done")
    res_idle = storage.clear_caches(store)
    assert "staging" in res_idle["cleared"]
    assert not (store.stage / "orphan.tmp").exists()
    # Prove nothing referenced was lost!
    assert store.asset_path(asset["id"]).is_file()
    assert (store.exports / "blender" / "cube.blend").is_file()
    assert (store.root / "presets" / "blobs" / "p1.bin").is_file()
    assert (store.root / "editors" / "blender" / "5.2" / "blender").is_file()


def test_clearing_caches_never_follows_a_link_out_of_the_library(tmp_path: Path):
    store = Store(tmp_path / "lib")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_bytes(b"n" * 5000)
    # One cache folder is itself a link, one holds a link beside a real file, one a link further down.
    link_folder(store.root / "ui_captures", outside)
    held = store.root / "browser_captures"
    held.mkdir(parents=True, exist_ok=True)
    (held / "shot.png").write_bytes(b"s" * 700)
    link_folder(held / "elsewhere", outside)
    deep = store.root / "drop_previews" / "d1"
    deep.mkdir(parents=True)
    (deep / "p.glb").write_bytes(b"p" * 300)
    link_folder(deep / "elsewhere", outside)

    caches = next(c for c in storage.storage_info(store)["consumers"] if c["id"] == "caches")
    assert caches["bytes"] == 1000  # what a link leads to is not ours
    res = storage.clear_caches(store)
    assert (outside / "notes.txt").read_bytes() == b"n" * 5000
    assert res["freedBytes"] == 1000 and list(held.iterdir()) == [] and not deep.exists()
    # The one that was left alone is said so, not reported as cleared.
    assert res["ok"] is False and len(res["errors"]) == 1 and "ui_captures" in res["errors"][0]
    assert "ui_captures" not in res["cleared"] and {"browser_captures", "drop_previews"} <= set(res["cleared"])
