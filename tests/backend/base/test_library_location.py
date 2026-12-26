"""Where the library is found, what still works after the user moved it, and what the storage page reports and clears."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from links import link_folder
from core_daemon import (
    component_build, component_sheets, editors, live_turns, local_reconstruction, publish, reference_jobs, single_asset,
    single_review, storage,
)
from core_daemon.api import create_app
from core_daemon.store import Store, default_root, file_digest, read_pointer, record_previous_root
from tests.backend.helpers.glb_fixture import sample_glb as make_glb


@pytest.fixture()
def old(tmp_path: Path) -> Store:
    """The library before it is moved."""
    return Store(tmp_path / "old")


def _move(old: Store) -> Store:
    new = old.root.with_name("new")
    shutil.move(str(old.root), str(new))
    record_previous_root(new, old.root)
    return Store(new)


def _save_png(path: Path, color: tuple[int, int, int, int] = (180, 120, 80, 255)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (64, 64), color).save(path)
    return path


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _add_glb(store: Store, name: str, operation: dict | None = None) -> dict:
    return store.add_staged(_write(store.stage / name, make_glb()), name, "local", operation=operation)


def test_the_library_is_the_configured_folder_or_the_recorded_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    monkeypatch.setenv("ASSET_STUDIO_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("ASSET_STUDIO_DATA_DIR", raising=False)

    # Neither is set: refused with a message naming both, on the command line as well.
    with pytest.raises(RuntimeError, match="ASSET_STUDIO_DATA_DIR") as refused:
        default_root()
    assert "library.json" in str(refused.value)
    proc = subprocess.run([sys.executable, "-m", "core_daemon", "serve"], env=dict(os.environ), capture_output=True, text=True, timeout=90)
    assert proc.returncode != 0 and "ASSET_STUDIO_DATA_DIR" in proc.stderr

    (cfg_dir / "library.json").write_text(json.dumps({"path": str(tmp_path / "pointed")}), encoding="utf-8")
    assert default_root() == tmp_path / "pointed"
    monkeypatch.setenv("ASSET_STUDIO_DATA_DIR", str(tmp_path / "env"))
    assert default_root() == tmp_path / "env"


def test_a_damaged_location_record_is_an_error_not_an_empty_library(tmp_path: Path):
    _write(tmp_path / "config" / "library.json", b"{corrupt")
    with pytest.raises(RuntimeError, match="unreadable"):
        read_pointer(tmp_path / "config")
    record = _write(tmp_path / "lib" / "library.json", b"{corrupt")
    with pytest.raises(ValueError):
        record_previous_root(record.parent, tmp_path / "old")
    with pytest.raises(ValueError):
        Store(record.parent)
    assert record.read_bytes() == b"{corrupt"


def test_only_paths_inside_the_old_library_follow_the_move(old: Store, tmp_path: Path):
    new = _move(old)
    assert new.resolve(old.root / "exports" / "abc" / "model.glb") == new.root / "exports" / "abc" / "model.glb"
    for outside in (tmp_path / "game_project" / "model.glb", tmp_path / "old_other" / "foo.glb"):  # the second shares the prefix
        assert new.resolve(outside) == outside


def test_single_asset_download_and_idempotent_deliver_survive_move(old: Store):
    job_id = "sa_" + "a" * 20
    job_dir = old.exports / "single_assets" / job_id
    concept = _save_png(job_dir / "concept.png")
    package = old.exports / "game_assets" / "pkg1"
    lod0 = _write(package / "game" / "lod0.glb", make_glb())
    bundle = _write(package / "godot.zip", b"PK\x03\x04fakezip")
    review = {"body": "matches concept cleanly"}
    (job_dir / "job.json").write_text(json.dumps({
        "id": job_id, "stage": "completed", "createdAt": time.time() - 10, "finishedAt": time.time(),
        "timeBudget": 900, "maxPreviews": 6, "usage": {}, "turnaround": {"status": "ready"},
        "sourceSha256": file_digest(concept), "selectedRevision": 1, "review": review, "revisions": [],
        "delivery": {"path": str(lod0), "bundlePath": str(bundle), "lods": [{"level": 0, "sha256": file_digest(lod0)}]},
    }), encoding="utf-8")

    new = _move(old)
    moved = (new.exports / "game_assets" / "pkg1").resolve()
    assert single_review.media(new, job_id, "model.glb", 0) == (moved / "game" / "lod0.glb", "model/gltf-binary")
    assert single_review.media(new, job_id, "godot.zip", 0)[0] == moved / "godot.zip"
    assert single_asset.run(new, "asset_deliver", job_id, {"revision": 1, "review": review})["stage"] == "completed"


def test_component_manifest_verify_and_review_survive_move(old: Store):
    cs_id = "cs_" + "1" * 20
    folder = old.exports / "component_views" / cs_id
    source = _save_png(folder / "source.png", (90, 140, 200, 255))
    sheet = _save_png(folder / "parts" / "body" / "sheet.png", (180, 90, 60, 255))
    isolation = _save_png(folder / "parts" / "body" / "isolation.png", (120, 190, 80, 255))
    source_sha, sheet_sha = file_digest(source), file_digest(sheet)
    manifest = {
        "id": cs_id, "workflow": component_sheets.WORKFLOW, "inputKind": "concept", "stage": "review", "count": 1,
        "sourcePath": str(source), "sourceSha256": source_sha, "manifestPath": str(folder / "manifest.json"), "errors": [], "specs": [],
        "components": [{
            "id": "body", "label": "Main body", "source": "channel_redraw", "details": ["rim"],
            "sheetPath": str(sheet), "sheetSha256": sheet_sha, "isolationPath": str(isolation),
            "sizeYUp": [1.0, 1.0, 1.0], "centerYUp": [0.0, 0.5, 0.0],
            "check": {"requiresRegeneration": False, "geometryCeiling": 95},
            "generation": {
                "model": "test-model", "seed": 42, "sourceSha256": source_sha, "sheetSha256": sheet_sha, "isolationSha256": file_digest(isolation),
                "signature": component_sheets._sign_provenance(old, source_sha, sheet_sha, "channel_redraw", "test-model"),
            },
            "views": {v: {"source": "channel_redraw"} for v in component_sheets.VIEWS},
            "review": {"accept": True, "sheet_sha256": sheet_sha, "views": {v: "ok" for v in component_sheets.VIEWS}, "details": ["verified rim"]},
        }],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    new = _move(old)
    moved = new.exports / "component_views" / cs_id
    data, _masks = component_build.reviewed_inputs(new, cs_id)
    assert data["components"][0]["sheetPath"] == str(moved / "parts" / "body" / "sheet.png")
    component_sheets._review(moved, manifest, store=new)
    assert (moved / "review.html").is_file()


def test_reference_concept_approve_survives_move(old: Store, monkeypatch: pytest.MonkeyPatch):
    job_id = "r3d_" + "b" * 12
    folder = old.root / "reference3d_jobs" / job_id
    pictures = {name: str(_save_png(folder / f"{name}.png")) for name in ("concept_source", "sheet", "front", "right", "top")}
    (folder / "job.json").write_text(json.dumps({
        "id": job_id, "name": "crate", "stage": "review", "createdAt": time.time(),
        "sourcePath": pictures["concept_source"], "referencePath": pictures["sheet"],
        "viewPaths": {view: pictures[view] for view in ("front", "right", "top")}, "params": {"targetLength": 1.0},
    }), encoding="utf-8")
    new = _move(old)
    seen: dict[str, str] = {}

    def fake_reconstruct(store, *, views, **_options):
        seen.update(views)
        assert all(Path(view).is_file() for view in views.values())
        glb = _write(store.root / "objects" / "dummy.glb", make_glb())
        return {"asset": {"id": "glb-fake"}, "path": glb, "stats": {"triangles": 100}, "warnings": [], "audit": {}, "parts": []}

    monkeypatch.setattr(local_reconstruction, "reconstruct", fake_reconstruct)
    replacement = Image.new("RGBA", (64, 64), (255, 0, 128, 255))
    assert reference_jobs.approve_concept(new, job_id, {"front": replacement}, run_async=False)["stage"] == "completed"
    assert str(new.root) in seen["right"] and str(new.root) in seen["top"]


def test_publish_delivered_file_and_receipt_reuse_survive_move(old: Store, tmp_path: Path):
    blend = _write(old.root / "deliverables" / "crate_001" / "crate.blend", b"BLENDER-fake-delivered-file")
    asset = _add_glb(old, "crate.glb", {
        "kind": "deliver", "deliverablesDir": str(blend.parent), "files": [{"engine": "generic", "format": "blend", "path": str(blend)}]})
    first = publish.publish(old, asset["id"], "blender", open_engine=False)
    assert (first["reused"], first["source"]) == (False, "deliver") and Path(first["path"]).is_file()

    new = _move(old)
    delivered = publish._delivered_file_for_target(new.operation(asset["id"]), "blender", store=new)
    assert delivered == new.root / "deliverables" / "crate_001" / "crate.blend"
    again = publish.publish(new, asset["id"], "blender", open_engine=False)
    assert again["reused"] is True and Path(again["path"]).is_relative_to(new.root) and Path(again["path"]).is_file()
    # A folder outside the library gets the moved file, without Blender.
    project = tmp_path / "blender_project"
    project.mkdir()
    third = publish.publish(new, asset["id"], "blender", project_path=str(project), open_engine=False)
    assert (third["reused"], third["source"], Path(third["path"]).parent) == (False, "deliver", project.resolve())


def test_agent_turn_retry_survives_move(old: Store):
    snap, _ev = live_turns.create(
        "refine chair", store=old, scope="model_3d", cli="claude",
        retry_spec={"assetId": "glb-1", "instruction": "refine chair"}, allocate_work_dir=True)
    turn = snap["id"]
    (old.root / "agent_turns" / turn / "work" / "draft.py").write_text("# draft", encoding="utf-8")
    live_turns.finish(turn, status="failed", error="interrupted", cleanup_work_on_success=False)
    with live_turns._LOCK:
        live_turns._TURNS.pop(turn, None)  # the program was restarted

    new = _move(old)
    assert live_turns.get(turn, store=new)["hasContext"] is True
    _reopened, context, _cancel = live_turns.reopen(new, turn)
    assert Path(context["workDir"]) == new.root / "agent_turns" / turn / "work"
    assert (Path(context["workDir"]) / "draft.py").is_file()
    live_turns.finish(turn, status="cancelled", cleanup_work_on_success=False)


def test_saved_editors_and_reports_survive_move(old: Store, tmp_path: Path):
    managed = _write(old.root / "editors" / "blender" / "5.2.0" / "blender", b"")
    own = _write(tmp_path / "own_godot" / "godot", b"")
    (old.root / "editors.json").write_text(json.dumps({"blender": str(managed), "godot": str(own)}), encoding="utf-8")
    report = _write(old.exports / "game_assets" / "ga_1" / "report.json", b'{"components": []}')
    asset = _add_glb(old, "ga.glb", {"kind": "build_game_asset", "report": str(report), "reportSha256": file_digest(report)})

    new = _move(old)
    saved = editors.load_saved_editors(new)
    assert Path(saved["blender"]) == new.root / "editors" / "blender" / "5.2.0" / "blender" and Path(saved["godot"]) == own
    assert editors.is_managed_path(saved["blender"], new) and not editors.is_managed_path(saved["godot"], new)
    operation = new.history(asset["id"])[0]["operation"]
    moved_report = new.resolve(operation["report"])
    assert moved_report == new.exports / "game_assets" / "ga_1" / "report.json" and file_digest(moved_report) == operation["reportSha256"]


def test_the_storage_page_shows_the_library_and_clears_its_caches(old: Store):
    new = _move(old)
    token = "t" * 32
    client = TestClient(create_app(new, token), headers={"Authorization": f"Bearer {token}"})
    info = client.get("/storage/info").json()
    assert Path(info["path"]) == new.root.resolve() and str(old.root.resolve()) in info["previousRoots"]
    assert client.get("/storage/tasks").json()["activeTasks"] == []
    shot = _write(new.root / "ui_captures" / "ui-1.png", b"c" * 1300)
    cleared = client.post("/storage/clear-cache").json()
    assert cleared["ok"] is True and cleared["freedBytes"] == 1300 and not shot.exists()


def test_clearing_caches_keeps_what_is_used_and_waits_for_running_tasks(tmp_path: Path):
    store = Store(tmp_path / "lib")
    asset = _add_glb(store, "cube.glb")
    kept = {
        "exports": _write(store.exports / "blender" / "cube.blend", b"b" * 3000),
        "presets": _write(store.root / "presets" / "blobs" / "p1.bin", b"p" * 4000),
        "editors": _write(store.root / "editors" / "blender" / "5.2" / "blender", b"e" * 5000),
    }
    orphan = _write(store.stage / "orphan.tmp", b"x" * 2000)
    caches = [_write(store.root / name, b"c" * 1500) for name in (
        "production/mannequin_cache/v5_a.glb", "ui_captures/ui-1.png", "drop_previews/d1_preview.glb",
        "editors/.downloads/blender.zip.part", "editors/.staging/tmp/file.bin")]
    used = {row["id"]: row["bytes"] for row in storage.storage_info(store)["consumers"]}
    assert used["assets"] >= asset["size"] and used["caches"] == 2000 + 5 * 1500
    assert {kind: used[kind] for kind in kept} == {"exports": 3000, "presets": 4000, "editors": 5000}

    store.submit("prov-busy-1", {"type": "provider.browser", "provider": "tripo", "action": "look"}, provider=True)
    assert ("provider_command", "prov-busy-1") in [(task["kind"], task["id"]) for task in storage.list_active_tasks(store)]
    assert "staging" in storage.clear_caches(store)["skipped"]
    assert orphan.is_file() and not any(path.exists() for path in caches[:3])

    store.withdraw("prov-busy-1", "done")
    assert "staging" in storage.clear_caches(store)["cleared"]
    assert not orphan.exists() and not any(path.exists() for path in caches)
    assert store.asset_path(asset["id"]).is_file() and all(path.is_file() for path in kept.values())


def test_clearing_caches_never_follows_a_link_out_of_the_library(tmp_path: Path):
    store = Store(tmp_path / "lib")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_bytes(b"n" * 5000)
    # One cache folder is itself a link, one holds a link beside a real file, one a link further down.
    link_folder(store.root / "ui_captures", outside)
    held = store.root / "production" / "mannequin_cache"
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
    assert "ui_captures" not in res["cleared"] and {"production/mannequin_cache", "drop_previews"} <= set(res["cleared"])
