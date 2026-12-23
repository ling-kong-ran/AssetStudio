"""One damaged local file: the list around it still opens, the user is told, and saving again works."""
from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core_daemon import (
    agent_cli,
    agent_model_jobs,
    ai_keys,
    commercial,
    concept_drafts,
    damaged_files,
    editor_updates,
    editors,
    engine_projects,
    providers,
    reference_jobs,
    remote_mcp,
    shared_files,
    single_review,
    skill_store,
    ui_vector,
)
from core_daemon.presets import store as preset_store
from core_daemon.api import create_app
from core_daemon.store import Problem, Store

TOKEN = "t" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN}


def _write(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _good_and_bad(store: Store, kind: str):
    """A readable and a damaged record of one list: (list function, id of the readable one, path of the damaged one)."""
    now = time.time()
    if kind == "concept drafts":
        root = store.root / "concept_drafts"
        _write(root / "cd_aaaaaaaaaaaaaaaa" / "draft.json", {
            "id": "cd_aaaaaaaaaaaaaaaa", "name": "crate", "state": "waiting", "createdAt": now, "updatedAt": now, "versions": []})
        return lambda: concept_drafts.list_drafts(store), "cd_aaaaaaaaaaaaaaaa", root / "cd_bbbbbbbbbbbbbbbb" / "draft.json"
    if kind == "reference jobs":
        root = store.root / "reference3d_jobs"
        _write(root / "r3d_aaaaaaaaaaaa" / "job.json", {
            "id": "r3d_aaaaaaaaaaaa", "name": "crate", "stage": "completed", "createdAt": now, "params": {}, "method": "local"})
        return lambda: reference_jobs.list_jobs(store), "r3d_aaaaaaaaaaaa", root / "r3d_bbbbbbbbbbbb" / "job.json"
    if kind == "agent turns":
        root = store.root / "agent_turns"
        _write(root / "turn_aaaaaaaaaaaa" / "turn.json", {
            "id": "turn_aaaaaaaaaaaa", "cli": "claude", "label": "Claude", "prompt": "a crate", "scope": "vfx", "status": "completed", "startedAt": now, "updatedAt": now, "finishedAt": now, "events": [],
            "reply": "", "toolLogs": [], "assetId": None, "createdNewAsset": False, "result": None, "error": None})
        return lambda: agent_cli.list_live_turns(store), "turn_aaaaaaaaaaaa", root / "turn_bbbbbbbbbbbb" / "turn.json"
    if kind == "single assets":
        root = store.exports / "single_assets"
        return lambda: single_review.recent(store), None, root / ("sa_" + "b" * 20) / "job.json"
    raise KeyError(kind)


@pytest.mark.parametrize("kind", ["concept drafts", "reference jobs", "agent turns", "single assets"])
@pytest.mark.parametrize("content", ["{broken json", "[]"])
def test_a_damaged_record_does_not_take_its_list_with_it(tmp_path, kind, content):
    store = Store(tmp_path)
    read, good, bad = _good_and_bad(store, kind)
    _write(bad, content)
    rows = read()
    rows = rows if isinstance(rows, list) else next(v for v in rows.values() if isinstance(v, list))
    assert [r["id"] for r in rows] == ([good] if good else [])
    damaged, = damaged_files.listed(store)
    assert damaged["path"] == str(bad) and damaged["detail"]
    # Deleting (or repairing) the file ends the notice.
    bad.unlink()
    assert damaged_files.listed(store) == []


def test_a_single_asset_record_with_missing_fields_is_skipped_and_reported(tmp_path):
    store = Store(tmp_path)
    key = "sa_" + "b" * 20
    bad = store.exports / "single_assets" / key / "job.json"
    _write(bad, {"id": key, "stage": "planning", "revisions": []})
    stopped = time.time() - agent_model_jobs.MCP_IDLE_TIMEOUT_SECONDS - 30
    os.utime(bad, (stopped, stopped))
    assert single_review.recent(store) == [] and agent_model_jobs.list_jobs(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(bad)]


def test_modelling_jobs_of_both_kinds_survive_a_damaged_one(tmp_path):
    store = Store(tmp_path)
    paths = [store.root / "agent_model_jobs" / "am_bbbbbbbbbbbb" / "job.json",
             store.exports / "single_assets" / ("sa_" + "b" * 20) / "job.json"]
    for path in paths:
        _write(path, "{broken")
    agent_model_jobs.list_jobs(store)
    assert {row["path"] for row in damaged_files.listed(store)} <= {str(p) for p in paths}
    assert str(paths[0]) in {row["path"] for row in damaged_files.listed(store)}


def test_the_sound_library_opens_around_a_record_it_cannot_read(tmp_path):
    import base64
    import io
    import wave

    from core_daemon import sfx_engine

    store = Store(tmp_path)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(44100)
        wav.writeframes(b"\x00\x10\x00\xf0" * 4410)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        ids = {name: client.post("/audio/import", json={"name": name, "wavBase64": base64.b64encode(buf.getvalue()).decode()}).json()["audio"]["id"]
               for name in ("door", "bell", "rain")}
        with store.write() as db:
            db.execute("UPDATE sfx_audio SET source='a_removed_engine' WHERE id=?", (ids["bell"],))
            db.execute("UPDATE sfx_audio SET layers_json='{broken' WHERE id=?", (ids["rain"],))
        library = client.get("/production/sfx/library").json()
        assert [row["name"] for row in library["items"]] == ["door"]
        assert {row["id"] for row in library["unreadable"]} == {ids["bell"], ids["rain"]}
        assert all(row["detail"] and row["name"] for row in library["unreadable"])
        assert [row["name"] for row in sfx_engine.list_audio(store)] == ["door"]
        # The user can get rid of them, and that ends the notice.
        for name in ("bell", "rain"):
            assert client.delete(f"/production/sfx/{ids[name]}").status_code == 200
        assert client.get("/production/sfx/library").json()["unreadable"] == []


def test_ui_projects_list_survives_a_damaged_project(tmp_path):
    store = Store(tmp_path)
    ui_vector.create_project(store, name="HUD", template_id="combat_hud", theme_id="tactical_slate")
    listed = ui_vector.list_projects(store)
    index = json.loads(ui_vector._index_path(store).read_text(encoding="utf-8"))
    index["order"].append("p-damaged")
    _write(ui_vector._index_path(store), index)
    _write(ui_vector._project_path(store, "p-damaged"), "{broken")
    again = ui_vector.list_projects(store)
    assert again["projects"] == listed["projects"] != []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(ui_vector._project_path(store, "p-damaged"))]


def test_a_damaged_job_record_does_not_stop_new_jobs_and_is_shown_to_the_user(tmp_path):
    store = Store(tmp_path)
    record = store.root / "production" / "jobs" / ("a" * 32 + ".json")
    _write(record, "{broken")
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        # The first request that needs the job manager reads every record.
        assert client.get("/production/jobs/" + "b" * 32).status_code == 404
        assert client.get("/production/jobs/" + "a" * 32).status_code == 500, "the damaged one itself says so"
        status = client.get("/production/status")
        assert status.status_code == 200, status.text
        assert [row["path"] for row in status.json()["damagedRecords"]] == [str(record)]


def _aside(path):
    return list(path.parent.glob(path.name + ".damaged-*"))


SETTINGS = {
    "agent": (lambda s: agent_cli._settings_path(s), lambda s: agent_cli.get_cli_settings(s),
              lambda s: agent_cli.save_cli_settings(s, timeout_minutes=30)["timeoutMinutes"] == 30),
    "remote access": (lambda s: remote_mcp.remote_config_path(s), lambda s: remote_mcp.load_remote_config(s),
                      lambda s: remote_mcp.update_remote_config(s, remote_enabled=True)["remoteEnabled"] is True),
    "editors": (lambda s: editors._config_path(s), lambda s: editors.load_saved_editors(s),
                lambda s: bool(editors.save_editor_override(s, "godot", None))),
    "skills": (lambda s: skill_store._settings_file(s), lambda s: skill_store.read_settings(s),
               lambda s: skill_store.update_settings(s, {"telemetryEnabled": True})["telemetryEnabled"] is True),
    "AI keys": (lambda s: ai_keys._keys_file(s), lambda s: ai_keys._read_raw(s),
                lambda s: bool(ai_keys.configure_ai_provider(s, "openai", api_key="sk-" + "a" * 40))),
    "Meshy key": (lambda s: providers._config_file(s), lambda s: providers._config(s),
                  lambda s: bool(providers.configure_provider(s, "meshy_api", None))),
    "editor versions": (lambda s: editor_updates._cache_path(s), lambda s: editor_updates.cached_latest(s),
                        lambda s: bool(editor_updates.check_latest(s, ["unreal"]))),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_damaged_settings_say_so_and_can_be_saved_again(tmp_path, name):
    store = Store(tmp_path)
    where, read, save = SETTINGS[name]
    path = where(store)
    _write(path, "{broken")
    with pytest.raises(Problem):
        read(store)
    assert path.read_text(encoding="utf-8") == "{broken", "reading never touches the file"
    assert save(store)
    kept, = _aside(path)
    assert kept.read_text(encoding="utf-8") == "{broken", "nothing of the user's is thrown away"
    assert str(kept) in {row["path"] for row in damaged_files.listed(store)}
    read(store)


def test_a_damaged_project_list_does_not_block_publishing(tmp_path):
    store = Store(tmp_path / "library")
    game = tmp_path / "game"
    game.mkdir()
    path = store.root / engine_projects._FILE
    _write(path, "{broken")
    engine_projects.approve(store, game)
    assert engine_projects.approved(store) == [game]
    assert len(_aside(path)) == 1


def test_a_damaged_account_cache_still_lets_the_user_sign_in(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_CLOUD_URL", raising=False)
    store = Store(tmp_path)
    from core_daemon import cloud_client

    _write(commercial._state_file(store), "{broken")
    _write(cloud_client._secret_file(store), "{broken")
    status = cloud_client.commercial_status(store)
    assert status["account"]["signedIn"] is False
    assert len(_aside(commercial._state_file(store))) == 1 and len(_aside(cloud_client._secret_file(store))) == 1


def test_a_damaged_preset_cache_is_fetched_again_instead_of_blocking_presets(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(preset_store, "_root", lambda: tmp_path)
    monkeypatch.setattr(preset_store, "_store", lambda: store)
    _write(tmp_path / "catalog.json", "{broken")
    assert preset_store._read("catalog.json", {}) == {}
    assert len(_aside(tmp_path / "catalog.json")) == 1


@pytest.mark.parametrize("name", SETTINGS)
def test_settings_in_use_elsewhere_are_not_taken_for_damaged(tmp_path, monkeypatch, name):
    """A virus scanner, or another thread replacing the file, keeps it from being opened for a moment or longer."""
    monkeypatch.setattr(shared_files, "WAITS", (0, 0, 0))
    store = Store(tmp_path)
    where, _, save = SETTINGS[name]
    save(store)
    path = where(store)
    if not path.is_file():
        _write(path, {})
    before, real, refusals = path.read_bytes(), type(path).read_text, []

    def busy(self, *a, **k):
        if self == path and len(refusals) < limit:
            refusals.append(self)
            raise PermissionError(13, "in use", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(type(path), "read_text", busy)
    limit = 99
    with pytest.raises(Problem):
        save(store)
    assert path.read_bytes() == before and _aside(path) == []
    refusals.clear()
    limit = 2
    assert save(store) and _aside(path) == []


@pytest.fixture()
def presets(tmp_path, monkeypatch):
    store = Store(tmp_path / "library")
    monkeypatch.setattr(preset_store, "_root", lambda: tmp_path)
    monkeypatch.setattr(preset_store, "_store", lambda: store)
    monkeypatch.setattr(preset_store, "_public_fetched", {})
    monkeypatch.setattr(preset_store, "_fetched", {})
    return tmp_path


def test_a_preset_cache_that_stays_in_use_reports_it_and_leaves_no_copy(presets, monkeypatch):
    monkeypatch.setattr(shared_files, "WAITS", (0, 0, 0))
    preset_store._write("index.json", {"a": 1})
    real, tries = os.replace, []

    def busy(source, target):
        tries.append(target)
        if len(tries) <= limit:
            raise PermissionError(13, "in use", str(target))
        real(source, target)

    monkeypatch.setattr(os, "replace", busy)
    limit = 99
    with pytest.raises(PermissionError):
        preset_store._write("index.json", {"a": 2})
    assert preset_store._read("index.json", {}) == {"a": 1} and list(presets.glob("*.tmp")) == []
    tries.clear()
    limit = 3
    preset_store._write("index.json", {"a": 2})
    assert preset_store._read("index.json", {}) == {"a": 2}


def test_a_preset_cache_is_read_and_written_by_threads_at_once(presets):
    doc = {"families": {str(i): {"items": [{"id": "x" * 100}] * 50} for i in range(4)}}
    preset_store._write("public_catalog.json", doc)
    end, wrong = time.time() + 1.5, []

    def work(step):
        try:
            while time.time() < end:
                step()
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001  (reported by the assertion)
            wrong.append(exc)

    def read():
        assert preset_store._read("public_catalog.json", {}) == doc

    threads = [threading.Thread(target=work, args=(step,)) for step in (read, read, lambda: preset_store._write("public_catalog.json", doc))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert wrong == [] and _aside(presets / "public_catalog.json") == []


@pytest.mark.parametrize("name", ["catalog.json", "public_catalog.json"])
def test_two_kinds_of_presets_fetched_at_once_are_both_kept(presets, monkeypatch, name):
    both_asked = threading.Barrier(2)

    def get(_url, *, params, headers):
        both_asked.wait(10)
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"items": [{"id": params["family"] + ".one"}]})

    monkeypatch.setattr(preset_store, "_client", lambda: SimpleNamespace(get=get))
    fetch = preset_store._fetch_public_catalog if name == "public_catalog.json" else lambda family: preset_store._fetch_catalog(family, "token")
    threads = [threading.Thread(target=fetch, args=(family,)) for family in ("model", "motion")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert set(preset_store._read(name, {})["families"]) == {"model", "motion"}
