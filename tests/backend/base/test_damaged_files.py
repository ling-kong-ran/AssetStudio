"""One damaged local file: the list around it still opens, the user is told, and saving again works."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import wave
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core_daemon import (
    cloud_client, commercial, component_checks, component_sheets, concept_drafts, damaged_files, deliver, editor_updates,
    editors, engine_projects, fidelity, i18n, live_turns, local_secrets, model_import, production, projects, publish, remote_mcp,
    shared_files, single_asset_jobs, single_review, skill_packages, skill_store, store as store_module, ui_vector,
)
from core_daemon.ai import channels, programs
from core_daemon.api import create_app
from core_daemon.const import const
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.workflow import runtime
from core_daemon.workflow.graphs import model_3d

TOKEN = "t" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN}


def _is_refused(read) -> Exception:
    """`read` ends with an error; one meant for the user is an error of the app, not of the request."""
    with pytest.raises((Problem, ValueError, OSError)) as err:
        read()
    assert not isinstance(err.value, Problem) or err.value.status == 500
    return err.value


def _write(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


NOW = time.time()
SINGLE = "sa_" + "b" * 20
# A list of records: its folder, a readable record, the id of the damaged one, how to list them and how to open one.
LISTS = {
    "concept drafts": (lambda s: s.root / "concept_drafts", "draft.json", "cd_bbbbbbbbbbbbbbbb",
                       {"id": "cd_aaaaaaaaaaaaaaaa", "name": "crate", "state": "waiting", "createdAt": NOW, "updatedAt": NOW, "versions": []},
                       lambda s: concept_drafts.list_drafts(s), None),
    "agent turns": (lambda s: s.root / "agent_turns", "turn.json", "turn_bbbbbbbbbbbb",
                    {"id": "turn_aaaaaaaaaaaa", "cli": "claude", "label": "Claude", "prompt": "a crate", "scope": "vfx", "status": "completed",
                     "startedAt": NOW, "updatedAt": NOW, "finishedAt": NOW, "events": [], "reply": "", "toolLogs": [], "assetId": None,
                     "createdNewAsset": False, "result": None, "error": None},
                    lambda s: live_turns.list_turns(s), lambda s, d: live_turns.get(d.name, store=s)),
    "agent models": (lambda s: s.root / "agent_model_jobs", "job.json", "am_bbbbbbbbbbbb",
                     {"id": "am_aaaaaaaaaaaa", "name": "crate", "stage": "completed", "createdAt": NOW},
                     lambda s: single_asset_jobs.list_jobs(s), lambda s, d: single_asset_jobs._read_raw(s, d.name)),
    "single assets": (lambda s: s.exports / "single_assets", "job.json", SINGLE, None,
                      lambda s: single_review.recent(s), lambda s, d: single_review._read(d)),
    "single assets among the models": (lambda s: s.exports / "single_assets", "job.json", SINGLE, None,
                                       lambda s: single_asset_jobs.list_jobs(s), lambda s, d: skill_store.extract_job_evidence(s, d.name)),
}


@pytest.mark.parametrize("kind", LISTS)
@pytest.mark.parametrize("content", ["{broken json", "[]"])
def test_a_damaged_record_does_not_take_its_list_with_it(tmp_path, kind, content):
    store = Store(tmp_path)
    root, file, damaged_id, good, read, open_one = LISTS[kind]
    if good:
        _write(root(store) / good["id"] / file, good)
    bad = root(store) / damaged_id / file
    _write(bad, content)
    rows = read(store)
    rows = rows if isinstance(rows, list) else next(v for v in rows.values() if isinstance(v, list))
    assert [r["id"] for r in rows] == ([good["id"]] if good else [])
    damaged, = damaged_files.listed(store)
    assert damaged["path"] == str(bad) and damaged["detail"]
    if open_one and content == "{broken json":
        _is_refused(lambda: open_one(store, bad.parent))
    # Deleting (or repairing) the file ends the notice.
    bad.unlink()
    assert damaged_files.listed(store) == []


def test_a_single_asset_record_with_missing_fields_is_skipped_and_reported(tmp_path):
    store = Store(tmp_path)
    bad = store.exports / "single_assets" / SINGLE / "job.json"
    _write(bad, {"id": SINGLE, "stage": "planning", "revisions": []})
    stopped = time.time() - const("wait.outside_agent") - 30
    os.utime(bad, (stopped, stopped))
    assert single_review.recent(store) == [] and single_asset_jobs.list_jobs(store) == []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(bad)]


def test_the_sound_library_opens_around_a_record_it_cannot_read(tmp_path):
    store = Store(tmp_path)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(44100)
        wav.writeframes(b"\x00\x10\x00\xf0" * 4410)
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        ids = {name: client.post("/production/sfx/import", params={"name": name, "category": "sfx"}, content=buf.getvalue()).json()["audio"]["id"]
               for name in ("door", "bell", "rain")}
        with store.write() as db:
            db.execute("UPDATE sfx_audio SET tags_json='7' WHERE id=?", (ids["bell"],))
            db.execute("UPDATE sfx_audio SET render_json='{broken' WHERE id=?", (ids["rain"],))
        library = client.get("/production/sfx/library").json()
        assert [row["name"] for row in library["items"]] == ["door"]
        assert {row["id"] for row in library["unreadable"]} == {ids["bell"], ids["rain"]}
        assert all(row["detail"] and row["name"] for row in library["unreadable"])
        # The user can get rid of them, and that ends the notice.
        for name in ("bell", "rain"):
            assert client.delete(f"/production/sfx/{ids[name]}").status_code == 200
        assert client.get("/production/sfx/library").json()["unreadable"] == []


def test_ui_projects_list_survives_a_damaged_project(tmp_path):
    store = Store(tmp_path)
    ui_vector.create_project(store, name="HUD", width=640, height=360)
    listed = ui_vector.list_projects(store)
    index = json.loads(ui_vector._index_path(store).read_text(encoding="utf-8"))
    index["order"].append("p-damaged")
    _write(ui_vector._index_path(store), index)
    _write(ui_vector._project_path(store, "p-damaged"), "{broken")
    again = ui_vector.list_projects(store)
    assert again["projects"] == listed["projects"] != []
    assert [row["path"] for row in damaged_files.listed(store)] == [str(ui_vector._project_path(store, "p-damaged"))]
    with pytest.raises(store_module.Problem, match="p-damaged"):
        ui_vector.load_document(store, "p-damaged")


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
    "agent": (lambda s: programs._settings_path(s), lambda s: programs.get_cli_settings(s),
              lambda s: programs.save_cli_settings(s, preferred_cli="codex")["preferredCli"] == "codex"),
    "remote access": (lambda s: remote_mcp.remote_config_path(s), lambda s: remote_mcp.load_remote_config(s),
                      lambda s: remote_mcp.update_remote_config(s, remote_enabled=True)["remoteEnabled"] is True),
    "editors": (lambda s: editors._config_path(s), lambda s: editors.load_saved_editors(s),
                lambda s: bool(editors.save_editor_override(s, "godot", None))),
    "skills": (lambda s: skill_store._settings_file(s), lambda s: skill_store.read_settings(s),
               lambda s: skill_store.update_settings(s, {"telemetryEnabled": True})["telemetryEnabled"] is True),
    "AI keys": (lambda s: channels._keys_file(s), lambda s: channels._read_raw(s),
                lambda s: bool(channels.configure_ai_provider(s, "openai", api_key="sk-" + "a" * 40))),
    "editor versions": (lambda s: editor_updates._cache_path(s), lambda s: editor_updates.cached_latest(s),
                        lambda s: bool(editor_updates.check_latest(s, ["unreal"]))),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_damaged_settings_say_so_and_can_be_saved_again(tmp_path, name):
    store = Store(tmp_path)
    where, read, save = SETTINGS[name]
    path = where(store)
    _write(path, "{broken")
    assert isinstance(_is_refused(lambda: read(store)), Problem)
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
    _write(commercial._state_file(store), "{broken")
    _write(cloud_client._secret_file(store), "{broken")
    status = cloud_client.commercial_status(store)
    assert status["account"]["signedIn"] is False
    assert len(_aside(commercial._state_file(store))) == 1 and len(_aside(cloud_client._secret_file(store))) == 1


def test_agent_settings_that_are_no_settings_are_refused(tmp_path):
    store = Store(tmp_path)
    _write(programs._settings_path(store), ["claude"])
    with pytest.raises(Problem) as err:
        programs.get_cli_settings(store)
    assert err.value.status == 500


def test_a_key_that_cannot_be_decrypted_is_shown_as_such(tmp_path):
    store = Store(tmp_path)
    channel = channels.DEFAULT_CHANNELS[0]["id"]
    _write(channels._keys_file(store), {"providers": {channel: {"protectedKey": "AAAA"}}})
    row, = [r for r in channels.list_ai_providers(store)["providers"] if r["id"] == channel]
    assert row["keyError"]
    with pytest.raises(Problem) as err:
        local_secrets.unprotect({"protectedKey": "AAAA"})
    assert err.value.status == 500


def test_a_skill_key_from_the_cloud_that_is_no_key_is_refused(tmp_path):
    with pytest.raises(Problem) as err:
        skill_store.pin_skill_keys(Store(tmp_path), [{"kid": "k1", "publicKey": "not-valid-base64!!!"}])
    assert err.value.code == "SKILL_KEYS_INVALID"


def _app_folder(patch, file) -> None:
    patch.delenv("ASSET_STUDIO_APP_VERSION", raising=False)
    patch.setattr(skill_packages, "_CACHED_APP_VERSION", None)
    patch.setattr(skill_packages, "__file__", str(file.parent / "core_daemon" / "skill_packages.py"))


# Files that come with the app or belong to another program: the name, how to point the app at one, and its reader.
OUTSIDE = {
    "game budgets": ("game_budgets.json", lambda patch, f: patch.setattr(deliver, "BUDGETS_FILE", f), deliver.load_game_budgets),
    "account service": ("cloud.json", lambda patch, f: patch.setattr(cloud_client, "BUILD_FILE", f), cloud_client._build_config),
    "translations": ("en.json", lambda patch, f: patch.setattr(i18n, "LOCALE_DIR", f.parent), lambda: i18n._catalog.__wrapped__("en")),
    "app version": ("package.json", _app_folder, skill_packages.app_version),
    "Codex settings": ("config.toml", lambda patch, f: patch.setenv("CODEX_HOME", str(f.parent)), programs.codex_model),
}


@pytest.mark.parametrize("name", OUTSIDE)
def test_a_damaged_file_that_is_not_the_librarys_is_an_error(tmp_path, monkeypatch, name):
    file, point_at, read = OUTSIDE[name]
    _write(tmp_path / file, "{broken")
    point_at(monkeypatch, tmp_path / file)
    _is_refused(read)


# Records nothing may take for empty: where one is and what reads it.
RECORDS = {
    "account": (commercial._state_file, lambda s, f: commercial._read_state(s)),
    "sign-in": (cloud_client._secret_file, lambda s, f: cloud_client.read_secrets(s)),
    "project folders": (lambda s: s.root / engine_projects._FILE, lambda s, f: engine_projects.entries(s)),
    "skill keys": (skill_store._pinned_keys_file, lambda s, f: skill_store.pinned_skill_keys(s)),
    "component sheet": (lambda s: component_sheets._folder(s, "cs_" + "a" * 20) / "manifest.json",
                        lambda s, f: component_sheets.load_set(s, "cs_" + "a" * 20)),
    "construction": (lambda s: s.root / "construction.json", lambda s, f: fidelity.load_construction_record(f.parent)),
}


@pytest.mark.parametrize("name", RECORDS)
def test_a_damaged_record_is_not_taken_for_an_empty_one(tmp_path, monkeypatch, name):
    monkeypatch.setattr(cloud_client, "BUILD_FILE", tmp_path / "no-build.json")
    store = Store(tmp_path / "library")
    where, read = RECORDS[name]
    path = where(store)
    _write(path, "{broken")
    error = _is_refused(lambda: read(store, path))
    if name == "skill keys":
        assert error.code == "SKILL_KEYS_CORRUPT"
    assert path.read_text(encoding="utf-8") == "{broken"


@pytest.mark.parametrize("content", ["{broken", "[]", '{"order": 3}', None])
def test_the_interfaces_stay_there_when_their_list_is_damaged(tmp_path, content):
    """The list is made anew from the documents; the damaged one is told of and kept. `None`: there is no list at all."""
    store = Store(tmp_path)
    index = ui_vector._index_path(store)
    ids = [ui_vector.create_project(store, name=name, width=800, height=600)["document"]["projectId"] for name in ("Menu", "Shop")]
    for age, pid in enumerate(ids):  # the first was changed last
        os.utime(ui_vector._project_path(store, pid), (1000 - age, 1000 - age))
    index.unlink() if content is None else index.write_text(content, encoding="utf-8")
    listed = ui_vector.list_projects(store)
    assert ([row["projectId"] for row in listed["projects"]], listed["activeProjectId"]) == (ids, ids[0])
    assert projects._collect_counts(store, {"default"}, "default")["default"]["ui_doc"] == 2
    assert [row["path"] for row in damaged_files.listed(store)] == ([] if content is None else [str(index)])
    assert content is None or index.read_text(encoding="utf-8") == content  # looking changes nothing
    third = ui_vector.create_project(store, name="Map", width=800, height=600)["document"]["projectId"]
    assert ui_vector.switch_project(store, ids[1])["document"]["name"] == "Shop"
    assert json.loads(index.read_text(encoding="utf-8")) == {"activeProjectId": ids[1], "order": [third, *ids]}
    assert [damaged_files.Path(row["path"]).read_text(encoding="utf-8") for row in damaged_files.listed(store)] == ([] if content is None else [content])


def test_the_damaged_record_of_a_changed_skill_is_named_and_the_text_beside_it_is_whole(tmp_path):
    store = Store(tmp_path)
    text, record = skill_store._override_paths(store, "assetstudio-vfx", "SKILL")
    _write(text, "# mine")
    _write(record, "{broken")
    override = skill_store.get_override(store, "assetstudio-vfx", "SKILL")
    assert (override["content"], override["baseVersion"]) == ("# mine", None) and override["damaged"]


def test_a_damaged_field_or_model_file_is_an_error(tmp_path):
    model = tmp_path / "broken.glb"
    model.write_bytes(b"NOT_A_GLB")
    for read in (
        lambda: store_module._parse_tags("{bad"),
        lambda: store_module._parse_origin_presets("{bad"),
        lambda: store_module._parse_origin_versions("{bad"),
        lambda: projects._normalize_settings("{bad"),
        lambda: runtime._iso_to_epoch("not-a-timestamp"),
        lambda: skill_store._row_to_lesson({"evidence_json": "{bad"}, "default"),
        lambda: publish._read_glb_json(model),
        lambda: component_checks._inspect_glb_texture_sizes(model),
        lambda: model_import.is_glb_magic(tmp_path / "missing.glb"),
    ):
        _is_refused(read)


def test_the_start_of_the_app_refuses_values_it_cannot_read(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SECRET_CHANNEL", "stdio")
    with pytest.raises(RuntimeError):
        cloud_client.load_shell_secrets(stream=io.StringIO("{not json\n"))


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


def test_a_damaged_preset_cache_is_fetched_again_instead_of_blocking_presets(presets):
    _write(presets / "catalog.json", "{broken")
    assert preset_store.read_json("catalog.json", {}) == {}
    kept, = _aside(presets / "catalog.json")
    assert kept.read_text(encoding="utf-8") == "{broken"


def test_a_preset_cache_that_stays_in_use_reports_it_and_leaves_no_copy(presets, monkeypatch):
    monkeypatch.setattr(shared_files, "WAITS", (0, 0, 0))
    preset_store.write_json("index.json", {"a": 1})
    real, tries = os.replace, []

    def busy(source, target):
        tries.append(target)
        if len(tries) <= limit:
            raise PermissionError(13, "in use", str(target))
        real(source, target)

    monkeypatch.setattr(os, "replace", busy)
    limit = 99
    with pytest.raises(PermissionError):
        preset_store.write_json("index.json", {"a": 2})
    assert preset_store.read_json("index.json", {}) == {"a": 1} and list(presets.glob("*.tmp")) == []
    tries.clear()
    limit = 3
    preset_store.write_json("index.json", {"a": 2})
    assert preset_store.read_json("index.json", {}) == {"a": 2}


def test_a_preset_cache_is_read_and_written_by_threads_at_once(presets):
    doc = {"families": {str(i): {"items": [{"id": "x" * 100}] * 50} for i in range(4)}}
    preset_store.write_json("public_catalog.json", doc)
    end, wrong = time.time() + 1.5, []

    def work(step):
        try:
            while time.time() < end:
                step()
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001  (reported by the assertion)
            wrong.append(exc)

    def read():
        assert preset_store.read_json("public_catalog.json", {}) == doc

    threads = [threading.Thread(target=work, args=(step,)) for step in (read, read, lambda: preset_store.write_json("public_catalog.json", doc))]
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
    assert set(preset_store.read_json(name, {})["families"]) == {"model", "motion"}
