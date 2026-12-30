"""Delivery into a Unity project: what the editor leaves behind must not turn a finished import into a failure, or block the next one."""
from __future__ import annotations

import json
import os
import struct
import threading
from pathlib import Path

import pytest
from glb_fixture import conversion, sample_glb
from limits_fixture import changed

from core_daemon import publish

from core_daemon.presets import paid_export
from core_daemon.store import Problem, Store
from core_daemon.workflow import procs
from core_daemon.workflow.types import Cancelled


class FakeUnity:
    """Stands in for the editor in batch mode: takes the job from the inbox, answers it, and keeps its log file open."""

    def __init__(self, project: Path) -> None:
        self.project, self.jobs, self.logs, self.dies = project, [], [], False
        self.dresses, self.chosen = True, []  # False: the receiver of an older version still runs. `chosen`: materials the project shows otherwise
        self.conversion = b""  # FBX files are not byte-identical from one conversion to the next

    def run(self, args, *, env=None, reads=()):
        log = open(args[args.index("-logFile") + 1], "w", encoding="utf-8")  # closed by the test, long after the editor is gone
        self.logs.append(log)
        path = Path(env["ASSETSTUDIO_UNITY_JOB"])
        job = json.loads(path.read_text(encoding="utf-8"))
        self.jobs.append(job)
        if "prefab" in job:
            prefab = self.project / job["prefab"]
            assert not prefab.exists()
            prefab.write_text("made by the import", encoding="utf-8")
            for made in (prefab, prefab.with_suffix(".fbx")):
                made.with_name(made.name + ".meta").write_text("guid: 0", encoding="utf-8")
        if "update" in job:
            assert (self.project / job["update"]).is_file()
            self.imported = (self.project / job["model"]).read_bytes()
        if self.dies:
            raise Problem(504, "the editor took too long")
        path.with_name(path.name + ".result").write_text(json.dumps(
            {"guid": "0" * 32, "meshes": 1, "existingPrefab": "existing" in job, "updatedPrefab": "update" in job,
             **({"dressed": True, "keptMaterials": self.chosen, "bareMaterials": []} if self.dresses and "materials" in job else {})}), encoding="utf-8")
        return ""


@pytest.fixture()
def unity(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "library")
    project = tmp_path / "game"
    (project / "ProjectSettings").mkdir(parents=True)
    (project / "ProjectSettings" / "ProjectVersion.txt").write_text("m_EditorVersion: 6000.0.1f1\n", encoding="utf-8")
    fake = FakeUnity(project)

    def convert(source, output, report, ident, *, store, **how):
        output.write_bytes(b"fbx of " + ident.encode() + fake.conversion)
        return conversion(source, **how)

    monkeypatch.setattr(publish, "editor_path", lambda kind, store: str(tmp_path / "6000.0.1f1" / "Editor" / "Unity"))
    fake.convert = convert
    monkeypatch.setattr(publish, "blender_worker", convert)
    monkeypatch.setattr(publish, "run", fake.run)
    fake.store, fake.asset = store, store.import_bytes(sample_glb(), "crate.glb")["id"]
    yield fake
    for log in fake.logs:
        log.close()


def _receipts(store: Store) -> int:
    with store.write() as db:
        return db.execute("SELECT COUNT(*) FROM publications WHERE receipt IS NOT NULL").fetchone()[0]


def test_a_log_file_still_in_use_does_not_undo_a_finished_import(unity):
    done = publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert done["status"] == "succeeded" and _receipts(unity.store) == 1
    assert publish.publish(unity.store, unity.asset, "unity", unity.project)["reused"] is True
    assert len(unity.jobs) == 1


def test_an_unconfirmed_import_is_checked_on_retry_and_never_written_again(unity):
    unity.dies = True
    with pytest.raises(Problem) as failed:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert failed.value.status == 504 and "took too long" in str(failed.value), "the cleanup must not replace the reason"
    prefab = unity.project / unity.jobs[0]["prefab"]
    prefab.write_text("edited in the project since", encoding="utf-8")

    unity.dies = False
    done = publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert done["existingPrefab"] is True and _receipts(unity.store) == 1
    assert unity.jobs[1]["existing"] == unity.jobs[0]["prefab"] and "prefab" not in unity.jobs[1]
    assert prefab.read_text(encoding="utf-8") == "edited in the project since"


def test_a_prefab_without_our_model_next_to_it_is_not_taken_over(unity):
    folder = unity.project / "Assets" / "AssetStudioAssets" / publish._folder_name("crate.glb", unity.asset)
    folder.mkdir(parents=True)
    (folder / "model.prefab").write_text("somebody else's", encoding="utf-8")
    with pytest.raises(Problem) as refused:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert refused.value.status == 409 and unity.jobs == []


def test_a_retry_finds_the_folder_it_began_also_when_the_model_was_renamed_since(unity):
    unity.dies = True
    with pytest.raises(Problem):
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    unity.store.update_asset_meta(unity.asset, name="barrel")
    unity.dies = False
    done = publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert done["existingPrefab"] is True and Path(done["path"]).parent.name.startswith("crate_")
    assert len(list((unity.project / "Assets" / "AssetStudioAssets").iterdir())) == 1


def test_a_model_delivered_under_its_long_name_stays_there(unity, monkeypatch):
    """Projects refer to the folders earlier releases made."""
    v2 = unity.store.import_bytes(_model("Body", "Lid"), "crate 2.glb", parent_id=unity.asset)["id"]
    with monkeypatch.context() as m:
        m.setattr(publish, "_folder_name", lambda _name, ident: ident)
        old = Path(publish.publish(unity.store, unity.asset, "unity", unity.project)["path"])
    assert old.parent.name == unity.asset
    assert publish.publish(unity.store, unity.asset, "unity", unity.project)["reused"] is True
    done = publish.publish(unity.store, v2, "unity", unity.project, replaces=unity.asset)
    assert done["updated"] is True and Path(done["path"]) == old


def test_scripts_of_the_project_that_do_not_compile_are_named(unity, monkeypatch):
    """The lines are those of Unity 6000.3. In another project a lot may follow them."""
    wrong = [r"Assets\My Scripts\Broken.cs(3,30): error CS1002: ; expected", r"Assets\Other.cs(3,5): error CS0246: The type or namespace name 'Missing' could not be found"]

    def run(args, **_how):
        log = [*wrong, r"Assets\Other.cs(4,26): warning CS0219: The variable 'unused' is assigned", "*** Tundra build failed", *wrong, "Scripts have compiler errors.", *["Shutting down"] * 300]
        Path(args[args.index("-logFile") + 1]).write_text("\n".join(log), encoding="utf-8")
        raise Problem(502, "the editor returned 1")

    monkeypatch.setattr(publish, "run", run)
    with pytest.raises(Problem, match="2 处编译错误") as failed:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert failed.value.status == 422 and str(failed.value).splitlines()[1:] == wrong


@pytest.mark.parametrize("is_open, said", [(True, "0.01 分钟内没有确认导入.*把「等打开着的 Unity 导入」改长"), (False, "尚未确认导入")])
def test_an_editor_that_does_not_answer_is_told(unity, tmp_path, monkeypatch, is_open, said):
    monkeypatch.setattr(publish, "_unity_has_open", lambda project: is_open)
    monkeypatch.setattr(publish, "run", lambda *_a, **_k: "")
    with changed(tmp_path, wait__unity_open=0.01), pytest.raises(Problem, match=said) as failed:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert failed.value.status == 504


def test_only_a_running_editor_counts_as_open(tmp_path: Path):
    assert publish._unity_has_open(tmp_path) is False
    lock = tmp_path / "Temp" / "UnityLockfile"
    lock.parent.mkdir()
    lock.touch()
    if os.name != "nt":
        assert publish._unity_has_open(tmp_path) is True
        return
    assert publish._unity_has_open(tmp_path) is False, "left behind by an editor that crashed or was stopped"
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.CreateFileW(str(lock), 0xC0000000, 0, None, 3, 0, None)  # shared with nobody, as Unity opens it
    try:
        assert publish._unity_has_open(tmp_path) is True
    finally:
        kernel32.CloseHandle(handle)


def test_a_receiver_script_changed_in_the_project_is_left_alone(unity):
    receiver = unity.project / "Assets" / "Editor" / "AssetStudioBridge.cs"
    receiver.parent.mkdir(parents=True)
    receiver.write_text("// the project's own changes", encoding="utf-8")
    with pytest.raises(Problem) as refused:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert refused.value.status == 409 and receiver.read_text(encoding="utf-8") == "// the project's own changes"


def _model(*parts: str, colliders: tuple[str, ...] = ()) -> bytes:
    """A GLB with these named parts, each below the one before it."""
    nodes = [{"name": name, **({"children": [i + 1]} if i + 1 < len(parts) else {}),
              **({"extras": {"assetstudio_collider": True}} if name in colliders else {})} for i, name in enumerate(parts)]
    raw = json.dumps({"asset": {"version": "2.0", "generator": "test"}, "scenes": [{"nodes": [0]}], "nodes": nodes}).encode()
    raw += b" " * (-len(raw) % 4)
    return struct.pack("<4sII", b"glTF", 2, 20 + len(raw)) + struct.pack("<I4s", len(raw), b"JSON") + raw


@pytest.fixture()
def crate(unity):
    """v1 is in the project and was worked on there; v2 was made from it."""
    unity.v1 = unity.store.import_bytes(_model("Body", "Lid", "Handle", colliders=("Hull",)), "crate.glb")["id"]
    unity.v2 = unity.store.import_bytes(_model("Body", "Lid", "Hull", "UCX_Body", colliders=("Hull",)), "crate 2.glb", parent_id=unity.v1)["id"]
    unity.prefab = Path(publish.publish(unity.store, unity.v1, "unity", unity.project)["path"])
    unity.fbx = unity.prefab.with_suffix(".fbx")
    unity.prefab.write_text("a light was added", encoding="utf-8")
    unity.fbx.with_name("model.fbx.meta").write_text("guid: 0, other import settings", encoding="utf-8")
    return unity


def _put(crate, ident: str, **kw) -> dict:
    return publish.publish(crate.store, ident, "unity", crate.project, **kw)


def _files(crate) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in crate.prefab.parent.iterdir()}


def test_a_new_version_takes_the_place_of_the_delivered_one(crate):
    meta = crate.fbx.with_name("model.fbx.meta").read_bytes()
    done = _put(crate, crate.v2, replaces=crate.v1)
    assert done["updated"] is True and done["replaced"] == crate.v1 and Path(done["path"]) == crate.prefab
    assert done["missingParts"] == ["Body/Lid/Handle"]
    assert crate.jobs[-1]["colliders"] == ["Hull"]  # marked as one; a name that looks like one is not enough
    assert crate.fbx.read_bytes() == b"fbx of " + crate.v2.encode()
    assert json.loads(crate.prefab.with_name("asset_manifest.json").read_text())["assetId"] == crate.v2
    # What belongs to the project was not written.
    assert crate.prefab.read_text(encoding="utf-8") == "a light was added"
    assert crate.fbx.with_name("model.fbx.meta").read_bytes() == meta
    assert len(list(crate.prefab.parent.parent.iterdir())) == 1

    again = _put(crate, crate.v2)
    assert again["reused"] is True and "updated" not in again and "missingParts" not in again
    # And back. Colliders the project may have removed from older parts are not added a second time.
    assert _put(crate, crate.v1, replaces=crate.v2)["missingParts"] == ["Body/Lid/Hull", "Body/Lid/Hull/UCX_Body"]
    assert crate.fbx.read_bytes() == b"fbx of " + crate.v1.encode() and crate.jobs[-1]["colliders"] == []


def test_without_a_named_version_nothing_in_the_project_is_replaced(crate):
    before = _files(crate)
    done = _put(crate, crate.v2)
    assert Path(done["path"]).parent.name == publish._folder_name("crate 2.glb", crate.v2) and "updated" not in done and _files(crate) == before
    with pytest.raises(Problem) as both:
        _put(crate, crate.v2, replaces=crate.v1)
    assert both.value.status == 409


def test_a_failed_update_leaves_the_delivered_version_as_it_was(crate):
    before = _files(crate)
    crate.dies = True
    with pytest.raises(Problem) as failed:
        _put(crate, crate.v2, replaces=crate.v1)
    assert failed.value.status == 504 and crate.imported == b"fbx of " + crate.v2.encode()
    assert _files(crate) == before
    crate.dies = False
    assert _put(crate, crate.v1)["reused"] is True


def test_an_update_that_is_stopped_while_unity_works_puts_the_delivered_version_back(crate, monkeypatch):
    before, stop = _files(crate), threading.Event()

    def goes_on(args, *, env=None, reads=()):  # it is open already, or never says that it is done
        crate.imported = crate.fbx.read_bytes()
        stop.set()

    monkeypatch.setattr(publish, "run", goes_on)
    with procs.bind(None, "run", lambda: "engine", stop=stop), pytest.raises(Cancelled):
        _put(crate, crate.v2, replaces=crate.v1)
    assert crate.imported == b"fbx of " + crate.v2.encode() and _files(crate) == before


@pytest.mark.parametrize("retry", ["v1", "v2"])
def test_an_update_that_was_cut_short_can_be_finished_or_taken_back(crate, monkeypatch, retry):
    class Killed(BaseException):
        pass

    def killed(*_a, **_k):
        raise Killed

    monkeypatch.setattr(publish, "_unity_import", killed)
    with pytest.raises(Killed):
        _put(crate, crate.v2, replaces=crate.v1)
    monkeypatch.undo()
    assert crate.fbx.read_bytes() == b"fbx of " + crate.v2.encode()
    monkeypatch.setattr(publish, "editor_path", lambda *a, **k: "Unity")
    monkeypatch.setattr(publish, "run", crate.run)
    monkeypatch.setattr(publish, "blender_worker", crate.convert)
    done = _put(crate, crate.v1) if retry == "v1" else _put(crate, crate.v2, replaces=crate.v1)
    assert done["reused"] is False and crate.fbx.read_bytes() == b"fbx of " + getattr(crate, retry).encode()


def test_a_model_file_edited_in_the_project_is_not_overwritten(crate):
    crate.fbx.write_bytes(b"edited in a modelling tool")
    with pytest.raises(Problem) as refused:
        _put(crate, crate.v2, replaces=crate.v1)
    assert refused.value.status == 409 and crate.fbx.read_bytes() == b"edited in a modelling tool"


def test_the_old_place_of_a_version_is_not_mixed_up_with_what_is_there_now(crate):
    _put(crate, crate.v2, replaces=crate.v1)
    before = _files(crate)
    with pytest.raises(Problem) as refused:
        _put(crate, crate.v1)
    assert refused.value.status == 409 and "crate 2" in str(refused.value) and _files(crate) == before


def test_an_update_is_refused_where_it_cannot_be_done(crate):
    stranger = crate.store.import_bytes(_model("Tree"), "tree.glb")["id"]
    for ident, target, replaces, status in ((crate.v2, "unity", stranger, 404), (crate.v2, "godot", crate.v1, 404), (crate.v2, "blender", crate.v1, 422)):
        with pytest.raises(Problem) as refused:
            publish.publish(crate.store, ident, target, crate.project, replaces=replaces)
        assert refused.value.status == status


def test_another_mark_does_not_replace_what_the_project_refers_to(crate, monkeypatch):
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: paid_export.ExportAuthorization(
        contains_paid=True, paid_presets=(), account_code="A-1"))
    crate.conversion = b" again"
    done = _put(crate, crate.v1)
    assert done["reused"] is False and done["accountCode"] == "A-1" and "replaced" not in done
    assert crate.prefab.read_text(encoding="utf-8") == "a light was added"
    assert "other import settings" in crate.fbx.with_name("model.fbx.meta").read_text(encoding="utf-8")


def test_the_versions_offered_for_an_update_come_from_recorded_sources(crate):
    store = crate.store
    v3 = store.import_bytes(_model("Body", "Wheel"), "completely renamed.glb", parent_id=crate.v2)["id"]
    sibling = store.import_bytes(_model("Body", "Rope"), "crate.glb", parent_id=crate.v1)["id"]
    namesake = store.import_bytes(_model("Body", "Moss"), "crate.glb")["id"]

    def offered(ident):
        return {v["assetId"]: v["direct"] for v in publish.deliveries(store, ident, "unity", crate.project)["updatable"]}

    assert offered(v3) == {crate.v1: True} and offered(namesake) == {}
    _put(crate, sibling)
    # Made from the same source, not from one another: listed, and not marked as the one to replace.
    assert offered(v3) == {crate.v1: True, sibling: False}
    store.update_asset_meta(crate.v1, category="motion_clip")
    assert offered(v3)[crate.v1] is False
    crate.prefab.unlink()
    assert offered(v3) == {sibling: False}
    assert publish.deliveries(store, sibling, "unity", crate.project)["delivered"] is True


def test_the_interface_and_agents_reach_the_same_update(crate):
    from fastapi.testclient import TestClient

    from core_daemon.api import create_app

    folder = str(crate.project)
    with TestClient(create_app(crate.store, "t" * 32), headers={"Authorization": "Bearer " + "t" * 32}) as client:
        listed = client.get(f"/assets/{crate.v2}/deliveries/unity", params={"projectPath": folder}).json()
        assert [v["assetId"] for v in listed["updatable"]] == [crate.v1]
        assert client.get(f"/assets/{crate.v2}/deliveries/blender").status_code == 422
        done = client.post(f"/assets/{crate.v2}/publish/unity", json={"projectPath": folder, "replaces": crate.v1})
        assert done.status_code == 200 and done.json()["updated"] is True


def test_a_unity_that_is_already_running_is_not_started_again(crate, monkeypatch):
    started = []
    monkeypatch.setattr(publish, "_resolve_gui_executable", lambda *a, **k: "Unity")
    monkeypatch.setattr(publish, "launch_editor_gui", lambda *a, **k: started.append(a) or {"pid": 1, "engineExecutable": "Unity"})
    assert _put(crate, crate.v1, open_engine=True)["engineLaunched"] is True
    monkeypatch.setattr(publish, "_unity_has_open", lambda _project: True)
    assert "engineLaunched" not in _put(crate, crate.v1, open_engine=True) and len(started) == 1


def test_license_error_hides_private_log_and_does_not_mask_an_unrelated_failure(unity, monkeypatch):
    def rejected(args, **kwargs):
        Path(args[args.index("-logFile") + 1]).write_text(
            "Machine Id: never display this\nNo valid Unity Editor license found. Please activate your license.",
            encoding="utf-8")
        raise Problem(502, "license diagnostics", extra={"editorExitCode": 198})
    monkeypatch.setattr(publish, "run", rejected)
    with pytest.raises(Problem) as error:
        publish.publish(unity.store, unity.asset, "unity", unity.project)
    assert error.value.code == "UNITY_LICENSE_REQUIRED"
    assert "Unity Hub" in str(error.value) and "Machine Id" not in str(error.value)
    assert _receipts(unity.store) == 0


def test_live_editor_requires_exact_session_and_separate_scene_confirmation(unity, monkeypatch):
    from core_daemon import editors
    result = publish.publish(unity.store, unity.asset, "unity", unity.project)
    live = {"pid": 77, "session": "77:1", "projectPath": str(unity.project.resolve())}
    monkeypatch.setattr(editors, "running_unity", lambda: {"editors": [live]})
    monkeypatch.setattr(publish, "_unity_has_open", lambda project: True)
    monkeypatch.setattr(publish, "run", lambda *a, **kw: pytest.fail("never start a second Unity editor"))
    for other in ["77:0", "78:1"]:
        with pytest.raises(Problem) as error:
            publish.publish(unity.store, unity.asset, "unity", unity.project, editor_session=other, open_engine=True)
        assert error.value.code == "UNITY_TARGET_CHANGED"
    project = str(unity.project)
    args = (unity.store, unity.asset, project, "77:1")
    requests = []
    def reply(program, project, stage, payload, *, session):
        assert program is None and session == "77:1"
        requests.append(payload)
        return {"sceneName": "open", "sceneKey": "stage", "guid": result["guid"], "placed": bool(payload["sceneKey"])}
    monkeypatch.setattr(publish, "_unity_import", reply)
    assert publish.publish(unity.store, unity.asset, "unity", project, editor_session="77:1", open_engine=True)["reused"]
    assert not publish.unity_scene(*args, None)["placed"]
    assert publish.unity_scene(*args, "stage")["placed"]
    assert all(r["expectedGuid"] == result["guid"] and r["sceneRequest"] for r in requests)
    with pytest.raises(Problem) as error:
        publish.unity_scene(*args, "other")
    assert error.value.code == "UNITY_TARGET_CHANGED"
    live["session"] = "77:2"
    with pytest.raises(Problem):
        publish.unity_scene(*args, "stage")
    assert len(requests) == 3


def test_live_job_uses_only_selected_process_and_returns_its_guid(unity, monkeypatch, tmp_path):
    from core_daemon import editors
    from time import monotonic

    live = {"pid": 87, "session": "87:2", "projectPath": str(unity.project.resolve())}
    monkeypatch.setattr(editors, "running_unity", lambda: {"editors": [live]})
    monkeypatch.setattr(publish, "_unity_has_open", lambda project: True)
    previous = publish.editor_path
    def installed(kind, store):
        if kind == "unity":
            pytest.fail("the chosen running editor does not need a separate installed version")
        return previous(kind, store)
    monkeypatch.setattr(publish, "editor_path", installed)
    def receive():
        queue = unity.project / "Library" / "AssetStudioBridge"
        until = monotonic() + 10
        while monotonic() < until:
            jobs = list(queue.glob("*.live"))
            if jobs:
                job = json.loads(jobs[0].read_text(encoding="utf-8"))
                assert job["editorPid"] == 87
                assert not list(queue.glob("*.job"))
                prefab = unity.project / job["prefab"]
                prefab.write_text("prefab", encoding="utf-8")
                for made in (prefab, prefab.with_suffix(".fbx")):
                    made.with_name(made.name + ".meta").write_text("guid: 0", encoding="utf-8")
                result = {"editorPid": 87, "guid": "a" * 32, "meshes": 1, "dressed": True, "bareMaterials": []}
                ready = queue / "response.tmp"
                ready.write_text(json.dumps(result), encoding="utf-8")
                ready.replace(jobs[0].with_name(jobs[0].name + ".result"))
                return
            threading.Event().wait(.01)
    server = threading.Thread(target=receive, daemon=True)
    server.start()
    with changed(tmp_path, wait__unity_open=0.1):
        receipt = publish.publish(unity.store, unity.asset, "unity", unity.project, editor_session="87:2", open_engine=True)
    server.join()
    assert receipt["editorPid"] == 87 and not unity.jobs and not receipt.get("engineLaunched")


def test_discovery_skips_background_workers_and_never_exposes_other_arguments(unity, monkeypatch):
    from types import SimpleNamespace
    from core_daemon import editors
    import psutil
    exe = editors.EDITOR_SPECS["unity"]["exeNames"][0]
    def proc(pid, args):
        return SimpleNamespace(info={"name": exe}, pid=pid, cmdline=lambda: [exe, *args], create_time=lambda: 23.0,
                               cwd=lambda: str(unity.project.parent))
    monkeypatch.setattr(psutil, "process_iter", lambda *a: [
        proc(1, ["-batchmode", "-projectPath", str(unity.project)]),
        proc(2, ["-projectPath", str(unity.project), "-logFile", "private"]),
        proc(3, ["-projectPath"])])
    assert editors.running_unity() == {"editors": [{"pid": 2, "session": "2:23.0", "projectPath": str(unity.project.resolve())}],
                                       "unavailable": [3]}
