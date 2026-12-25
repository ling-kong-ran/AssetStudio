"""An exported scene is there only when all of it is."""
from pathlib import Path
from unittest.mock import Mock

import pytest
from glb_fixture import assert_glb_matches_except_licence, sample_glb
from scene_fixtures import actor, exported, scene

from core_daemon.scene_design import engines
from core_daemon.scene_design.glb import with_normals
from core_daemon.store import Problem, Store


def _lock(code: int) -> PermissionError:
    exc = PermissionError("injected lock")
    exc.winerror = code
    return exc


@pytest.fixture
def delays(monkeypatch):
    calls = []
    clock = Mock(wraps=engines.time, sleep=calls.append)
    monkeypatch.setattr(engines, "time", clock)
    return calls


@pytest.mark.parametrize("locks", [(), (5, 32, 33)])
def test_a_locked_folder_is_tried_again_without_making_the_scene_again(tmp_path, monkeypatch, delays, locks):
    store = Store(tmp_path / "library")
    src = tmp_path / "pilot.glb"
    src.write_bytes(sample_glb())
    model = store.import_path(src)
    rename = Path.rename
    attempts = []

    def locked(stage, target):
        if stage.name == "scene":
            attempts.append((stage, target))
            assert (stage / "project.godot").is_file()
            assert not target.exists()
            if len(attempts) <= len(locks):
                raise _lock(locks[len(attempts) - 1])
        return rename(stage, target)

    monkeypatch.setattr(Path, "rename", locked)
    result = exported(store, scene([actor("pilot", model["id"])]), title="Harbour")
    assert len(attempts) == 1 + len(locks)
    assert len(set(attempts)) == 1
    assert delays == [0.05, 0.1, 0.2][:len(locks)]
    assert result["licence"] == "commercial"
    assert result["said"]["licenceUntil"] == "perpetual"
    assert_glb_matches_except_licence(
        Path(result["manifestPath"]).with_name("models").joinpath(result["said"]["models"][0]["node"] + ".glb").read_bytes(),
        with_normals(src.read_bytes()),
        "commercial",
        "perpetual",
    )
    assert Path(result["open"]).is_file()
    assert not list(store.stage.glob("scene_*"))


def test_permanent_lock_fails_cleanly(tmp_path, monkeypatch, delays):
    store = Store(tmp_path / "library")
    src = tmp_path / "pilot.glb"
    src.write_bytes(sample_glb())
    model = store.import_path(src)

    def locked(stage, target):
        raise _lock(32)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(Problem, match="WinError 32") as caught:
        exported(store, scene([actor("pilot", model["id"])]), title="RetryTest")
    assert caught.value.status == 423
    assert caught.value.code == "SCENE_BUNDLE_LOCKED"
    assert "RetryTest_godot" in str(caught.value)
    assert delays == [0.05, 0.1, 0.2, 0.4, 0.8]
    assert not list(store.stage.glob("scene_*"))
    assert not list((store.root / "exports/scenes").iterdir())


@pytest.mark.parametrize("exc", [PermissionError("generic permission"), _lock(112), OSError("other")])
def test_unrelated_errors_preserve_original_diagnostics(tmp_path, monkeypatch, delays, exc):
    def failed(stage, target):
        raise exc

    monkeypatch.setattr(Path, "rename", failed)
    with pytest.raises(OSError) as caught:
        engines._move(tmp_path / "staged", tmp_path / "final")
    assert caught.value is exc
    assert not delays


def test_concurrent_destination_is_not_replaced_during_backoff(tmp_path, monkeypatch, delays):
    stage = tmp_path / "staged"
    stage.mkdir()
    (stage / "scene.json").write_text("pending")
    destination = tmp_path / "final"
    rename = Path.rename

    def race(path, target):
        if not target.exists():
            target.mkdir()
            raise _lock(5)
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", race)
    with pytest.raises(Problem) as caught:
        engines._move(stage, destination)
    assert caught.value.status == 409
    assert list(destination.iterdir()) == []
    assert (stage / "scene.json").read_text() == "pending"
    assert delays == [0.05]
