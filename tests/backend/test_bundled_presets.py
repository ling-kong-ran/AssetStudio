"""The motions that ship with the app work signed out and offline, and stand in for a cloud preset of the same id."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from core_daemon import motion_library, preset_store
from core_daemon.api import create_app
from core_daemon.store import Problem, Store

TOKEN = "bundled-presets-token-0123456789abcdef"
LOCALES = {"zh-CN", "en", "ja", "ko", "de", "fr", "es", "pt-BR", "ru", "it", "tr", "pl"}


@pytest.fixture()
def signed_out(tmp_path: Path, monkeypatch) -> Store:
    store = Store(tmp_path / "data")
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    monkeypatch.setattr(preset_store, "_client", lambda: None)  # no cloud at all
    return store


def test_every_bundled_motion_is_free_public_domain_and_complete() -> None:
    entries = preset_store.bundled("motion")
    assert len(entries) >= 12
    for asset_id, entry in entries.items():
        folder = preset_store._bundled_root() / "motion" / entry["slug"]
        doc = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert folder.name == entry["slug"] and asset_id == f"motion.{entry['slug']}"
        assert doc["tier"] == "free" and doc["provenance"]["license"] == "CC0-1.0" == doc["meta"]["license"]
        assert set(doc["i18n"]) >= LOCALES and all(doc["i18n"][k]["name"] for k in LOCALES)
        assert doc["meta"]["motionCategory"] in ("locomotion", "combat", "interact") and doc["meta"]["skeletonStandard"]
        assert (folder / "payload.glb").read_bytes()[:4] == b"glTF" and (folder / "thumb.png").read_bytes()[:4] == b"\x89PNG"


def test_signed_out_and_offline_they_list_preview_and_join_the_library(signed_out: Store) -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(create_app(signed_out, TOKEN)) as api:
        listed = {p["id"]: p for p in api.get("/production/motion/presets", headers=headers).json()["presets"]}
        assert listed and all(p["bundled"] and p["state"] == "ready" and p["access"] == "granted" for p in listed.values())
        for figure in ("female", "male"):
            shown = api.get(f"/production/motion/presets/run_cycle/preview?mannequin={figure}", headers=headers)
            assert shown.status_code == 200 and shown.content[:4] == b"glTF"
        assert api.get(f"/production/presets/{listed['run_cycle']['assetId']}/thumbnail", headers=headers).status_code == 200
        assert preset_store.start_download("motion.run_cycle") == {"state": "ready"}
    made = motion_library.generate_preset_motion(signed_out, "run_cycle")["asset"]
    assert made["motionCategory"] == "locomotion" and signed_out.asset(made["id"])
    assert not preset_store.is_paid_preset("motion.run_cycle")


def test_everything_else_still_needs_an_account(signed_out: Store) -> None:
    for use in (preset_store.get, preset_store.open, preset_store.check):
        with pytest.raises(Problem) as err:
            use("motion.not_in_the_app")
        assert err.value.code == "AUTH_REQUIRED"
    assert preset_store.catalog("model") == []


def test_the_cloud_copy_of_a_bundled_motion_is_not_listed_twice(signed_out: Store, monkeypatch) -> None:
    cloud = [{"id": f"motion.{slug}", "slug": slug, "tier": "free", "i18n": {}, "meta": {"duration": 1.0}}
             for slug in ("walk_cycle", "only_in_the_cloud")]
    monkeypatch.setattr(preset_store, "_fetch_public_catalog", lambda *a, **k: {"items": cloud})
    monkeypatch.setattr(preset_store, "_fetch_catalog", lambda *a, **k: {"items": cloud})
    for signed_in in (False, True):
        monkeypatch.setattr(preset_store, "_token", lambda: "t" if signed_in else None)
        rows = {p["id"]: p for p in motion_library.list_motion_presets()}
        assert len(rows) == len(motion_library.list_motion_presets()) == len(preset_store.bundled("motion")) + 1
        assert rows["walk_cycle"]["bundled"] and not rows["only_in_the_cloud"]["bundled"]


class _Cloud:
    """Counts what is asked of it and always answers `status`."""

    def __init__(self, status: int) -> None:
        self.status, self.asked = status, []

    def get(self, path: str, **_: object) -> httpx.Response:
        self.asked.append(path)
        return httpx.Response(self.status, json={"items": []})


def test_previewing_one_never_asks_the_cloud(signed_out: Store, monkeypatch) -> None:
    cloud = _Cloud(503)
    monkeypatch.setattr(preset_store, "_client", lambda: cloud)
    with TestClient(create_app(signed_out, TOKEN)) as api:
        for preset in ("run_cycle", "sword_slash", "run_cycle"):
            shown = api.get(f"/production/motion/presets/{preset}/preview?mannequin=female",
                            headers={"Authorization": f"Bearer {TOKEN}"})
            assert shown.status_code == 200
        listed = api.get("/production/motion/presets?bundledOnly=true", headers={"Authorization": f"Bearer {TOKEN}"}).json()
        assert {p["assetId"] for p in listed["presets"]} == set(preset_store.bundled("motion"))
        assert api.post("/production/motion/preset", json={"presetId": "run_cycle"},
                        headers={"Authorization": f"Bearer {TOKEN}"}).status_code < 300
    motion_library.generate_preset_motion(signed_out, "run_cycle")
    assert cloud.asked == []


@pytest.mark.parametrize("family", ["motion", "model"])
def test_a_cloud_without_an_answer_is_not_asked_again_at_once(signed_out: Store, monkeypatch, family: str) -> None:
    cloud, clock = _Cloud(503), [1000.0]
    monkeypatch.setattr(preset_store, "_client", lambda: cloud)
    monkeypatch.setattr(preset_store, "_now", lambda: clock[0])
    preset_store.public_catalog(family)
    preset_store.public_catalog(family)
    assert len(cloud.asked) == 1
    preset_store.public_catalog(family, refresh=True)  # asked for by the user
    assert len(cloud.asked) == 2
    clock[0] += preset_store.RETRY_OFFLINE + 1
    cloud.status = 200
    preset_store.public_catalog(family)
    assert len(cloud.asked) == 3
