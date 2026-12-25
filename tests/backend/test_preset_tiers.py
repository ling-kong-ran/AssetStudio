"""An asset is free or paid, and a paid one has one price. What an earlier version left on the disk, or a cloud says that is
neither, is never taken for free and never keeps the app from working."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.presets import library, store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.workflow import packs

TOKEN = "preset-tiers-token-0123456789abcdef"
META = {"group": "g", "storeCategory": "scene_prop", "credit": "c", "dimensions": [1, 1, 1]}


def item(slug: str, tier: str, price: int = 0, family: str = "model", **more) -> dict:
    return {"id": f"{family}.{slug}", "family": family, "slug": slug, "tier": tier, "price": price, "versionId": "av_" + slug, "version": 1, "size": 1,
            "plainSize": 1, "meta": META, "i18n": {"zh-CN": {"name": slug}}, "access": "granted" if tier == "free" else "credits", **more}


class Cloud:
    """Answers the catalogue with `items`, or like a cloud nobody can reach while they are None."""

    def __init__(self, items: list[dict] | None = None) -> None:
        self.items = items

    def get(self, path: str, **_: object) -> httpx.Response:
        if self.items is None:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json={"items": self.items})


@pytest.fixture
def cloud(tmp_path: Path, monkeypatch) -> Cloud:
    """The store of an account that is signed in."""
    made = Cloud()
    preset_store.configure(store=Store(tmp_path / "data"), root=None, client=made, cache_limit=None, pinned=True)
    monkeypatch.setattr(preset_store, "_token", lambda: "t")
    monkeypatch.setattr(preset_store, "_device_id", lambda: "d1")
    monkeypatch.setattr(preset_store, "_local_plan_lapsed", lambda: False)
    yield made
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


@pytest.mark.parametrize("tier", ["plan", "credits", "pro", "", None])
def test_a_tier_that_is_neither_free_nor_paid_is_an_error_that_names_the_two(tier) -> None:
    with pytest.raises(Problem) as refused:
        preset_store.is_paid_tier(tier)
    assert refused.value.status == 502 and "free、paid" in str(refused.value)
    assert (preset_store.is_paid_tier("free"), preset_store.is_paid_tier("paid")) == (False, True)


def test_a_list_leaves_out_an_entry_with_another_tier_and_counts_it(cloud: Cloud) -> None:
    cloud.items = [item("chair", "free"), item("lamp", "paid", 5), item("old", "credits", 5), {**item("none", "free"), "tier": None}]
    found = library.listing("model")
    assert [(row["id"], row["tier"], row["price"], row["state"]) for row in found["presets"]] == [
        ("chair", "free", 0, "download"), ("lamp", "paid", 5, "locked")]
    assert found["skipped"] == 2 and not {"yourPrice", "planFree"} & set(found["presets"][1])
    with pytest.raises(Problem, match="free, paid"):
        library.get("model.old")


def test_the_files_of_an_earlier_version_neither_stop_the_app_nor_open_anything(cloud: Cloud, monkeypatch) -> None:
    root = preset_store._root()
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    was = [item("chair", "free", planFree=False, yourPrice=0), item("lamp", "credits", 5, planFree=True, yourPrice=0, access="granted"),
           item("desk", "plan", planFree=False, access="granted")]
    session = preset_store.hashlib.sha256(b"t").hexdigest()[:16]
    (root / "catalog.json").write_text(json.dumps({"session": session, "families": {"model": {"etag": "e", "fetchedAt": 1, "items": was}}}))
    (root / "public_catalog.json").write_text(json.dumps({"families": {"model": {"etag": "e", "fetchedAt": 1, "items": was}}}))
    (root / "index.json").write_text(json.dumps({f"model.{slug}": {"assetId": f"model.{slug}", "tier": tier, "versionId": "av", "version": 1, "size": 1,
                                                                "deviceId": "d1", "wrappedKey": {"k": 1}}
                                                 for slug, tier in (("chair", "free"), ("lamp", "credits"), ("desk", "plan"))}))
    # Without a connection: the free one is listed, nothing else is, and only its key stays on the disk.
    with TestClient(create_app(preset_store._store(), TOKEN), headers={"Authorization": "Bearer " + TOKEN}) as api:
        listed = api.get("/production/presets?family=model").json()
    assert [row["id"] for row in listed["presets"]] == ["chair"] and listed["skipped"] == 2
    assert [ident for ident, rec in preset_store._index().items() if "wrappedKey" in rec] == ["model.chair"]
    assert preset_store.is_paid_preset("model.chair") is False
    for ident in ("model.lamp", "model.desk"):
        with pytest.raises(Problem) as refused:
            preset_store.is_paid_preset(ident)
        assert refused.value.code == "CLOUD_ERROR" and "free、paid" in str(refused.value)
    # The cloud answers again: what it says now counts.
    cloud.items = [item("chair", "free"), item("lamp", "paid", 5)]
    preset_store.invalidate_catalog()
    assert [(row["id"], row["access"]) for row in library.listing("model", refresh=True)["presets"]] == [("chair", "granted"), ("lamp", "credits")]
    assert preset_store.is_paid_preset("model.lamp") is True
    with monkeypatch.context() as gone:  # signed out, the public list is the one that is read
        gone.setattr(preset_store, "_token", lambda: None)
        cloud.items = None
        assert [row["id"] for row in library.listing("model")["presets"]] == ["chair"]


def test_a_paid_workflow_is_charged_for_by_use_and_opens_for_nobody(cloud: Cloud, monkeypatch) -> None:
    """Also when the cloud's list or the unlocks of the licence say that this account has it."""
    assert [name for name, kind in library.FAMILIES.items() if kind.per_use] == [packs.FAMILY]
    assert not library.charged_per_use("workflow", "free") and not library.charged_per_use("model", "paid")
    held = item("smoke", "paid", 30, family="workflow", access="per_use")
    cloud.items = [held]
    for use in (preset_store.check, preset_store.ensure, preset_store.start_download):
        with pytest.raises(Problem) as refused:
            use("workflow.smoke")
        assert (refused.value.status, refused.value.code) == (403, "CHARGED_PER_USE"), use.__name__
    licence = {"commercial": True, "assets": {"unlocks": ["workflow.smoke", "model.lamp"]}}
    assert preset_store._licensed(licence, held) is False
    lamp = item("lamp", "paid", 5)
    assert preset_store._licensed(licence, lamp) is True
    assert preset_store._licensed({**licence, "commercial": False}, lamp) is False
    assert preset_store._licensed({**licence, "assets": {"unlocks": []}}, lamp) is False
    assert preset_store._licensed({}, item("chair", "free")) is True
