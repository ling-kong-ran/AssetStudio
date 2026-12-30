"""An asset is free or paid, and a paid one has one price. What an earlier version left on the disk, or a cloud says that is
neither, is never taken for free and never keeps the app from working."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from core_daemon import scenes
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import library, paid_export, store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.workflow.package import paid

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
    # Model counts in this fixture refer to the synthetic catalogue. Keep other bundled families
    # available for the entitlement checks below. Offline model imports have their own tests.
    shipped = preset_store.bundled
    monkeypatch.setattr(preset_store, "bundled", lambda family: {} if family == "model" else shipped(family))
    made = Cloud()
    preset_store.configure(store=Store(tmp_path / "data"), root=None, client=made, cache_limit=None, pinned=True)
    monkeypatch.setattr(preset_store, "_token", lambda: "t")
    monkeypatch.setattr(preset_store, "_device_id", lambda: "d1")
    monkeypatch.setattr(preset_store, "_local_plan_lapsed", lambda: False)
    yield made
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


def test_a_tier_that_is_neither_free_nor_paid_is_an_error_that_names_the_two(subtests) -> None:
    for tier in ["plan", "credits", "pro", "", None]:
        with subtests.test(tier=tier):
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
        assert refused.value.code == "PRESET_UNREADABLE" and ident in str(refused.value) and "tier (free, paid)" in str(refused.value)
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
    assert [name for name, kind in library.FAMILIES.items() if kind.per_use] == [paid.FAMILY]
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


def test_what_this_app_cannot_use_as_it_is_is_not_mentioned(cloud: Cloud, monkeypatch) -> None:
    """Neither listed nor counted as missing, signed in or not. Naming it says why."""
    def own_fields(entry):
        if entry["slug"] == "smoke":
            raise preset_store.NotOffered(409, "needs an update", code="NEEDS_UPDATE")
        return {}

    monkeypatch.setattr(library.FAMILIES["workflow"].load(), "own_fields", own_fields)
    smoke = item("smoke", "paid", 30, family="workflow", access="per_use")
    cloud.items = [smoke, {**smoke, "id": "workflow.broken", "meta": None}, item("plain", "free", family="workflow")]
    for token in ("t", None):
        monkeypatch.setattr(preset_store, "_token", lambda token=token: token)
        found = library.listing("workflow", refresh=True)
        assert [row["id"] for row in found["presets"]] == ["plain"] and found["skipped"] == 1  # the broken one
    monkeypatch.setattr(preset_store, "_token", lambda: "t")
    with pytest.raises(Problem, match="needs an update"):
        library.get("workflow.smoke")
    cloud.items = [item("smoke", "paid", 30), item("plain", "free")]
    assert [row["id"] for row in library.listing("model", refresh=True)["presets"]] == ["smoke", "plain"]  # any other kind is


# ---------------------------------------------------------------- what the catalogue no longer lists

GRAPH = {"layers": []}


def known_paid(ident: str) -> bool | str:
    """What the store says of it, and what the export gate then takes along. An error by its code."""
    said = []
    for ask in (lambda: preset_store.is_paid_preset(ident),
                lambda: bool(paid_export.collect_paid_presets(None, vfx_items=[{"assetId": ident, "name": "Smoke", "graph": GRAPH}]))):
        try:
            said.append(ask())
        except Problem as exc:
            said.append(exc.code)
    assert said[0] == said[1], said
    return said[0]


def test_what_was_paid_stays_paid_when_it_is_taken_off_sale(cloud: Cloud) -> None:
    cloud.items = [item("smoke", "paid", 5, family="vfx"), item("dust", "free", family="vfx")]
    preset_store.catalog("vfx")
    cloud.items = []
    assert "vfx.smoke" not in {entry["id"] for entry in preset_store.catalog("vfx", refresh=True)}
    assert (known_paid("vfx.smoke"), known_paid("vfx.dust")) == (True, False)
    # The next catalogue that lists it counts, also the public one of somebody who is signed out.
    cloud.items = [item("smoke", "free", family="vfx"), item("dust", "paid", 5, family="vfx")]
    preset_store.public_catalog("vfx", refresh=True)
    assert (known_paid("vfx.smoke"), known_paid("vfx.dust")) == (False, True)


def test_an_effect_the_catalogue_never_listed_is_an_error_and_not_free(cloud: Cloud) -> None:
    """Also one that an earlier version saw with a tier that is gone, and that was taken off sale since."""
    session = preset_store._token_hash("t")
    was = {"etag": "e", "fetchedAt": 1, "items": [item("old", "plan", family="vfx")]}
    preset_store.write_json("catalog.json", {"session": session, "families": {"vfx": was}})
    cloud.items = [item("dust", "free", family="vfx")]
    preset_store.catalog("vfx", refresh=True)
    for ident in ("vfx.old", "vfx.typo"):
        assert known_paid(ident) == "PRESET_NOT_FOUND"
        with pytest.raises(Problem) as refused:
            scenes._protect_scene_for_storage({"items": [{"id": "e1", "name": "Smoke", "assetId": ident, "vfx": GRAPH}]})
        assert refused.value.extra == {"assetId": ident} and "Smoke" in str(refused.value) and ident in str(refused.value)
    # One's own effects have ids of their own, wherever they were made, and nobody is asked about them.
    cloud.items = None
    for ident in ("fx-1", "designed.0a1b", "9f8e", "", None):
        scene = {"items": [{"id": "e1", "name": "Smoke", "assetId": ident, "vfx": GRAPH}]}
        assert scenes._protect_scene_for_storage(scene) == scene
    assert not preset_store.is_paid_preset(next(iter(preset_store.bundled("sfx"))))


def test_a_cloud_without_a_catalogue_does_not_say_that_an_asset_does_not_exist(cloud: Cloud, monkeypatch) -> None:
    monkeypatch.setattr(cloud, "get", lambda *a, **k: httpx.Response(500))
    assert known_paid("vfx.smoke") == "CLOUD_ERROR"


# ---------------------------------------------------------------- bad rows


@pytest.mark.parametrize("bad", [{"access": None}, {"access": "member"}, {"slug": None}, {"id": None}, {"id": 7}, "text", None])
def test_one_bad_row_of_the_catalogue_is_counted_and_the_others_are_listed(cloud: Cloud, monkeypatch, bad) -> None:
    lamp = item("lamp", "paid", 5)
    broken = {key: value for key, value in {**lamp, **bad}.items() if value is not None} if isinstance(bad, dict) else bad
    cloud.items = [broken, item("chair", "free")]
    for token in ("t", None):  # signed in the account's list, else the public one
        monkeypatch.setattr(preset_store, "_token", lambda now=token: now)
        found = library.listing("model", refresh=True)
        if token is None and isinstance(bad, dict) and "access" in bad:
            assert ([row["id"] for row in found["presets"]], found["skipped"]) == (["lamp", "chair"], 0)  # nobody has access there
        else:
            assert ([row["id"] for row in found["presets"]], found["skipped"]) == (["chair"], 1)
    monkeypatch.setattr(preset_store, "_token", lambda: "t")
    with pytest.raises(Problem) as refused:
        preset_store.check("model.lamp")
    assert refused.value.code == ("PRESET_UNREADABLE" if isinstance(bad, dict) and "id" not in bad else "PRESET_NOT_FOUND")
    assert preset_store.check("model.chair")["access"] == "granted"


def test_an_agent_is_told_that_the_list_is_not_complete(cloud: Cloud) -> None:
    server = create_compact_mcp(preset_store._store())

    def listed() -> dict:
        answer = asyncio.run(server.call_tool("model_3d", {"action": "list_presets"}))
        return json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text)["data"]

    cloud.items = [item("chair", "free")]
    assert "skipped" not in listed()
    preset_store.invalidate_catalog()
    cloud.items = [item("chair", "free"), {"id": "model.broken"}]
    found = listed()
    assert (found["total"], found["skipped"]) == (1, 1) and "incomplete" in found["skippedReason"]


# ---------------------------------------------------------------- off sale, and the subscription ended


def test_an_unlocked_asset_that_is_off_sale_says_that_the_subscription_ended(cloud: Cloud) -> None:
    cloud.items = [item("lamp", "paid", 5, access="plan", unlocked=True, subscriptionRequired=True, subscriptionLapsed=True, delisted=True)]
    row, = library.rows("model")
    assert (row["state"], row["delisted"], row["unlocked"], row["subscriptionLapsed"]) == ("expired", True, True, True)


def test_what_the_catalogue_does_not_list_is_asked_of_the_cloud_before_an_export(cloud: Cloud, monkeypatch) -> None:
    """The cloud says why: withdrawn, or the subscription. "There is no such asset" would tell nobody what is missing."""
    cloud.items, answers = [], []
    monkeypatch.setattr(cloud, "post", lambda path, **_: answers.pop(0), raising=False)
    lapsed = {"access": "plan", "unlocked": True, "subscriptionRequired": True, "subscriptionLapsed": True}
    for answer, code in ((httpx.Response(410), "PRESET_WITHDRAWN"), (httpx.Response(403, json=lapsed), "NOT_ENTITLED")):
        answers.append(answer)
        with pytest.raises(Problem) as refused:
            preset_store.require_live_grant("model.lamp", force=True)
        assert refused.value.code == code and not answers
    assert refused.value.extra["reason"] == "subscription_lapsed"
