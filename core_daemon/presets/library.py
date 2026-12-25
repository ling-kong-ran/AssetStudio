"""The finished assets as the app lists them, one shape of row for every kind."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from . import store
from ..i18n import display_tags, tr
from ..store import Problem


@dataclass(frozen=True)
class Family:
    """A kind of asset. `module` has `own_fields(entry)`, the fields only this kind has. `switch` names a function of the
    module that says whether the kind is offered. `cloud`: the cloud has assets of this kind too, else all of them ship
    with the app. `thumb`: every asset of this kind has a picture. `preview`: it can be tried in a viewport, and for that
    the cloud hands it to anybody, without a login and at full quality; of any other kind that would give the asset away.
    `per_use`: a paid one is charged for each time it is used, so it cannot be unlocked for good. Nothing charges for a use
    yet, so until something does nobody has a paid one and no list shows it."""

    module: str
    switch: str | None = None
    cloud: bool = True
    thumb: bool = True
    preview: bool = False
    per_use: bool = False

    def load(self) -> ModuleType:
        return importlib.import_module(self.module)


FAMILIES = {
    "model": Family("core_daemon.model_library", preview=True),
    "motion": Family("core_daemon.motion_library", preview=True),
    "vfx": Family("core_daemon.vfx_library", preview=True),
    "sfx": Family("core_daemon.sound_design.clips", cloud=False),
    "ui": Family("core_daemon.ui_vector", cloud=False),
    "set": Family("core_daemon.scene_design.shipped", cloud=False),
    "workflow": Family("core_daemon.workflow.packs", switch="enabled", per_use=True),
    "skill": Family("core_daemon.agent_skills", cloud=False, thumb=False),
}


def charged_per_use(family: str, tier: str) -> bool:
    """Of the kinds only the cloud keeps, none is."""
    kind = FAMILIES.get(family)
    return kind is not None and kind.per_use and store.is_paid_tier(tier)


Unreadable = store.Unreadable


def fields(entry: dict[str, Any], *names: str) -> dict[str, Any]:
    """These fields of an entry's `meta`, every one of which it has to have."""
    missing = [name for name in names if name not in entry["meta"]]
    if missing:
        raise Unreadable(entry["id"], *missing)
    return {name: entry["meta"][name] for name in names}


def row(entry: dict[str, Any]) -> dict[str, Any]:
    """An entry of the store as every list shows it. `name` and `description` are the Chinese texts that are stored with
    what a user makes of the asset; `i18n` has them in every language. `state` and `access` are the store's. `delisted`: it is no longer offered to anybody else, this
    account keeps it because it may use it, or could with a subscription."""
    meta, texts = entry.get("meta"), entry.get("i18n")
    missing = [name for name, there in (("slug", bool(entry.get("slug"))), ("meta", isinstance(meta, dict)),
                                        ("i18n", isinstance(texts, dict))) if not there]
    for name, known in (("tier", store.TIERS), ("access", store.ACCESS)):
        if entry.get(name) not in known:
            missing.append(f"{name} ({', '.join(known)})")
    if missing:
        raise Unreadable(entry["id"], *missing)
    zh, tags = texts.get("zh-CN") or {}, list(meta.get("tags") or [])
    family = store.family_of(entry["id"])
    return {
        "id": entry["slug"], "assetId": entry["id"], "family": family, "name": zh.get("name") or entry["slug"],
        "description": zh.get("description") or "", "i18n": texts, "tags": tags, "tagLabels": display_tags(texts, tags),
        "drop": meta.get("drop"), "thumb": bool(entry.get("thumbUrl")), "bundled": bool(entry.get("bundled")),
        "delisted": bool(entry.get("delisted")),
        **{key: entry.get(key) for key in ("tier", "price", "access", "state", "unlocked", "subscriptionRequired",
                                           "subscriptionLapsed")},
        "progress": entry.get("progress"),
        **_family(family).load().own_fields(entry),
    }


def listing(family: str, *, refresh: bool = False, bundled_only: bool = False) -> dict[str, Any]:
    """{"presets", "skipped"}: what ships with the app, then the account's catalogue, or signed out the public one.
    `bundled_only` answers at once, without the cloud. `skipped` counts the entries that cannot be read. What is
    charged for by use is neither listed nor counted: nobody could get it. Until the operator opens subscriptions the cloud
    names no paid asset at all, except to an account that has one."""
    kind = _family(family)
    if kind.switch and not getattr(kind.load(), kind.switch)():
        return {"presets": [], "skipped": 0}
    if bundled_only or not kind.cloud:
        entries = list(store.bundled(family).values())
    else:
        entries = store.catalog(family, refresh=refresh) if store.signed_in() else []
        if not store.signed_in():  # the cloud may have ended the session just now
            entries = store.public_catalog(family, refresh=refresh)
    rows, skipped = [], 0
    for entry in entries:
        if entry.get("tier") == "paid" and charged_per_use(family, "paid"):
            continue
        try:
            rows.append(row(entry))
        except Unreadable:
            skipped += 1
    return {"presets": rows, "skipped": skipped}


def rows(family: str) -> list[dict[str, Any]]:
    return listing(family)["presets"]


def get(asset_id: str) -> dict[str, Any]:
    """One row, or the store's error (AUTH_REQUIRED, OFFLINE_NOT_CACHED, PRESET_NOT_FOUND)."""
    return row(store.get(asset_id))


def find(asset_id: str) -> dict[str, Any] | None:
    """What the list says of one asset, signed in or not, None when it is not listed. The cloud is not asked for one that
    ships with the app."""
    family = store.family_of(asset_id)
    ours = store.bundled(family).get(asset_id)
    return row(ours) if ours else next((r for r in rows(family) if r["assetId"] == asset_id), None)


def check(asset_id: str) -> dict[str, Any]:
    """Its row when it can be used now, else the error a use would fail with, without downloading anything."""
    return row(store.check(asset_id))


def unlock(asset_id: str, expected: int | None = None) -> dict[str, Any]:
    """Spends the credits; what the account service says about it, and the asset's row as it is now under `preset`."""
    result = store.unlock(asset_id, expected=expected)
    return {**{key: value for key, value in result.items() if key not in ("licence", "entry")}, "preset": row(result["entry"])}


def _family(name: str) -> Family:
    if name not in FAMILIES:
        raise Problem(422, tr("没有 {value} 这类素材，可用 {names}", value=name[:40], names="、".join(FAMILIES)), code="PRESET_FAMILY")
    return FAMILIES[name]
