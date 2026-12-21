"""Designs for tests that need finished effects. Finished presets are cloud presets (docs/PRESET_DELIVERY.md): the
repository ships none, so these come from two places.

    pack_designs()      the designs of the content pack's `vfx` family (ASSET_STUDIO_CONTENT_DIR, else the
                        repository's content/); {} when there is none, and the tests that need the real content skip.
    synthetic(name)     small designs built here, so every test runs with no content pack and no network.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from core_daemon import vfx_library, vfx_volume

REPO = Path(__file__).resolve().parents[2]


def content_pack() -> Path | None:
    configured = os.environ.get("ASSET_STUDIO_CONTENT_DIR")
    for path in (Path(configured) if configured else None, REPO / "content"):
        if path and (path / "vfx").is_dir():
            return path
    return None


@lru_cache(maxsize=1)
def pack_designs() -> dict[str, dict[str, Any]]:
    """slug -> {"graph": the design (pictures inline), "meta": the asset's meta.json document} from the content pack."""
    pack = content_pack()
    out: dict[str, dict[str, Any]] = {}
    for folder in sorted((pack / "vfx").iterdir()) if pack else []:
        payload = next(folder.glob("payload.*"), None)
        if payload and (folder / "meta.json").is_file():
            out[folder.name] = {"graph": vfx_library.parse_payload(payload.read_bytes()),
                                "doc": json.loads((folder / "meta.json").read_text(encoding="utf-8"))}
    return out


@pytest.fixture
def pack_gas(monkeypatch):
    """The content pack's gas volumes as if this account had downloaded them, so a pack design that burns or smokes
    can be checked and exported with no cloud. Nothing changes when there is no content pack."""
    pack = content_pack()
    folder = pack / "vfx_volume" if pack else None
    entries, files = {}, {}
    for asset in sorted(folder.iterdir()) if folder and folder.is_dir() else []:
        meta = json.loads((asset / "meta.json").read_text(encoding="utf-8"))["meta"]
        entries[asset.name] = {"file": asset.name + ".png", **{k: meta[k] for k in vfx_volume.ENTRY_KEYS if k in meta}}
        files[asset.name] = asset / "payload.png"
    real = vfx_volume.gas_png
    monkeypatch.setattr(vfx_volume, "_provisional", entries)
    monkeypatch.setattr(vfx_volume, "gas_png", lambda name: files[name].read_bytes() if name in files else real(name))


def pack_params(*, only: set[str] | None = None) -> list[Any]:
    """pytest parameters for the pack's designs; one skipped parameter when there is no content pack."""
    slugs = [s for s in pack_designs() if only is None or s in only]
    return slugs or [pytest.param(None, marks=pytest.mark.skip(reason="no content pack next to the repository"))]


def mask(name: str, size: int = 32) -> dict[str, Any]:
    """A layer texture: a small synthetic grey ramp as an embedded PNG."""
    image = Image.linear_gradient("L").resize((size, size)).convert("RGB")
    out = io.BytesIO()
    image.save(out, "PNG")
    return {"url": "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii"), "label": name}


@lru_cache(maxsize=1)
def _fixtures():
    return json.loads((REPO / "tests/fixtures/vfx-designs.json").read_text("utf8"))


SYNTHETIC = {key: item["name"] for key, item in _fixtures()["items"].items()}


def synthetic(name: str) -> dict[str, Any]:
    """Independent copy of an authored test graph. Never run a text planner in fixture setup."""
    data = _fixtures()
    return copy.deepcopy({**data["items"][name], "graph": data["designs"][name]})


def form(key: str, kind: str) -> dict[str, Any]:
    data = json.loads((REPO / "tests/backend/data/vfx_forms.json").read_text("utf8"))[key]
    return dict(name=key, kind=kind, category="战斗特效", color=data["color"], graph=data["graph"])


def roof_rain():
    item = synthetic("rain")
    item["graph"]["design"]["roof"] = dict(width=.43, depth=.52, height=.72)
    return item


def band(layout):
    item = synthetic("campfire")
    for layer in item["graph"]["layers"][3:]:
        layer["layout"] = layout
        layer["nodes"][0]["params"]["count"] = 8
    return item


def textured(name: str = "shield") -> dict[str, Any]:
    """A synthetic item whose second layer carries a texture picture (the form a cloud preset's zip is made from)."""
    item = synthetic(name)
    item["graph"]["layers"][1]["texture"] = {**mask("test_ramp"), "strength": 1, "tile": 1, "alphaFromLuma": False}
    return item
