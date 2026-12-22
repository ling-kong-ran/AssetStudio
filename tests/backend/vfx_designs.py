"""Effects for tests that need a finished one. Finished presets are cloud presets (docs/PRESET_DELIVERY.md) and the
repository ships none, so these are the designs of tests/fixtures/vfx."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/vfx"


def synthetic(name: str) -> dict[str, Any]:
    """An independent copy of an effect: name, category, color and graph."""
    return json.loads((FIXTURES / f"{name}.json").read_text("utf8"))


def ramp(size: int = 32) -> str:
    """A small grey ramp as an embedded PNG."""
    out = io.BytesIO()
    Image.linear_gradient("L").resize((size, size)).convert("LA").save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def textured(name: str = "shield") -> dict[str, Any]:
    """An effect with a layer that draws a picture (the form a cloud preset's zip is made from)."""
    item = synthetic(name)
    layer = next(x for x in item["graph"]["layers"] if (x.get("look") or {}).get("mask"))
    layer["look"]["mask"] = {"type": "image", "texture": "ramp", "grid": [1, 1], "cycles": 1}
    item["graph"]["textures"] = {"ramp": {"prompt": "a grey ramp", "url": ramp()}}
    return item


def planned(name: str) -> dict[str, Any]:
    """What core_daemon.vfx.api.planned answers when the model designs that effect."""
    item = synthetic(name)
    first = item["graph"]["design"]["phases"][0]
    beats = [{"phase": first["id"], "frame": f, "shows": "test"} for f in (0, first["frames"] - 1)]
    return {**item, "beats": beats, "notices": [], "planner": "fixed", "model": "fixed", "calls": 1}
