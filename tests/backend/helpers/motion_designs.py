"""Hand-written motion designs for tests, which have nothing to do with one another."""
from __future__ import annotations

import json
import math
from typing import Any

from PIL import Image
from places import TESTS

from core_daemon.motion_design import look

BEATS = [{"t": 0, "name": "start", "shows": "as it begins"}]
FIXTURES = TESTS / "fixtures/motion"


def design(name: str) -> dict[str, Any]:
    """An independent copy of tests/fixtures/motion/<name>.json: slash, walk or jump."""
    return json.loads((FIXTURES / f"{name}.json").read_text("utf8"))


def plain_pictures(monkeypatch) -> None:
    """A plain picture for every frame of a motion. Drawing the body takes seconds, and test_motion_design has it drawn."""
    monkeypatch.setattr(look, "picture", lambda motion, frame, view, *, size=(340, 340), **_: Image.new("RGB", size, (frame % 256, 90, 40)))


def from_clip(clip: str, seconds: float, *, loop: bool = False, **parts) -> dict[str, Any]:
    """A design that is a recorded clip but for `parts`."""
    return {"seconds": seconds, "loop": loop, "beats": [{"t": 0, "name": "start", "shows": "as recorded"}],
            "clips": [{"clip": clip, "at": 0, "from": 0, "to": seconds, **({"travel": True} if loop else {})}], **parts}


def bent(given: dict[str, Any], degrees: float, *, start=(0.0, 0.0), face: float = 0.0, keys: int = 5) -> dict[str, Any]:
    """A design that goes straight along z, on an arc instead that begins at `start` in the direction `face` and turns by
    `degrees` to the left until its end."""
    way, end = given["path"][-1]["at"][1], given["path"][-1]["t"]

    def placed(x, z):
        turned, radius, first = math.radians(degrees * z / way), way / math.radians(degrees), math.radians(face)
        across, along = radius - (radius - x) * math.cos(turned), (radius - x) * math.sin(turned)
        return (start[0] + across * math.cos(first) + along * math.sin(first), start[1] - across * math.sin(first) + along * math.cos(first),
                face + degrees * z / way)

    out = {**given, "path": []}
    for i in range(keys):
        x, z, yaw = placed(0, way * i / (keys - 1))
        out["path"].append({"t": end * i / (keys - 1), "at": [x, z], "face": yaw})
    for foot in ("leftFoot", "rightFoot"):
        out[foot] = []
        for item in given[foot]:
            x, z, yaw = placed(item["at"][0], item["at"][2])
            out[foot].append({**item, "at": [x, item["at"][1], z], "yaw": item["yaw"] + yaw})
    return out
