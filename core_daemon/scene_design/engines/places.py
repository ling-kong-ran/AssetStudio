"""Sums that every engine needs of the manifest, in the axes of the scene."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...workflow.edits import read_glb_bytes, write_glb_bytes
from ..glb import SHINES
from ..spread import with_copies

DARK = 0.002  # light that is no longer seen


def around(degrees: float) -> np.ndarray:
    """The axes, as columns, of something turned around the vertical."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def axes(rotation) -> np.ndarray:
    """The axes of [..., (x, y, z, w)]."""
    x, y, z, w = np.moveaxis(np.asarray(rotation, float), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def towards(at, to) -> np.ndarray:
    """The axes of a lamp that shines along its -z."""
    back = np.subtract(at, to).astype(float)
    back /= np.linalg.norm(back)
    side = np.cross([0, 0, 1] if abs(back[1]) > 0.999 else [0, 1, 0], back)
    side /= np.linalg.norm(side)
    return np.stack([side, np.cross(back, side), back], 1)


def reach(light: dict[str, Any], shown: float) -> float:
    """Metres that a lamp reaches; where none are given, until nothing of it is seen. `shown`: `light` of the manifest."""
    return light.get("range") or max(10.0, 2 * math.sqrt(light["strength"] * shown / math.pi / DARK))


def frames_of(shots: list[dict[str, Any]], shot: dict[str, Any]) -> list[int]:
    """The frames in which the camera of a shot moves: into a shot that goes on from here it moves along, or it would stand still for one."""
    follows = next((one for one in shots if one["from"] == shot["to"]), None)
    return list(range(shot["from"], shot["to"] + (1 if follows and not follows["cut"] else 0)))


def set_model(raw: bytes, nodes: list[dict[str, Any]], light: float) -> bytes:
    """The model of a set for an engine that reads GLB: every copy a node, surfaces that shine by themselves in the light of the picture
    (`light` of the manifest), and `shadow` in the extras of every node, whether it throws one."""
    about, doc, shining = {node["name"]: node for node in nodes}, read_glb_bytes(raw), set()
    for node in doc.gltf["nodes"]:
        said = about[node["name"]]
        node["extras"] = {"shadow": said["shadow"]}
        if not said.get("model"):
            shining |= {part["material"] for part in doc.gltf["meshes"][node["mesh"]]["primitives"]}
    for index in shining:
        if own := doc.gltf["materials"][index].get("extensions", {}).get(SHINES):
            own["emissiveStrength"] *= light
    return with_copies(write_glb_bytes(doc))
