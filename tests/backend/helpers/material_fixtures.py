"""Authored material stacks and synthetic geometry bakes for the material tests.

Importing this module puts `core_daemon/scripts` on the import path, so that `studio_materials` can be imported next.
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np
from places import HELPERS, ROOT

SCRIPTS_DIR = ROOT / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from studio_bakes import compute_material_proximity  # noqa: E402

FIXTURES_JSON = HELPERS / "fixtures" / "material_stacks.json"


def build_fixture_part(name: str, *, color_overrides: list[str] | None = None) -> dict[str, Any]:
    """A fresh authored part, optionally in three other colours: main, secondary and wear."""
    part = json.loads(FIXTURES_JSON.read_text(encoding="utf-8"))[name]
    if color_overrides:
        main, second, worn = color_overrides
        first, *others = part["layers"]
        first["color"] = main
        for key in {"secondary_color", "attenuation_color"} & first.keys():
            first[key] = second
        for wear in others:
            if wear["type"] == "wear":
                wear["color"] = worn
    return part


def layer(kind: str, *, mask: str | dict[str, Any] = "all", blend: str = "normal", opacity: float = 1.0, **params: Any) -> dict[str, Any]:
    """One authored layer; it covers the whole part unless told otherwise."""
    return {
        "type": kind, "mask": {"source": mask} if isinstance(mask, str) else mask, "blend": blend, "opacity": opacity, **params,
    }


def _part_frame(name: str, x: tuple[float, float], half_depth: float, half_span: tuple[float, float, float],
                axes: list | None = None) -> dict[str, Any]:
    """Local frame and bounds of a part one metre tall, as `compute_part_principal_axes` reports them."""
    return {
        "name": name,
        "centroid": [(x[0] + x[1]) / 2, 0.0, 0.5],
        "axes": axes or [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        "local_min": [-half for half in half_span],
        "local_max": list(half_span),
        "local_span": [2.0 * half for half in half_span],
        "world_min": [x[0], -half_depth, 0.0],
        "world_max": [x[1], half_depth, 1.0],
    }


def _cube(bakes: dict[str, Any], uu: np.ndarray, vv: np.ndarray) -> None:
    """Panel with convex borders and a concave crease at u=0.5, turning from the front (v=0) to face up (v=1)."""
    pos, nor = bakes["position_ws"], bakes["normal_ws"]
    pos[..., 0], pos[..., 1], pos[..., 2] = uu - 0.5, (vv - 0.5) * 0.2, vv
    nor[..., 2] = np.clip((vv - 0.3) / 0.4, 0.0, 1.0)
    nor[..., 1] = -np.sqrt(np.maximum(1.0 - nor[..., 2] ** 2, 0.0))
    bakes["tangent_ws"][..., 0] = 1.0
    border = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
    concave = np.clip(1.0 - np.abs(uu - 0.5) / 0.08, 0.0, 1.0)
    bakes["curvature"] = np.clip(np.clip(1.0 - border / 0.12, 0.0, 1.0) - concave, -1.0, 1.0)
    bakes["ao"] = np.clip(1.0 - 0.75 * concave - 0.25 * (1.0 - vv), 0.1, 1.0)
    bakes["thickness"] = np.clip(border * 2.5, 0.05, 1.0)
    bakes["part_axes"] = {0: _part_frame(bakes["part_names"][0], (-0.5, 0.5), 0.1, (0.5, 0.5, 0.1))}


def _bar(bakes: dict[str, Any], uu: np.ndarray, vv: np.ndarray, angle: float, aspect: float) -> None:
    """Bevelled bar masked to its silhouette; `angle` is measured in the image, 0 lying and 90 upright."""
    cos, sin = np.float32(math.cos(math.radians(angle))), np.float32(math.sin(math.radians(angle)))
    dx, dy = uu - 0.5, 0.5 - vv
    along, across = dx * cos + dy * sin, dy * cos - dx * sin
    half_length = np.float32(0.45)
    half_width = np.float32(half_length / aspect)
    covered = (np.abs(along) <= half_length) & (np.abs(across) <= half_width)
    side = np.clip(across / half_width, -1.0, 1.0)
    pos, nor = bakes["position_ws"], bakes["normal_ws"]
    pos[..., 0], pos[..., 2] = dx, vv
    nor[..., 0], nor[..., 2] = -0.35 * side * sin, -0.35 * side * cos
    nor[..., 1] = -np.sqrt(np.maximum(1.0 - nor[..., 0] ** 2 - nor[..., 2] ** 2, 0.05))
    bakes["tangent_ws"][..., 0] = 1.0
    edge = np.minimum(half_width - np.abs(across), half_length - np.abs(along))
    curvature = np.where(covered, np.clip(1.0 - edge / (half_width * 0.35), 0.0, 1.0), 0.0)
    bakes["covered"], bakes["curvature"] = covered, curvature
    bakes["ao"] = np.where(covered, 0.95 - curvature * 0.10, 1.0)
    bakes["thickness"] = np.where(covered, np.clip(1.0 - np.abs(side) * 0.6, 0.1, 1.0), 0.1)
    axes = [[float(cos), 0.0, float(-sin)], [float(-sin), 0.0, float(-cos)], [0.0, -1.0, 0.0]]
    bakes["part_axes"] = {
        0: _part_frame(bakes["part_names"][0], (-0.5, 0.5), 0.05, (float(half_length), float(half_width), 0.05), axes)
    }


def _two_island_box(bakes: dict[str, Any], uu: np.ndarray, vv: np.ndarray) -> None:
    """Front panel cut at X=0 into two UV islands; the right one is turned by 90 degrees in the UV map."""
    pos = bakes["position_ws"]
    rows = (vv >= 0.12) & (vv <= 0.88)
    left, right = rows & (uu >= 0.06) & (uu <= 0.44), rows & (uu >= 0.56) & (uu <= 0.94)
    pos[left, 0], pos[left, 2] = -0.5 + 0.5 * (uu[left] - 0.06) / 0.38, (vv[left] - 0.12) / 0.76
    pos[right, 0], pos[right, 2] = 0.5 * (vv[right] - 0.12) / 0.76, (uu[right] - 0.56) / 0.38
    bakes["covered"] = left | right
    bakes["normal_ws"][left | right] = (0.0, -1.0, 0.0)
    bakes["tangent_ws"][left], bakes["bitangent_ws"][left] = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    bakes["tangent_ws"][right], bakes["bitangent_ws"][right] = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
    bakes["part_axes"] = {0: _part_frame(bakes["part_names"][0], (-0.5, 0.5), 0.05, (0.5, 0.5, 0.01))}


def _ice_and_metal(bakes: dict[str, Any], uu: np.ndarray, vv: np.ndarray) -> None:
    """Metal for X in [-1, 0] touching ice for X in [0, 1]; the top strip faces up."""
    pos, nor, ice, top = bakes["position_ws"], bakes["normal_ws"], uu >= 0.5, vv > 0.75
    pos[..., 0], pos[..., 2] = (uu - 0.5) * 2.0, vv
    nor[..., 1] = -1.0
    nor[top] = (0.0, 0.0, 1.0)
    bakes["tangent_ws"][..., 0] = 1.0
    bakes["part_id"] = ice.astype(np.int32)
    bakes["thickness"][ice] = np.clip(1.0 - np.abs(uu[ice] - 0.75) * 4.0, 0.05, 1.0)
    bakes["part_axes"] = {
        0: _part_frame(bakes["part_names"][0], (-1.0, 0.0), 0.1, (0.5, 0.5, 0.1)),
        1: _part_frame(bakes["part_names"][1], (0.0, 1.0), 0.1, (0.5, 0.5, 0.1)),
    }


_SHAPES = {
    "cube": (_cube, ["TestPart"]),
    "bar": (_bar, ["StripPart"]),
    "two_island_box": (_two_island_box, ["SeamPanel"]),
    "ice_and_metal": (_ice_and_metal, ["MetalPlate", "IceShard"]),
}


def build_synthetic_bakes(size: int, shape: str, *, part_names: list[str] | None = None, **options: float) -> dict[str, Any]:
    """Geometry bakes of a simple shape, computed without Blender. `bar` takes `angle` and `aspect`."""
    texel = (np.arange(size, dtype=np.float32) + 0.5) / size
    uu, vv = np.meshgrid(texel, texel)
    build, names = _SHAPES[shape]
    bakes: dict[str, Any] = {
        "size": size,
        "covered": np.ones((size, size), dtype=bool),
        **{key: np.zeros((size, size, 3), np.float32) for key in ("position_ws", "normal_ws", "tangent_ws", "bitangent_ws")},
        "ao": np.ones((size, size), np.float32),
        "curvature": np.zeros((size, size), np.float32),
        "thickness": np.full((size, size), 0.7, np.float32),
        "tangent_normal": np.broadcast_to(np.float32([0.5, 0.5, 1.0]), (size, size, 3)).copy(),
        "part_id": np.zeros((size, size), np.int32),
        "part_names": list(part_names or names),
        "material_proximity": {},
    }
    build(bakes, uu, vv, **options)
    covered = bakes["covered"]
    if shape != "two_island_box":
        bitangent = np.cross(bakes["normal_ws"], bakes["tangent_ws"])
        bakes["bitangent_ws"] = (bitangent / np.linalg.norm(bitangent, axis=-1, keepdims=True)).astype(np.float32)
    bakes["part_id"][~covered] = -1
    bakes["slot_id"] = bakes["part_id"]
    frames = bakes["part_axes"].values()
    low = np.min([frame["world_min"] for frame in frames], axis=0).astype(np.float32)
    high = np.max([frame["world_max"] for frame in frames], axis=0).astype(np.float32)
    bakes.update(bbox_min=low, bbox_max=high, longest=float((high - low).max()))
    if len(names) > 1:
        for index, name in enumerate(bakes["part_names"]):
            points = bakes["position_ws"][bakes["part_id"] == index]
            bakes["material_proximity"][("part", name)] = compute_material_proximity(
                bakes["position_ws"], covered, points, low, high, falloff=0.5
            )
        bakes["material_proximity"][("tag", "ice")] = bakes["material_proximity"][("part", bakes["part_names"][1])]
    return bakes


def with_tagged_point(bakes, tag, point):
    """A separate tagged source can affect the material while living outside this object's atlas."""
    target = np.array([point], dtype=np.float32)
    low = np.minimum(target[0], bakes["bbox_min"])
    high = np.maximum(target[0], bakes["bbox_max"])
    field = compute_material_proximity(bakes["position_ws"], bakes["covered"], target, low, high, falloff=.5)
    return {**bakes, "material_proximity": {**bakes["material_proximity"], ("tag", tag): field}}


def seam_bakes(size: int, x: float) -> tuple[dict[str, Any], tuple, tuple]:
    """`two_island_box` whose two seam edges hold the same 3D points at `x`, with the texel indices of both edges."""
    bakes = build_synthetic_bakes(size, "two_island_box")
    ys, xs = np.nonzero(bakes["covered"])
    left, right = xs < size // 2, xs >= size // 2
    column, row = xs[left].max(), ys[right].min()
    rows, columns = np.unique(ys[left]), np.unique(xs[right])
    count = min(len(rows), len(columns))
    edges = (rows[:count], np.full(count, column)), (np.full(count, row), columns[:count])
    for edge in edges:
        bakes["position_ws"][(*edge, 0)] = x
        bakes["position_ws"][(*edge, 2)] = np.linspace(0.08, 0.92, count, dtype=np.float32)
    return bakes, *edges
