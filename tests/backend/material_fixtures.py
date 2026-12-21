"""Test-only material stack fixtures (moved out of product code/data under AUTHORED, NOT PICKED).

Product code ships ONLY layer types and mask sources (`core_daemon/data/materials.json`).
These fixtures exist strictly for deterministic unit tests and stage-verification sheets.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

FIXTURES_JSON = Path(__file__).resolve().parent / "fixtures" / "material_stacks.json"
_CACHE: dict[str, Any] | None = None


def load_fixture_stacks() -> dict[str, dict[str, Any]]:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(FIXTURES_JSON.read_text(encoding="utf-8")).get("fixtures", {})
    return _CACHE


def list_fixture_names() -> list[str]:
    return sorted(load_fixture_stacks().keys())


def build_fixture_part(
    name: str,
    *,
    color_overrides: list[str] | None = None,
    extra_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Return a fresh explicit authored material dict (`{'layers': [...], 'tags': [...]}`) from a test fixture."""
    fixtures = load_fixture_stacks()
    if name not in fixtures:
        raise KeyError(f"Unknown test fixture stack: {name!r}")
    spec = copy.deepcopy(fixtures[name])
    layers = spec["layers"]
    if color_overrides:
        c0 = color_overrides[0]
        c1 = color_overrides[1] if len(color_overrides) > 1 else c0
        c2 = color_overrides[2] if len(color_overrides) > 2 else c1
        if layers and "color" in layers[0]:
            layers[0]["color"] = c0
        if layers and "secondary_color" in layers[0] and len(color_overrides) > 1:
            layers[0]["secondary_color"] = c1
        if layers and "attenuation_color" in layers[0] and len(color_overrides) > 1:
            layers[0]["attenuation_color"] = c1
        for lyr in layers[1:]:
            if lyr.get("type") == "wear" and len(color_overrides) > 2:
                lyr["color"] = c2
    tags = sorted(set(spec.get("tags") or []) | set(extra_tags or []))
    return {"layers": layers, "tags": tags}


def build_synthetic_bakes(
    size: int = 128,
    *,
    shape: str = "cube",
    part_names: list[str] | None = None,
    bar_angle_deg: float = 90.0,
    bar_aspect: float = 6.0,
) -> dict[str, Any]:
    """Build deterministic synthetic Stage 2 geometry bakes in pure NumPy for unit tests.

    Supported shapes:
      - "cube": beveled box with convex edges, concave groove, upward top face, height gradient, thickness.
      - "bar": elongated bevelled bar masked to its own silhouette at `bar_angle_deg` (0=horiz, 90=vert).
      - "two_island_box": two separate UV islands meeting along an identical 3D world seam (for seam continuity tests).
      - "ice_and_metal": two parts side-by-side (`MetalPlate` + `IceShard`) with proximity field.
    """
    import math
    import numpy as np
    from studio_bakes import compute_material_proximity

    sz = int(size)
    u = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    v = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    uu, vv = np.meshgrid(u, v)

    covered = np.ones((sz, sz), dtype=bool)
    pos = np.zeros((sz, sz, 3), dtype=np.float32)
    nor = np.zeros((sz, sz, 3), dtype=np.float32)
    tan = np.zeros((sz, sz, 3), dtype=np.float32)
    bit = np.zeros((sz, sz, 3), dtype=np.float32)
    ao = np.ones((sz, sz), dtype=np.float32)
    curv = np.zeros((sz, sz), dtype=np.float32)
    thk = np.full((sz, sz), 0.7, dtype=np.float32)
    part_id = np.zeros((sz, sz), dtype=np.int32)
    slot_id = np.zeros((sz, sz), dtype=np.int32)
    tnorm = np.zeros((sz, sz, 3), dtype=np.float32)
    tnorm[:, :, 0] = 0.5
    tnorm[:, :, 1] = 0.5
    tnorm[:, :, 2] = 1.0
    proximity: dict[str, np.ndarray] = {}

    if shape == "two_island_box":
        # Two disjoint UV islands (left [0.06, 0.44] and right [0.56, 0.94]) that represent
        # two adjacent halves of a continuous 3D surface meeting cleanly at X = 0.0!
        # Right edge of island 0 (u=0.44) has X = 0.0; left edge of island 1 (u=0.56) has X = 0.0!
        # Even better: island 1 is rotated 90 degrees in UV space to verify UV-rotation invariance!
        covered[:] = False
        m0 = (uu >= 0.06) & (uu <= 0.44) & (vv >= 0.12) & (vv <= 0.88)
        m1 = (uu >= 0.56) & (uu <= 0.94) & (vv >= 0.12) & (vv <= 0.88)
        covered = m0 | m1

        # Island 0: X in [-0.5, 0.0], Z in [0.0, 1.0], Y = 0.0
        tx0 = (uu[m0] - 0.06) / (0.44 - 0.06)  # 0..1 -> X in [-0.5, 0.0]
        tz0 = (vv[m0] - 0.12) / (0.88 - 0.12)  # 0..1 -> Z in [0.0, 1.0]
        pos[m0, 0] = -0.5 + 0.5 * tx0
        pos[m0, 1] = 0.0
        pos[m0, 2] = tz0
        nor[m0] = (0.0, -1.0, 0.0)
        tan[m0] = (1.0, 0.0, 0.0)
        bit[m0] = (0.0, 0.0, 1.0)

        # Island 1: adjacent half X in [0.0, +0.5], Z in [0.0, 1.0], Y = 0.0
        # Rotated 90 deg in UV so V maps to X and U maps to Z!
        tx1 = (vv[m1] - 0.12) / (0.88 - 0.12)  # 0..1 -> X in [0.0, +0.5]
        tz1 = (uu[m1] - 0.56) / (0.94 - 0.56)  # 0..1 -> Z in [0.0, 1.0]
        pos[m1, 0] = 0.5 * tx1
        pos[m1, 1] = 0.0
        pos[m1, 2] = tz1
        nor[m1] = (0.0, -1.0, 0.0)
        tan[m1] = (0.0, 0.0, 1.0)
        bit[m1] = (1.0, 0.0, 0.0)

        part_id[~covered] = -1
        slot_id[~covered] = -1
        pnames = part_names or ["SeamPanel"]
        paxes = {
            0: {
                "name": pnames[0],
                "centroid": [0.0, 0.0, 0.5],
                "axes": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                "local_min": [-0.5, -0.5, -0.01],
                "local_max": [0.5, 0.5, 0.01],
                "local_span": [1.0, 1.0, 0.02],
                "world_min": [-0.5, 0.0, 0.0],
                "world_max": [0.5, 0.0, 1.0],
            }
        }
        bbox_min = np.array([-0.5, -0.05, 0.0], np.float32)
        bbox_max = np.array([0.5, 0.05, 1.0], np.float32)
    elif shape == "ice_and_metal":
        # Left half: MetalPlate at X in [-1.0, 0.0]; Right half: IceShard at X in [0.0, 1.0]
        m0 = uu < 0.5
        m1 = ~m0
        pos[:, :, 0] = (uu - 0.5) * 2.0
        pos[:, :, 1] = 0.0
        pos[:, :, 2] = vv
        nor[:, :, 1] = -1.0
        # Top strip faces upward
        top_strip = vv > 0.75
        nor[top_strip] = (0.0, 0.0, 1.0)
        tan[:, :, 0] = 1.0
        bit[:, :, 2] = 1.0
        bit[top_strip] = (0.0, 1.0, 0.0)
        part_id[m0] = 0
        part_id[m1] = 1
        slot_id[m0] = 0
        slot_id[m1] = 1
        thk[m1] = np.clip(1.0 - np.abs(uu[m1] - 0.75) * 4.0, 0.05, 1.0)
        pnames = part_names or ["MetalPlate", "IceShard"]
        bbox_min = np.array([-1.0, -0.1, 0.0], np.float32)
        bbox_max = np.array([1.0, 0.1, 1.0], np.float32)
        proximity["ice"] = compute_material_proximity(pos, covered, pos[m1], bbox_min, bbox_max, falloff=0.5)
        proximity[f"part:{pnames[1].lower()}"] = proximity["ice"]
        proximity[f"part:{pnames[0].lower()}"] = compute_material_proximity(pos, covered, pos[m0], bbox_min, bbox_max, falloff=0.5)
        paxes = {
            0: {
                "name": pnames[0],
                "centroid": [-0.5, 0.0, 0.5],
                "axes": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                "local_min": [-0.5, -0.5, -0.1],
                "local_max": [0.5, 0.5, 0.1],
                "local_span": [1.0, 1.0, 0.2],
                "world_min": [-1.0, -0.1, 0.0],
                "world_max": [0.0, 0.1, 1.0],
            },
            1: {
                "name": pnames[1],
                "centroid": [0.5, 0.0, 0.5],
                "axes": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                "local_min": [-0.5, -0.5, -0.1],
                "local_max": [0.5, 0.5, 0.1],
                "local_span": [1.0, 1.0, 0.2],
                "world_min": [0.0, -0.1, 0.0],
                "world_max": [1.0, 0.1, 1.0],
            },
        }
    elif shape == "bar":
        # Elongated bevelled bar tilted in front plane at `bar_angle_deg` (image convention: 0=horiz, 90=vert;
        # note v increases upward in UV/world Z, so image y_down = 1 - v).
        aspect = float(np.clip(float(bar_aspect), 3.2, 10.0))
        rad = math.radians(float(bar_angle_deg))
        dx = uu - np.float32(0.5)
        dy_down = np.float32(0.5) - vv
        along = dx * np.float32(math.cos(rad)) + dy_down * np.float32(math.sin(rad))
        across = -dx * np.float32(math.sin(rad)) + dy_down * np.float32(math.cos(rad))
        half_len = np.float32(0.45)
        half_w = np.float32(half_len / aspect)
        covered = (np.abs(along) <= half_len) & (np.abs(across) <= half_w)

        pos[:, :, 0] = uu - np.float32(0.5)
        pos[:, :, 1] = np.float32(0.0)
        pos[:, :, 2] = vv
        s_across = np.clip(across / np.maximum(half_w, np.float32(1e-4)), -1.0, 1.0)
        ex = np.float32(-math.sin(rad))
        ez = np.float32(-math.cos(rad))
        nx_c = s_across * np.float32(0.35) * ex
        nz_c = s_across * np.float32(0.35) * ez
        ny_c = -np.sqrt(np.maximum(np.float32(1.0) - nx_c * nx_c - nz_c * nz_c, np.float32(0.05)))
        nor[:, :, 0] = nx_c
        nor[:, :, 1] = ny_c
        nor[:, :, 2] = nz_c
        tan[:, :, 0] = np.float32(1.0)
        bit = np.cross(nor, tan).astype(np.float32)
        bit /= np.maximum(np.linalg.norm(bit, axis=-1, keepdims=True), np.float32(1e-8))

        edge_margin = np.minimum(half_w - np.abs(across), half_len - np.abs(along))
        curv = np.where(
            covered,
            np.clip(np.float32(1.0) - edge_margin / np.maximum(half_w * np.float32(0.35), np.float32(1e-4)), 0.0, 1.0),
            0.0,
        )
        ao = np.where(covered, np.float32(0.95) - curv * np.float32(0.10), np.float32(1.0))
        thk = np.where(covered, np.clip(np.float32(1.0) - np.abs(s_across) * np.float32(0.6), 0.1, 1.0), np.float32(0.1))
        part_id[~covered] = -1
        slot_id[~covered] = -1
        pnames = part_names or ["StripPart"]
        e_maj = np.array([math.cos(rad), 0.0, -math.sin(rad)], dtype=np.float64)
        e_min = np.array([-math.sin(rad), 0.0, -math.cos(rad)], dtype=np.float64)
        e_dep = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        bbox_min = np.array([-0.5, -0.05, 0.0], np.float32)
        bbox_max = np.array([0.5, 0.05, 1.0], np.float32)
        paxes = {
            0: {
                "name": pnames[0],
                "centroid": [0.0, 0.0, 0.5],
                "axes": [e_maj.tolist(), e_min.tolist(), e_dep.tolist()],
                "frame_axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "local_min": [float(-half_len), float(-half_w), -0.05],
                "local_max": [float(half_len), float(half_w), 0.05],
                "local_span": [float(2.0 * half_len), float(2.0 * half_w), 0.10],
                "world_min": [-0.5, -0.05, 0.0],
                "world_max": [0.5, 0.05, 1.0],
            }
        }
    else:
        # Synthetic cube/panel with rich variation across all geometry channels
        pos[:, :, 0] = uu - 0.5
        pos[:, :, 1] = (vv - 0.5) * 0.2
        pos[:, :, 2] = vv
        # Smooth normal tilt from front-facing (bottom) to upward-facing (top)
        nz = np.clip((vv - 0.3) / 0.4, 0.0, 1.0)
        ny = -np.sqrt(np.maximum(1.0 - nz * nz, 0.0))
        nor[:, :, 0] = 0.0
        nor[:, :, 1] = ny
        nor[:, :, 2] = nz
        tan[:, :, 0] = 1.0
        bit = np.cross(nor, tan).astype(np.float32)
        bit /= np.maximum(np.linalg.norm(bit, axis=-1, keepdims=True), 1e-8)

        # Convex ridge near borders, concave crease down center u=0.5
        border_dist = np.minimum(np.minimum(uu, 1.0 - uu), np.minimum(vv, 1.0 - vv))
        convex = np.clip(1.0 - border_dist / 0.12, 0.0, 1.0)
        concave = np.clip(1.0 - np.abs(uu - 0.5) / 0.08, 0.0, 1.0)
        curv = np.clip(convex - concave, -1.0, 1.0)
        ao = np.clip(1.0 - 0.75 * concave - 0.25 * (1.0 - vv), 0.1, 1.0)
        thk = np.clip(border_dist * 2.5, 0.05, 1.0)
        pnames = part_names or ["TestPart"]
        bbox_min = np.array([-0.5, -0.1, 0.0], np.float32)
        bbox_max = np.array([0.5, 0.1, 1.0], np.float32)
        paxes = {
            0: {
                "name": pnames[0],
                "centroid": [0.0, 0.0, 0.5],
                "axes": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                "local_min": [-0.5, -0.5, -0.1],
                "local_max": [0.5, 0.5, 0.1],
                "local_span": [1.0, 1.0, 0.2],
                "world_min": [-0.5, -0.1, 0.0],
                "world_max": [0.5, 0.1, 1.0],
            }
        }

    longest = float(np.max(bbox_max - bbox_min))
    return {
        "size": sz,
        "covered": covered,
        "position_ws": pos,
        "normal_ws": nor,
        "tangent_ws": tan,
        "bitangent_ws": bit,
        "ao": ao,
        "curvature": curv,
        "thickness": thk,
        "tangent_normal": tnorm,
        "part_id": part_id,
        "slot_id": slot_id,
        "part_names": pnames,
        "part_axes": paxes,
        "material_proximity": proximity,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "longest": max(longest, 1e-4),
    }
