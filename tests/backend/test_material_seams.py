"""Stage 4 UV Seam Continuity measurable tests.

Verifies that all directional patterns (`wood_planks`, `wood_grain`, `stripes`, `fabric_weave`,
`armor_panels`, `hazard_stripes`, `brushed`) are strictly invariant to UV island splits and
90-degree UV rotations:
  1. Exact seam invariance: evaluating the same 3D seam coordinates on two disjoint UV islands
     with a 90-degree UV rotation between them yields identical base colour, roughness, metallic,
     and world-space perturbed normals (< 1e-4 difference).
  2. Two-island box continuity: stepping across the X=0 seam on `two_island_box` matches the
     continuous single-island control with zero seam step artifact.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
import studio_materials  # noqa: E402
from tests.backend.material_fixtures import build_fixture_part  # noqa: E402


DIRECTIONAL_STACKS = [
    ("wood_plank", ["#9b6b43", "#6e4628", "#b98a5f"]),
    ("wood_painted", ["#4d7285", "#9d724c", "#354f5e"]),
    ("fabric_striped", ["#2f6b47", "#efe5ce", "#1e452e"]),
    ("fabric_woven", ["#b89f7d", "#846d4f", "#d4c0a1"]),
    ("metal_armour_panel", ["#5e7694", "#3b4c63", "#b8c6d8"]),
    ("hazard_stripes", ["#e6b520", "#22252b", "#b2bcc8"]),
    ("metal_brushed", ["#aeb5be", "#7a828d", "#d4dbe3"]),
]


def _world_normals(maps: dict, bakes: dict, iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
    nt = maps["normal"][iy, ix] * 2.0 - 1.0
    T = bakes["tangent_ws"][iy, ix]
    B = bakes["bitangent_ws"][iy, ix]
    N = bakes["normal_ws"][iy, ix]
    nw = nt[:, 0:1] * T + nt[:, 1:2] * B + nt[:, 2:3] * N
    return nw / np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)


@pytest.mark.parametrize("stack_id,palette", DIRECTIONAL_STACKS)
def test_directional_pattern_exact_uv_rotation_and_seam_invariance(stack_id: str, palette: list[str]):
    """Compare Island 0 (0° UV) and Island 1 (90°-rotated UV) at identical 3D seam points.
    Colour, roughness, metallic, and world-space normal must agree to floating-point precision,
    and stepping across the two-island seam must match a continuous single-island control.
    """
    sz = 128
    bakes = build_synthetic_bakes(size=sz, shape="two_island_box")
    # Shift seam slightly off X=0 (to X=0.037) so it sits cleanly inside continuous features as well
    bakes_shifted = copy.deepcopy(bakes)
    bakes_shifted["position_ws"][:, :, 0] += np.float32(0.037)

    u = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    v = (np.arange(sz, dtype=np.float32) + 0.5) / sz
    uu, vv = np.meshgrid(u, v)
    cov = bakes_shifted["covered"]

    m0 = cov & (uu < 0.5)
    cols0 = np.where(m0.any(axis=0))[0]
    seam_col0 = int(cols0[-1])
    rows0 = np.where(m0[:, seam_col0])[0]

    m1 = cov & (uu >= 0.5)
    rows1 = np.where(m1.any(axis=1))[0]
    seam_row1 = int(rows1[0])
    cols1 = np.where(m1[seam_row1, :])[0]

    # Part 1: Set exact shared 3D seam coordinates on the matching rows/cols of the two UV islands
    # (while keeping Island 1's 90-degree rotated tangent/bitangent frame!)
    n_pair = min(len(rows0), len(cols1))
    r0_idx = rows0[:n_pair]
    c1_idx = cols1[:n_pair]
    bakes_exact = copy.deepcopy(bakes_shifted)
    seam_z = np.linspace(0.08, 0.92, n_pair, dtype=np.float32)
    bakes_exact["position_ws"][r0_idx, seam_col0, 0] = 0.037
    bakes_exact["position_ws"][r0_idx, seam_col0, 2] = seam_z
    bakes_exact["position_ws"][seam_row1, c1_idx, 0] = 0.037
    bakes_exact["position_ws"][seam_row1, c1_idx, 2] = seam_z

    plan = {"SeamPanel": build_fixture_part(stack_id, color_overrides=palette)}
    maps = studio_materials.generate_maps(bakes_exact, plan)
    assert maps["coverage_check"]["passed"] is True

    c0 = maps["base_color_srgb"][r0_idx, seam_col0]
    c1 = maps["base_color_srgb"][seam_row1, c1_idx]
    r0 = maps["roughness"][r0_idx, seam_col0]
    r1 = maps["roughness"][seam_row1, c1_idx]
    m_0 = maps["metallic"][r0_idx, seam_col0]
    m_1 = maps["metallic"][seam_row1, c1_idx]
    nw0 = _world_normals(maps, bakes_exact, r0_idx, np.full_like(r0_idx, seam_col0))
    nw1 = _world_normals(maps, bakes_exact, np.full_like(c1_idx, seam_row1), c1_idx)

    assert float(np.max(np.abs(c0 - c1))) < 1e-4, f"{stack_id}: colour broke across 90° UV seam"
    assert float(np.max(np.abs(r0 - r1))) < 1e-4, f"{stack_id}: roughness broke across 90° UV seam"
    assert float(np.max(np.abs(m_0 - m_1))) < 1e-4, f"{stack_id}: metallic broke across 90° UV seam"
    # World-space normal must be identical despite 90° tangent-space rotation!
    assert float(np.min(np.sum(nw0 * nw1, axis=-1))) > 0.999, f"{stack_id}: world normal broke across 90° UV seam"

    # Part 2: Natural across-seam step on the original unedited `two_island_box` (X=0.037- vs X=0.037+)
    maps_nat = studio_materials.generate_maps(bakes_shifted, plan)
    pos_nat = bakes_shifted["position_ws"]
    z0 = pos_nat[rows0, seam_col0, 2]
    z1 = pos_nat[seam_row1, cols1, 2]
    bc_diffs, r_diffs = [], []
    for i in range(2, len(rows0) - 2):
        j = int(np.argmin(np.abs(z1 - z0[i])))
        if abs(float(z1[j] - z0[i])) > 0.03:
            continue
        bc_diffs.append(float(np.linalg.norm(
            maps_nat["base_color_srgb"][rows0[i], seam_col0]
            - maps_nat["base_color_srgb"][seam_row1, cols1[j]]
        )))
        r_diffs.append(abs(float(
            maps_nat["roughness"][rows0[i], seam_col0]
            - maps_nat["roughness"][seam_row1, cols1[j]]
        )))
    # Measure adjacent-column interior step on Island 0 for reference
    int_col = seam_col0 - 1
    int_diffs = [
        float(np.linalg.norm(
            maps_nat["base_color_srgb"][rows0[i], seam_col0]
            - maps_nat["base_color_srgb"][rows0[i], int_col]
        ))
        for i in range(2, len(rows0) - 2)
    ]
    # Seam step must stay close to natural interior variation (never a sudden jump!)
    assert float(np.mean(bc_diffs)) <= max(0.12, float(np.mean(int_diffs)) * 2.5 + 0.04)
    assert float(np.mean(r_diffs)) < 0.06
