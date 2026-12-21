"""Stage 3 Mask Sources measurable tests.

Verifies every declarative mask source (`all`, `curvature_convex`, `curvature_concave`, `ao`,
`thickness`, `normal_up`, `normal_dir`, `height_gradient`, `noise_3d`, `cells_3d`, `part_id`,
`edge_band`, `near_material`) and combinator (`and`, `or`, `invert`, `subtract`) on synthetic shapes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.backend.material_fixtures import build_synthetic_bakes  # noqa: E402
import studio_materials  # noqa: E402


def _eval_on_bakes(bakes: dict, mask_spec: dict, part_idx: int = 0) -> np.ndarray:
    cov = bakes["covered"] & (bakes["part_id"] == part_idx)
    pinfo = bakes["part_axes"][part_idx]
    pos = bakes["position_ws"][cov]
    nor = bakes["normal_ws"][cov]
    centroid = np.asarray(pinfo["centroid"], dtype=np.float32)
    basis = np.asarray(pinfo["axes"], dtype=np.float32)
    lmin = np.asarray(pinfo["local_min"], dtype=np.float32)
    lspan = np.maximum(np.asarray(pinfo["local_span"], dtype=np.float32), 1e-4)
    local_norm = np.clip(((pos - centroid) @ basis.T - lmin) / lspan, 0.0, 1.0)
    prox = {k: arr[cov] for k, arr in (bakes.get("material_proximity") or {}).items()}
    vals = studio_materials.evaluate_mask(
        mask_spec,
        pos_ws=pos,
        nor_ws=nor,
        ao=bakes["ao"][cov],
        curvature=bakes["curvature"][cov],
        thickness=bakes["thickness"][cov],
        local_norm=local_norm,
        part_name=bakes["part_names"][part_idx],
        part_id_val=part_idx,
        bbox_min=bakes["bbox_min"],
        bbox_max=bakes["bbox_max"],
        longest=bakes["longest"],
        proximity=prox,
    )
    out = np.zeros(bakes["covered"].shape, dtype=np.float32)
    out[cov] = vals
    return out


def test_every_geometry_mask_source_on_synthetic_cube():
    bakes = build_synthetic_bakes(size=96, shape="cube")
    h, w = bakes["covered"].shape

    # 1. all
    m_all = _eval_on_bakes(bakes, {"source": "all"})
    assert np.allclose(m_all, 1.0)

    # 2. curvature_convex: peaks at outer borders, zero in interior crease
    m_conv = _eval_on_bakes(bakes, {"source": "curvature_convex", "low": 0.2, "high": 0.8})
    assert float(m_conv[2, w // 4]) > 0.75
    assert float(m_conv[h // 2, w // 2]) < 0.05

    # 3. curvature_concave: peaks down center groove u=0.5, zero at outer borders
    m_conc = _eval_on_bakes(bakes, {"source": "curvature_concave", "low": 0.2, "high": 0.8})
    assert float(m_conc[h // 2, w // 2]) > 0.80
    assert float(m_conc[h // 2, 4]) < 0.05

    # 4. ao: high in occluded center groove / bottom, low at open top interior
    m_ao = _eval_on_bakes(bakes, {"source": "ao", "low": 0.15, "high": 0.75})
    assert float(m_ao[h // 2, w // 2]) > float(m_ao[int(h * 0.85), w // 4]) + 0.45

    # 5. thickness: thick in center interior, thin at edges
    m_thk = _eval_on_bakes(bakes, {"source": "thickness", "low": 0.2, "high": 0.8})
    assert float(m_thk[h // 2, w // 2]) > 0.85
    assert float(m_thk[1, 1]) < 0.05

    # 6. normal_up: high on top rows (nz -> 1), zero on bottom rows (nz -> 0)
    m_up = _eval_on_bakes(bakes, {"source": "normal_up", "low": 0.4, "high": 0.85})
    assert float(m_up[int(h * 0.85), w // 2]) > 0.95
    assert float(m_up[int(h * 0.15), w // 2]) < 0.05

    # 7. normal_dir: front-facing (-Y) lights up bottom rows, zero on top rows
    m_front = _eval_on_bakes(bakes, {"source": "normal_dir", "dir": [0.0, -1.0, 0.0], "low": 0.5, "high": 0.9})
    assert float(m_front[int(h * 0.15), w // 2]) > 0.95
    assert float(m_front[int(h * 0.85), w // 2]) < 0.05

    # 8. height_gradient: monotonically increases from bottom (v=0) to top (v=1)
    m_hg = _eval_on_bakes(bakes, {"source": "height_gradient", "low": 0.1, "high": 0.9})
    assert float(m_hg[int(h * 0.92), w // 2]) > 0.95
    assert float(m_hg[int(h * 0.08), w // 2]) < 0.05

    # 9. noise_3d: non-constant bounded field in [0, 1]
    m_noise = _eval_on_bakes(bakes, {"source": "noise_3d", "scale": 8.0, "octaves": 3, "low": 0.25, "high": 0.75})
    assert 0.0 <= float(m_noise.min()) and float(m_noise.max()) <= 1.0
    assert float(m_noise.std()) > 0.15

    # 10. cells_3d: edge mode highlights narrow Voronoi boundaries
    m_cells = _eval_on_bakes(bakes, {"source": "cells_3d", "scale": 6.0, "mode": "edge", "low": 0.6, "high": 0.95})
    assert float(m_cells.max()) > 0.85 and float(m_cells.mean()) < 0.45

    # 11. edge_band: selects exact band along local axis 1 (height)
    m_band = _eval_on_bakes(bakes, {"source": "edge_band", "axis": 1, "band": [0.6, 0.85], "feather": 0.02})
    assert float(m_band[int(h * 0.72), w // 2]) > 0.95
    assert float(m_band[int(h * 0.25), w // 2]) < 0.05


def test_part_id_and_near_material_masks_on_two_part_shape():
    bakes = build_synthetic_bakes(size=64, shape="ice_and_metal")

    # part_id matches exact part ids only (MetalPlate = part 0, IceShard = part 1)
    m_p0 = _eval_on_bakes(bakes, {"source": "part_id", "parts": ["MetalPlate"]}, part_idx=0)
    m_p1 = _eval_on_bakes(bakes, {"source": "part_id", "parts": ["MetalPlate"]}, part_idx=1)
    assert float(m_p0[bakes["part_id"] == 0].mean()) == pytest.approx(1.0)
    assert float(m_p1[bakes["part_id"] == 1].mean()) == pytest.approx(0.0)

    # Counterexamples: regex and substring must NOT match MetalPlate
    m_regex = _eval_on_bakes(bakes, {"source": "part_id", "parts": ["Metal.*"]}, part_idx=0)
    m_sub = _eval_on_bakes(bakes, {"source": "part_id", "parts": ["Metal"]}, part_idx=0)
    assert float(m_regex[bakes["part_id"] == 0].mean()) == pytest.approx(0.0)
    assert float(m_sub[bakes["part_id"] == 0].mean()) == pytest.approx(0.0)

    # near_material('ice') is strong on MetalPlate near X=0 and zero near X=-1
    m_near = _eval_on_bakes(bakes, {"source": "near_material", "tag": "ice", "low": 0.15, "high": 0.85}, part_idx=0)
    x = bakes["position_ws"][:, :, 0]
    metal = bakes["part_id"] == 0
    assert float(m_near[metal & (x > -0.12)].mean()) > 0.85
    assert float(m_near[metal & (x < -0.75)].mean()) < 0.05

    # near_part(['IceShard']) produces the same proximity mask by named part without needing tags
    m_near_part = _eval_on_bakes(bakes, {"source": "near_part", "parts": ["IceShard"], "low": 0.15, "high": 0.85}, part_idx=0)
    assert np.allclose(m_near_part, m_near, atol=1e-5)


def test_mask_combinators_and_or_invert_subtract():
    bakes = build_synthetic_bakes(size=64, shape="cube")
    m_up = _eval_on_bakes(bakes, {"source": "normal_up", "low": 0.4, "high": 0.8})
    m_conv = _eval_on_bakes(bakes, {"source": "curvature_convex", "low": 0.2, "high": 0.8})

    m_and = _eval_on_bakes(bakes, {
        "op": "and",
        "masks": [
            {"source": "normal_up", "low": 0.4, "high": 0.8},
            {"source": "curvature_convex", "low": 0.2, "high": 0.8},
        ],
    })
    assert np.allclose(m_and, m_up * m_conv, atol=1e-5)

    m_or = _eval_on_bakes(bakes, {
        "op": "or",
        "masks": [
            {"source": "normal_up", "low": 0.4, "high": 0.8},
            {"source": "curvature_convex", "low": 0.2, "high": 0.8},
        ],
    })
    assert np.allclose(m_or, np.maximum(m_up, m_conv), atol=1e-5)

    m_inv = _eval_on_bakes(bakes, {"op": "invert", "mask": {"source": "normal_up", "low": 0.4, "high": 0.8}})
    assert np.allclose(m_inv, 1.0 - m_up, atol=1e-5)

    m_sub = _eval_on_bakes(bakes, {
        "op": "subtract",
        "a": {"source": "normal_up", "low": 0.4, "high": 0.8},
        "b": {"source": "curvature_convex", "low": 0.2, "high": 0.8},
    })
    assert np.allclose(m_sub, np.clip(m_up - m_conv, 0.0, 1.0), atol=1e-5)

    m_remap = _eval_on_bakes(bakes, {
        "op": "remap",
        "mask": {"source": "normal_up", "low": 0.4, "high": 0.8},
        "in_low": 0.0, "in_high": 1.0, "out_low": 0.2, "out_high": 0.8,
    })
    assert np.allclose(m_remap, 0.2 + 0.6 * m_up, atol=1e-4)

    m_ss = _eval_on_bakes(bakes, {
        "op": "smoothstep",
        "mask": {"source": "height_gradient", "low": 0.0, "high": 1.0},
        "low": 0.3, "high": 0.7,
    })
    assert float(m_ss[2, 32]) < 0.01 and float(m_ss[60, 32]) > 0.99
