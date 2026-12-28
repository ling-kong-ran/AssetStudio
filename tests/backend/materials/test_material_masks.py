"""Every mask source and combinator selects the intended texels of a synthetic part."""
from __future__ import annotations

import numpy as np
import pytest

from material_fixtures import build_synthetic_bakes
import studio_materials


def _mask(bakes: dict, spec: dict, part: int = 0) -> np.ndarray:
    """Evaluate a mask on one part; texels of other parts are NaN."""
    texels = bakes["covered"] & (bakes["part_id"] == part)
    frame = {key: np.float32(value) for key, value in bakes["part_axes"][part].items() if key != "name"}
    position = bakes["position_ws"][texels]
    out = np.full(texels.shape, np.nan, dtype=np.float32)
    out[texels] = studio_materials.evaluate_mask(
        spec,
        pos_ws=position,
        nor_ws=bakes["normal_ws"][texels],
        ao=bakes["ao"][texels],
        curvature=bakes["curvature"][texels],
        thickness=bakes["thickness"][texels],
        local_norm=np.clip(((position - frame["centroid"]) @ frame["axes"].T - frame["local_min"]) / frame["local_span"], 0, 1),
        part_name=bakes["part_names"][part],
        part_id_val=part,
        bbox_min=bakes["bbox_min"],
        bbox_max=bakes["bbox_max"],
        longest=bakes["longest"],
        proximity={key: field[texels] for key, field in bakes["material_proximity"].items()},
    )
    return out


# Places on the cube panel, as fractions of (v, u). It has convex borders, a groove at u=0.5, and turns from facing
# the front at the bottom to facing up at the top.
GROOVE, SIDE = (0.5, 0.5), (0.5, 0.04)


@pytest.mark.parametrize(
    "spec, selected, left_out",
    [
        pytest.param({"source": "curvature_convex", "low": 0.2, "high": 0.8}, (0.02, 0.25), GROOVE, id="convex_edges"),
        pytest.param({"source": "curvature_concave", "low": 0.2, "high": 0.8}, GROOVE, SIDE, id="concave_groove"),
        pytest.param({"source": "thickness", "low": 0.2, "high": 0.8}, GROOVE, (0.01, 0.01), id="thick_middle"),
        pytest.param({"source": "normal_up", "low": 0.4, "high": 0.85}, (0.85, 0.5), (0.15, 0.5), id="facing_up"),
        pytest.param({"source": "normal_dir", "dir": [0.0, -1.0, 0.0], "low": 0.5, "high": 0.9}, (0.15, 0.5), (0.85, 0.5), id="facing_front"),
        pytest.param({"source": "height_gradient", "low": 0.1, "high": 0.9}, (0.92, 0.5), (0.08, 0.5), id="height"),
        pytest.param({"source": "edge_band", "axis": 1, "band": [0.6, 0.85], "feather": 0.02}, (0.72, 0.5), (0.25, 0.5), id="band"),
    ],
)
def test_geometry_mask_selects_its_place(spec: dict, selected: tuple, left_out: tuple) -> None:
    mask = _mask(build_synthetic_bakes(96, "cube"), spec)
    inside, outside = (mask[int(v * 96), int(u * 96)] for v, u in (selected, left_out))
    assert inside > 0.95 and outside < 0.05


def test_uniform_occlusion_and_procedural_masks() -> None:
    bakes = build_synthetic_bakes(96, "cube")
    assert np.allclose(_mask(bakes, {"source": "all"}), 1.0)
    occluded = _mask(bakes, {"source": "ao", "low": 0.15, "high": 0.75})
    assert occluded[48, 48] > occluded[81, 24] + 0.45
    noise = _mask(bakes, {"source": "noise_3d", "scale": 8.0, "octaves": 3, "low": 0.25, "high": 0.75})
    assert 0.0 <= noise.min() and noise.max() <= 1.0 and noise.std() > 0.15
    cell_edges = _mask(bakes, {"source": "cells_3d", "scale": 6.0, "mode": "edge", "low": 0.6, "high": 0.95})
    assert cell_edges.max() > 0.85 and cell_edges.mean() < 0.45


def test_part_masks_match_exact_names_and_proximity_fades() -> None:
    bakes = build_synthetic_bakes(64, "ice_and_metal")
    metal, ice = bakes["part_id"] == 0, bakes["part_id"] == 1
    for name, on_metal in (("MetalPlate", 1.0), ("Metal.*", 0.0), ("Metal", 0.0)):
        assert np.all(_mask(bakes, {"source": "part_id", "parts": [name]})[metal] == on_metal), name
    assert np.all(_mask(bakes, {"source": "part_id", "parts": ["MetalPlate"]}, part=1)[ice] == 0.0)

    near = _mask(bakes, {"source": "near_material", "tag": "ice", "low": 0.15, "high": 0.85})
    x = bakes["position_ws"][..., 0]
    assert near[metal & (x > -0.12)].mean() > 0.85
    assert near[metal & (x < -0.75)].mean() < 0.05
    named = _mask(bakes, {"source": "near_part", "parts": ["IceShard"], "low": 0.15, "high": 0.85})
    assert np.allclose(named[metal], near[metal], atol=1e-5)
    with pytest.raises(ValueError, match="near_part"):
        _mask(bakes, {"source": "near_part", "parts": ["iceshard"], "low": 0.15, "high": 0.85})
    with pytest.raises(ValueError, match="near_material"):
        _mask(bakes, {"source": "near_material", "tag": "Ice", "low": 0.15, "high": 0.85})


UP = {"source": "normal_up", "low": 0.4, "high": 0.8}
CONVEX = {"source": "curvature_convex", "low": 0.2, "high": 0.8}


def test_gradient_axes_distinguish_world_and_measured_part_coordinates() -> None:
    bakes = build_synthetic_bakes(64, "cube")
    spec = {"source": "height_gradient", "low": 0., "high": 1.}
    # +Y in world coordinates and the local depth direction (-Y) are opposite.
    world_y = _mask(bakes, {**spec, "space": "world", "axis": 1})
    local_depth = _mask(bakes, {**spec, "space": "part", "axis": 2})
    np.testing.assert_allclose(world_y, 1 - local_depth, atol=1e-5)
    world_x = _mask(bakes, {**spec, "space": "world", "axis": 0})
    assert world_x[10, 2] < .01 and world_x[10, 61] > .99
    world_z = _mask(bakes, {**spec, "space": "world", "axis": 2})
    np.testing.assert_allclose(world_z, _mask(bakes, spec))
    np.testing.assert_allclose(world_z, _mask(bakes, {**spec, "space": "part", "axis": 1}))
    for bad in ({"axis": 3}, {"space": "unknown"}, {"axis": False}):
        with pytest.raises(ValueError, match="height_gradient"):
            _mask(bakes, {**spec, **bad})


@pytest.mark.parametrize(
    "spec, expected",
    [
        ({"op": "and", "masks": [UP, CONVEX]}, lambda up, convex: up * convex),
        ({"op": "or", "masks": [UP, CONVEX]}, np.maximum),
        ({"op": "invert", "mask": UP}, lambda up, _: 1.0 - up),
        ({"op": "subtract", "a": UP, "b": CONVEX}, lambda up, convex: np.clip(up - convex, 0.0, 1.0)),
        ({"op": "remap", "mask": UP, "in_low": 0.0, "in_high": 1.0, "out_low": 0.2, "out_high": 0.8}, lambda up, _: 0.2 + 0.6 * up),
    ],
    ids=["and", "or", "invert", "subtract", "remap"],
)
def test_mask_combinators(spec: dict, expected) -> None:
    bakes = build_synthetic_bakes(64, "cube")
    assert np.allclose(_mask(bakes, spec), expected(_mask(bakes, UP), _mask(bakes, CONVEX)), atol=1e-5)


def test_smoothstep_mask_saturates_outside_its_range() -> None:
    height = {"source": "height_gradient", "low": 0.0, "high": 1.0}
    mask = _mask(build_synthetic_bakes(64, "cube"), {"op": "smoothstep", "mask": height, "low": 0.3, "high": 0.7})
    assert mask[2, 32] < 0.01 and mask[60, 32] > 0.99
