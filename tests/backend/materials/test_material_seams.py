"""Directional patterns stay continuous where a surface is cut into UV islands that are turned against each other."""
from __future__ import annotations

import numpy as np
import pytest

from material_fixtures import build_fixture_part, seam_bakes, with_tagged_point
import studio_materials


@pytest.mark.parametrize("stack", ["wood_plank", "fabric_woven", "metal_armour_panel", "hazard_stripes"])
def test_pattern_is_the_same_on_both_sides_of_a_turned_uv_seam(stack: str) -> None:
    bakes, left, right = seam_bakes(128, 0.037)
    bakes = with_tagged_point(bakes, "ice", [0., .1, .55])
    maps = studio_materials.generate_maps(bakes, {"SeamPanel": build_fixture_part(stack)})
    assert maps["coverage_check"]["passed"] is True
    for name in ("base_color_srgb", "roughness", "metallic"):
        assert np.abs(maps[name][left] - maps[name][right]).max() < 1e-4, name

    def world_normals(edge: tuple) -> np.ndarray:
        normal = maps["normal"][edge] * 2.0 - 1.0
        frame = np.stack([bakes[key][edge] for key in ("tangent_ws", "bitangent_ws", "normal_ws")], axis=1)
        world = np.einsum("ij,ijk->ik", normal, frame)
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    assert (world_normals(left) * world_normals(right)).sum(axis=1).min() > 0.999
