"""Generated patches should preserve a closed wall and reject a printed target."""

import numpy as np
import pytest

from core_daemon.component_loft import _Assembly
from core_daemon.loft_relief import annular_features, relief_patch
from core_daemon.delivery_audit import audit_delivery


def panel(cx=102, cy=86, size=23, contrast=57):
    row, col = np.indices((180, 270))
    x, y = col - cx, row - cy
    r = np.hypot(x, y) / size
    values = np.full_like(r, 95.0)
    values[r < 1] = (164.0 + contrast * np.cos(np.arctan2(y, x)))[r < 1]
    values[r < 0.70] = 68.0
    values[r < 0.52] = 152.0
    return np.repeat(values[:, :, None], 3, axis=2).astype(np.uint8), np.ones_like(r, bool)


def test_edges_of_a_flat_print_are_insufficient():
    assert not list(annular_features(*panel(contrast=0)))
    rgb, mask = panel()
    mask[:, :100] = False
    assert not list(annular_features(rgb, mask))


@pytest.mark.parametrize("x,y,size", [(102, 86, 23), (165, 108, 21)])
def test_embossed_region_follows_evidence_and_welds_into_original_node(tmp_path, x, y, size):
    rgb, mask = panel(x, y, size)
    model = _Assembly(np.array([1.0, 2.7, 1.8]))
    end = model.material("End", color=[80, 80, 80], metallic=0.0, roughness=0.7)
    side = model.material("Side", image=rgb, mask=mask, metallic=0.0, roughness=0.7)
    section = np.linspace(1, 0, 16)
    rings = np.asarray(
        [
            [[0.24, t, 1.0]] + [[0.76, t, z] for z in section] + [[0.24, t, z] for z in section[:0:-1]]
            for t in np.linspace(0, 1, 30)
        ]
    )
    wall = [(side, "side")] * 15
    strips = [(end, "wrap"), *wall, (end, "wrap"), *wall]
    patch = relief_patch(rings, 1, 16, rgb, mask, model.dims, (side, side), {})
    assert len(patch.features) == 1
    np.testing.assert_allclose(patch.features[0]["center"], [(x + 0.5) / 270, (y + 0.5) / 180], atol=0.01)
    points = np.asarray(patch.points)
    assert points[:, 0].max() > 0.78 and points[:, 0].min() < 0.22
    assert patch.skip
    assert not relief_patch(rings, 1, 16, rgb, mask, model.dims, (side, side), patch.skip).points
    model._write("Panel", rings, [0.5, 0.5, 0], strips, (end, "cap_xz"), cells={}, patch=patch)
    out = tmp_path / "combined.glb"
    out.write_bytes(model.writer.pack({}, components=model.components))
    checked = audit_delivery(out)
    assert checked["meshCount"] == 1
    assert checked["degenerateTriangles"] == checked["zeroAreaTexturedUVs"] == 0
