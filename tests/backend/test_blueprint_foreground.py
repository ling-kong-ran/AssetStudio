"""Regressions for silhouette extraction, independent of any particular asset."""

import numpy as np
import pytest
from PIL import Image

from core_daemon.blueprint_vision import (
    _connected_components_2d,
    _exterior_flood_fill,
    _foreground_mask,
    _largest_island_mask,
)


@pytest.mark.parametrize("bg, tint", [(104, [55, 50, 27]), (190, [70, 70, 70]), (151, [45, 53, 51]), (250, [75, 68, 54]), (250, [54, 68, 75])])
def test_soft_shadows_only_outside_solid_edges(bg, tint):
    y, x = np.ogrid[:160, :224]
    falloff = np.clip((62 - np.hypot(x - 133, y - 91)) / 21, 0, 1)
    pixels = np.rint(bg - falloff[..., None] * np.array(tint)).astype(np.uint8)
    pixels[34:124, 45:120] = [bg - int(t) for t in tint]
    pixels[34:124, 116:120] = [235, 200, 120]
    pixels[34:124, 45:49] = [230, 225, 214]
    pixels[34:38, 45:120] = [240, 230, 198]
    pixels[120:124, 45:120] = [195, 174, 129]
    mask = _foreground_mask(Image.fromarray(pixels))
    assert not mask[90, 160]  # exterior floor
    assert mask[45:118, 52:114].all()  # the exact same pigment behind a contour


def test_crisp_dark_solid_and_through_hole_survive():
    pixels = np.full((140, 180, 3), 126, np.uint8)
    pixels[20:120, 24:146] = [65, 73, 88]
    pixels[42:90, 60:100] = 126
    mask = _foreground_mask(Image.fromarray(pixels))
    assert mask.sum() == 100 * 122 - 48 * 40
    assert mask[35, 64] and not mask[50, 75]


def test_label_paths_keep_four_connectivity_and_empty_inputs():
    grid = np.eye(9, dtype=bool)
    assert _exterior_flood_fill(grid).sum() == 2
    assert not _connected_components_2d(grid)
    parts = _connected_components_2d(grid, min_pixels=1)
    assert [int(xs.item()) for ys, xs in parts] == list(range(9))
    assert not _exterior_flood_fill(np.empty((0, 2), dtype=bool)).size
    assert not _largest_island_mask(np.zeros((5, 5), dtype=bool)).any()


def test_secondary_border_captions_strip_but_detached_parts_stay():
    mask = np.zeros((221, 201), dtype=bool)
    mask[6:16, 22:166] = True
    mask[40:190, 22:102] = True
    mask[64:168, 125:168] = True
    filtered = _largest_island_mask(mask)
    assert not filtered[6:16].any()
    assert filtered[60, 62] and filtered[120, 142]


def test_near_background_paint_does_not_cut_a_false_hole():
    pixels = np.full((160, 200, 3), 120, np.uint8)
    pixels[14:-14, 20:-20] = [52, 78, 195]
    pixels[45:52, 70:72] = [116, 122, 123]
    pixels[68:73, 67:72] = 120
    pixels[71, 88:96] = 120
    pixels[42:47, 131:135] = 121
    mask = _foreground_mask(Image.fromarray(pixels))
    assert mask[45:52, 70:72].all()
    assert not mask[68:73, 67:72].any()
    assert not mask[71, 88:96].any()
    assert not mask[42:47, 131:135].any()
