"""Synthetic projections exercise geometry independently of any reference pack."""

import json

import numpy as np
import pytest
from scipy.ndimage import label

from core_daemon.branch_parts import branch_parts


def _views(v):
    samples = {k: v.any(i) for i, k in enumerate(("right", "front", "top"))}
    images = {k: np.full((*m.shape, 3), 97, np.uint8) for k, m in samples.items()}
    return images, samples


def _checked(v):
    saved = v.copy()
    parts = branch_parts(v, *_views(v))
    np.testing.assert_array_equal(v, saved)
    occupied = np.zeros_like(v)
    kept = v.copy()
    for p in parts:
        mask = p["mask"]
        assert mask.dtype == bool and mask.shape == v.shape
        assert label(mask)[1] == 1 and v[mask].all() and not occupied[mask].any()
        assert p["axis"] in range(3) and 0 < p["confidence"] <= 1
        json.dumps(p["evidence"])
        occupied |= mask
        if "remove" in p:
            kept[p["remove"]] = False
    assert (kept & ~occupied).any() and kept[occupied].all()
    for axis in range(3):
        np.testing.assert_array_equal(kept.any(axis), v.any(axis))
    return parts


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("reverse", (False, True))
def test_supports_continue_through_a_short_crossing(axis, reverse):
    v = np.zeros((50, 40, 60), bool)
    v[3:47, 3:37, 41:52] = True
    v[6:44, 7:12, 20:24] = True
    for x in (6, 39):
        for y in (7, 28):
            v[x:x+5, y:y+5, 4:41] = True
    oriented = np.moveaxis(v[:, :, ::-1] if reverse else v, 2, axis)
    parts = _checked(oriented)
    supports = [p for p in parts if p["kind"] == "support"]
    assert len(supports) == 4
    assert all(p["axis"] == axis and p["mask"].sum() == 5*5*37 for p in supports)


def test_paint_needs_a_corresponding_section_step():
    v = np.zeros((48, 40, 44), bool)
    v[5:43, 4:36, 3:41] = True
    images, samples = _views(v)
    for image in images.values():
        image[:, 12:20] = 224
    assert branch_parts(v, images, samples) == []
    v[5:7, :, 12:41] = v[41:43, :, 12:41] = False
    v[:, 4:6, 12:41] = v[:, 34:36, 12:41] = False
    images, samples = _views(v)
    assert branch_parts(v, images, samples) == []
    for key in ("front", "right"):
        images[key][:, :12] = 232
    result = branch_parts(v, images, samples)
    assert len(result) == 1 and result[0]["axis"] == 2
    assert result[0]["mask"].sum() == v[:, :, :12].sum()
    for key in images:
        images[key][~samples[key]] = 255
    np.testing.assert_array_equal(branch_parts(v, images, samples)[0]["mask"], result[0]["mask"])


def test_narrow_neck_does_not_require_colour():
    v = np.zeros((44, 44, 60), bool)
    v[4:40, 4:40, 3:31] = True
    v[17:27, 17:27, 31:38] = True
    v[8:36, 8:36, 38:56] = True
    parts = _checked(v)
    assert len(parts) == 2
    assert {int(p["mask"].sum()) for p in parts} == {10*10*7, 28*28*18}


def test_exposed_tip_limits_depth_only_if_all_projections_survive():
    v = np.zeros((56, 44, 60), bool)
    v[4:52, 4:40, 4:30] = True
    v[4:34, 4:40, 30:43] = True
    v[40:47, 4:40, 30:43] = True
    v[40:47, 20:27, 43:51] = True
    clipped = [p for p in _checked(v) if "remove" in p]
    assert len(clipped) == 1
    assert clipped[0]["mask"].sum() == 7*7*21
    v[4:34, 4:15, 30:43] = False
    assert not any("remove" in p for p in _checked(v))


def test_perforations_and_smooth_tapers_are_not_branch_evidence():
    x, y, z = np.ogrid[:50, :45, :52]
    smooth = (x-25)**2 + (y-22)**2 + (z-26)**2 < 20**2
    assert _checked(smooth) == []
    ring = ((x-25)**2 + (z-26)**2 < 21**2) & (abs(y-22) < 4)
    ring |= ((x-25)**2 + (z-26)**2 < 10**2) & (abs(y-22) < 12)
    for i in (11, 39):
        ring &= (x-i)**2 + (z-26)**2 >= 3**2
    assert _checked(ring) == []
