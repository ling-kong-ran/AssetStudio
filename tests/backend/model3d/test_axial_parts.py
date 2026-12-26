"""Axis-aligned stepped solids, seen only through orthographic images."""

import json

import numpy as np
import pytest
from scipy.ndimage import label

from core_daemon.axial_parts import axial_parts


def _views(axis, shape, paint, keys):
    model = np.moveaxis(shape, 0, axis)
    samples = {k: model.any(axis=i) for i, k in enumerate(keys)}
    images = {k: np.full((*a.shape, 3), 65, np.uint8) for k, a in samples.items()}
    images[keys[axis]][:] = paint
    hull = np.ones_like(model)
    for i, sample in enumerate(samples.values()):
        hull &= np.expand_dims(sample, i)
    return hull, images, samples


def _check(volume, parts):
    labels = np.zeros_like(volume)
    removals = np.zeros_like(volume)
    for p in parts:
        json.dumps(p["evidence"])
        assert 0 <= p["confidence"] <= 1
        assert label(p["mask"])[1] == 1
        assert not (p["mask"] & labels).any()
        labels |= p["mask"]
        removals |= p["remove"]
    assert not (labels & removals).any()
    assert not ((labels | removals) & ~volume).any()
    for axis in range(3):
        assert np.array_equal(volume.any(axis), (volume & ~removals).any(axis))
    assert label(volume & ~labels & ~removals)[1] == 1


@pytest.mark.parametrize("axis, keys", [(0, ("right", "front", "top")), (1, ("left", "back", "bottom")),
                                        (2, ("right", "front", "bottom"))])
def test_stepped_annuli_and_projection_safe_corner_trimming(axis, keys):
    solid = np.zeros((37, 62, 51), bool)
    solid[13:24, 3:-3, 4:-4] = True
    u, v = np.ogrid[:62, :51]
    dist = np.hypot(u - 26, v - 23)
    solid[7:30] |= dist <= 13
    solid[3:7] |= dist <= 9
    solid[:, dist <= 5] = False
    paint = np.full((62, 51, 3), 83, np.uint8)
    paint[dist <= 13] = (10, 126, 201)
    paint[dist <= 9] = (236, 123, 98)
    volume, images, samples = _views(axis, solid, paint, keys)
    parts = axial_parts(volume, images, samples)
    assert len(parts) == 2
    _check(volume, parts)
    assert sorted(p["evidence"]["steps"] for p in parts) == [1, 2]
    assert sorted(p["evidence"]["thickness"] for p in parts) == [6, 10]
    for p in parts:
        assert p["axis"] == axis
        assert p["remove"].any()
        assert p["evidence"]["boreRadius"] == pytest.approx(5, abs=0.5)
        assert not np.moveaxis(p["mask"], axis, 0)[:, dist <= 5].any()


@pytest.mark.parametrize("centers, mirrored", [((15, 45), False), ((15,), True)])
def test_partial_occlusion_and_repetition(centers, mirrored):
    solid = np.zeros((32, 62, 40), bool)
    solid[6:26, 4:-4, 9:35] = True
    u, v = np.ogrid[:62, :40]
    paint = np.full((62, 40, 3), 73, np.uint8)
    for center in centers:
        disk = np.hypot(u - center, v - 11) <= 8
        paint[disk] = (222, 165, 165)
        solid[3:11] |= disk
        if mirrored:
            solid[21:29] |= disk
    volume, images, samples = _views(0, solid, paint, ("right", "front", "top"))
    parts = axial_parts(volume, images, samples)
    assert len(parts) == len(centers) * (2 if mirrored else 1)
    _check(volume, parts)
    assert all(p["axis"] == 0 and p["evidence"]["thickness"] == 8 for p in parts)
    assert all(p["evidence"]["boreRadius"] == 0 for p in parts)


def test_flat_paint_and_unrelated_steps_do_not_imply_relief():
    solid = np.zeros((24, 60, 64), bool)
    solid[10:20, 4:-4, 4:-4] = True
    u, v = np.ogrid[:60, :64]
    paint = np.full((60, 64, 3), 65, np.uint8)
    paint[np.hypot(u - 17, v - 18) < 10] = 200
    for step in (False, True):
        if step:
            solid[3:10, 30:50, 30:50] = True
        volume, images, samples = _views(1, solid, paint, ("right", "front", "top"))
        rng = np.random.default_rng(13)
        for k, mask in samples.items():
            images[k][~mask] = rng.integers(256, size=(int((~mask).sum()), 3))
        assert not axial_parts(volume, images, samples)
        del samples["right"]
        assert not axial_parts(volume, images, samples)


def test_opposing_camera_can_supply_the_only_visible_rim():
    solid = np.zeros((22, 42, 41), bool)
    solid[9:18, 4:-4, 4:-4] = True
    u, v = np.ogrid[:42, :41]
    disk = np.hypot(u - 21, v - 20) <= 10
    solid[3:9] |= disk
    paint = np.full((42, 41, 3), 84, np.uint8)
    volume, images, samples = _views(0, solid, paint, ("right", "front", "top"))
    assert not axial_parts(volume, images, samples)
    samples["left"] = samples["right"]
    images["left"] = paint.copy()
    images["left"][disk] = 170
    parts = axial_parts(volume, images, samples)
    assert len(parts) == 1
    _check(volume, parts)
