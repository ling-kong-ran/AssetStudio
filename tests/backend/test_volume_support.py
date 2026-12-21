"""Hidden geometry is an alternative hypothesis, constrained by the visible rays."""

import json

import numpy as np
import pytest
from scipy.ndimage import label

from core_daemon.volume_support import refine_supports


_VIEWS = (("left", "right"), ("front", "back"), ("bottom", "top"))


def _hull(x_band=(10, 13), y_band=(12, 15)):
    """Two elevations, each with separated posts and a transverse span."""
    x = np.zeros((30, 34), bool)
    y = np.zeros((36, 34), bool)
    x[2:5, 2:30] = x[25:28, 2:30] = True
    y[3:7, 2:30] = y[30:34, 2:30] = True
    x[2:28, slice(*x_band)] = y[3:34, slice(*y_band)] = True
    x[2:28, 24:30] = y[3:34, 24:30] = True
    return x[:, None, :] & y[None, :, :]


def _samples(volume, omit=("bottom",)):
    return {k: volume.any(axis=i) for i, pair in enumerate(_VIEWS) for k in pair if k not in omit}


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("reverse", [True, False])
def test_only_hidden_intersection_is_removed(axis, reverse):
    original = _hull()
    target = original.copy()
    target[5:25, 7:30, 12] = False
    volume, target = (np.moveaxis(v[:, :, ::-1] if reverse else v, 2, axis)
                      for v in (original, target))
    before = volume.copy()
    samples = _samples(volume, (_VIEWS[axis][int(reverse)],))
    result, report = refine_supports(volume, samples)
    np.testing.assert_array_equal(volume, before)
    np.testing.assert_array_equal(result, target)
    assert label(result)[1] == label(volume)[1] == 1
    assert report["applied"] and report["removedVoxels"] == (before ^ target).sum()
    assert report["regions"][0]["axis"] == "xyz"[axis]
    assert report["uncertainty"] and report["assumption"]
    json.dumps(report)
    for i, pair in enumerate(_VIEWS):
        for sign, key in enumerate(pair):
            if key in samples:
                np.testing.assert_array_equal(result.any(axis=i), samples[key])
                a, b = (np.flip(v, i) if sign else v for v in (volume, result))
                np.testing.assert_array_equal(a.argmax(axis=i), b.argmax(axis=i))
    assert not refine_supports(result, samples)[1]["applied"]


def _unchanged(volume, samples):
    before = volume.copy()
    result, report = refine_supports(volume, samples)
    np.testing.assert_array_equal(result, before)
    assert not report["applied"] and report["removedVoxels"] == 0


def test_every_supplied_axial_view_must_be_fully_occluded():
    volume = _hull()
    _unchanged(volume, _samples(volume, ()))  # bottom sees the plate directly
    _unchanged(volume, _samples(volume, ("top", "bottom")))
    _unchanged(volume, _samples(volume, ("left", "right")))
    volume[2:28, 3:34, 2:5] = True
    assert refine_supports(volume, _samples(volume, ()))[1]["applied"]
    volume[9, 11, 24:30] = False  # even a single visible ray must veto the cut
    _unchanged(volume, _samples(volume))


def test_thick_or_disjoint_spans_and_continuous_solids_are_unchanged():
    for v in (_hull((7, 13), (12, 18)), _hull((9, 17), (9, 17)),
              _hull((9, 11), (12, 14)), _hull((2, 30), (2, 30))):
        _unchanged(v, _samples(v))


def test_inconsistent_supports_or_missing_contacts_veto_the_hypothesis():
    v = _hull()
    samples = _samples(v)
    samples["front"][2:28, :] = True
    _unchanged(v, samples)
    v[2:5, 3:7, 13:] = False
    _unchanged(v, _samples(v))
    v = _hull()
    v[11, 11, 12] = False
    _unchanged(v, _samples(v))


def test_aligned_spans_keep_intermediate_posts_and_require_stable_flanks():
    v = _hull((10, 12), (10, 12))
    v[13:15] = v[2]  # an additional pair of supports
    result, report = refine_supports(v, _samples(v))
    assert report["applied"]
    np.testing.assert_array_equal(result[13:15], v[13:15])
    assert not result[8, 15, 10:12].any() and not result[20, 15, 10:12].any()
    v[:, :, :9] = False  # just one occupied slice before the spans
    _unchanged(v, _samples(v))
