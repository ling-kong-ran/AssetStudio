"""Interior calibration must work on ordinary props without coincident outline evidence."""

import numpy as np
import pytest

from core_daemon.workflow.model3d import blockout
from core_daemon.workflow.model3d import contour_fit as cf
from core_daemon.workflow.model3d import reference_fit as rf
from core_daemon.workflow.model3d import region_fit as regions


def test_overlapping_or_unseen_swatches_supply_no_evidence():
    mask = np.ones((160, 160), bool)
    subject = np.zeros_like(mask)
    subject[:, :72] = True
    rgb = np.full((*mask.shape, 3), 150, np.uint8)
    assert regions._likelihood(rgb, mask, mask, subject) is None
    rgb[:, :72] = [198, 56, 84]
    assert regions._likelihood(rgb, mask, ~subject, subject) is None
    confidence = regions._likelihood(rgb, mask, mask, subject)
    assert confidence[80, 48] > .8 and confidence[80, 125] < .1


def test_wide_base_gain_cannot_hide_a_single_protruding_tip():
    mask = np.zeros((32, 64), bool)
    mask[10:30, 10:54] = True
    behind = np.full(mask.size, -1)
    depth = np.full(mask.size, np.inf)
    error = regions._outline_error(mask)

    def score(pixels):
        sample = pixels, None, {"primID": np.zeros(len(pixels)), "tfar": np.ones(len(pixels))}
        return regions._score(sample, behind, depth, np.array([True, False]), mask, mask, error)

    pixels = np.flatnonzero(mask)
    a, v, old = score(pixels[::2])
    b, w, new = score(np.append(pixels, 32 + 5 * mask.shape[1]))
    assert b > a and w > v
    assert old == 0 and new == pytest.approx(5.)


def test_no_time_left_skips_even_the_first_raycast():
    z = np.zeros((2, 9))
    assert regions.propose(None, z, None, None, [[0, 1]], None, seconds=0) is z


def _panel(tmp_path):
    pytest.importorskip("embreex")
    panel = {"id": "plate", "centerYUp": [0, 1., 0], "sizeYUp": [3.2, 2., .3]}
    strips = [{"id": f"rib{i}", "centerYUp": [x, 1., z], "sizeYUp": [.24, 1.15, .23],
               "imageBox": [.15, .15, .85, .85]}
              for i, (x, z) in enumerate([(-.6, .2), (.6, .2), (0., -.2)])]
    geo = rf.Triangles.load(blockout.boxes_glb([panel, *strips], tmp_path / "panel.glb"))
    parts = {"plate": {"id": "plate", "placements": [panel]},
             "rib": {"id": "rib", "placements": strips, "embedIn": ["plate"]}}
    camera = {"target": [0, 1., 0], "azimuthDeg": 0., "elevationDeg": 0., "distance": 8.,
              "image": {"scale": .23, "offset": [.50, .50], "aspect": [320, 234]}}
    x = rf.camera_values(camera)
    image = geo.trace(camera["target"], x, (320, 234))[0]
    ref = rf.Reference(np.zeros((234, 320, 3)), image >= 0, 320)
    report = {"interfaceChecks": [], "joints": {"joints": []}, "seats": [[p["id"], "plate"] for p in strips]}
    fit = cf.SceneFit(geo, parts, camera["target"], x, ref)
    fit.bind(parts, report)
    target = np.zeros_like(fit.limit)
    for p in strips:
        target[geo.owners.index(p["id"]), 3] = .30
    goal = fit.transformed(target).trace(camera["target"], x, ref.size)[0]
    np.testing.assert_array_equal(ref.mask, goal >= 0)
    ref.rgb[ref.mask] = [38, 55, 80]
    ref.rgb[ref.mask & (geo.nodes[goal] != geo.owners.index("plate"))] = [215, 155, 38]
    return fit, parts, camera, ref, report


def test_silhouette_does_not_have_to_change_for_a_visible_rib_to_improve(tmp_path):
    fit, parts, cam, ref, report = _panel(tmp_path)
    groups = regions.groups(fit, parts, report)
    z = np.zeros_like(fit.limit)
    updated = regions.propose(fit, z, cam, ref, groups, lambda: None, seconds=20)
    assert not z.any()
    assert len(groups) == 1
    for name in ("rib0", "rib1"):
        i = fit.geo.owners.index(name)
        assert 0.1 < updated[i, 3] <= fit.limit[i, 3]
        assert not updated[i, 6:].any()
        assert fit.transformed(updated).support(i)[:, 1].min() == pytest.approx(fit.geo.support(i)[:, 1].min())
    for name in ("plate", "rib2"):
        assert not updated[fit.geo.owners.index(name)].any()
    assert not regions.propose(fit, z, cam, ref, groups, lambda: None, seconds=0).any()


def test_hidden_unseated_and_articulated_parts_do_not_supply_an_edit_group(tmp_path):
    fit, parts, cam, ref, report = _panel(tmp_path)
    report["seats"].pop()
    report["joints"]["joints"] = [{"name": "rib0", "parent": "plate"}]
    assert not regions.groups(fit, parts, report)
    report["joints"]["joints"] = []
    groups = regions.groups(fit, parts, report)
    assert len(groups) == 1
    parts["rib"]["placements"][0]["pivotYUp"] = [0., 0., 0.]
    assert not regions.groups(fit, parts, report)

    def cancel():
        raise InterruptedError("stop")

    with pytest.raises(InterruptedError):
        regions.propose(fit, np.zeros_like(fit.limit), cam, ref, groups, cancel)
