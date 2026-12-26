"""Shape continuity and compatible construction replay, without any prop-specific fixtures."""

import numpy as np
import pytest

from core_daemon import loft_sections, solid_model as sm, solid_surfaces as surfaces, stage_quality
from core_daemon.workflow.model3d.geometry_cache import mesh_digest

SECTION = [[-50, -45], [25, -50], [50, 10], [-35, 50]]
END = [[-40, -36], [42, -29], [31, 44], [-45, 33]]
PALETTE = {"a": ["856655", .4, .1, {}], "b": ["444499", .3, .8, {}]}
KEYS = [[-50, 80, 72, 0, 0, 0], [-23, 100, 95, 4, -3, -9], [21, 61, 70, 11, 0, 14], [50, 32, 24, 19, 4, 22]]


def build(kind, opts, version=10, *, high=True, simplify=0):
    return sm.construct([[kind, "a", 0, 0, 0, 100, 100, 100, opts]], [.56, 1.6, .5],
                        high_poly=high, simplify=simplify, construction_version=version)


def test_monotone_profiles_have_no_overshoot_and_keep_every_control_section():
    fine = np.asarray(loft_sections.sample(KEYS, smooth=True, high=True, simplify=0))
    coarse = np.asarray(loft_sections.sample(KEYS, smooth=True, high=False, simplify=3))
    assert len(KEYS) < len(coarse) < len(fine)
    for rows in (fine, coarse):
        assert (np.diff(rows[:, 0]) > 0).all()
        np.testing.assert_array_equal(rows[np.isin(rows[:, 0], np.transpose(KEYS)[0])], KEYS)
        for a, b in zip(KEYS, KEYS[1:]):
            interval = rows[(rows[:, 0] >= a[0]) & (rows[:, 0] <= b[0])]
            assert (interval >= np.minimum(a, b)).all() and (interval <= np.maximum(a, b)).all()


@pytest.mark.parametrize("profile", [{"outline": SECTION, "endOutline": END}, {"n": 20}, {"cut": 15}])
def test_changing_sections_keep_authored_bands_and_are_closed(profile):
    options = {**profile, "interpolate": "smooth", "rings": KEYS, "bands": [None, "b", None]}
    before, = build("loft", options)
    assert len(before.faces) > before.sides * 5
    tri = before.points[before.faces]
    edge = np.sort(np.stack([before.faces, np.roll(before.faces, -1, 1)], axis=2).reshape(-1, 2), axis=1)
    assert np.all(np.unique(edge, return_counts=True, axis=0)[1] == 2)
    sel = np.asarray(before.finishes) == "b"
    assert sel.any()
    np.testing.assert_allclose([tri[sel, :, 1].min(), tri[sel, :, 1].max()], [-.23 * 1.6, .21 * 1.6], atol=1.e-6)
    assert surfaces.export_glb([before], PALETTE)[:4] == b"glTF"
    after = build("loft", {**options, "bands": ["b", None, "b"]})
    assert mesh_digest([before], include_finishes=False) == mesh_digest(after, include_finishes=False)
    with pytest.raises(ValueError):
        build("loft", options, 9)


@pytest.mark.parametrize("opts", [
    {"endOutline": END},
    {"outline": SECTION, "endOutline": END[2:] + END[:2]},
    {"outline": SECTION, "endOutline": END[:3]},
    {"interpolate": "round"},
    {"rings": [[-50, 100, 100, 0, 0, -240], [50, 90, 90, 0, 0, 240]]},
])
def test_invalid_or_reversed_correspondence_is_rejected(opts):
    with pytest.raises(ValueError):
        build("loft", {"rings": KEYS, **opts})


@pytest.mark.parametrize("bore", [30, 86, 97])
def test_fillet_widens_both_mouths_and_preserves_wall(bore):
    opts = {"hole": bore, "n": 32, "bevelEnds": [18, 12]}
    shell, = build("tube", opts)
    rings = shell.points.reshape(16, 32, 3)
    radius = np.ptp(rings[:, :, 0], axis=1) * .5
    outer, inner = radius[:8], radius[8:][::-1]
    assert (outer > inner).all()
    assert outer[0] < outer[3] and outer[7] < outer[4]
    assert inner[0] > inner[3] and inner[7] > inner[4]
    assert inner[3] / outer[3] == pytest.approx(bore / 100.)
    np.testing.assert_allclose((outer + inner), np.repeat((outer + inner)[3], 8), atol=1.e-6)
    assert surfaces.export_glb([shell], PALETTE)[:4] == b"glTF"


def test_lip_continuity_and_replay(tmp_path):
    options = {"n": 32, "axis": "z", "bevel": 7, "hole": 82}
    ops = [["tube", "a", 0, 0, 0, 100, 100, 100, options]]
    rates, archives = [], []
    for version in (9, 10, 9):
        shells = sm.construct(ops, [1., 1., .24], high_poly=True, construction_version=version)
        data = surfaces.export_glb(shells, PALETTE)
        path = tmp_path / f"rim-{version}.glb"
        path.write_bytes(data)
        stats = stage_quality.check_uvs(path, platform="pc")
        rates.append(stats["metrics"]["flatVisibleSeamPct"])
        archives.append(data)
    assert rates[1] < 15 and rates[1] < rates[0]
    assert archives[0] == archives[2]
