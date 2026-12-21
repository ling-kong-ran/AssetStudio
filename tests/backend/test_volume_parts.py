"""Synthetic regressions for solid partitioning and assembly coordinates."""

import numpy as np
import pytest

from core_daemon.volume_parts import _fit_rings, _interfaces, _islands, partition, set_pivots


def _views(v):
    return {key: v.any(i) for i, key in enumerate(("right", "front", "top"))}


def _proposal(mask, confidence=.9, **kwargs):
    return dict(mask=mask, kind="layer", axis=0, confidence=confidence, evidence={}, **kwargs)


def test_partition_rejections_are_atomic_and_keep_the_accepted_solid():
    v = np.ones((10, 8, 6), bool)
    x, y, z = np.indices(v.shape)
    proposals = [
        _proposal(x == 0, .4),
        _proposal(x == 1, np.nan),
        _proposal((x == 2) & (y == 0)),
        _proposal((x == 1) | (x == 7)),
        _proposal(x == 0),
        _proposal(x < 2),
        _proposal(x == 1, remove=(x == 5) & (z == 3)),
        _proposal(x > 0),
    ]
    (merged, pieces), report = partition(v, _views(v), proposals)
    assert report["rejected"] == dict(weak=3, disconnected=1, overlap=1, silhouette=1, no_core=1)
    assert report["removedVoxels"] == 0 and v.all() and merged.all()
    assert len(pieces) == 2
    np.testing.assert_array_equal(pieces[0]["mask"], x > 0)
    np.testing.assert_array_equal(pieces[1]["mask"], x == 0)


def test_second_subtraction_cannot_erase_the_remaining_half_of_a_ray():
    v = np.ones((10, 8, 6), bool)
    x, y, z = np.indices(v.shape)
    ray = (x == 5) & (z == 3)
    first = _proposal(x == 9, remove=ray & (y < 4))
    second = _proposal(x == 0, remove=ray & (y >= 4))
    (merged, groups), report = partition(v, _views(v), [first, second])
    assert report["rejected"] == {"silhouette": 1} and report["removedVoxels"] == 4
    np.testing.assert_array_equal(merged, v & ~first["remove"])
    np.testing.assert_array_equal(sum(p["mask"] for p in groups), merged)
    for i in range(3):
        np.testing.assert_array_equal(merged.any(i), v.any(i))


def test_islands_require_first_hits_from_two_distinct_axes():
    v = np.zeros((14, 14, 14), bool)
    v[2:11, 2:7, 2:11] = True
    small = np.zeros_like(v)
    small[4:8, 9:12, 4:8] = True
    v |= small
    v[12, 12, 12] = True
    views = _views(v)
    # The large block occludes the small one in front. Opposite cameras
    # looking along X also provide only one independent axis.
    limited = dict(front=views["front"], right=views["right"], left=views["right"])
    assert not _islands(v, limited, 12)
    (island,) = _islands(v, views, 12)
    assert set(island["evidence"]["visibleAxes"]) == {0, 2}
    np.testing.assert_array_equal(island["mask"], small)


@pytest.mark.parametrize("contact, faces, joint", [
    ("side", 9, (5, 4.5, 6)),
    ("wall", 42, None),
    ("cap", 9, (3.5, 6, 6)),
    ("both", 18, None),
])
def test_interfaces_only_locate_a_joint_at_one_short_contact(contact, faces, joint):
    body = np.zeros((24, 12, 12), bool)
    arm = np.zeros_like(body)
    arm[4:20, 5:8, 5:8] = True
    if contact in ("side", "wall"):
        end = 7 if contact == "side" else 18
        body[4:end, 2:5, 5:8] = True
    else:
        body[2:4, 2:8, 5:8] = True
        if contact == "both":
            body[20:22, 2:8, 5:8] = body[4:20, 2:4, 5:8] = True
    groups = [dict(mask=body, kind="body", axis=None), dict(mask=arm, kind="branch", axis=0)]
    metadata = [dict(name="Body"), dict(name="Arm")]
    _interfaces(groups, metadata)
    assert metadata[0]["contacts"] == [dict(name="Arm", gridFaces=faces)]
    assert metadata[1]["contacts"] == [dict(name="Body", gridFaces=faces)]
    if joint is None:
        assert "joint" not in groups[1]
    else:
        np.testing.assert_allclose(groups[1]["joint"], joint)


def test_pivot_conversion_keeps_scaled_vertices_and_transforms_raw_joints_once():
    vertices = np.array([[2., 4., 3.], [4., 8., 7.]] * 4)
    chunks = [dict(start=i, stop=i+2) for i in range(0, 8, 2)]
    chunks[1]["joint"] = chunks[2]["joint"] = np.array([4., 6., 8.])
    kinds = [("body", None), ("support", 2), ("radial", 1), ("island", None)]
    info = [dict(kind=k, axis=a) for k, a in kinds]
    set_pivots(vertices, chunks, {"components": info}, .5, np.array([1., 2., 3.]), 2.)
    assert [c["pivot"] for c in chunks] == [[3, 6, .5], [6, 8, 10.5], [6, 8, 10.5], [3, 6, 5]]
    assert [p["pivotMode"] for p in info] == ["base", "contact", "fitted_axis", "bounds_center"]
    assert info[1]["pivotYUp"] == [6, 10.5, -8]
    assert info[1]["axisYUp"] == [0, 1, 0] and info[2]["axisYUp"] == [0, 0, -1]


def test_ring_fit_preserves_the_bore_cap_and_clipped_section():
    x, y, z = np.ogrid[:25, :10, :27]
    distance = np.hypot(x - 12, z - 13)
    mask = (distance >= 4) & (distance <= 10) & (y >= 2) & (y <= 7)
    mask[:12, 7] = False
    piece = dict(mask=mask, axis=1, evidence=dict(center=[12, 13], boreRadius=4))
    base = np.array([-3., 1., -4.])
    camera = dict(vox=.25, coords=[b + .25*np.arange(n) for b, n in zip(base, mask.shape)])
    # Two small wall quads at distinct radii, plus cap and clipped-end probes.
    grid = [[12+r*a, h, 13+r*b] for r in (4.2, 9.9)
            for a, b, h in [(1, 0, 3), (.8, .6, 3), (.8, .6, 6), (1, 0, 6)]]
    points = base + .25*np.array(grid + [[19, 2, 13], [16.2, 7, 13]])
    fitted, moved = _fit_rings(points, np.arange(8).reshape(2, 4), piece, camera)
    assert moved == 8
    np.testing.assert_array_equal(fitted[:, 1], points[:, 1])
    np.testing.assert_array_equal(fitted[8:], points[8:])
    local = (fitted - base)/.25
    radii = np.hypot(local[:, 0] - 12, local[:, 2] - 13)
    np.testing.assert_allclose(radii[:4], 4)
    np.testing.assert_allclose(radii[4:8], np.sqrt(mask[:, 3].sum()/np.pi + 4**2))
