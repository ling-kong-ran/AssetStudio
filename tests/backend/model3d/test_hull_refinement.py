"""Synthetic checks for optional visual hull refinement; no validation image is used as input."""
from collections import Counter

import numpy as np
from scipy.ndimage import label

from core_daemon.voxel_carving import (
    _sample_mask_2d,
    carve_multiview_voxel_mesh,
    refine_orthographic_views,
)


def _carve(views, resolution, **kw):
    return carve_multiview_voxel_mesh(views, resolution=resolution, target_extent=2.,
                                       top_orientation="x_horiz", sdf_smooth_sigma=.5, **kw)


def test_diagonally_touching_holes_no_longer_create_four_way_surface_edges():
    front = np.ones((56, 56), bool)
    front[10:18, 10:18] = False
    front[18:26, 18:26] = False
    views = {"front": front, "right": np.ones((56, 14), bool)}
    base = _carve(views, 56)
    disabled = _carve(views, 56, refine_shape=False)
    assert base["nonManifoldEdges"] > 0
    for key in ("_verts", "_quads"):
        np.testing.assert_array_equal(disabled[key], base[key])
    result = _carve(views, 56, refine_shape=True)
    assert result["nonManifoldEdges"] == 0 and result["isWatertight"]
    assert result["meanSilhouetteIoU"] >= 99.9
    # Independently verify the winding and incidence of the delivered quads.
    quads = result["_quads"]
    directed = Counter(zip(quads.ravel(), np.roll(quads, -1, axis=1).ravel()))
    assert all(n == directed[b, a] == 1 for (a, b), n in directed.items())
    # The two real holes are not plugged by a fill-all operation.
    assert abs(result["filledVoxels"] - front.sum()*14) <= 14


def test_zero_smoothing_keeps_sharp_corners():
    square = np.zeros((160, 160), bool)
    square[30:130, 30:130] = True
    views = {"top": square, "right": square, "front": square}

    def farthest(sigma):
        verts = carve_multiview_voxel_mesh(views=views, resolution=48, target_extent=2.0, sdf_smooth_sigma=sigma)["_verts"]
        return float(np.linalg.norm(verts - (0, 0, 1), axis=1).max())

    # The corners of a 2 m cube lie sqrt(3) = 1.732 from its centre.
    assert farthest(0.0) > 1.65 and farthest(0.0) > farthest(2.0) + 0.05


def test_plan_confirmed_taper_is_round_and_preserves_elevations():
    n = 72
    y, x = np.indices((n, n))
    u, v = (x+.5)/n*2-1, (y+.5)/n*2-1
    elevation = abs(u) < .84-.22*v**2
    plan = u*u+v*v < .84**2
    views = {"front": elevation, "right": elevation, "top": plan}
    original = _carve(views, n)
    refined = _carve(views, n, refine_shape=True)

    def radial_error(result):
        X, Y, Z = result["_verts"].T
        side = (Z > .08) & (Z < 1.92)
        target = .84-.22*(Z-1)**2
        return np.abs(np.hypot(X, Y)-target)[side]

    assert refined["isWatertight"] and refined["meanSilhouetteIoU"] >= 99.9
    assert radial_error(refined).mean() < radial_error(original).mean()*.4
    assert np.quantile(radial_error(refined), .99) < .04
    # Identical elevations with a square plan are evidence for a boxy taper.
    views["top"] = (abs(u) < .84) & (abs(v) < .84)
    square = _carve(views, n)
    square_refined = _carve(views, n, refine_shape=True)
    np.testing.assert_array_equal(square_refined["_verts"], square["_verts"])
    np.testing.assert_array_equal(square_refined["_quads"], square["_quads"])


def _thin_elevation():
    mask = np.zeros((256, 100), bool)
    mask[69:240, 47:53] = True
    mask[208:240, 43:57] = True
    rgb = np.full((*mask.shape, 3), 230, np.uint8)
    rgb[mask] = 40
    rgb[65:69, 49:51] = 199
    rgb[19:65, 39:61] = 207
    rgb[10:15, 4:20] = 0  # disconnected decoration
    return rgb, mask


def test_slender_connected_attachment_requires_orthogonal_confirmation():
    rgb, mask = _thin_elevation()
    unchanged = rgb.copy(), mask.copy()
    # A second image from behind or an iso panel cannot confirm an extension.
    for key in ("back", "iso"):
        single = refine_orthographic_views({"front": (rgb, mask), key: (rgb, mask)})
        np.testing.assert_array_equal(single["front"][1], mask)
    views = {"front": (rgb, mask), "right": (rgb, mask)}
    grown = refine_orthographic_views(views)
    for key in views:
        assert grown[key][1][30, 50] and not grown[key][1][12, 7]
        assert label(grown[key][1])[1] == 1
    result = _carve({k: v[1] for k, v in grown.items()}, 96, refine_shape=True)
    assert result["isWatertight"]
    assert np.ptp(result["_verts"][result["_verts"][:, 2] > 1.7, 0]) > .16
    np.testing.assert_array_equal(rgb, unchanged[0])
    np.testing.assert_array_equal(mask, unchanged[1])


def test_subpixel_rails_survive_but_empty_gaps_remain_open():
    source = np.zeros((160, 48), bool)
    source[12:150, 21:27] = True
    source[60, 6:42] = True
    x = np.arange(2, 48, 4)[None, :]
    y = np.arange(2, 160, 4)[:, None]
    coarse = _sample_mask_2d(source, x, y, cell=4)
    refined = _sample_mask_2d(source, x, y, cell=4, preserve_thin=True)
    assert refined.sum() > coarse.sum() and label(refined)[1] == 1
    assert refined[15, 2] and refined[15, 9]
    source[83:99] = False
    broken = _sample_mask_2d(source, x, y, cell=4, preserve_thin=True)
    assert label(broken)[1] == 2 and not broken[22].any()
