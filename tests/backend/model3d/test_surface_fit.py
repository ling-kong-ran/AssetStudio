"""Compare delivered meshes with the same refined hull before contour fitting."""
from unittest.mock import patch

import numpy as np
import pytest

from core_daemon.voxel_carving import carve_multiview_voxel_mesh


def _carve(views, resolution=72, top_orientation="x_horiz", **kwargs):
    return carve_multiview_voxel_mesh(
        views, resolution=resolution, refine_shape=True, top_orientation=top_orientation,
        target_extent=2., z_origin=-1., sdf_smooth_sigma=.5, **kwargs,
    )


def _baseline(views, **kwargs):
    # Keep all the existing section rounding, crossing repair and Taubin passes.
    with patch("core_daemon.voxel_carving.fit_multiview_surface", lambda v, *args: (v, {})):
        return _carve(views, **kwargs)


def _coordinates(size=240):
    y, x = (np.indices((size, size))+.5)*(2/size)-1
    return x, -y


def _normal_step(mesh):
    """Mean angle between normals across each edge of the actual output quads."""
    verts, faces = mesh["_verts"], mesh["_quads"]
    a, b, c, d = verts[faces].transpose(1, 0, 2)
    normal = np.cross(a-c, b-d)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    key = np.minimum(i, j).astype(np.int64)*len(verts) + np.maximum(i, j)
    left, right = (np.argsort(key).reshape(-1, 2)//4).T
    dot = np.sum(normal[left]*normal[right], axis=1)
    return np.degrees(np.arccos(np.clip(dot, -1, 1))).mean()


def test_sphere_reduces_radial_error_and_normal_steps_without_remeshing(tmp_path):
    x, y = _coordinates()
    disc = x*x+y*y <= 1
    views = dict(front=disc, right=disc, top=disc)
    old = _baseline(views)
    result = _carve(views, out_npz_path=tmp_path/"fitted.npz")
    report = result["surfaceFit"]
    assert report["applied"] and 0 < report["maxShiftVoxels"] <= 1
    assert report["contourErrorAfterVoxels"] < .5*report["contourErrorBeforeVoxels"]
    assert report["movedVertices"] > .95*result["vertexCount"]
    assert result["isWatertight"] and result["bounds"]["min"][2] == -1.
    np.testing.assert_array_equal(result["_quads"], old["_quads"])
    with np.load(result["npzPath"]) as saved:
        np.testing.assert_array_equal(saved["verts"], result["_verts"])
        np.testing.assert_array_equal(saved["quads"], result["_quads"])

    def radial_error(mesh):
        return np.abs(np.linalg.norm(mesh["_verts"], axis=1)-1).mean()

    assert radial_error(result) < .35*radial_error(old)
    assert _normal_step(result) < .3*_normal_step(old)
    # Independently test both triangulations for inward or degenerate faces.
    for triangle in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3)):
        a, b, c = result["_verts"][result["_quads"][:, triangle]].transpose(1, 0, 2)
        assert (np.sum(np.cross(b-a, c-a)*a, axis=1) > 0).all()


def test_six_views_fit_nonuniform_sections_and_protect_flat_caps():
    def profile(z):
        return .71-.145*np.cos(2*np.pi*(z-.2))

    def contour(theta):
        return 1+.022*np.sin(2*theta)**2*(.4+.6*np.sin(theta))

    x, y = _coordinates()
    front = abs(x) < profile(y)
    right = abs(x) < .78*profile(y)
    top = np.hypot(x, y/.78) < .855*contour(np.arctan2(y/.78, x))
    plan = np.rot90(top, -1)
    views = dict(front=front, right=right, top=plan, back=front[:, ::-1],
                 left=right[:, ::-1], bottom=plan[::-1])
    old = _baseline(views, top_orientation="y_horiz")
    result = _carve(views, top_orientation="y_horiz")
    assert result["surfaceFit"]["applied"]
    assert result["isWatertight"]
    np.testing.assert_array_equal(result["_quads"], old["_quads"])

    def radial_error(mesh):
        x, y, z = mesh["_verts"].T
        target = profile(z)*contour(np.arctan2(y/.78, x))
        return np.abs(np.hypot(x, y/.78)-target)[abs(z) < .9].mean()

    assert radial_error(result) < .45*radial_error(old)
    cap = abs(old["_verts"][:, 2]) > .98

    def source_cap(mesh):
        # Final bounding-box centering can shift the entire asymmetric model.
        p = mesh["_projection"]
        return ((mesh["_verts"][cap]-[0, 0, p["z_origin"]])/p["scale_world"]+p["origin"])

    np.testing.assert_allclose(source_cap(result), source_cap(old), atol=2e-5)


@pytest.mark.parametrize("kind,reason", [
    ("box", "non_round_plan"), ("ledge", "abrupt_profile"), ("hole", "split_contour"),
    ("rail", "thin_structure"), ("missing", "missing_orthogonal_view"),
])
def test_unsupported_or_sensitive_geometry_keeps_refined_hull(kind, reason):
    x, z = _coordinates(160)
    silhouette = abs(x) < .8
    plan = x*x+z*z < .8**2
    if kind == "box":
        plan = (abs(x) < .8) & (abs(z) < .8)
    elif kind == "ledge":
        silhouette &= (z < -.1) | (abs(x) < .65)
    elif kind == "hole":
        silhouette &= (x*x+z*z > .25**2)
    elif kind == "rail":
        silhouette &= (abs(z) > .12) | (abs(x) < .045)
    views = dict(front=silhouette, right=silhouette, top=plan)
    if kind == "missing":
        del views["top"]
    old = _baseline(views, resolution=48)
    result = _carve(views, resolution=48)
    report = result["surfaceFit"]
    assert report["reason"] == reason and not report["applied"]
    assert report["movedVertices"] == 0 and report["maxShiftVoxels"] == 0
    np.testing.assert_array_equal(result["_verts"], old["_verts"])
    np.testing.assert_array_equal(result["_quads"], old["_quads"])
