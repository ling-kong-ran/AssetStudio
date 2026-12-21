"""Geometry-only fixtures. No source image, object category or stored curve required."""

import numpy as np
import pytest
from PIL import Image

from core_daemon.component_loft import component_loft
from core_daemon.local_reconstruction import measure_parts
from core_daemon.motion_edit import _load_glb, _read_accessor

from core_daemon.section_fit import cross_section, fit_pairs, frontal_sections, radial_profile


@pytest.mark.parametrize("height", [100, 200, 400])
def test_constant_section_is_not_forced_to_taper(height):
    mask = np.zeros((height, 2 * height), bool)
    mask[height * 45 // 100 : height * 55 // 100] = True
    _, thickness = frontal_sections(mask, np.linspace(0, 0.44, 27), np.full(27, 0.5))
    np.testing.assert_allclose(2 * thickness, 0.1, atol=1e-6)


def _labeled_box(stripe):
    """An opaque flat slab with a painted stripe and two side rollers."""
    top = np.zeros((120, 240, 3), np.uint8)
    side = np.full((40, 240, 3), 96, np.uint8)
    front = np.zeros((40, 120, 3), np.uint8)
    top[20:100] = 96
    top[60 - stripe // 2 : 60 + stripe // 2, 20:-20] = (35, 60, 215)
    front[:, 20:100] = 96
    front[10:30, 40:80] = (25, 190, 60)
    for img, centers, major in [(top, (10, 110), 48), (side, (20,), 48), (front, (10, 110), 10)]:
        y, x = np.indices(img.shape[:2]) + 0.5
        if img is front:
            y, x = x, y
        for center in centers:
            img[
                ((y - center) / 10) ** 2 + ((x - x.shape[1] / 2 if img is not front else x - 20) / major) ** 2
                <= 1
            ] = (215, 70, 25)
    return {name: (im, im.any(axis=2)) for name, im in (("top", top), ("right", side), ("front", front))}


def test_color_does_not_change_flat_geometry_and_front_label_survives(tmp_path):
    from io import BytesIO
    import struct

    baseline = None
    for width in (32, 76):
        inputs = _labeled_box(width)
        measured = measure_parts(inputs, target_length=240, top_y_horiz=True)
        blob, stats = component_loft(inputs, measured, 64, material_plan={"metallic": 0.0, "roughness": 0.6})
        assert stats["meshCount"] == 3
        path = tmp_path / f"{width}.glb"
        path.write_bytes(blob)
        doc = _load_glb(path)
        gltf = doc.gltf
        body = gltf["meshes"][0]["primitives"]
        points = np.vstack([_read_accessor(doc, p["attributes"]["POSITION"], "VEC3") for p in body])
        np.testing.assert_allclose(np.ptp(points, axis=0), [80, 40, 240], atol=1e-4)
        assert all(abs(x) == pytest.approx(40) for x in points[:, 0])
        if baseline is not None:
            np.testing.assert_array_equal(points, baseline)
        baseline = points
        front = next(p for p in body if gltf["materials"][p["material"]]["name"] == "Forward finish")
        uv = _read_accessor(doc, front["attributes"]["TEXCOORD_0"], "VEC2")
        assert np.all(uv.min(axis=0) < 0.5) and np.all(uv.max(axis=0) > 0.5)
        mat = gltf["materials"][front["material"]]
        texture = gltf["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        view = gltf["bufferViews"][gltf["images"][texture["source"]]["bufferView"]]
        start = 28 + struct.unpack_from("<I", blob, 12)[0] + view.get("byteOffset", 0)
        with Image.open(BytesIO(blob[start : start + view["byteLength"]])) as image:
            assert image.getpixel((image.width // 2, image.height // 2)) == (25, 190, 60)


@pytest.mark.parametrize("curved", [False, True])
def test_profile_tracks_variable_radii_and_flat_ends(curved):
    y, x = np.meshgrid((np.arange(240) + 0.5) / 240, (np.arange(160) + 0.5) / 160)

    def radius(t):
        return 0.08 * (1 - 0.45 * np.sin(t * np.pi) ** 2) if curved else np.full_like(t, 0.08)

    mask = (y >= 0.1) & (y < 0.9) & (np.abs(np.minimum(x, 1 - x) - 0.2) < radius((y - 0.1) / 0.8))
    member = {"pivot01": [0.2, 0.5, 0.5], "bbox01": {"y": [0.1, 0.9], "x": [0.12, 0.28]}}
    positions, measured = radial_profile(mask, member, 22)
    assert np.max(np.abs(measured - radius((positions - 0.1) / 0.8) / 0.08)) < 0.08
    if not curved:
        assert np.ptp(measured) < 1.0e-6
    assert radial_profile(np.zeros_like(mask), member, 22) is None


def test_side_sections_depend_on_observed_front_curvature():
    y, x = np.indices((160, 180))
    flat = np.abs(x - 89.5) < 54
    arc = flat & (((x - 89.5) / 54) ** 2 + ((y - 79.5) / 80) ** 2 <= 1)
    levels = np.linspace(0.5, 1, 10)

    def widths(mask):
        return cross_section(mask, np.full(16, 0.3), np.ones(16), 0.025, levels)

    assert widths(flat) == pytest.approx(np.ones_like(levels))
    curved = widths(arc)
    assert 0.05 < curved[-1] < 0.35
    assert np.all(np.diff(curved) <= 0)


def test_front_thickness_requires_bilateral_evidence():
    z, x = np.indices((240, 240))
    distance = np.minimum(x + 0.5, 239.5 - x) / 240
    mask = (distance < 0.32) & (np.abs(1 - (z + 0.5) / 240 - (0.16 + 0.8 * distance)) < 0.04)
    positions = np.linspace(0, 0.34, 34)
    start = 0.14 + positions * 0.8
    height, r = frontal_sections(mask, positions, start)
    assert np.mean(np.abs(height[:20] - (start[:20] + 0.02))) < 0.005
    assert np.mean(r[:20]) == pytest.approx(0.04, abs=0.003)
    mask[:, :120] = False
    assert frontal_sections(mask, positions, start) is None


def test_two_view_disagreement_is_resolved_without_moving_main_axis():
    # Two offset cylinders of constant radius attached to an opaque central block.
    # Its side projection conceals both cylinders. The front establishes their height.
    def box(x):
        return np.array([[[x, y, 0], [1 - x, y, 0], [1 - x, y, 1], [x, y, 1]] for y in [0.0, 1.0]])

    def circular(x):
        a = np.arange(24) * np.pi / 12
        return np.array([[[x + 0.13 * np.cos(t), y, 0.53 + 0.13 * np.sin(t)] for t in a] for y in [0.2, 0.8]])

    pending = {"main": {"rings": box(0.27)}}
    for name, x in (("first", 0.18), ("second", 0.82)):
        pending[name] = dict(rings=circular(x), pivot=[x, 0.5, 0.53])
    v, u = (np.indices((200, 200)) + 0.5) / 200
    x = np.minimum(u, 1 - u)
    masks = {
        "front": (x > 0.27) | ((x - 0.18) ** 2 + (1 - v - 0.45) ** 2 < 0.13**2),
        "top": (np.minimum(v, 1 - v) > 0.27)
        | ((abs(u - 0.5) < 0.3) & (np.abs(np.minimum(v, 1 - v) - 0.18) < 0.13)),
        "right": np.ones_like(x, bool),
    }
    pairs = [
        {
            "shape": "rounded",
            "members": [{"id": key, "bbox01": {"z": [0.4, 0.66]}} for key in ("first", "second")],
        }
    ]
    reports = fit_pairs(pending, pairs, masks, np.ones(3), lambda y, z: np.full_like(z, 0.23))
    assert reports["adjustedPairs"] == 1
    assert reports["proxyBefore"]["front"] < reports["proxyAfter"]["front"]
    assert reports["proxyBefore"]["top"] == reports["proxyAfter"]["top"]
    for name in ("first", "second"):
        part = pending[name]
        np.testing.assert_allclose(part["rings"][..., :2], part["sample_at"][..., :2])
        assert part["pivot"][2] == pytest.approx(0.45, abs=0.015)
    np.testing.assert_array_equal(pending["main"]["rings"], box(0.27))
