"""Synthetic material observations. No stored samples or semantic part labels."""

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from core_daemon.multiview_glb import _GLB
from core_daemon.surface_materials import surface_material


def _observe(image, mask=None, metallic=0.65, roughness=0.55, inferred=False):
    writer = _GLB()
    index = surface_material(writer, "Sample", image=image, mask=mask, metallic=metallic, roughness=roughness, inferred=inferred)
    material = writer.materials[index]
    assert material["extras"]["surfaceSource"] == ("inferred" if inferred else "projected")
    pbr = material["pbrMetallicRoughness"]

    def read(key):
        if key not in pbr:
            return None
        tex = writer.textures[pbr[key]["index"]]
        view = writer.views[writer.images[tex["source"]]["bufferView"]]
        start = view["byteOffset"]
        with Image.open(BytesIO(writer.data[start : start + view["byteLength"]])) as image:
            return np.asarray(image).astype(int)

    return read("baseColorTexture"), read("metallicRoughnessTexture")


@pytest.mark.parametrize("transpose", [False, True])
def test_broad_soft_extrema_are_compressed_without_flattening_or_reversing_the_gradient(transpose):
    _, x = np.indices((96, 256))
    base = 140 + 108 * np.exp(-0.5 * ((x - 64) / 16) ** 2) - 88 * np.exp(-0.5 * ((x - 192) / 16) ** 2)
    rgb = np.rint(base[:, :, None] + [2, 0, -2]).astype(np.uint8)
    out, packed = _observe(rgb.transpose(1, 0, 2) if transpose else rgb)
    if transpose:
        out = out.transpose(1, 0, 2)
    assert 16 < rgb[48, 64, 1] - out[48, 64, 1] <= 42
    assert 8 < out[48, 192, 1] - rgb[48, 192, 1] <= 20
    np.testing.assert_array_equal(out[48, 128], rgb[48, 128])
    assert np.all(np.diff(out[48, 64:193, 1]) <= 1)
    assert packed is None


def test_hard_labels_and_dark_inlays_are_preserved_on_flat_paint():
    image = np.full((96, 256, 3), 128, np.uint8)
    image[30:50, 25:28] = 255
    image[60:64, 25:29] = 255
    image[8:15, 80:150] = 45
    image[20:30, 80:150] = 20
    image[70:74, 180:245] = 145
    out, packed = _observe(image)
    np.testing.assert_array_equal(out, image)
    assert packed is None


def test_pigment_stays_nonmetallic_in_shadow_and_neutral_inlay_keeps_its_prior():
    row, _ = np.indices((96, 160))
    level = 0.3 + 0.7 * row / 95
    image = np.rint(level[:, :, None] * [152, 61, 39])
    image[:, 80:] = np.rint(level[:, 80:, None] * [148, 151, 155])
    image[35:60, 97:120] = 246
    image = image.astype(np.uint8)
    out, packed = _observe(image)
    assert packed is not None
    metal = packed[:, :, 2]
    assert metal[:, 40].max() < 0.35 * metal[:, 140].min()
    assert np.ptp(metal[:, 40]) <= 2
    assert abs(metal[45, 108] - 255 * 0.65) < 1
    np.testing.assert_array_equal(out[35:60, 97:120], image[35:60, 97:120])
    np.testing.assert_array_equal(out[:, 40], image[:, 40])


def test_lighting_estimate_stops_at_mask_and_keeps_closed_chart_seam():
    y, x = np.indices((96, 160))
    v = 120 + 100 * np.exp(-0.5 * ((y - 14) / 8) ** 2)
    image = np.rint(v[:, :, None] + [0, 0, 0]).astype(np.uint8)
    image[-1] = image[0]
    mask = x > 10
    first, _ = _observe(image, mask, inferred=True)
    image[~mask] = [255, 0, 255]
    second, _ = _observe(image, mask, inferred=True)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[-1], first[0])
    np.testing.assert_array_equal(first[:, 0], first[:, 11])
