"""Synthetic registered observations of a widening extrusion."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image

from core_daemon.component_loft import _Assembly
from core_daemon.surface_fusion import _exposed_top, _match_exposure, _sample, _visible, fuse_shell
from core_daemon.surface_materials import _separate_light


def _solid(color):
    rgb = np.empty((96, 192, 3), np.uint8)
    rgb[:] = color
    return rgb, np.ones(rgb.shape[:2], bool)


def _read(model, index):
    writer = model.writer
    material = writer.materials[index]
    texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    png = writer.images[writer.textures[texture]["source"]]
    view = writer.views[png["bufferView"]]
    offset = view["byteOffset"]
    with Image.open(BytesIO(writer.data[offset : offset + view["byteLength"]])) as im:
        return np.asarray(im)


def test_chart_tracks_both_flanks_without_repeating_paint_onto_the_bottom():
    y = np.linspace(0, 1, 33)
    radius = 0.065 + np.minimum(1, y / 0.20) * 0.365
    rings = np.array(
        [
            [(0.5 - r, t, 0.82), (0.5 + r, t, 0.82), (0.5 + r, t, 0.18), (0.5 - r, t, 0.18)]
            for t, r in zip(y, radius)
        ]
    )
    model = _Assembly(np.array([1.0, 1.5, 0.8]), material_plan={"metallic": 0.2, "roughness": 0.55})
    top = _solid([38, 90, 144])
    front = _solid([140, 48, 43])
    front[0][:, 96:] = [35, 155, 70]
    side = _solid(103)
    side[0][:, 96:99] = 45
    side[0][:, 99:102] = 175
    initial = model.material("Initial", color=(100, 100, 100), metallic=0.2, roughness=0.55)
    surfaces = [(initial, name) for name in ("top", "side", "wrap", "side")]
    old = {(i, j): (initial, "front") for i in range(6) for j in (1, 3)}
    patch = SimpleNamespace(skip={(17, 1)})
    strips, cells, maps, info = fuse_shell(
        model, rings, surfaces, old, patch, top=top, side=side, front=front
    )
    assert strips == surfaces and (17, 1) not in cells and (21, 0) not in cells
    projected, plane = cells[21, 1]
    inferred = cells[21, 3][0]
    assert cells[21, 2][0] == inferred != projected
    assert model.writer.materials[inferred]["extras"]["surfaceSource"] == "inferred"
    atlas = _read(model, projected)
    np.testing.assert_array_equal(atlas, _read(model, inferred))
    np.testing.assert_array_equal(atlas[0], atlas[-1])
    uv = maps[plane]
    assert uv.shape == (len(y), 5, 2) and np.all((uv > 0) & (uv < 1))
    assert np.all(np.diff(uv[:, :, 1], axis=1) > 0)
    assert np.all(np.diff(uv[:, :, 0], axis=0) > 0)
    assert info["size"] == list(atlas.shape[1::-1])
    assert info["blendedPct"] > 1 and info["unseenFinishPct"] > 15
    assert info["observedPct"] + info["inferredPct"] == 100
    h, w = atlas.shape[:2]
    mid = [round(v * h - 0.5) for v in (uv[0, :-1, 1] + uv[0, 1:, 1]) / 2]
    column = round(uv[3, 0, 0] * w - 0.5)
    # The front view has distinct left and right colours.
    assert atlas[mid[1], column, 1] > 140
    assert atlas[mid[3], column, 0] > 128
    for row in (mid[1], mid[3]):
        assert atlas[row].max() >= 170
        assert atlas[row].min() <= 50
        np.testing.assert_array_equal(atlas[row, -20:], 103)
    # A sharp two-tone side marking should have no imprint on the unseen base.
    np.testing.assert_array_equal(atlas[mid[2], w // 3 :], 103)


def test_self_occlusion_and_attachment_footprints_exclude_the_farther_surface():
    v, u = np.indices((32, 24), dtype=np.float32)
    v %= 16
    distance = np.zeros_like(v)
    distance[:16] = 0.5
    visible = _visible(u, v, distance, np.ones_like(u), (16, 24), 1 / 24)
    assert visible[:16].min() == 1 and visible[16:].max() == 0
    panel = _solid([77, 146, 111])
    pairs = [{"members": [{"bbox01": {"x": [0.28, 0.48], "y": [0.30, 0.55]}}]}]
    _, mask = _exposed_top(panel, pairs)
    assert not mask[35, 80] and mask[20, 120] and panel[1].all()
    pairs[0]["members"][0]["bbox01"] = {"x": [0, 1], "y": [0, 1]}
    hidden = _exposed_top(panel, pairs)
    _, score, seen, confidence = _sample(hidden, (u / 24, v / 16, distance, np.ones_like(u)), 1, None)
    assert not score.any() and not seen.any() and not confidence.any()


def test_overlap_calibration_requires_shared_tonal_evidence():
    a = np.broadcast_to(np.linspace(60, 174, 120)[None, :, None], (40, 120, 3)).astype(np.float32)
    b = a + [14, 12, 10]
    b[:, :24] = [200, 50, 210]
    mask = np.ones(a.shape[:2], bool)
    np.testing.assert_allclose(_match_exposure(a, b, mask), [-14, -12, -10])
    np.testing.assert_array_equal(_match_exposure(a, b, ~mask), 0)
    np.testing.assert_array_equal(_match_exposure(a, np.full_like(a, 130), mask), 0)


def test_broad_saturation_is_attenuated_but_a_hard_white_inlay_is_unchanged():
    rgb, mask = _solid(110)
    y, x = np.indices(mask.shape)
    flare = 115 + 195 * np.exp(-(((x - 49) / 30) ** 2) - ((y - 48) / 32) ** 2)
    rgb[:] = np.clip(flare[..., None], 0, 255)
    rgb[28:68, 126:161] = 255
    result = _separate_light(rgb, mask)
    assert 175 < result[48, 49, 0] < 210
    np.testing.assert_array_equal(result[:, 115:], rgb[:, 115:])
    np.testing.assert_array_equal(result[0, :10], rgb[0, :10])
