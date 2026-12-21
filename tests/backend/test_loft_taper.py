"""Synthetic, independently registered projections of paired tilted plates."""

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from core_daemon.component_loft import UnsupportedShape, _Assembly
from core_daemon.delivery_audit import audit_delivery
from core_daemon.loft_taper import _edge, tapered_pair


def _fixture(upward=False, *, projection=True, offset=0.064):
    def z(t):
        return 1 - (0.17 + 0.95 * t) if upward else 0.17 + 0.95 * t

    # The central surface obscures the inner third of each plate from above.
    x, y = (np.indices((240, 400)) + 0.5) / np.array([240, 400])[:, None, None]
    t = np.minimum(x, 1 - x)
    relief = projection & (abs(t - 0.09) < 0.014)
    # A unilateral spur is not a reliable measurement of a paired feature.
    leading = 0.35 - 0.38 * t - 0.05 * relief - 0.05 * (abs(x - 0.15) < 0.01)
    plan = (y >= leading) & (y < 0.59 + 0.09 * t)
    top = np.zeros((*t.shape, 3), np.uint8)
    top[plan] = (110, 105, 100)
    top[(t > 0.03) & (y >= 0.41) & (y < 0.54)] = (20, 120, 80)
    top[t >= 0.2] = (240, 10, 40)

    r, c = (np.indices((240, 320)) + 0.5) / np.array([240, 320])[:, None, None]
    dist = np.minimum(c, 1 - c)
    front = np.zeros((*r.shape, 3), np.uint8)
    front[(dist >= 0.26) | (abs(1 - r - z(dist)) <= 0.03)] = (120, 100, 65)
    # The side camera is brighter and displaced. Only this view can see
    # a narrow second finish just before the mechanical joint.
    v, u = (np.indices((240, 400)) + 0.5) / np.array([240, 400])[:, None, None]
    side = np.full((*u.shape, 3), (165, 158, 150), np.uint8)
    painted = (u >= 0.41 + offset) & (u < 0.54 + offset)
    side[painted] = (30, 180, 120)
    side[painted & (abs(1 - v - (z(0.252) + 0.03)) < 0.012)] = (200, 180, 30)
    views = {k: (rgb, rgb.any(axis=2)) for k, rgb in (("top", top), ("front", front), ("right", side))}
    members = []
    for name, sign in (("negX", 1), ("posX", -1)):
        tip = 0 if sign == 1 else 1
        members.append(
            dict(
                id=name,
                side=name,
                bbox01=dict(
                    x=sorted([tip, tip + sign * 0.26]),
                    y=[0.26, 0.61],
                    z=sorted([z(0) + (-0.03 if sign == 1 else 0.03), z(0.30)]),
                ),
                pivot01=[tip + sign * 0.26, 0.47, z(0.26)],
                outline01=[
                    [tip + sign * a, b] for a, b in ((0.03, 0.41), (0.19, 0.41), (0.19, 0.54), (0.03, 0.54))
                ],
            )
        )
    side_patch = [[a + offset, z(b) + 0.03] for a, b in ((0.41, 0.03), (0.41, 0.3), (0.54, 0.3), (0.54, 0.03))]
    pair = dict(shape="tapered", members=members, sideOutline01=side_patch)
    return pair, views


def _fit(pair, views):
    model = _Assembly(np.array([1.2, 2.0, 0.9]), material_plan={"metallic": 0.25, "roughness": 0.52})
    body = ([0, 1], [0.2, 0.2], [1, 1], [0, 0], lambda y, z: 0.2)
    trim = model.material("Edge", color=[108, 104, 101], metallic=0.25, roughness=0.52)
    under = model.material("Base", color=[50, 55, 50], metallic=0.25, roughness=0.52)
    tapered_pair(model, pair, views["top"][1], body, trim, under, views["front"][1], views=views)
    return model


@pytest.mark.parametrize("upward, projection", [(False, True), (True, False)])
def test_measured_detail_and_closed_geometry(tmp_path, upward, projection):
    pair, views = _fixture(upward, projection=projection)
    model = _fit(pair, views)
    left = model.pending["negX"]
    right = model.pending["posX"]
    rings = left["rings"]
    np.testing.assert_allclose(1 - rings[:, :, 0], right["rings"][:, :, 0])
    np.testing.assert_allclose(rings[:, :, 1:], right["rings"][:, :, 1:])
    # Only a bilateral excursion extends the wall. Its flat upper face and
    # the rest of the chord keep the measured slope.
    x = rings[:, 0, 0]
    delta = 0.35 - 0.38 * x - rings[:, :, 1].min(axis=1)
    assert delta[abs(x - 0.09) < 0.01].max() == pytest.approx(0.05 if projection else 0, abs=0.005)
    assert abs(delta[abs(x - 0.15) < 0.01]).max() < 0.005
    if projection:
        row = rings[delta.argmax()]
        tab = row[row[:, 1] < row[:, 1].min() + 0.01]
        assert 0 < np.ptp(tab[:, 2]) < 0.25 * np.ptp(row[:, 2])
        assert {"bevel", "extension", "return"} <= left["uv_maps"].keys()
    else:
        assert "return" not in left["uv_maps"]
    upper = next(i for i, (_, plane) in enumerate(left["strips"]) if plane == "surface")
    np.testing.assert_allclose(rings[:, upper, 2], rings[:, upper + 1, 2])
    assert np.max(np.abs(np.diff(rings[x < 0.21, upper, 2], n=2))) < 0.001
    assert left["pivot"][0] == pytest.approx(0.30)
    assert right["pivot"][0] == pytest.approx(0.70)
    assert x[-1] > 0.30
    blob, stats = model.finish([pair], {k: mask for k, (_, mask) in views.items()}, lambda y, z: 0.2)
    assert stats["isWatertight"] and stats["meshCount"] == 2
    path = tmp_path / "plates.glb"
    path.write_bytes(blob)
    check = audit_delivery(path)
    assert check["zeroAreaTexturedUVs"] == check["degenerateTriangles"] == 0


@pytest.mark.parametrize("offset", [-0.045, 0.064])
def test_registered_side_paint_reaches_joint_without_copying_occluder(offset):
    pair, views = _fixture(offset=offset)
    model = _fit(pair, views)
    writer = model.writer
    item = model.pending["posX"]
    index = next(mat for mat, plane in item["strips"] if plane == "surface")
    tex = writer.materials[index]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = writer.images[writer.textures[tex]["source"]]
    view = writer.views[image["bufferView"]]
    first = view["byteOffset"]
    pixels = np.asarray(Image.open(BytesIO(writer.data[first : first + view["byteLength"]])))
    assert not ((pixels[:, :, 0] > 205) & (pixels[:, :, 1] < 35)).any()
    span = abs(np.ptp(item["rings"][:, 0, 0]))

    def row(x):
        return pixels[round(x / span * len(pixels))]

    # In the overlap the two exposure levels should produce the same hue
    # and brightness, even across the transition into side-only evidence.
    for x in (0.12, 0.18, 0.22, 0.28):
        sample = row(x)
        np.testing.assert_allclose(sample[round(0.6 * len(sample))], [20, 120, 80], atol=4)
    hidden = row(0.252)
    assert ((hidden[:, 0] > 110) & (hidden[:, 2] < 40)).sum() > len(hidden) / 4


def test_missing_opposite_profile_is_not_guessed():
    pair, views = _fixture()
    views["front"][1][:, :160] = False
    with pytest.raises(UnsupportedShape):
        _fit(pair, views)


def test_round_shoulder_keeps_its_width_while_sharp_returns_are_separate():
    stations = np.linspace(0, 1, 121)
    line = 0.2 + 0.1 * stations
    dome = np.maximum(0, 1 - ((stations - 0.3) / 0.1) ** 2)
    tab = (np.abs(stations - 0.72) < 0.04).astype(float)
    _, reach = _edge(stations, line + 0.06 * (tab + dome), 1, stations, 0.001)
    assert reach[36] > reach[41] > reach[45] > 0
    assert np.max(np.abs(np.diff(reach[:55]))) < 0.015
    assert np.max(np.abs(np.diff(reach[55:]))) > 0.05
