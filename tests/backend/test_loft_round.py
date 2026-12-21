"""Procedural fixtures for axial profile fitting and local material registration."""

from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from core_daemon.component_loft import _Assembly, UnsupportedShape
from core_daemon.delivery_audit import audit_delivery
from core_daemon.loft_round import _frontal_rings, _profile, round_pair


def _rollers(shape="cylinder", *, shift=0, marked=True):
    h, w, depth = 180, 240, 80
    r = 18
    start, stop = 24, 216
    center = h // 5
    members = []
    for cx, label in ((center, "negX"), (h - center, "posX")):
        members.append(
            {
                "id": label,
                "side": label,
                "pivot01": [cx / h, 0.5, 0.5],
                "bbox01": {
                    "x": [(cx - r) / h, (cx + r) / h],
                    "y": [start / w, stop / w],
                    "z": [0.5 - r / depth, 0.5 + r / depth],
                },
            }
        )
    views = {}
    for view, height in (("top", h), ("right", depth)):
        t, y = np.indices((height, w)) + 0.5
        if view == "right":
            y -= shift
        u = (y - (start + stop) / 2) / ((stop - start) / 2)
        distance = np.abs(np.minimum(t, h - t) - center) if view == "top" else np.abs(t - depth / 2)
        if shape == "ellipsoid":
            fg = (distance / r) ** 2 + u**2 <= 1
        else:
            radius = r if shape != "stepped" else np.where(y < 90, 0.7 * r, r)
            fg = (np.abs(u) < 1) & (distance < radius)
        if view == "top" and shape == "spur":
            transverse = np.minimum(t, h - t)
            fg |= (transverse > center) & (y > 75) & (y < 140)
            fg |= (transverse > center - r - 5) & (y > 96) & (y < 110)
        rgb = np.full((*fg.shape, 3), [240, 250, 255], np.uint8)
        rgb[fg] = [125, 130, 135]
        if marked:
            rgb[fg & (y >= 94) & (y < 176)] = [36, 145, 70]
            rgb[fg & (y >= 88) & (y < 91)] = [28, 34, 30]
            if view == "right":
                rgb[fg & (distance < 4) & (y >= 143) & (y < 153)] = [190, 24, 40]
        views[view] = (rgb, fg)
    row, col = np.indices((depth, h)) + 0.5
    disk = np.hypot(np.minimum(col, h - col) - center, row - depth / 2) < r
    front = np.zeros((depth, h, 3), np.uint8)
    front[disk] = [50, 60, 170]
    front[disk & (row < depth / 2)] = [175, 160, 25]
    views["front"] = (front, disk)
    return views, {"members": members}, _Assembly(np.array([h, w, depth]), material_plan={"metallic": 0.35, "roughness": 0.42})


def _image(model, material):
    writer = model.writer
    index = writer.materials[material]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = writer.images[writer.textures[index]["source"]]
    source = writer.views[image["bufferView"]]
    offset = source["byteOffset"]
    with Image.open(BytesIO(writer.data[offset : offset + source["byteLength"]])) as png:
        return np.asarray(png)


@pytest.mark.parametrize("shape", ["cylinder", "ellipsoid"])
def test_profile_preserves_flat_faces_and_tracks_rounded_poles(shape):
    views, pair, model = _rollers(shape, marked=False)
    round_pair(model, pair, 32, views=views)
    for part in model.pending.values():
        rings = part["rings"]
        y = rings[:, 0, 1]
        measured = np.ptp(rings[..., 0], axis=1) / 0.2
        assert np.all(np.diff(y) > 0)
        if shape == "cylinder":
            np.testing.assert_allclose(measured, 1)
        else:
            assert max(measured[0], measured[-1]) < 0.04
            expected = np.sqrt(np.maximum(0, 1 - ((y - 0.5) / 0.4) ** 2))
            assert np.mean(np.abs(expected - measured)) < 0.025
    with pytest.raises(UnsupportedShape):
        _profile(np.zeros_like(views["top"][1]), pair["members"][0])


def test_camera_alignment_and_caps_survive_cylindrical_unwrap(tmp_path):
    views, pair, model = _rollers(shift=5)
    # Candidate edges can land exactly on the centre of a source pixel.
    for member in pair["members"]:
        member["bbox01"]["y"] = [24.5 / 240, 215.5 / 240]
    round_pair(model, pair, 30, views=views)
    part = model.pending["posX"]
    rings = part["rings"]
    np.testing.assert_allclose(np.ptp(rings[..., 0], axis=1), 0.2)
    uv = part["uv_maps"]["round"]
    assert np.all(np.diff(uv[..., 0], axis=0) > 0)
    assert np.all(np.diff(uv[..., 1], axis=1) > 0)
    tex = _image(model, part["strips"][0][0])
    np.testing.assert_array_equal(tex[0], tex[-1])
    # The lateral marking projects once on the outboard face. It does not
    # wrap to the reverse face or wind up at its original shifted position.
    pos = np.interp(148 / 240, rings[:, 0, 1], uv[:, 0, 0])
    col = round(tex.shape[1] * pos)
    assert tex[0, col, 0] > 160 and tex[len(tex) // 2, col, 0] < 65
    assert tex[0, col + round(9 / 192 * tex.shape[1]), 0] < 65
    assert tex[..., 2].max() < 160
    disk = _image(model, part["front_cap"][0])
    assert disk[len(disk) // 4, len(disk) // 2, 2] > 140
    assert disk[3 * len(disk) // 4, len(disk) // 2, 2] < 40
    assert part["front_cap"] != part["cap"]
    # The writer validates directed edge closure and positive volume before
    # splitting seams. Independently check the serialized primitives.
    for name, pending in model.pending.items():
        model._write(name, **pending)
    path = tmp_path / "rollers.glb"
    path.write_bytes(model.writer.pack({}, components=model.components))
    audit = audit_delivery(path)
    assert audit["meshCount"] == 2
    assert audit["zeroAreaTexturedUVs"] == audit["degenerateTriangles"] == 0


def test_lateral_spur_does_not_inflate_a_complete_ring():
    views, pair, model = _rollers("spur")
    round_pair(model, pair, 48, views=views)
    rings = model.pending["posX"]["rings"]
    np.testing.assert_allclose(np.ptp(rings[..., 2], axis=1), 36 / 80, atol=1e-6)
    assert rings[..., 0].max() > 0.91
    np.testing.assert_allclose(rings[..., 0].min(axis=1), 0.7)


def test_shared_material_transition_on_a_shoulder_locates_a_groove():
    traces = []
    for marked in (False, True):
        views, pair, model = _rollers("stepped", marked=marked)
        round_pair(model, pair, 48, views=views)
        rings = model.pending["negX"]["rings"]
        traces.append(np.interp(np.arange(240), rings[:, 0, 1] * 240, np.ptp(rings[..., 0], axis=1)))
    plain, marked = traces
    assert (plain - marked)[86:93].max() > 0.005
    np.testing.assert_allclose(plain[120:200], marked[120:200])


def test_front_registration_needs_a_concentric_edge():
    row, col = np.indices((120, 240)) + 0.5
    distance = np.hypot(np.minimum(col, 240 - col) - 49, row - 72)
    mask = distance < 26
    image = np.full((*mask.shape, 3), 145, np.uint8)
    assert _frontal_rings((image, mask), 0.2, 0.5, 0.1, 0.2) is None
    image[np.abs(distance - 15) < 1.5] = 38
    radial, colour = _frontal_rings((image, mask), 0.2, 0.5, 0.1, 0.2)
    assert radial[colour[:, 0].argmin()] == pytest.approx(15 / 24, abs=0.075)


@pytest.mark.parametrize("shape", ["cylinder", "ellipsoid"])
def test_high_contrast_bands_leave_smooth_profiles_unchanged(shape):
    result = []
    for marked in (False, True):
        views, pair, model = _rollers(shape, marked=marked)
        if marked:
            for rgb, mask in (views["top"], views["right"]):
                rgb[:, 38:41][mask[:, 38:41]] = [18, 24, 28]
        round_pair(model, pair, 32, views=views)
        pending = model.pending["posX"]
        assert not pending["cells"]
        result.append(pending["rings"])
    np.testing.assert_allclose(*result)


def test_flat_lugs_require_both_a_tangent_and_a_local_material_boundary():
    views, pair, model = _rollers("spur", marked=False)
    top, _ = views["top"]
    side, mask = views["right"]
    # The transverse side protrusion has independent contrast in the side
    # view. The top patch gains relief only when a side tangent confirms it.
    side[36:44, 96:110] = [194, 188, 125]
    for center in (36, 144):
        top[center - 3 : center + 3, 128:141] = [65, 170, 100]
    round_pair(model, pair, 32, views=views)
    assert model.pending["posX"]["rings"][..., 2].max() == pytest.approx(0.5 + 18 / 80)
    mask[17:22, 128:141] = True
    side[17:22, 128:141] = 130
    model = _Assembly(model.dims, material_plan=model.material_plan)
    round_pair(model, pair, 32, views=views)
    left, right = (model.pending[name]["rings"] for name in ("negX", "posX"))
    assert left.shape == right.shape
    np.testing.assert_allclose(np.sort(1 - left[..., 0]), np.sort(right[..., 0]), atol=1e-8)
    np.testing.assert_allclose(np.sort(left[..., 2]), np.sort(right[..., 2]), atol=1e-8)
    # Flat outer faces have many coplanar vertices spanning both axes.
    for dim, bound in ((0, 0.901), (2, 0.726)):
        face = right[right[..., dim] > bound]
        assert np.ptp(face[:, dim]) < 1e-7
        assert np.ptp(face[:, 1]) * 240 > 8
        assert np.ptp(face[:, 2 - dim]) > 0.01
    for name, pending in model.pending.items():
        assert np.all(np.diff(pending["uv_maps"]["round"][..., 1], axis=1) > 0)
        model._write(name, **pending)
