"""Synthetic orthographic observations of a shell with an inset upper panel."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from core_daemon.component_loft import _Assembly, _body, _panel_height, _wall_finishes
from core_daemon.motion_edit import _load_glb, _read_accessor


def _sloped_shell(start=0.20, observed=None):
    # A widening, rising end precedes the painted opening. Its crown is
    # visible from the front while the inset itself is visible from above.
    width, length, height = 144, 300, 100
    x = np.abs((np.arange(width) + 0.5) / width - 0.5)
    y = (np.arange(length) + 0.5) / length
    z = 1 - (np.arange(height) + 0.5) / height
    half = 0.05 + 0.45 * np.minimum(y / 0.30, 1)
    plan = x[:, None] < half
    opening = (x[:, None] < half - 0.075) & (y > start) & (y < 0.86)
    top = np.full((width, length, 3), 120, np.uint8)
    top[opening] = [20, 150, 80]
    roof = 0.46 + 0.54 * np.minimum(y / 0.30, 1)
    floor = 0.32 * np.maximum(1 - y / 0.30, 0)
    lateral = (z[:, None] <= roof) & (z[:, None] >= floor)
    side = np.full((height, length, 3), 95, np.uint8)
    frontal = z[:, None] < 1 - 0.38 * x
    front = np.full((height, width, 3), 145, np.uint8)
    panel = None
    if observed is not None:
        panel = (x < 0.18) & (z[:, None] >= observed) & (z[:, None] < observed + 0.08)

    model = _Assembly(np.array([width, length, height]))
    pbr = {"metallic": 0.0, "roughness": 0.7}
    surface = model.material("Panel", image=top, mask=plan, **pbr)
    edge = model.material("Rim", color=[140, 140, 140], **pbr)
    under = model.material("Lower", color=[85, 85, 85], **pbr)
    end = model.material("Forward", image=front, mask=frontal, **pbr)
    body = _body(
        model,
        top,
        plan,
        side,
        lateral,
        frontal,
        [],
        surface,
        front,
        edge,
        under,
        end,
        stations=101,
        front_panel=panel,
        side_pbr=pbr,
    )
    return model, body


@pytest.mark.parametrize("start", [0.16, 0.24])
def test_sloping_end_has_one_crown_before_the_inset(start):
    model, (ys, width, ceiling, base, _) = _sloped_shell(start)
    pending = model.pending["Body"]
    rings = pending["rings"]
    strips = pending["strips"]
    cells = pending["cells"]

    def coating(i, j):
        return cells.get((i, j), strips[j])[1]

    before = ys < start - 0.06
    inside = (ys > start + 0.06) & (ys < 0.80)
    # The centre lies on the crown before the opening, then drops below
    # the side rims. Changing the opening must change where this occurs.
    np.testing.assert_allclose(rings[before, 0, 2], ceiling[before])
    recess = rings[:, :, 2].max(axis=1) - rings[:, 0, 2]
    assert np.all(recess[inside] > 0.03)
    assert np.all(rings[:, :, 2].min(axis=1) >= base - 1e-8)
    assert np.all(width[before] < np.median(width[inside]))
    assert np.allclose(rings[ys > 0.92, 0, 2], ceiling[ys > 0.92])
    assert all(coating(i, 0) == "front" for i in np.flatnonzero(before))
    assert all(coating(i, 0) == "top" for i in np.flatnonzero(inside))
    assert coating(np.searchsorted(ys, start) - 1, 0) == "lip"
    # The forward-facing slope continues across the adjoining rounded
    # strips instead of running two decorative lines to the first section.
    lip = np.flatnonzero([plane == "lip" for _, plane in strips])
    assert len(lip) >= 2
    assert all(coating(0, j) == "front" for j in lip)


def test_panel_height_constrains_only_a_compatible_near_opening():
    mask = np.zeros((100, 180), bool)
    mask[12:28, 45:135] = True
    mask[14:22, 10:30] = True
    assert _panel_height(mask) == pytest.approx(0.72)
    assert _panel_height(None) is None
    assert _panel_height(np.zeros_like(mask)) is None
    mask[:, 45:135] = False
    assert _panel_height(mask) is None
    v, u = np.indices(mask.shape)
    assert _panel_height((v > u) & (v < u + 8)) is None

    plain, (ys, _, roof, floor, _) = _sloped_shell()
    adjusted, (_, _, lifted, _, _) = _sloped_shell(observed=0.70)
    _, (_, _, incompatible, _, _) = _sloped_shell(observed=0.25)
    lip = np.searchsorted(ys, 0.20)
    original = plain.pending["Body"]["rings"][lip, 0, 2]
    fitted = adjusted.pending["Body"]["rings"][lip, 0, 2]
    assert abs(fitted - 0.70) < 0.01 < abs(original - 0.70)
    assert np.all(lifted > floor)
    np.testing.assert_allclose(lifted[ys > 0.62], roof[ys > 0.62], atol=1e-6)
    np.testing.assert_allclose(incompatible, roof)


def test_shell_normals_are_shared_across_projection_boundaries(tmp_path):
    model, _ = _sloped_shell()
    model._write("Body", **model.pending["Body"])
    path = tmp_path / "shell.glb"
    path.write_bytes(model.writer.pack({}, components=model.components))
    doc = _load_glb(path)
    fields = {}
    for primitive in doc.gltf["meshes"][0]["primitives"]:
        name = doc.gltf["materials"][primitive["material"]]["name"]
        attrs = primitive["attributes"]
        xyz = _read_accessor(doc, attrs["POSITION"], "VEC3")
        normals = _read_accessor(doc, attrs["NORMAL"], "VEC3")
        # Omit the end caps, which intentionally have a hard crease.
        points = fields.setdefault(name, {})
        for point, normal in zip(xyz, normals):
            if abs(point[2]) < model.dims[1] / 2 - 1e-4:
                points[tuple(point)] = normal
    for side in ("Side finish", "Side finish (inferred)"):
        for border in ("Forward", "Rim"):
            common = fields[side].keys() & fields[border].keys()
            assert len(common) > 4
            for point in common:
                np.testing.assert_allclose(fields[side][point], fields[border][point], atol=1e-6)


def _base_image(model, index):
    writer = model.writer
    tex = writer.materials[index]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = writer.images[writer.textures[tex]["source"]]
    view = writer.views[image["bufferView"]]
    offset = view["byteOffset"]
    with Image.open(BytesIO(writer.data[offset : offset + view["byteLength"]])) as png:
        return np.asarray(png)


def test_wall_projection_preserves_handedness_visibility_and_fades_only_on_turn():
    model = _Assembly(np.ones(3))
    y = np.linspace(0, 1, 51)
    width = 0.06 + 0.35 * np.minimum(1, y / 0.30)
    section = np.array([[[0.5 + r, t, z] for z in (1, 0)] for t, r in zip(y, width)])
    side = np.full((64, 200, 3), 80, np.uint8)
    front = np.full((64, 160, 3), [32, 100, 40], np.uint8)
    front[:, 80:] = [150, 90, 55]
    visible = np.ones(front.shape[:2], bool)
    visible[:16] = False
    lateral = np.ones(side.shape[:2], bool)

    side_pbr = {"metallic": 0.0, "roughness": 0.7}
    positive, negative = _wall_finishes(model, side, lateral, front, visible, section, side_pbr=side_pbr)
    right = _base_image(model, positive)
    left = _base_image(model, negative)
    np.testing.assert_array_equal(right[32, 1], front[32, -1])
    np.testing.assert_array_equal(left[32, 1], front[32, 0])
    for atlas in (right, left):
        np.testing.assert_array_equal(atlas[:12], side[:12])
        np.testing.assert_array_equal(atlas[:, 60:], side[:, 60:])
        contrast = np.abs(atlas[32, :, 0].astype(int) - 80)
        assert np.all(np.diff(contrast) <= 0)
        assert np.count_nonzero((contrast > 0) & (contrast < contrast.max())) > 8

    section[..., 0] = 0.9
    for index in _wall_finishes(model, side, lateral, front, visible, section, side_pbr=side_pbr):
        np.testing.assert_array_equal(_base_image(model, index), side)
