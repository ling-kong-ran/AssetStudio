"""A GLB can have complete texture coverage and still have a conspicuous chart seam."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from core_daemon.delivery_audit import audit_delivery
from core_daemon.multiview_glb import _GLB
from core_daemon.surface_seams import SurfaceSeams


@pytest.mark.parametrize("split", [False, True])
def test_coplanar_uv_islands_are_checked_in_the_exported_model(tmp_path, split):
    writer = _GLB()
    for i, points in enumerate(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 1, 0], [1, 0, 0], [1, 1, 0]],
        ]
    ):
        changed = i and split
        stream = BytesIO()
        Image.new("RGB", (4, 4), "white" if changed else "black").save(stream, format="PNG")
        paint = writer.material(str(i), texture=stream.getvalue(), metallic=0.0, roughness=0.7)
        normal = [0.6, 0, 0.8] if changed else [0, 0, 1]
        writer.primitive(
            np.array(points, float),
            np.tile(normal, (3, 1)),
            np.array([[0, 0], [0, 1], [1, 0]], float),
            np.array([[0, 1, 2]]),
            paint,
        )
    path = tmp_path / "patch.glb"
    path.write_bytes(writer.pack({}))
    audit = audit_delivery(path)
    assert audit["mappedTextureAreaPct"] == 100
    seam = audit["nodes"][0]["surfaceSeams"]
    assert seam["smoothEdges"] == 1
    assert seam["normalAngleDeg"]["mean"] == pytest.approx(36.87 if split else 0, abs=0.001)
    assert seam["baseColorStep8bit"]["mean"] == (255 if split else 0)
    assert seam["sameMaterialBaseColorStep8bit"] is None
    assert seam["crossMaterialBaseColorStep8bit"] == seam["baseColorStep8bit"]


@pytest.mark.parametrize("same_material_jump", [True, False])
def test_only_same_material_colour_steps_warn_on_mixed_seams(tmp_path, same_material_jump):
    writer = _GLB()
    atlas = np.zeros((16, 16, 3), np.uint8)
    atlas[:, 8:] = 255
    stream = BytesIO()
    Image.fromarray(atlas).save(stream, format="PNG")
    # Equal names and image bytes do not make two glTF slots the same material.
    paints = [writer.material("Paint", texture=stream.getvalue(), metallic=0.0, roughness=0.7) for _ in range(2)]
    for i in range(6):
        same = i < 3
        for side, points in enumerate([
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 1, 0], [1, 0, 0], [1, 1, 0]],
        ]):
            uv = np.array([[.1, .2], [.1, .8], [.4, .2]])
            if side and same == same_material_jump:
                uv[:, 0] += .5
            normal = [.6, 0, .8] if side and not same else [0, 0, 1]
            writer.primitive(
                np.array(points, float) + [i * 2, 0, 0],
                np.tile(normal, (3, 1)),
                uv,
                np.array([[0, 1, 2]]),
                paints[0 if same else side],
            )
    path = tmp_path / "mixed.glb"
    path.write_bytes(writer.pack({}))
    report = audit_delivery(path)
    seam = report["nodes"][0]["surfaceSeams"]
    assert seam["smoothEdges"] == 6
    assert seam["baseColorStep8bit"]["sampledEdges"] == 6
    assert seam["baseColorStep8bit"]["aboveThresholdLengthPct"] == 50
    same = seam["sameMaterialBaseColorStep8bit"]
    cross = seam["crossMaterialBaseColorStep8bit"]
    assert same["sampledEdges"] == cross["sampledEdges"] == 3
    assert same["aboveThresholdLengthPct"] == (100 if same_material_jump else 0)
    assert cross["aboveThresholdLengthPct"] == (0 if same_material_jump else 100)
    assert any("色差" in w for w in report["warnings"]) == same_material_jump
    assert any("法线跳变" in w for w in report["warnings"])


@pytest.mark.parametrize("offset,fold", [(0.002, 0), (0, 2)])
def test_distinct_edges_and_physical_creases_are_not_seams(offset, fold):
    seam = SurfaceSeams()
    for row in [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, offset], [1, 0, offset], [1, 1, fold]]]:
        seam.add(np.array(row, float), np.array([[0, 1, 2]]), None, None)
    assert seam.summary()["smoothEdges"] == 0


def test_unknown_channels_do_not_become_perfect_matches():
    seam = SurfaceSeams()
    for row in [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [1, 1, 0]]]:
        seam.add(np.array(row, float), np.array([[0, 1, 2]]), None, None)
    assert seam.summary()["normalAngleDeg"] is None
    assert seam.summary()["baseColorStep8bit"] is None
    assert seam.summary()["sameMaterialBaseColorStep8bit"] is None
    assert seam.summary()["crossMaterialBaseColorStep8bit"] is None
