"""A GLB can have complete texture coverage and still have a conspicuous chart seam."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from core_daemon.delivery_audit import audit_delivery
from core_daemon.multiview_glb import _GLB
from core_daemon.surface_seams import SurfaceSeams

# Two triangles that share an edge.
TRIANGLES = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0], [1, 1, 0]]]


def _triangle(writer, points, uv, material, tilted=False):
    normal = [0.6, 0, 0.8] if tilted else [0, 0, 1]
    writer.primitive(np.array(points, float), np.tile(normal, (3, 1)), np.array(uv, float), np.array([[0, 1, 2]]), material)


def _png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _audit(path, writer):
    path.write_bytes(writer.pack({}))
    report = audit_delivery(path)
    return report, report["nodes"][0]["surfaceSeams"]


@pytest.mark.parametrize("split", [False, True])
def test_coplanar_uv_islands_are_checked_in_the_exported_model(tmp_path, split):
    writer = _GLB()
    for i, points in enumerate(TRIANGLES):
        changed = i and split
        paint = _png(Image.new("RGB", (4, 4), "white" if changed else "black"))
        material = writer.material(str(i), texture=paint, metallic=0.0, roughness=0.7)
        _triangle(writer, points, [[0, 0], [0, 1], [1, 0]], material, tilted=changed)
    audit, seam = _audit(tmp_path / "patch.glb", writer)
    assert audit["mappedTextureAreaPct"] == 100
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
    # Equal names and image bytes do not make two glTF slots the same material.
    paints = [writer.material("Paint", texture=_png(Image.fromarray(atlas)), metallic=0.0, roughness=0.7) for _ in range(2)]
    for i in range(6):
        same = i < 3
        for side, points in enumerate(TRIANGLES):
            uv = np.array([[.1, .2], [.1, .8], [.4, .2]])
            if side and same == same_material_jump:
                uv[:, 0] += .5
            _triangle(writer, np.add(points, [i * 2, 0, 0]), uv, paints[0 if same else side], tilted=side and not same)
    report, seam = _audit(tmp_path / "mixed.glb", writer)
    assert seam["smoothEdges"] == seam["baseColorStep8bit"]["sampledEdges"] == 6
    assert seam["baseColorStep8bit"]["aboveThresholdLengthPct"] == 50
    same, cross = seam["sameMaterialBaseColorStep8bit"], seam["crossMaterialBaseColorStep8bit"]
    assert same["sampledEdges"] == cross["sampledEdges"] == 3
    assert same["aboveThresholdLengthPct"] == (100 if same_material_jump else 0)
    assert cross["aboveThresholdLengthPct"] == (0 if same_material_jump else 100)
    assert any("色差" in w for w in report["warnings"]) == same_material_jump
    assert any("法线跳变" in w for w in report["warnings"])


def _joined(offset=0, fold=0):
    seam = SurfaceSeams()
    for row in (TRIANGLES[0], [[0, 1, offset], [1, 0, offset], [1, 1, fold]]):
        seam.add(np.array(row, float), np.array([[0, 1, 2]]), None, None)
    return seam.summary()


@pytest.mark.parametrize("options", [{"offset": 0.002}, {"fold": 2}], ids=["distinct_edges", "physical_crease"])
def test_distinct_edges_and_physical_creases_are_not_seams(options):
    assert _joined(**options)["smoothEdges"] == 0


def test_unknown_channels_do_not_become_perfect_matches():
    summary = _joined()
    assert summary["smoothEdges"] == 1
    for channel in ("normalAngleDeg", "baseColorStep8bit", "sameMaterialBaseColorStep8bit", "crossMaterialBaseColorStep8bit"):
        assert summary[channel] is None, channel
