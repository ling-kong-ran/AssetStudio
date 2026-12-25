"""Verify that the offline comparison uses the exported GLB, not the sheet, for both passes."""

import json
import re
from io import BytesIO

import numpy as np
from PIL import Image
from test_engine_lods import _box

from core_daemon import component_inspection as inspection
from core_daemon.multiview_glb import _GLB


def _component(tmp_path):
    dest = tmp_path / "components" / "sample"
    dest.mkdir(parents=True)
    Image.new("RGB", (360, 240), "magenta").save(dest / "sheet.png")
    path = dest / "master.glb"
    _box(path, steps=3)
    return path


def test_portable_detail_comparison_from_master(tmp_path, monkeypatch):
    path = _component(tmp_path)
    monkeypatch.setattr(inspection, "_SIZE", 144)
    item = {"label": "<em>Component</em>", "details": ["grooves & ridges", "<script>bad()</script>"]}
    result = inspection.inspect_component(tmp_path, path, item)
    assert not result["inspectionWarnings"] and result["details"] == item["details"]
    assert str(tmp_path) not in json.dumps(result)
    page = tmp_path / result["inspectionPath"]
    html = page.read_text("utf8")
    assert "&lt;em&gt;" in html and "grooves &amp; ridges" in html and "<script>bad()" not in html
    assert "source.png" not in html and html.count('src="sheet.png"') == 4
    for link in re.findall(r'(?:src|href)="([^"#]+)"', html):
        assert (page.parent / link).is_file()
    renders = result["inspectionRenders"]
    assert set(renders) == {"iso", "top", "front", "right", "reverse", "underside"}
    for paths in renders.values():
        color, clay = [np.asarray(Image.open(tmp_path / paths[mode])) for mode in ("color", "clay")]
        assert color.shape == clay.shape == (144, 144, 4)
        assert np.array_equal(color[:, :, 3], clay[:, :, 3]) and color[:, :, 3].any()
        assert (clay[:, :, :3] == clay[:, :, :1]).all()
        assert np.any(color[:, :, 0] != color[:, :, 1])
        assert not np.any((color[:, :, 0] > 0) & (color[:, :, 1] == 0))


def test_alpha_hole_is_not_a_geometric_hole(tmp_path, monkeypatch):
    monkeypatch.setattr(inspection, "_SIZE", 128)
    writer = _GLB()
    texture = np.full((16, 16, 4), [130, 80, 45, 255], np.uint8)
    texture[4:12, 4:12, 3] = 0
    stream = BytesIO()
    Image.fromarray(texture).save(stream, format="PNG")
    material = writer.material("Masked", texture=stream.getvalue(), metallic=0.0, roughness=0.7)
    writer.materials[material]["alphaMode"] = "MASK"
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    points = np.column_stack([uv, np.zeros(4)])
    writer.primitives.append(
        {
            "material": material,
            "attributes": {
                "POSITION": writer.array(points, "VEC3", True),
                "TEXCOORD_0": writer.array(uv, "VEC2"),
            },
            "indices": writer.array(np.array([0, 1, 2, 0, 2, 3]), "SCALAR"),
        }
    )
    path = tmp_path / "master.glb"
    path.write_bytes(writer.pack({}))
    Image.new("RGB", (200, 200), "white").save(tmp_path / "sheet.png")
    result = inspection.inspect_component(tmp_path, path, {"label": "Mask"})
    front = result["inspectionRenders"]["front"]
    with Image.open(tmp_path / front["clay"]) as clay, Image.open(tmp_path / front["color"]) as color:
        assert color.getpixel((64, 64))[3] == 0 and clay.getpixel((64, 64))[3] == 255
        assert clay.getpixel((64, 64)) == clay.getpixel((14, 64))
    # The perfectly flat panel has empty edge-on views. Keep the usable
    # evidence, but never classify these partial results as ready for review.
    assert result["inspectionPath"] is None
    assert any("右视" in warning for warning in result["inspectionWarnings"])


def test_a_model_that_cannot_be_drawn_is_never_disguised_as_complete(tmp_path, monkeypatch):
    def unreadable(*_args, **_kwargs):
        raise ValueError("no surface to draw")

    path = _component(tmp_path)
    monkeypatch.setattr(inspection, "load_scene", unreadable)
    result = inspection.inspect_component(tmp_path, path, {"label": "Large"})
    assert result["inspectionPath"] is None and result["inspectionRenders"] == {}
    warning = result["inspectionWarnings"][0]
    assert "no surface to draw" in warning and "斜视" in warning and "底部" in warning


def test_expected_repeat_is_checked_on_untextured_geometry(tmp_path, monkeypatch):
    from core_daemon import component_repeat

    def measure(rgb, mask):
        assert mask.dtype == bool and mask.any()
        assert (rgb == rgb[:, :, :1]).all()
        return {"count": 5, "confidence": 0.81}

    monkeypatch.setattr(inspection, "_SIZE", 144)
    monkeypatch.setattr(component_repeat, "radial_repeat", measure)
    item = {"label": "Ring", "check": {"radialCounts": {"top": {"expected": 9}}}}
    result = inspection.inspect_component(tmp_path, _component(tmp_path), item)
    assert result["clayRadialCounts"]["top"]["status"] == "mismatch"
    assert "白模检测到 5 个" in (tmp_path / result["inspectionPath"]).read_text("utf8")


def test_clay_exposes_parallel_depth_step_without_a_color_difference(tmp_path, monkeypatch):
    monkeypatch.setattr(inspection, "_SIZE", 128)
    writer = _GLB()
    material = writer.material("Single finish", color=(70, 120, 90), metallic=0.0, roughness=0.7)
    for x, depth in ((-1, 0), (0, 0.3)):
        points = np.array([[x, 1, depth], [x, -1, depth], [x + 1, -1, depth], [x + 1, 1, depth]])
        writer.primitives.append(
            {
                "material": material,
                "attributes": {"POSITION": writer.array(points, "VEC3", True)},
                "indices": writer.array(np.array([0, 1, 2, 0, 2, 3]), "SCALAR"),
            }
        )
    path = tmp_path / "master.glb"
    path.write_bytes(writer.pack({}))
    scene, low, high = inspection.load_scene(path)[:3]
    images = inspection._passes(scene, None, low, high, "front")
    assert (images["color"][64, 36:92] == images["color"][64, 36]).all()
    assert images["clay"][64, 64, 0] < images["clay"][64, 36, 0]


def test_visible_coincident_materials_reported_but_not_covered_surfaces(tmp_path, monkeypatch):
    monkeypatch.setattr(inspection, "_SIZE", 128)
    writer = _GLB()
    for i, (z, color) in enumerate([(0, (200, 50, 20)), (0, (22, 160, 90)), (.1, (100, 100, 100))]):
        points = np.array([[0, 0, z], [1, 0, z], [1, 1, z], [0, 1, z]])
        writer.primitives.append({
            "material": writer.material(f"Layer{i}", color=color, metallic=0.0, roughness=0.7),
            "attributes": {"POSITION": writer.array(points, "VEC3", True)},
            "indices": writer.array(np.array([0, 1, 2, 0, 2, 3]), "SCALAR"),
        })
    path = tmp_path / "master.glb"
    path.write_bytes(writer.pack({}))
    scene, low, high = inspection.load_scene(path)[:3]
    visible = {}
    checked = inspection._passes(scene[:2], None, low, high, "front", visible)
    assert visible["front"]["pixels"] > 5000
    original = inspection._passes(scene[:2], None, low, high, "front")
    assert all(np.array_equal(checked[k], original[k]) for k in checked)
    for layers in (scene, scene[::-1], scene[:1], [scene[0], scene[0]]):
        covered = {}
        inspection._passes(layers, None, low, high, "front", covered)
        assert not covered
