"""Exercise real PBR resources and delivery checks on general geometric fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from core_daemon.component_assembly import assemble_components
from core_daemon.motion_edit import _dump_glb, _load_glb, _read_accessor
from core_daemon.solid_model import construct
from core_daemon.solid_surfaces import export_glb, validate_palette
from core_daemon.stage_quality import check_topology, check_uvs
from core_daemon.tile_uv import raster_tile
from core_daemon.workflow.model3d import module_lods
from core_daemon.workflow.model3d.deliver_steps import _measure_glb_mesh_stats

PALETTE = {
    "enamel": ["777cab", 0.47, 0.27, {"layers": [["wave", 6, -4, 0.12, 0.08, 0.13]], "micro": [0.1, 0.2, 0.2]}],
    "trim": ["303343", 0.25, 0.77, {"layers": [["wave", 1, -9, 0.12, 0.08, 0.13]], "micro": [0.1, 0.2, 0.2]}],
    "light": ["54f7fd", 0.22, 0.12, {"layers": [["wave", 0, -2, 0.12, 0.08, 0.13]], "micro": [0.1, 0.2, 0.2]}, 1.35, 0.8],
}
OPS = [
    ["box", "enamel", 0, 0, 0, 100, 90, 60, {"bevel": 7, "rim": "trim"}],
    ["tube", "trim", 0, 50, 0, 15, 10, 10, {"n": 16}],
    ["cylinder", "light", 0, 20, 30, 24, 26, 10, {"axis": "z"}],
]


def _compile(folder, name="case", ops=OPS):
    file = folder / f"{name}.glb"
    file.write_bytes(export_glb(construct(ops, [1.5, 2.3, 1.1]), PALETTE))
    return file


def test_cut_wall_unfolds_without_changing_the_shape_or_existing_sources(tmp_path):
    hole = ["cylinder", "trim", 2, 0, 0, 58, 66, 120, {"axis": "z", "n": 40}]
    recipe = {
        "solids": [["box", "enamel", 0, 0, 0, 100, 100, 100, {"axis": "z", "difference": [hole]}]],
        "size": [1.2, 0.9, 0.33],
        "purpose": "highpoly",
    }
    stats = []
    geometry = []
    for version in (2, 3, 2):
        shells = module_lods.detail_shells({**recipe, "constructionVersion": version})
        geometry.append(shells[0])
        path = tmp_path / f"bore{len(stats)}.glb"
        path.write_bytes(export_glb(shells, PALETTE))
        result = check_uvs(path, platform="pc")
        stats.append(result["metrics"])
    assert stats[1]["flatVisibleSeamPct"] < stats[0]["flatVisibleSeamPct"] * 0.3
    assert stats[1]["texelDensityP50"] == pytest.approx(stats[0]["texelDensityP50"], rel=0.02)
    np.testing.assert_array_equal(geometry[0].points, geometry[1].points)
    np.testing.assert_array_equal(geometry[0].faces, geometry[1].faces)
    assert (tmp_path / "bore0.glb").read_bytes() == (tmp_path / "bore2.glb").read_bytes()


def test_shape_checkpoint_never_builds_discarded_uvs_or_tangents(monkeypatch):
    from core_daemon import solid_surfaces as surfaces

    def unused(*args):
        raise AssertionError("unnecessary chart or tangent processing")

    monkeypatch.setattr(surfaces, "material_uv", unused)
    monkeypatch.setattr(surfaces, "_tangents", unused)
    mesh = construct([["box", "a", 0, 0, 0, 100, 100, 100]], [1, 2, 3], high_poly=True)
    assert export_glb(mesh, {"a": ["113355", 0.5, 0.2]}, stage="shape")[:4] == b"glTF"


def test_stable_metric_charts_and_resources(tmp_path):
    src = _compile(tmp_path)
    other = _compile(tmp_path, "panel", OPS[:1])
    dest = tmp_path / "pair.glb"
    assemble_components(
        [
            {
                "id": f"panel_{i}",
                "centerYUp": [2 * i, 1.15, 0],
                "sizeYUp": [1.5, 2.3, 1.1],
                "path": str(path),
                "mirrorX": bool(i),
            }
            for i, path in enumerate((src, other))
        ],
        dest,
    )
    gltf = _load_glb(dest).gltf
    assert len(gltf["images"]) == 9 and len(gltf["materials"]) == 3
    assert _measure_glb_mesh_stats(dest)["quadRatio"] == 1
    assert not check_topology(dest)["defects"]
    report = check_uvs(dest)
    assert not report["defects"]
    assert report["metrics"]["texelDensityP50"] == pytest.approx(1024, abs=0.1)
    assert report["metrics"]["mappedFacePct"] == 100
    assert report["metrics"]["verifiedTiledSets"] == 3
    assert report["metrics"]["sharedIslandAreaPct"] > 0
    assert report["metrics"]["minPaddingPx"] is None
    assert {m["alphaMode"] for m in gltf["materials"]} == {"BLEND", "OPAQUE"}
    glow = next(m for m in gltf["materials"] if m["name"] == "light")
    assert glow["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] == 1.35


@pytest.mark.parametrize("damage", ["clamp", "swapped", "declared", "fold"])
def test_wrapping_or_a_label_alone_cannot_mask_a_uv_fault(tmp_path, damage):
    src = _compile(tmp_path, "panel", OPS[:1])
    doc = _load_glb(src)
    if damage == "clamp":
        doc.gltf["samplers"][0]["wrapT"] = 33071
    elif damage == "swapped":
        doc.gltf["textures"][0]["source"] = 1
    elif damage == "declared":
        doc.gltf["materials"][0]["extras"]["studioTile"]["parameters"][0] = "ffffff"
    else:
        idx = doc.gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
        off = doc.gltf["bufferViews"][doc.gltf["accessors"][idx]["bufferView"]]["byteOffset"]
        uv = _read_accessor(doc, idx, "VEC2")
        doc.bin_data[off + 24 : off + 32] = uv[1].astype("<f4").tobytes()
    src.write_bytes(_dump_glb(doc))
    result = check_uvs(src)
    assert result["metrics"]["verifiedTiledSets"] < 2
    assert result["defects"]


def test_repeat_coverage_measured_instead_of_assumed():
    triangles = np.array([[[3, 0.2], [10, 0.2], [3, 0.3]], [[3, 0.3], [10, 0.3], [10, 0.2]]])
    report = raster_tile(triangles, 256)
    assert 0.09 < report["coverage"].mean() < 0.11
    assert report["overlap_shared"].any()


def test_lod_compiles_smaller_closed_geometry_with_required_finish(tmp_path):
    recipe = {"solids": OPS, "size": [1.5, 2.3, 1.1], "palette": validate_palette(PALETTE)}
    selections = module_lods._selections({"A": recipe}, {"A": 2}, [256, 128])
    total = 512
    for level, selected in enumerate(selections, 1):
        path = tmp_path / f"level{level}.glb"
        path.write_bytes(export_glb(selected["A"], recipe["palette"]))
        triangles = 2 * _measure_glb_mesh_stats(path)["triangles"]
        assert 0.35 <= triangles / total <= 0.7
        assert not check_topology(path)["defects"]
        assert {m["name"] for m in _load_glb(path).gltf["materials"]} == set(PALETTE)
        total = triangles
