"""Export validation must use active-scene geometry, not GLB metadata or construction masks."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from core_daemon.component_steps import get_step_handler
from core_daemon.delivery_audit import (
    _count_hard_edges_inside_uv_islands,
    _Mapping,
    _projections,
    _stretched_area,
    audit_delivery,
)
from core_daemon.motion_edit import _dump_glb, _load_glb
from core_daemon.multiview_glb import _GLB
from core_daemon.store import Problem
from stage_quality_helpers import make_box_mesh, write_glb_parts


def _triangle(path, *, texture=False):
    writer = _GLB()
    # Oblique triangle with a different right angle in each orthographic view.
    # An unused vertex, including its accessor maximum, lies far outside the model.
    points = np.array([[0, 0, 0], [2, 0, -2], [0, 1, -2], [250, 250, 250]])
    attrs = {"POSITION": writer.array(points, "VEC3", bounds=True)}
    prim = {"attributes": attrs, "indices": writer.array(np.array([0, 1, 2]), "SCALAR")}
    if texture:
        stream = BytesIO()
        Image.new("RGB", (2, 2), "blue").save(stream, format="PNG")
        prim["material"] = writer.material("Paint", texture=stream.getvalue(), metallic=0.0, roughness=0.74)
        texture_info = writer.materials[0]["pbrMetallicRoughness"]["baseColorTexture"]
        texture_info["extensions"] = {"KHR_texture_transform": {"texCoord": 1}}
        attrs["TEXCOORD_0"] = writer.array(np.zeros((4, 2)), "VEC2")
        attrs["TEXCOORD_1"] = writer.array(np.array([[0, 0], [1, 0], [0, 1], [0, 0]]), "VEC2")
    writer.primitives.append(prim)
    path.write_bytes(writer.pack({"meanSilhouetteIoU": 100., "partCount": 45}))
    return _load_glb(path)


def _mask(points, shape=(240, 140)):
    im = Image.new("L", shape)
    ImageDraw.Draw(im).polygon(points, fill=255)
    return np.asarray(im) > 0


def _ramp(channels, encoding="PNG"):
    image = np.full((16, 16, 4), [128, 128, 255, 255], dtype=np.uint8)
    for channel in channels:
        image[:, :, "RGBA".index(channel)] = np.arange(16) * 17
    stream = BytesIO()
    source = Image.fromarray(image)
    if encoding == "JPEG":
        source = source.convert("RGB")
    source.save(stream, format=encoding)
    return stream.getvalue()


def _map(doc, channels, *, encoding="PNG", uri=False):
    """Append a ramp with variations only in the chosen channels."""
    g = doc.gltf
    raw = _ramp(channels, encoding)
    mime = "image/" + encoding.lower()
    if uri:
        descriptor = {"uri": f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")}
    else:
        descriptor = {"bufferView": len(g["bufferViews"]), "mimeType": mime}
        g["bufferViews"].append({"buffer": 0, "byteOffset": len(doc.bin_data), "byteLength": len(raw)})
        doc.bin_data.extend(raw)
        doc.bin_data.extend(bytes(-len(raw) % 4))
        g["buffers"][0]["byteLength"] = len(doc.bin_data)
    g["images"].append(descriptor)
    g["textures"].append({"source": len(g["images"]) - 1, "sampler": 0})
    return {"index": len(g["textures"]) - 1, "texCoord": 1}


def test_fixed_ortho_axes_alias_and_unused_vertex(tmp_path):
    path = tmp_path / "one.glb"
    _triangle(path)
    front = _mask([(15, 109), (214, 109), (15, 10)])
    right = _mask([(15, 109), (214, 109), (214, 10)])
    top = _mask([(15, 10), (214, 209), (214, 10)], (230, 220))
    with pytest.raises(Problem):
        audit_delivery(path, masks={"front": (None, front), "side": right, "top": top})
    result = audit_delivery(path, masks={"front": (None, front), "right": right, "top": top})
    assert result["bounds"]["size"] == [2, 1, 2]
    assert result["meshCount"] == result["triangles"] == 1
    assert result["plainAreaPct"] == 100
    assert result["structure"]["status"] == "single_mesh"
    assert result["materialCount"] == 0
    surface = result["surfaceMaterials"]
    assert surface["primitiveCount"] == 1
    assert all(value == 0 for key, value in surface.items() if key != "primitiveCount")
    assert result["mappedTextureAreaPct"] == 0
    assert not result["structure"]["independentPivotCandidates"]
    assert result["structure"]["verifiedInEngine"] is False
    assert set(result["perViewIoU"]) == {"front", "right", "top"}
    assert min(result["perViewIoU"].values()) > 98
    assert result["heldOut"] is None
    assert audit_delivery(path, masks={"front": right})["meanSilhouetteIoU"] < 38
    assert audit_delivery(path, masks={"top": top}, flip_top=(True, False))["meanSilhouetteIoU"] < 38
    plan = np.rot90(top)
    assert audit_delivery(path, masks={"top": plan}, top_orientation="x_horiz")["meanSilhouetteIoU"] > 98
    assert audit_delivery(path, masks={"front": top})["meanSilhouetteIoU"] < 60


def test_iso_uses_z_up_camera_and_stays_out_of_ortho_average(tmp_path):
    path = tmp_path / "iso.glb"
    _triangle(path)
    mask = _mask([(15, 109), (214, 109), (15, 10)])
    result = audit_delivery(path, masks={"front": mask}, iso_mask=mask)
    expected = {"view": "iso", "camera": "studio_42_28_estimate", "silhouetteIoU": 56.17, "missingPct": 26.68, "excessPct": 30.54}
    assert result["heldOut"] == expected
    assert audit_delivery(path, iso_mask=(None, mask))["heldOut"] == expected
    assert result["meanSilhouetteIoU"] == result["perViewIoU"]["front"]
    assert "iso" not in result["perViewIoU"]
    assert audit_delivery(path, iso_mask=mask)["heldOut"] == expected
    assert audit_delivery(path, iso_mask=np.zeros((8, 8)))["heldOut"] is None


def test_active_scene_instance_transforms_surface_area_and_pivots(tmp_path):
    path = tmp_path / "kit.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    # A second mesh shares the same geometry but has no material.
    g["meshes"].append({"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]})
    transform = np.eye(4)
    transform[:3, 3] = [2, 0, 1]
    g["nodes"] = [
        {"translation": [12, -3, 0], "rotation": [0, 0, 1, 0], "children": [1, 2, 3]},
        {"mesh": 0, "name": "A", "matrix": transform.T.ravel().tolist()},
        {"mesh": 0, "name": "B", "translation": [-2, 0, 0]},
        {"mesh": 1, "name": "C", "scale": [2, 2, 2]},
        {"mesh": 1, "name": "Unused", "scale": [200, 200, 200]},
    ]
    g["scenes"].append({"nodes": [4]})
    path.write_bytes(_dump_glb(doc))
    a = audit_delivery(path, expected_parts=["A", "B", "C"])
    assert a["meshCount"] == a["triangles"] == 3
    assert a["meanSilhouetteIoU"] is None
    assert a["nodes"][0]["pivot"] == [10, -3, 1]
    assert a["nodes"][0]["bounds"]["min"] == [8, -4, -1]
    assert a["nodes"][1]["pivot"] == [14, -3, 0]
    assert a["bounds"]["max"] == [14, -3, 1]
    assert a["texturedAreaPct"] == 33.33
    assert a["mappedTextureAreaPct"] == 33.33
    assert a["materialCount"] == a["baseColorImageCount"] == 1
    assert a["surfaceCount"] == 3
    assert a["surfaceMaterials"]["materialCount"] == 1
    assert a["surfaceMaterials"]["primitiveCount"] == 3
    assert a["surfaceMaterials"]["projectedAreaPct"] == a["surfaceMaterials"]["inferredAreaPct"] == 0
    assert a["plainAreaPct"] == 66.67
    assert a["surfaceArea"] == pytest.approx(6 * np.sqrt(6))
    assert a["zeroAreaTexturedUVs"] == 0
    assert a["structure"]["independentPivotCandidates"]
    assert a["structure"]["distinctPivotCount"] == 3
    missing = audit_delivery(path, expected_parts=["B", "Unused"])["structure"]
    assert missing["status"] == "missing_parts"
    assert missing["missingParts"] == ["Unused"]
    assert audit_delivery(path, expected_parts=4)["structure"]["status"] == "missing_parts"
    json.dumps(a, allow_nan=False)


def test_surface_materials_are_weighted_by_world_area_and_actual_channels(tmp_path):
    path = tmp_path / "materials.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    # Deliberately wrong construction claims and an unreferenced broken material.
    g["extras"]["surfaceMaterials"] = {"projectedAreaPct": 100, "normalAreaPct": 100}
    paint = g["materials"][0]
    paint["extras"] = {"surfaceSource": "projected"}
    paint["pbrMetallicRoughness"]["metallicRoughnessTexture"] = _map(doc, "GB", uri=True)
    paint["normalTexture"] = _map(doc, "RG", encoding="JPEG")
    metal = deepcopy(paint)
    metal.pop("normalTexture")
    metal["extras"] = {"surfaceSource": "inferred"}
    metal["pbrMetallicRoughness"].update(roughnessFactor=0, metallicFactor=.9)
    g["materials"].extend([metal, {"normalTexture": {"index": -1}}])
    g["meshes"].append(deepcopy(g["meshes"][0]))
    g["meshes"][1]["primitives"][0]["material"] = 1
    g["nodes"].append({"mesh": 1, "scale": [2, 2, 2]})
    g["scenes"][0]["nodes"].append(1)
    path.write_bytes(_dump_glb(doc))

    result = audit_delivery(path)
    assert result["baseColorImageCount"] == 1
    assert result["surfaceMaterials"] == {
        "primitiveCount": 2, "materialCount": 2, "invalidMapCount": 0, "constantMapCount": 0,
        "projectedAreaPct": 20, "inferredAreaPct": 80,
        "metallicRoughnessAreaPct": 100, "roughnessAreaPct": 20, "metallicAreaPct": 80,
        "normalAreaPct": 20,
    }
    json.dumps(result, allow_nan=False)


def test_partial_uv_collapse_excludes_only_affected_area_of_each_map(tmp_path):
    path = tmp_path / "partial.glb"
    writer = _GLB()
    writer.material("paint", texture=_ramp("B"), packed=_ramp("G"), metallic=0.0, roughness=0.74, source="inferred")
    mat = writer.materials[0]
    mat["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 1
    mat["normalTexture"] = {**writer._image("normal", _ramp("RG")), "texCoord": 1}
    # Use a normalized integer UV channel for base color and normals. The
    # second, four-times-larger triangle collapses in this UV channel alone.
    xyz = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [0, 2, 0]]
    uv = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [0, 0]], dtype="<u2")
    attrs = {"POSITION": writer.array(np.array(xyz), "VEC3"),
             "TEXCOORD_0": writer.array(np.array(xyz)[:, :2] / 2, "VEC2"),
             "TEXCOORD_1": len(writer.accessors)}
    writer.accessors.append({"type": "VEC2", "componentType": 5123, "normalized": True, "count": 5,
                             "bufferView": writer.view((uv * 65535).tobytes())})
    writer.primitives.append({"attributes": attrs, "material": 0,
                              "indices": writer.array(np.array([0, 1, 2, 0, 3, 4]), "SCALAR")})
    path.write_bytes(writer.pack({}))

    result = audit_delivery(path)
    surface = result["surfaceMaterials"]
    assert result["zeroAreaTexturedUVs"] == 1
    assert result["mappedTextureAreaPct"] == surface["inferredAreaPct"] == surface["normalAreaPct"] == 20
    assert surface["roughnessAreaPct"] == surface["metallicRoughnessAreaPct"] == 100
    assert surface["invalidMapCount"] == surface["invalidUvMapCount"] == 1
    step = get_step_handler("uv_material_check")({"contract": {}, "master_path": path, "audit": result})
    assert not step["ok"] and len(step["issues"]) == 1 and "UV" in step["issues"][0]


def test_interpolation_noise_at_one_code_step_is_not_pbr_detail(tmp_path):
    path = tmp_path / "steps.glb"
    writer = _GLB()
    rgb = np.full((16, 16, 3), 128, np.uint8)
    rgb[:, :8] = [128, 129, 130]
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    mat = writer.material("Paint", color=[128] * 3, packed=stream.getvalue(), metallic=0.0, roughness=0.74)
    writer.primitive(np.eye(3), np.eye(3), np.eye(3, 2), np.array([[0, 1, 2]]), mat)
    path.write_bytes(writer.pack({}))
    surface = audit_delivery(path)["surfaceMaterials"]
    assert surface["roughnessAreaPct"] == 0
    assert surface["metallicAreaPct"] == surface["metallicRoughnessAreaPct"] == 100


@pytest.mark.parametrize("offsets", [(0., 2.), (2., 0.)])
def test_shared_slot_can_vary_on_only_one_primitive(tmp_path, offsets):
    path = tmp_path / "shared.glb"
    writer = _GLB()
    mat = writer.material("Edge", color=[100] * 3, packed=_ramp("GB"), metallic=0.0, roughness=0.74)
    for offset in offsets:
        # Clamp-to-edge makes only the offset UV region constant.
        uv = np.eye(3, 2) + [offset, 0]
        writer.primitive(np.eye(3) + offset, np.eye(3), uv, np.array([[0, 1, 2]]), mat)
    path.write_bytes(writer.pack({}))
    result = audit_delivery(path)
    surface = result["surfaceMaterials"]
    assert surface["materialCount"] == 1 and surface["primitiveCount"] == 2
    assert surface["roughnessAreaPct"] == surface["metallicAreaPct"] == 50
    assert surface["constantMapCount"] == 0
    assert not any("常量" in warning for warning in result["warnings"])


@pytest.mark.parametrize("case", ["unused_channels", "unused_tile", "zero_factors", "unlit"])
def test_constant_and_disabled_maps_do_not_inflate_pbr_coverage(tmp_path, case):
    path = tmp_path / "constant.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    mat = g["materials"][0]
    mat["extras"] = {"surfaceSource": "projected"}
    pbr = mat["pbrMetallicRoughness"]
    pbr["baseColorTexture"].pop("extensions")  # no useful base color UV
    pbr["metallicRoughnessTexture"] = _map(doc, "RA" if case == "unused_channels" else "GB")
    mat["normalTexture"] = _map(doc, "BA" if case == "unused_channels" else "RG")
    if case == "unused_tile":
        for info in (mat["normalTexture"], pbr["metallicRoughnessTexture"]):
            info["texCoord"] = 0
            info["extensions"] = {"KHR_texture_transform": {"texCoord": 1, "offset": [2, 0]}}
    if case == "zero_factors":
        pbr["roughnessFactor"] = 0
        mat["normalTexture"]["scale"] = 0
    if case == "unlit":
        mat["extensions"] = {"KHR_materials_unlit": {}}
    g["nodes"].append({"mesh": 0})
    g["scenes"][0]["nodes"].append(1)
    path.write_bytes(_dump_glb(doc))
    result = audit_delivery(path)
    surface = result["surfaceMaterials"]
    assert surface["constantMapCount"] == 2  # repeated instances reuse the same two bindings
    assert surface["invalidMapCount"] == surface["projectedAreaPct"] == 0
    assert surface["metallicRoughnessAreaPct"] == surface["normalAreaPct"] == 0
    assert any("常量" in warning for warning in result["warnings"])


@pytest.mark.parametrize("case", ["bad_data", "range", "negative", "missing_uv", "singular", "bad_factor", "huge"])
def test_optional_map_damage_keeps_other_material_and_geometry_results(tmp_path, case):
    path = tmp_path / "invalid-map.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    mat = g["materials"][0]
    mat["normalTexture"] = _map(doc, "RG")
    pbr = mat["pbrMetallicRoughness"]
    info = pbr["metallicRoughnessTexture"] = _map(doc, "G")
    if case == "bad_data":
        g["images"][-1] = {"uri": "data:image/png;base64,@@"}
    if case == "range":
        g["bufferViews"][-1]["byteLength"] += 1000
    if case == "negative":
        info["index"] = -1
    if case == "missing_uv":
        info["texCoord"] = 12
    if case == "singular":
        info["extensions"] = {"KHR_texture_transform": {"scale": [0, 1]}}
    if case == "bad_factor":
        pbr["roughnessFactor"] = float("nan")
    if case == "huge":
        stream = BytesIO()
        Image.new("L", (1, 32769)).save(stream, format="PNG")
        g["images"][-1] = {"uri": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()}
    path.write_bytes(_dump_glb(doc))
    result = audit_delivery(path)
    surface = result["surfaceMaterials"]
    assert surface["invalidMapCount"] == 1
    assert surface["metallicRoughnessAreaPct"] == surface["constantMapCount"] == 0
    assert surface["normalAreaPct"] == result["mappedTextureAreaPct"] == 100
    assert any("无效" in warning for warning in result["warnings"])


def test_material_groups_sharing_origins_and_uv_degeneracy(tmp_path):
    path = tmp_path / "group.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    g["scenes"][0]["nodes"] = [0, 1]
    g["nodes"] = [{"name": "Metal", "mesh": 0}, {"name": "Paint", "mesh": 0}]
    g["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].pop("extensions")
    path.write_bytes(_dump_glb(doc))
    result = audit_delivery(path)
    assert result["structure"]["status"] == "shared_pivots"
    assert not result["structure"]["independentPivotCandidates"]
    assert result["zeroAreaTexturedUVs"] == 2
    assert result["texturedAreaPct"] == 100
    assert result["mappedTextureAreaPct"] == 0
    assert result["warnings"] and result["recommendations"]


@pytest.mark.parametrize("mode", [5, 6])
def test_unindexed_strip_or_fan_and_vertex_colours(tmp_path, mode):
    path = tmp_path / "strip.glb"
    writer = _GLB()
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    attrs = {"POSITION": writer.array(points, "VEC3"), "COLOR_0": writer.array(np.ones((4, 4)), "VEC4")}
    writer.primitives.append({"attributes": attrs, "mode": mode})
    path.write_bytes(writer.pack({}))
    result = audit_delivery(path)
    assert result["triangles"] == 2
    assert result["vertexColorAreaPct"] == 100
    assert result["texturedAreaPct"] == result["plainAreaPct"] == 0


def test_mesh_name_is_not_a_named_pivot_and_child_is_linked(tmp_path):
    path = tmp_path / "linked.glb"
    doc = _triangle(path)
    g = doc.gltf
    g["nodes"] = [{"name": "Hull", "mesh": 0, "children": [1]},
                  {"mesh": 0, "translation": [0, 0, 5]}]
    g["meshes"][0]["name"] = "Wing"
    path.write_bytes(_dump_glb(doc))
    assert audit_delivery(path)["structure"]["status"] == "linked_transforms"
    a = audit_delivery(path, expected_parts=["Hull", "Wing"])
    assert a["structure"]["missingParts"] == ["Wing"]
    assert not a["structure"]["independentPivotCandidates"]
    with pytest.raises(Problem):
        audit_delivery(path, expected_parts=["Hull", "Hull"])


@pytest.mark.parametrize("kind", ["truncated", "outside", "negative", "cycle", "bad_uv", "bad_image",
                                   "no_area", "external", "duplicate", "missing", "nonfinite"])
def test_invalid_glbs_report_actionable_problem(tmp_path, kind):
    path = tmp_path / "invalid.glb"
    doc = _triangle(path, texture=True)
    g = doc.gltf
    prim = g["meshes"][0]["primitives"][0]
    if kind == "outside":
        g["accessors"][0]["count"] = 2
    if kind == "negative":
        g["nodes"][0]["mesh"] = -1
    if kind == "cycle":
        g["nodes"][0]["children"] = [0]
    if kind == "bad_uv":
        prim["attributes"].pop("TEXCOORD_1")
    if kind == "bad_image":
        g["images"][0]["bufferView"] = 0
    if kind == "no_area":
        g["nodes"][0]["scale"] = [0, 0, 0]
    if kind == "external":
        g["images"] = [{"uri": "https://invalid.local/texture.png"}]
    if kind == "duplicate":
        g["scenes"][0]["nodes"] = [0, 0]
    if kind == "missing":
        g["scenes"][0]["nodes"] = []
    if kind == "nonfinite":
        g["nodes"][0]["translation"] = [0, 1, float("inf")]
    path.write_bytes(_dump_glb(doc) if kind != "truncated" else b"glTF")
    with pytest.raises(Problem) as exc:
        audit_delivery(path)
    assert exc.value.status == 422 and str(exc.value)


def _cube(path, *, flip=False, stretch=1.0, overlap=False, shared=None, normal=(128, 128, 255)):
    """A closed unit cube with a base colour and a normal map, and one fault at a time."""
    points, faces, normals, uvs = make_box_mesh((1.0, 1.0, 1.0))
    if flip:
        faces[0] = faces[0][::-1]
    if overlap:
        uvs = np.tile(uvs[:4], (6, 1))
    images = []
    for colour in ((160, 140, 120), normal):
        stream = BytesIO()
        Image.new("RGB", (64, 64), colour).save(stream, format="PNG")
        images.append(stream.getvalue())
    part = dict(name="Cube", positions=points, faces=faces, normals=normals, uvs=uvs * [stretch, 1],
                extras=shared and {"sharedUVGroup": shared})
    material = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "normalTexture": {"index": 1}}
    return write_glb_parts(path, [part], materials=[material], images_png=images)


def test_a_clean_part_passes_every_colour_check_and_gets_its_diagnostic_images(tmp_path):
    report = audit_delivery(_cube(tmp_path / "clean.glb"), diagnostics_dir=tmp_path / "diagnostics")
    checks = report["colorChecks"]
    assert checks["passed"] is True, checks
    assert all(checks[name]["passed"] is True for name in (
        "faceOrientation", "uvStretch", "texelDensity", "uvOverlaps", "hardEdgesInsideIslands", "normalMapSanity"))
    assert checks["faceOrientation"]["closedInwardTriangles"] == 0
    assert set(report["diagnostics"]) == {"face_orientation", "uv_stretch", "texel_density", "uv_layout", "normal_map"}
    for name, path in report["diagnostics"].items():
        assert Path(path).stat().st_size > 1000, f"empty diagnostic {name}"
        with Image.open(path) as image:
            assert image.size == (1024, 1024)
    # Mirrored parts may share their texture area: that overlap is listed on its own and passes.
    overlaps = audit_delivery(_cube(tmp_path / "shared.glb", overlap=True, shared="MirrorPair_0"))["colorChecks"]["uvOverlaps"]
    assert overlaps["passed"] is True and overlaps["overlapAreaPct"] == 0.0 and overlaps["sharedIslandAreaPct"] > 50.0


@pytest.mark.parametrize("fault, check, measure, above", [
    pytest.param({"flip": True}, "faceOrientation", "closedInwardTriangles", 0, id="inward triangle"),
    pytest.param({"overlap": True}, "uvOverlaps", "overlapAreaPct", 50, id="accidental overlap"),
    pytest.param({"normal": (128, 128, 60)}, "normalMapSanity", "lowBluePct", 50, id="normals into the surface"),
    pytest.param({"normal": (0, 0, 0)}, "normalMapSanity", "unbakedPct", 50, id="unbaked normals"),
    pytest.param({"stretch": 0.15}, "uvStretch", "p95AngleRatio", 3, id="stretched uv"),
])
def test_colour_checks_name_the_fault(tmp_path, fault, check, measure, above):
    checks = audit_delivery(_cube(tmp_path / "faulty.glb", **fault))["colorChecks"]
    assert checks[check]["passed"] is False and checks["passed"] is False
    assert checks[check][measure] > above


def test_hard_edges_count_only_inside_a_uv_island():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 1, 2], [3, 5, 4]])
    normals = np.repeat(np.array([[0, 0, 1], [0, -1, 0]], np.float32), 3, axis=0)
    joined = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, -1]], np.float32)
    split = joined + np.repeat([[0.0, 0.0], [0.2, 0.2]], 3, axis=0)
    assert _count_hard_edges_inside_uv_islands(points, faces, normals, joined) == 1
    assert _count_hard_edges_inside_uv_islands(points, faces, normals, split) == 0


def test_uv_stretch_uses_actual_image_aspect_and_texture_transform():
    faces = np.array([[0, 1, 2]])
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mapping = _Mapping(uv, np.array([False]), [1, 1], [0, 0], 0.0)
    area = np.ones(1)
    assert _stretched_area(pts, faces, area, mapping, (128, 64)) == 0
    assert _stretched_area(pts, faces, area, mapping, (32, 128)) == 1
    assert _stretched_area(pts, faces, area, mapping._replace(scale=[8, 1]), (32, 128)) == 0
    assert _stretched_area(pts, faces, area, mapping._replace(rotation=np.pi / 2), (32, 128)) == 0


def test_any_heading_accepts_a_mirrored_side_and_a_turned_top_but_not_a_wrong_front():
    def wedge(a, b):  # an L outline: every turn and mirror image of it differs
        tri = np.array([[0, 0, 0], [4, 0, 0], [4, 1, 0], [0, 0, 0], [4, 1, 0], [0, 1, 0],
                        [0, 1, 0], [1, 1, 0], [1, 3, 0], [0, 1, 0], [1, 3, 0], [0, 3, 0]], float)
        out = np.zeros_like(tri)
        out[:, a], out[:, b] = tri[:, 0], tri[:, 1]
        return out

    def score(view, a, b, change, loose):
        points = wedge(a, b)
        geometry, lo, hi = [(points, np.arange(12).reshape(4, 3))], points.min(0), points.max(0)
        upright = np.zeros((300, 400), bool)
        upright[200:, :], upright[:, :100] = True, True
        best = max((_projections(geometry, {view: np.rot90(m, k)}, lo, hi, "y_horiz", (False, False))[view], k, f)
                   for f, m in enumerate((upright, upright[:, ::-1])) for k in range(4))
        assert best[0] > 95
        mask = np.rot90((upright, upright[:, ::-1])[best[2]], best[1])
        return _projections(geometry, {view: change(mask)}, lo, hi, "y_horiz", (False, False), loose)[view]

    mirror, turn = (lambda m: m[:, ::-1]), (lambda m: np.rot90(m))
    assert score("right", 2, 1, mirror, False) < 60 < 95 < score("right", 2, 1, mirror, True)
    assert score("top", 0, 2, turn, False) < 60 < 95 < score("top", 0, 2, turn, True)
    assert score("top", 0, 2, mirror, True) < 80  # a mirrored top view is another part
    assert score("front", 0, 1, mirror, True) < 60
