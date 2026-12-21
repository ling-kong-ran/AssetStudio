"""Export validation must use active-scene geometry, not GLB metadata or construction masks."""
import base64
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw
import pytest

from core_daemon.delivery_audit import audit_delivery, held_out_mesh
from core_daemon.motion_edit import _dump_glb, _load_glb
from core_daemon.multiview_glb import _GLB
from core_daemon.store import Problem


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
    expected = held_out_mesh({"_verts": np.array([[0, 0, 0], [2, 2, 0], [0, 2, 1]]),
                              "_quads": np.array([[0, 1, 2, 2]])}, mask)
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
    from core_daemon.component_steps import get_step_handler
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


def _write_colored_box_glb(
    path,
    *,
    flip_face_idx=None,
    uv_scale_x=1.0,
    overlap_faces=False,
    shared_group=None,
    normal_rgb=(128, 128, 255),
):
    """Build a self-contained closed unit cube GLB with baseColor + normal PNGs for color-audit tests."""
    import struct
    from io import BytesIO
    from PIL import Image

    # 6 distinct cube faces (24 verts, 12 tris) with clean per-face UVs in a 3x2 grid
    face_specs = [
        # (corners CCW looking from outside, normal)
        ([(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)], (0, 0, 1)),
        ([(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)], (0, 0, -1)),
        ([(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)], (1, 0, 0)),
        ([(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)], (-1, 0, 0)),
        ([(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)], (0, 1, 0)),
        ([(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)], (0, -1, 0)),
    ]
    pts, nrms, uvs, idxs = [], [], [], []
    for fi, (quad, n) in enumerate(face_specs):
        base = len(pts)
        col = 0 if overlap_faces else (fi % 3)
        row = 0 if overlap_faces else (fi // 3)
        u0, u1 = col * 0.30 + 0.02, col * 0.30 + 0.02 + 0.25 * uv_scale_x
        v0, v1 = row * 0.45 + 0.04, row * 0.45 + 0.04 + 0.38
        q_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        for p, uv in zip(quad, q_uv):
            pts.append(p)
            nrms.append(n)
            uvs.append(uv)
        t0 = [base, base + 1, base + 2]
        t1 = [base, base + 2, base + 3]
        if flip_face_idx == fi:
            t0 = t0[::-1]
        idxs.extend(t0 + t1)

    pts_a = np.asarray(pts, dtype=np.float32)
    nrms_a = np.asarray(nrms, dtype=np.float32)
    uvs_a = np.asarray(uvs, dtype=np.float32)
    idxs_a = np.asarray(idxs, dtype=np.uint16)

    bc_buf = BytesIO()
    Image.new("RGB", (64, 64), (160, 140, 120)).save(bc_buf, format="PNG")
    nrm_buf = BytesIO()
    Image.new("RGB", (64, 64), normal_rgb).save(nrm_buf, format="PNG")

    chunks = [pts_a.tobytes(), nrms_a.tobytes(), uvs_a.tobytes(), idxs_a.tobytes(), bc_buf.getvalue(), nrm_buf.getvalue()]
    views, bin_data = [], bytearray()
    for ch in chunks:
        while len(bin_data) % 4:
            bin_data.append(0)
        views.append({"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(ch)})
        bin_data.extend(ch)
    while len(bin_data) % 4:
        bin_data.append(0)

    node = {"name": "Cube", "mesh": 0}
    if shared_group:
        node["extras"] = {"sharedUVGroup": shared_group}

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{
            "name": "Cube",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "Mat",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "normalTexture": {"index": 1},
        }],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [
            {"bufferView": 4, "mimeType": "image/png"},
            {"bufferView": 5, "mimeType": "image/png"},
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pts_a), "type": "VEC3",
             "min": pts_a.min(axis=0).tolist(), "max": pts_a.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrms_a), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uvs_a), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": len(idxs_a), "type": "SCALAR"},
        ],
    }
    import json
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(bin_data)
    hdr = struct.pack("<III", 0x46546C67, 2, total)
    path.write_bytes(hdr + struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(bin_data), 0x004E4942) + bytes(bin_data))


def test_color_coded_audits_and_diagnostic_images(tmp_path):
    from pathlib import Path
    from PIL import Image

    clean = tmp_path / "clean.glb"
    _write_colored_box_glb(clean)
    diag_dir = tmp_path / "diagnostics"
    rep = audit_delivery(clean, diagnostics_dir=diag_dir)
    cc = rep["colorChecks"]
    assert cc["passed"] is True, cc
    assert cc["faceOrientation"]["passed"] is True
    assert cc["faceOrientation"]["closedInwardTriangles"] == 0
    assert cc["uvStretch"]["passed"] is True
    assert cc["texelDensity"]["passed"] is True
    assert cc["uvOverlaps"]["passed"] is True
    assert cc["hardEdgesInsideIslands"]["passed"] is True
    assert cc["normalMapSanity"]["passed"] is True
    diag = rep["diagnostics"]
    assert set(diag.keys()) == {"face_orientation", "uv_stretch", "texel_density", "uv_layout", "normal_map"}
    for key, fpath in diag.items():
        p = Path(fpath)
        assert p.is_file() and p.stat().st_size > 1000, f"missing/empty diagnostic {key}"
        with Image.open(p) as im:
            assert im.size == (1024, 1024)

    # 1. Inward-facing triangle on a closed part MUST fail faceOrientation
    flipped = tmp_path / "flipped.glb"
    _write_colored_box_glb(flipped, flip_face_idx=0)
    cc_flip = audit_delivery(flipped)["colorChecks"]
    assert cc_flip["faceOrientation"]["passed"] is False
    assert cc_flip["faceOrientation"]["closedInwardTriangles"] >= 1
    assert cc_flip["passed"] is False

    # 2. Accidental UV overlap fails, whereas shared-group overlap is listed separately and passes
    ov_bad = tmp_path / "ov_bad.glb"
    _write_colored_box_glb(ov_bad, overlap_faces=True, shared_group=None)
    cc_ov = audit_delivery(ov_bad)["colorChecks"]
    assert cc_ov["uvOverlaps"]["passed"] is False
    assert cc_ov["uvOverlaps"]["overlapAreaPct"] > 50.0

    ov_shared = tmp_path / "ov_shared.glb"
    _write_colored_box_glb(ov_shared, overlap_faces=True, shared_group="MirrorPair_0")
    cc_shr = audit_delivery(ov_shared)["colorChecks"]
    assert cc_shr["uvOverlaps"]["passed"] is True
    assert cc_shr["uvOverlaps"]["overlapAreaPct"] == 0.0
    assert cc_shr["uvOverlaps"]["sharedIslandAreaPct"] > 50.0

    # 3. Bad normal map (blue < 128 pointing into surface) fails normalMapSanity
    bad_nrm = tmp_path / "bad_nrm.glb"
    _write_colored_box_glb(bad_nrm, normal_rgb=(128, 128, 60))
    cc_nrm = audit_delivery(bad_nrm)["colorChecks"]
    assert cc_nrm["normalMapSanity"]["passed"] is False
    assert cc_nrm["normalMapSanity"]["lowBluePct"] > 50.0

    # 4. Unbaked black normal map fails normalMapSanity
    unb_nrm = tmp_path / "unb_nrm.glb"
    _write_colored_box_glb(unb_nrm, normal_rgb=(0, 0, 0))
    cc_unb = audit_delivery(unb_nrm)["colorChecks"]
    assert cc_unb["normalMapSanity"]["passed"] is False
    assert cc_unb["normalMapSanity"]["unbakedPct"] > 50.0

    # 5. Stretched UV (> 3x) fails uvStretch
    stretched = tmp_path / "stretched.glb"
    _write_colored_box_glb(stretched, uv_scale_x=0.15)
    cc_str = audit_delivery(stretched)["colorChecks"]
    assert cc_str["uvStretch"]["passed"] is False
    assert cc_str["uvStretch"]["p95AngleRatio"] > 3.0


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
        from core_daemon.delivery_audit import _projections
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
