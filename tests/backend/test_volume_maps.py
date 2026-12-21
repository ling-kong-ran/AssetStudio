"""The game GLB must preserve the baked length and its UV chart after instancing."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon import solid_bake, solid_model, solid_surfaces, volume_maps
from core_daemon.motion_edit import _GLBDocument, _dump_glb, _load_glb


def _glass(tmp_path):
    size = [2, 1, 3]
    recipe = {"size": size, "palette": solid_surfaces.validate_palette({"clear": ["4880cc", 0.2, 0, {"transmission": [0.58, 1.25], "volume": ["729cb4", 0.5, 0.2]}, 0, 0.4]})}
    shells = solid_model.construct([["box", "clear", 0, 0, 0, 100, 100, 100]], size)
    uv, _ = solid_bake.unwrap(shells, recipe["palette"], 128)
    record = solid_bake.maps(shells, shells, recipe["palette"], uv, 128, tmp_path)
    poses = [
        {"id": "one", "sizeYUp": size},
        {"id": "two", "sizeYUp": [4, 2, 6], "mirrorX": True},
        {"id": "wide", "sizeYUp": [5, 0.8, 3]},
    ]
    pages = volume_maps.baked(recipe, poses, shells, uv, record, lambda: None)
    return pages, uv, shells, poses, record


def test_thickness_is_in_mesh_units_even_beyond_a_fifth_of_the_diagonal(tmp_path):
    pages, uv, shells, poses, record = _glass(tmp_path)
    assert record["bakeQuality"]["thicknessScaleM"] == pytest.approx(3.0, abs=0.005)
    assert pages["one"].png == pages["two"].png != pages["wide"].png
    assert pages["two"].metres == pages["one"].metres * 2
    tri = shells[0].points[shells[0].faces][:, solid_bake.CORNERS].reshape(-1, 3, 3)
    a, b, c = tri.transpose(1, 0, 2)
    axes = np.argmax(abs(np.cross(b - a, c - a)), axis=1)
    x, y = (uv.mean(1) * 128).astype(int).T
    for p in poses:
        page = pages[p["id"]]
        with Image.open(BytesIO(page.png)) as im:
            rgb = np.asarray(im)
        assert not rgb[:, :, [0, 2]].any()
        observed = rgb[y, x, 1] * (page.metres / 255.0)
        np.testing.assert_allclose(observed, np.asarray(p["sizeYUp"])[axes], atol=0.045)


def test_distant_volume_uses_one_linear_lookup_and_keeps_tiled_surface_uv():
    from core_daemon import finish_layers
    from core_daemon.motion_edit import _read_accessor

    palette = solid_surfaces.validate_palette({
        "clear": ["4880cc", 0.2, 0, {"transmission": [0.58, 1.25], "volume": ["729cb4", 0.5, 0.2]}, 0, 0.4],
        "frame": ["737373", 0.5, 0.4, {}, 0, 1],
    })
    shells = solid_model.construct([
        ["box", "clear", 0, 0, 0, 100, 100, 100],
        ["box", "frame", 0, 0, 0, 95, 95, 95],
    ], [2, 1, 3])
    doc = _load_glb(solid_surfaces.export_glb(shells, palette, texels_per_metre=128))
    finish_layers.optical_layers(doc)
    previous = [p["attributes"].copy() for p in doc.gltf["meshes"][0]["primitives"]]
    existing = len(doc.gltf["images"])
    volume_maps.distant(doc, lambda: None)
    restored = _load_glb(_dump_glb(doc))
    g = restored.gltf
    assert len(g["images"]) == existing + 1
    for before, p in zip(previous, g["meshes"][0]["primitives"], strict=True):
        attrs = p["attributes"]
        mat = g["materials"][p["material"]]
        assert all(attrs[k] == v for k, v in before.items())
        if mat["name"] == "frame":
            assert attrs == before
            continue
        ext = mat["extensions"]["KHR_materials_volume"]
        texture = g["textures"][ext["thicknessTexture"]["index"]]
        sampler = g["samplers"][texture["sampler"]]
        assert sampler["minFilter"] == sampler["magFilter"] == 9729
        assert sampler["wrapS"] == sampler["wrapT"] == 33071
        view = g["bufferViews"][g["images"][texture["source"]]["bufferView"]]
        start = view["byteOffset"]
        data = restored.bin_data[start : start + view["byteLength"]]
        with Image.open(BytesIO(data)) as im:
            assert im.size == (256, 1)
            np.testing.assert_array_equal(np.asarray(im)[0, :, 1], np.arange(256))
        assert p["material"] >= 0 and ext["thicknessTexture"]["texCoord"] == 1
        uv = _read_accessor(restored, attrs["TEXCOORD_1"])
        axis = abs(_read_accessor(restored, attrs["NORMAL"])).argmax(1)
        assert (uv[:, 1] == 0.5).all()
        readback = (uv[:, 0] * 256 - 0.5) * (ext["thicknessFactor"] / 255)
        # The inner, disjoint opaque shell never shortens the outer path.
        np.testing.assert_allclose(readback, np.array([2, 1, 3])[axis], atol=0.0001)
    with pytest.raises(ValueError, match="overwrite"):
        volume_maps.distant(restored, lambda: None)


def test_separate_material_scales_and_shared_images_roundtrip(tmp_path):
    pages, *_ = _glass(tmp_path)
    mat = {"extensions": {"KHR_materials_volume": {"attenuationDistance": 3, "thicknessFactor": 0.08}}}
    gltf = {"asset": {"version": "2.0"}, "materials": [mat, {"name": "opaque"}], "nodes": [], "meshes": []}
    for i, name in enumerate(["one", "two", "wide", "copy"]):
        gltf["nodes"].append({"name": name, "mesh": i})
        gltf["meshes"].append({"primitives": [
            {"material": 0, "attributes": {"TEXCOORD_1": 2}}, {"material": 1, "attributes": {}}
        ]})
    pages["copy"] = pages["one"]
    doc = _GLBDocument(gltf, bytearray(), False, [])
    volume_maps.bind(doc, pages, lambda: None)
    restored = _load_glb(_dump_glb(doc))
    g = restored.gltf
    assert len(g["materials"]) == 4 and len(g["images"]) == 2 and len(g["textures"]) == 2
    for node in g["nodes"]:
        clear, opaque = g["meshes"][node["mesh"]]["primitives"]
        assert opaque["material"] == 1
        ext = g["materials"][clear["material"]]["extensions"]["KHR_materials_volume"]
        assert ext["attenuationDistance"] == 3
        assert ext["thicknessFactor"] == pages[node["name"]].metres
        assert ext["thicknessTexture"]["texCoord"] == 1
        texture = g["textures"][ext["thicknessTexture"]["index"]]
        view = g["bufferViews"][g["images"][texture["source"]]["bufferView"]]
        start = view["byteOffset"]
        assert start % 4 == 0
        assert restored.bin_data[start : start + view["byteLength"]] == pages[node["name"]].png


def test_skip_opaque_and_reject_wrong_atlas_or_missing_uv(tmp_path):
    opaque = {"palette": {"a": ["999999", 0.4, 0, {}, 0, 1, 0.5]}}
    assert volume_maps.baked(opaque, [], [SimpleNamespace(finishes=["a"])], None, {}, lambda: None) == {}
    pages, uv, shells, poses, record = _glass(tmp_path)
    recipe = {"size": [2, 1, 3], "palette": {"clear": ["4488aa", 0.2, 0, {"transmission": [0.58, 1.25], "volume": ["729cb4", 0.5, 0.2]}, 0, 0.4, 1]}}
    with pytest.raises(ValueError, match="UV atlas"):
        volume_maps.baked(recipe, poses, shells, uv[:-1], record, lambda: None)
    with pytest.raises(ValueError, match="physical scale"):
        volume_maps.baked(recipe, poses, shells, uv, {**record, "resolution": 64}, lambda: None)
    gltf = {
        "materials": [{"extensions": {"KHR_materials_volume": {}}}],
        "nodes": [{"name": "one", "mesh": 0}],
        "meshes": [{"primitives": [{"material": 0, "attributes": {}}]}],
    }
    with pytest.raises(ValueError, match="missing thickness"):
        volume_maps.bind(_GLBDocument(gltf, bytearray(), False, []), pages, lambda: None)
