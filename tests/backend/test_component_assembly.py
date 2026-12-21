"""Assembly, downstream LOD generation and failure isolation on local static GLBs."""

import base64
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from test_engine_lods import _box, _embedded, _image

from core_daemon.component_assembly import assemble_components
from core_daemon.delivery_audit import _geometry, audit_delivery
from core_daemon.game_asset import build_game_asset
from core_daemon.motion_edit import _dump_glb, _load_glb, _read_accessor
from core_daemon.multiview_glb import _GLB
from core_daemon.store import Problem, Store


def _item(path, name="Part", **fields):
    return {
        "id": name,
        "path": path,
        "centerYUp": [0, 0, 0],
        "sizeYUp": [2, 3, 1],
        **fields,
    }


@pytest.mark.parametrize("mirror", [1, -1])
def test_recover_zero_tangent_from_normal_map_uv_without_touching_valid_corners(mirror):
    from core_daemon.component_assembly import _restore_tangents

    linear = np.array([[0., -3., 0.], [2., 0., 0.], [0., 0., 1.]])
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]) @ linear.T
    faces = np.array([[0, 1, 2]])
    attrs = {"NORMAL": np.tile([0., 0., 1.], (3, 1)),
             "TANGENT": np.array([[0., 0., 0., 1.], [0., 1., 0., -1.], [1., 0., 0., 1.]]),
             "TEXCOORD_0": np.zeros((3, 2)), "TEXCOORD_1": np.array([[0., 0.], [1., 0.], [0., mirror]])}
    before = attrs["TANGENT"].copy()
    _restore_tangents(points, faces, attrs, linear, "TEXCOORD_0")
    np.testing.assert_array_equal(attrs["TANGENT"], before)
    _restore_tangents(points, faces, attrs, linear, "TEXCOORD_1")
    np.testing.assert_allclose(attrs["TANGENT"][0], [1, 0, 0, mirror])
    np.testing.assert_array_equal(attrs["TANGENT"][1:], before[1:])


def _check_orientation(doc):
    for mesh in doc.gltf["meshes"]:
        for prim in mesh["primitives"]:
            points, faces = _geometry(doc, prim, np.eye(4))
            a, b, c = points[faces].transpose(1, 0, 2)
            attrs = prim["attributes"]
            normals = _read_accessor(doc, attrs["NORMAL"])
            assert np.allclose(np.linalg.norm(normals, axis=1), 1)
            assert (
                np.einsum("ij,ikj->ik", np.cross(b - a, c - a), normals[faces]) > 0
            ).all()
            assert np.allclose(
                _read_accessor(doc, attrs["COLOR_0"]), [0.4, 0.6, 0.8, 1]
            )


def test_opaque_batches_keep_triangles_and_attributes_per_mirrored_placement(tmp_path):
    src = tmp_path / "source.glb"
    doc = _box(src, steps=4)
    for material in doc.gltf["materials"]:
        material["alphaMode"] = "OPAQUE"
    src.write_bytes(_dump_glb(doc))
    paths = [tmp_path / "separate.glb", tmp_path / "batched.glb"]
    results = []
    for batch, path in zip((False, True), paths):
        assemble_components([_item(src, mirrorX=True, rotationYDeg=25, batchOpaque=batch)], path)
        model = _load_glb(path)
        _check_orientation(model)
        faces = {}
        for primitive in model.gltf["meshes"][0]["primitives"]:
            vertices, tris = _geometry(model, primitive, np.eye(4))
            uv = _read_accessor(model, primitive["attributes"]["TEXCOORD_0"])
            faces.setdefault(primitive["material"], []).extend(np.column_stack([vertices, uv])[tris].tolist())
        results.append(faces)
    assert results[0] == results[1]
    assert len(model.gltf["meshes"][0]["primitives"]) == 2


def test_shared_textured_master_keeps_one_palette_across_distinct_selections(tmp_path):
    src = tmp_path / "source.glb"
    doc = _box(src, steps=4)
    targets = [
        _item(src, "First", sourceNodes=["Panel"]),
        _item(src, "Next", sourceNodes=["Second"]),
    ]
    path = tmp_path / "out.glb"
    assemble_components(targets, path)
    result = _load_glb(path)
    assert list(_embedded(result)) == list(_embedded(doc))
    assert len(result.gltf["materials"]) == 2
    for mesh in result.gltf["meshes"]:
        assert {p["material"] for p in mesh["primitives"]} == {0, 1}

    # Identical JSON indices and names cannot stand in for image content.
    copy = tmp_path / "copy.glb"
    other = _box(copy, steps=4)
    view = other.gltf["bufferViews"][other.gltf["images"][0]["bufferView"]]
    replacement = _image((130, 160, 200))
    payload = bytearray(other.bin_data)
    view.update(byteOffset=len(payload), byteLength=len(replacement))
    payload.extend(replacement)
    other.bin_data = bytes(payload)
    other.gltf["buffers"][0]["byteLength"] = len(payload)
    copy.write_bytes(_dump_glb(other))
    targets[1]["path"] = copy
    assemble_components(targets, path)
    result = _load_glb(path)
    assert list(_embedded(result)) == [*list(_embedded(doc)), *list(_embedded(other))]
    assert {p["material"] for p in result.gltf["meshes"][1]["primitives"]} == {2, 3}


def test_multipart_mirror_textures_and_game_delivery(tmp_path):
    src, other, master = [
        tmp_path / f"{name}.glb" for name in ("src", "other", "master")
    ]
    doc = _box(src, steps=4)
    doc.gltf["nodes"][2].update(translation=[-2, 0, 0], scale=[-1, 1, 1])
    doc.gltf["nodes"][0]["rotation"] = [0, 0, 1, 1]
    src.write_bytes(_dump_glb(doc))
    before = src.read_bytes()
    second = _box(other, steps=4)
    second.gltf["nodes"] = [{"mesh": 0}]
    png = _image((201, 22, 75))
    second.gltf["images"][0] = {
        "uri": "data:image/png;base64," + base64.b64encode(png).decode()
    }
    second.gltf["materials"][1]["normalTexture"] = {"index": 1}
    second.gltf["materials"][1]["extras"] = {"surfaceSource": "inferred"}
    other.write_bytes(_dump_glb(second))
    items = [
        _item(src, "Left", centerYUp=[-3, 2, 1], pivotYUp=[-2, 1, 0]),
        _item(other, "Body", sizeYUp=[1, 2, 3]),
        _item(src, "Right", centerYUp=[3, 2, 1], mirrorX=True),
    ]
    report = assemble_components(items, master)
    assert src.read_bytes() == before
    assert str(tmp_path) not in json.dumps(report, allow_nan=False)
    assert [part["sourceMeshCount"] for part in report["components"]] == [2, 1, 2]
    assert report["components"][0]["sourceSizeYUp"] == pytest.approx([2, 10, 2])
    result = _load_glb(master)
    gltf = result.gltf
    names = ["Left", "Body", "Right"]
    assert [m["name"] for m in gltf["meshes"]] == names
    assert gltf["nodes"] == [
        {
            "name": item["id"],
            "translation": item.get("pivotYUp", item["centerYUp"]),
            "mesh": i,
        }
        for i, item in enumerate(items)
    ]
    assert [p["material"] for m in gltf["meshes"] for p in m["primitives"]] == (
        [0, 1] * 6 + [2, 3] * 3 + [0, 1] * 6
    )
    assert len(gltf["materials"]) == 4
    assert [m["name"] for m in gltf["materials"][:2]] == ["Ceramic", "Paint"]
    assert len({m["name"] for m in gltf["materials"]}) == 4
    paint = gltf["materials"][3]
    assert (
        paint["normalTexture"]["index"]
        == paint["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
        == 3
    )
    assert paint["extras"]["surfaceSource"] == "inferred"
    assert gltf["textures"][
        paint["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    ] == {
        "source": 2,
        "sampler": 1,
        "name": "Tex_2_Map",
    }
    assert all("uri" not in image for image in gltf["images"])
    for table in ("textures", "images"):
        assert len({item["name"].casefold() for item in gltf[table]}) == len(gltf[table])
    assert list(_embedded(result)) == [
        *list(_embedded(doc)),
        png,
        list(_embedded(doc))[1],
    ]
    _check_orientation(result)
    audit = audit_delivery(master, expected_parts=names)
    assert audit["structure"]["independentPivotCandidates"]
    for node, item in zip(audit["nodes"], items):
        assert node["bounds"]["size"] == pytest.approx(item["sizeYUp"])
        assert node["bounds"]["min"] == pytest.approx(
            np.subtract(item["centerYUp"], np.array(item["sizeYUp"]) / 2)
        )

    game = build_game_asset(
        Store(tmp_path / "store"), source_glb_path=str(master), budget=600
    )
    assert len(game["lods"]) == 3
    with ZipFile(game["bundlePath"]) as project:
        colliders = json.loads(project.read("colliders.json"))["colliders"]
        assert [c["matrix"][12:15] for c in colliders] == [
            n["translation"] for n in gltf["nodes"]
        ]
        for i in range(3):
            path = Path(project.extract(f"lod{i}.glb", tmp_path / "check"))
            lod = _load_glb(path)
            assert lod.gltf["nodes"] == gltf["nodes"]
            assert lod.gltf["materials"] == gltf["materials"]
            assert list(_embedded(lod)) == list(_embedded(result))
            _check_orientation(lod)
            assert audit_delivery(path)["zeroAreaTexturedUVs"] == 0


def test_preserved_nodes_share_group_fit_and_keep_mirrored_pivots_in_engine_lods(tmp_path):
    source = tmp_path / "src.glb"
    master = tmp_path / "assembled.glb"
    _box(source, steps=4)
    placements = [
        _item(source, "Left", centerYUp=[-2, 2, 3], preserveNodes=True),
        _item(source, "Right", centerYUp=[2, 2, 3], mirrorX=True, preserveNodes=True),
    ]
    result = assemble_components(placements, master)
    assert not result["warnings"]
    assert len(result["components"]) == 2
    gltf = _load_glb(master).gltf
    nodes = gltf["nodes"]
    assert [n["name"] for n in nodes] == [
        "Left__Panel", "Left__Second", "Right__Panel", "Right__Second"
    ]
    assert [node["name"] for c in result["components"] for node in c["nodes"]] == [n["name"] for n in nodes]
    assert np.allclose([n["translation"] for n in nodes],
                       [[-1.5, 2, 3], [-2.5, 2, 3], [1.5, 2, 3], [2.5, 2, 3]])
    assert gltf["scenes"][0]["nodes"] == [0, 1, 2, 3]
    assert all(set(n) == {"name", "translation", "mesh"} for n in nodes)
    _check_orientation(_load_glb(master))
    game = build_game_asset(Store(tmp_path / "test"), source_glb_path=str(master), budget=900)
    with ZipFile(game["bundlePath"]) as archive:
        colliders = json.loads(archive.read("colliders.json"))["colliders"]
        assert [c["matrix"][12:15] for c in colliders] == [n["translation"] for n in nodes]
        for i in range(3):
            lod = _load_glb(Path(archive.extract(f"lod{i}.glb", tmp_path / "check")))
            assert lod.gltf["nodes"] == nodes
            _check_orientation(lod)


def test_asymmetric_geometry_mirrors_about_box_center_with_offsite_pivot(tmp_path):
    src, dst = tmp_path / "source.glb", tmp_path / "assembly.glb"
    w = _GLB()
    xy = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0]])
    w.primitives.append(
        {
            "attributes": {
                "POSITION": w.array(xy, "VEC3", True),
                "NORMAL": w.array(np.tile([-1, 0, 1], (3, 1)) / np.sqrt(2), "VEC3"),
                "TANGENT": w.array(np.tile([2**-0.5, 0, 2**-0.5, 1], (3, 1)), "VEC4"),
            }
        }
    )
    src.write_bytes(w.pack({}))
    assemble_components([_item(src, pivotYUp=[8, 0, 0], mirrorX=True)], dst)
    doc = _load_glb(dst)
    prim = doc.gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos, faces = _geometry(doc, prim, np.eye(4))
    assert np.allclose(
        pos + [8, 0, 0], [[1, -1.5, -0.5], [-1, -1.5, 0.5], [1, 1.5, -0.5]]
    )
    assert faces.tolist() == [[0, 2, 1]]
    assert np.allclose(
        _read_accessor(doc, attrs["NORMAL"]), np.array([1, 0, 2]) / np.sqrt(5)
    )
    tangent = _read_accessor(doc, attrs["TANGENT"])
    assert np.allclose(tangent[:, :3], np.array([-2, 0, 1]) / np.sqrt(5))
    assert np.all(tangent[:, 3] == -1)


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "part"},
        {"id": "bad/name"},
        {"centerYUp": [0, 1]},
        {"pivotYUp": [0, np.inf, 0]},
        {"sizeYUp": [1, 0, 1]},
        {"sizeYUp": [1, True, 1]},
        {"mirrorX": "false"},
        {"pivotYUp": [0, 1e12, 0]},
    ],
)
def test_bad_placements(tmp_path, bad):
    src, dst = tmp_path / "source.glb", tmp_path / "assembly.glb"
    _box(src, steps=1)
    with pytest.raises(Problem) as exc:
        assemble_components([_item(src), {**_item(src, "Other"), **bad}], dst)
    assert exc.value.status == 422
    assert not dst.exists()
    with pytest.raises(Problem, match="覆盖"):
        assemble_components([_item(src)], src)


@pytest.mark.parametrize(
    "bad",
    [
        "cycle",
        "mesh",
        "animated",
        "skin",
        "morph",
        "singular",
        "material",
        "texture",
        "sampler",
        "image",
        "uri",
        "buffer",
        "view",
        "accessor",
        "uv",
    ],
)
def test_broken_references_cannot_alias_another_input_or_replace_output(tmp_path, bad):
    src, other, dst = [tmp_path / f"{name}.glb" for name in ("src", "other", "master")]
    _box(src, steps=1)
    doc = _box(other, steps=1)
    g = doc.gltf
    prim = g["meshes"][0]["primitives"][0]
    if bad == "cycle":
        g["nodes"][1]["children"] = [0]
    elif bad == "mesh":
        g["nodes"][1]["mesh"] = -1
    elif bad == "animated":
        g["animations"] = [{}]
    elif bad == "skin":
        g["nodes"][1]["skin"] = 0
    elif bad == "morph":
        prim["targets"] = [{"POSITION": 0}]
    elif bad == "singular":
        g["nodes"][1]["scale"] = [0, 1, 1]
    elif bad == "material":
        prim["material"] = -1
    elif bad == "texture":
        g["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = -1
    elif bad == "sampler":
        g["textures"][0]["sampler"] = -1
    elif bad == "image":
        g["textures"][0]["source"] = -1
    elif bad == "uri":
        g["images"][0] = {"uri": "external.png"}
    elif bad == "buffer":
        g["bufferViews"][-1]["byteLength"] += 16
    elif bad == "view":
        g["accessors"][0]["bufferView"] = False
    elif bad == "accessor":
        prim["attributes"]["POSITION"] = -1
    elif bad == "uv":
        g["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 3
    other.write_bytes(_dump_glb(doc))
    dst.write_bytes(b"keep")
    with pytest.raises(Problem) as exc:
        assemble_components([_item(src), _item(other, "Other")], dst)
    assert exc.value.status == 422
    assert dst.read_bytes() == b"keep"
