"""Exercise engine delivery on synthetic charts, instances, open panels and tiny meshes."""

import json
from collections import Counter
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import ConvexHull

from core_daemon.delivery_audit import _geometry, audit_delivery
from core_daemon.engine_lods import _crease_normals, _editor_compatible, _lod_channels, _redistribute_far_lod, build_engine_lods
from core_daemon.motion_edit import _dump_glb, _load_glb, _read_accessor
from core_daemon.multiview_glb import _GLB
from core_daemon.store import Problem


@pytest.mark.parametrize("target,expected", [(430, [100, 80, 90]), (300, [100, 70, 75])])
def test_far_lod_capacity_is_redistributed_across_instances(target, expected):
    class Chart:
        def __init__(self, floor):
            self.floor = floor
            self.faces = range(100)

        def reduce(self, goal):
            self.faces = range(max(goal, self.floor))

    # A non-reducible mesh, three instances of one flexible mesh and a
    # smaller chart that runs out of legal contractions on the last pass.
    meshes = [Chart(100), Chart(4), Chart(75)]
    _redistribute_far_lod(meshes, {0: 1, 1: 3, 2: 1}, [0, 1, 2], target)
    assert [len(m.faces) for m in meshes] == expected


@pytest.mark.parametrize("invalid", [
    {"name": "FIRST"}, {"name": "not valid"}, {"mesh": 0}, {"children": []},
    {"scale": [1, 1, 1]}, {"matrix": []}, {"rotation": [0, 0, 0, 1]},
    {"translation": [0, 0, float("nan")]}, {"name": "0pivot"},
])
def test_editor_contract_per_mesh_ignores_asset_origin(invalid):
    right = {"name": "Other_1", "mesh": 1, "translation": [1, 2, 3]}
    doc = {"meshes": [{}, {}], "nodes": [{"name": "first", "mesh": 0}, right]}
    assert _editor_compatible(doc, 2)
    assert not _editor_compatible(doc, 1)
    assert not _editor_compatible(dict(doc, images=[{"uri": "maps/albedo.png"}]), 2)
    right.update(invalid)
    assert not _editor_compatible(doc, 2)


def _image(rgb):
    stream = BytesIO()
    Image.new("RGB", (8, 8), rgb).save(stream, format="PNG")
    return stream.getvalue()


def test_split_charts_rejoin_only_across_a_shallow_manifold_edge():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.15]])
    triangles = np.array([[0, 1, 2], [1, 0, 3]])
    normals, corners = _crease_normals(points, triangles)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert np.array_equal(corners[0, :2], corners[1, 1::-1])
    points[3] = [0., 0., 1.]
    _, corners = _crease_normals(points, triangles)
    assert len(np.unique(corners)) == 6
    points[3] = points[2]
    _, same_direction = _crease_normals(points, np.array([[0, 1, 2], [0, 1, 3]]))
    assert len(np.unique(same_direction)) == 6


def test_texture_capabilities_are_per_mesh_and_respect_optional_normal_maps():
    extensions = {"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}}
    doc = {"materials": [{"extensions": extensions}, {"normalTexture": {"index": 0}}]}
    a = {"primitives": [{"material": 0}]}
    b = {"primitives": [{"material": 1}]}
    assert _lod_channels(doc, a) == (True, True)
    assert _lod_channels(doc, b) == (False, False)
    extensions["KHR_materials_clearcoat"] = {"clearcoatTexture": {"index": 1}}
    assert _lod_channels(doc, a) == (False, True)
    extensions["KHR_materials_clearcoat"]["clearcoatNormalTexture"] = {"index": 2}
    assert _lod_channels(doc, a) == (False, False)
    doc["materials"][0]["extensions"] = {"unknown_extension": {}}
    assert _lod_channels(doc, a) == (False, False)


def _box(path, steps=8):
    writer = _GLB()
    writer.material("Ceramic", color=[120, 175, 201], metallic=0.22, roughness=0.48)
    writer.material("Paint", texture=_image((63, 181, 200)), packed=_image((0, 151, 78)), metallic=0.0, roughness=0.74)
    axis = np.linspace(-1, 1, steps + 1)
    u, v = np.meshgrid(axis, axis)
    uv = np.column_stack((u.ravel(), v.ravel())) * 0.5 + 0.5
    a = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
    b, c, d = a + 1, a + steps + 1, a + steps + 2
    faces = np.r_[np.column_stack((a, b, d)), np.column_stack((a, d, c))]
    for i in range(3):
        for side in (-1, 1):
            normal = np.roll([0, 0, side], i)
            p = np.roll(np.column_stack((u.ravel(), side * v.ravel(), np.full(u.size, side))), i, axis=1)
            attrs = {
                "POSITION": writer.array(p, "VEC3", True),
                "NORMAL": writer.array(np.tile(normal, (len(p), 1)), "VEC3"),
                "TEXCOORD_0": writer.array(uv, "VEC2"),
                "COLOR_0": writer.array(np.tile([0.4, 0.6, 0.8, 1], (len(p), 1)), "VEC4"),
            }
            writer.primitives.append(
                dict(attributes=attrs, material=int(side == 1), indices=writer.array(faces.ravel(), "SCALAR"))
            )
    path.write_bytes(writer.pack({}))
    doc = _load_glb(path)
    doc.gltf["nodes"] = [
        {"name": "Root", "children": [1, 2], "translation": [1, 2, 3], "scale": [2, 1, 1]},
        {"name": "Panel", "translation": [1, 0, 0], "mesh": 0},
        {"name": "Second", "translation": [-1, 0, 0], "mesh": 0},
    ]
    path.write_bytes(_dump_glb(doc))
    return doc


def _embedded(doc):
    for image in doc.gltf["images"]:
        view = doc.gltf["bufferViews"][image["bufferView"]]
        start = view["byteOffset"]
        yield bytes(doc.bin_data[start : start + view["byteLength"]])


def test_workflow_lods_strip_only_topology_metadata_and_do_not_generate_colliders(tmp_path, monkeypatch):
    from core_daemon import collider_decomp

    source = tmp_path / "master.glb"
    doc = _box(source, steps=4)
    attrs = doc.gltf["meshes"][0]["primitives"][0]["attributes"]
    attrs["_AS_FACE"] = attrs["NORMAL"]
    source.write_bytes(_dump_glb(doc))
    original = source.read_bytes()
    monkeypatch.setattr(collider_decomp, "build_model_colliders", lambda *a: pytest.fail("duplicate colliders"))
    out = tmp_path / "lod"
    report = build_engine_lods(source, out, budget=500, include_colliders=False)
    assert source.read_bytes() == original
    assert "colliders" not in report and not (out / "colliders.json").exists()
    for level in report["lods"]:
        result = _load_glb(out / level["file"])
        assert "_AS_FACE" not in result.gltf["meshes"][0]["primitives"][0]["attributes"]
        _assert_closed_and_oriented(result)
    attrs["_OTHER"] = attrs["NORMAL"]
    source.write_bytes(_dump_glb(doc))
    with pytest.raises(Problem, match="_OTHER"):
        build_engine_lods(source, out, budget=500, include_colliders=False)


def _assert_closed_and_oriented(doc):
    edges = Counter()
    for prim in doc.gltf["meshes"][0]["primitives"]:
        attrs = prim["attributes"]
        pos, faces = _geometry(doc, prim, np.eye(4))
        assert len(_read_accessor(doc, attrs["COLOR_0"])) == len(pos)
        a, b, c = pos[faces].transpose(1, 0, 2)
        normal = _read_accessor(doc, attrs["NORMAL"])
        assert (np.einsum("ij,ikj->ik", np.cross(b - a, c - a), normal[faces]) > 0).all()
        for face in pos[faces]:
            for p, q in zip(face, np.roll(face, 1, axis=0)):
                edges[tuple(p), tuple(q)] += 1
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())


def test_colour_only_per_triangle_uv_does_not_lock_all_lower_lods(tmp_path):
    source = tmp_path / "source.glb"
    writer = _GLB()
    writer.material("Red", color=[190, 70, 50], metallic=0.2, roughness=0.52)
    y, x = np.mgrid[:10, :10]
    points = np.column_stack([x.ravel(), y.ravel(), 0.03 * np.cos(x.ravel())])
    a = np.arange(100).reshape(10, 10)[:-1, :-1].ravel()
    faces = np.vstack([np.column_stack([a, a + 1, a + 11]), np.column_stack([a, a + 11, a + 10])])
    uv = np.tile([[0, 0], [1, 0], [1, 1]], (len(faces), 1)) + np.repeat(
        np.arange(len(faces))[:, None] * 0.003, 3, axis=0
    )
    attrs = {
        "POSITION": writer.array(points[faces.ravel()], "VEC3", True),
        "NORMAL": writer.array(np.tile([0.0, 0.0, 1.0], (faces.size, 1)), "VEC3"),
        "TEXCOORD_0": writer.array(uv, "VEC2"),
    }
    writer.primitives.append({"attributes": attrs, "material": 0})
    source.write_bytes(writer.pack({}))
    out = tmp_path / "game"
    result = build_engine_lods(source, out, budget=200)
    assert (out / "lod0.glb").read_bytes() == source.read_bytes()
    assert all(lod["withinBudget"] for lod in result["lods"])
    assert result["warnings"] and "UV" in result["warnings"][0]
    for i in [1, 2]:
        doc = _load_glb(out / f"lod{i}.glb")
        assert set(doc.gltf["meshes"][0]["primitives"][0]["attributes"]) == {"POSITION", "NORMAL"}
        assert not audit_delivery(out / f"lod{i}.glb")["degenerateTriangles"]


@pytest.mark.parametrize("normal_map", [False, True])
def test_far_lod_honours_texture_charts_and_tangent_usage(tmp_path, normal_map):
    source = tmp_path / "source.glb"
    writer = _GLB()
    writer.material("Panel", texture=_image((103, 77, 194)), metallic=0.0, roughness=0.7)
    y, x = np.mgrid[:10, :10]
    points = np.column_stack([x.ravel(), y.ravel(), 0.03 * np.cos(x.ravel())])
    a = np.arange(100).reshape(10, 10)[:-1, :-1].ravel()
    faces = np.vstack([np.column_stack([a, a + 1, a + 11]), np.column_stack([a, a + 11, a + 10])])
    vertices = points[faces.ravel()]
    angle = np.repeat(np.arange(len(faces)) * 0.001, 3)
    tangents = np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)])
    writer.primitives.append({"material": 0, "attributes": {
        "POSITION": writer.array(vertices, "VEC3", True),
        "NORMAL": writer.array(np.tile([0.0, 0.0, 1.0], (faces.size, 1)), "VEC3"),
        "TEXCOORD_0": writer.array(vertices[:, :2] / 9, "VEC2"),
        "TANGENT": writer.array(tangents, "VEC4"),
    }})
    source.write_bytes(writer.pack({}))
    if normal_map:
        doc = _load_glb(source)
        doc.gltf["materials"][0]["normalTexture"] = {"index": 0}
        source.write_bytes(_dump_glb(doc))
    out = tmp_path / "game"
    result = build_engine_lods(source, out, budget=200)
    assert (out / "lod0.glb").read_bytes() == source.read_bytes()
    far = _load_glb(out / "lod2.glb")
    attrs = far.gltf["meshes"][0]["primitives"][0]["attributes"]
    assert ("TANGENT" in attrs) == normal_map
    assert result["lods"][2]["withinBudget"] != normal_map
    assert list(_embedded(far)) == list(_embedded(_load_glb(source)))
    pos = _read_accessor(far, attrs["POSITION"])
    assert np.allclose(_read_accessor(far, attrs["TEXCOORD_0"]), pos[:, :2] / 9)
    assert not audit_delivery(out / "lod2.glb")["zeroAreaTexturedUVs"]


def test_progressive_lods_keep_charts_pbr_and_nested_instances(tmp_path):
    src, out = tmp_path / "source.glb", tmp_path / "engine"
    doc = _box(src)
    before = src.read_bytes()
    report = build_engine_lods(src, out, budget=384)
    assert src.read_bytes() == before
    assert report["sourceTriangles"] == 2 * 6 * 8 * 8 * 2
    assert not report["warnings"]
    assert [x["target"] for x in report["lods"]] == [384, 192, 96]
    for index, lod in enumerate(report["lods"]):
        file = out / f"lod{index}.glb"
        check = _load_glb(file)
        assert lod["level"] == index and lod["file"] == file.name
        assert 0 < lod["triangles"] <= lod["target"] and lod["withinBudget"]
        assert check.gltf["nodes"] == doc.gltf["nodes"]
        assert check.gltf["materials"] == doc.gltf["materials"]
        assert list(_embedded(check)) == list(_embedded(doc))
        assert [p["material"] for p in check.gltf["meshes"][0]["primitives"]] == [0, 1] * 3
        assert file.stat().st_size < len(before)
        _assert_closed_and_oriented(check)
        audit = audit_delivery(file)
        assert audit["triangles"] == lod["triangles"]
        assert audit["degenerateTriangles"] == audit["zeroAreaTexturedUVs"] == 0
        assert audit["meshCount"] == 2
    colliders = json.loads((out / "colliders.json").read_text("utf-8"))["colliders"]
    assert colliders == report["colliders"]
    assert [c["name"] for c in colliders] == ["Panel", "Second"]
    for index, (collider, x) in enumerate(zip(colliders, (3, -1)), start=1):
        assert collider["nodeIndex"] == index and collider["type"] == "convex"
        assert collider["matrix"][12:] == [x, 2, 3, 1]
        hull = ConvexHull(collider["points"])
        assert hull.volume == pytest.approx(8, rel=0.001)
        corners = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
        assert np.max(corners @ hull.equations[:, :3].T + hull.equations[:, 3]) <= 0


def test_protected_mesh_does_not_rebuild_an_empty_candidate_graph(tmp_path, monkeypatch):
    from core_daemon.engine_lods import _Mesh

    src = tmp_path / "source.glb"
    _box(src, steps=1)
    doc = _load_glb(src)
    mesh = _Mesh(doc, doc.gltf["meshes"][0])
    candidates = mesh._candidates
    calls = []

    def counted():
        calls.append(1)
        return candidates()

    monkeypatch.setattr(mesh, "_candidates", counted)
    mesh.reduce(6)
    mesh.reduce(3)
    assert len(calls) == 1 and len(mesh.faces) == 12


def test_low_poly_uses_original_bytes_and_reports_protected_corners(tmp_path):
    src, out = tmp_path / "source.glb", tmp_path / "engine"
    _box(src, steps=1)
    report = build_engine_lods(src, out, budget=500)
    assert [x["triangles"] for x in report["lods"]] == [24, 24, 24]
    assert [x["withinBudget"] for x in report["lods"]] == [True, False, False]
    assert len(report["warnings"]) == 2
    assert (out / "lod0.glb").read_bytes() == src.read_bytes()
    with pytest.raises(Problem, match="LOD0"):
        build_engine_lods(src, out, budget=6)
    assert (out / "lod0.glb").read_bytes() == src.read_bytes()
    with pytest.raises(Problem, match="覆盖"):
        build_engine_lods(out / "lod0.glb", out, budget=40)


def test_open_unindexed_mesh_gets_a_finite_collider_and_keeps_islands(tmp_path):
    src, out = tmp_path / "sheet.glb", tmp_path / "engine"
    writer = _GLB()
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]]
    writer.primitives.append({"attributes": {"POSITION": writer.array(points, "VEC3", True)}})
    src.write_bytes(writer.pack({}))
    report = build_engine_lods(src, out, budget=2)
    assert [x["triangles"] for x in report["lods"]] == [2, 2, 2]
    assert ConvexHull(report["colliders"][0]["points"]).volume > 0
    with pytest.raises(Problem, match="LOD0"):
        build_engine_lods(src, out, budget=1)


@pytest.mark.parametrize("unsupported", ["skin", "morph", "lines", "uri", "invalid"])
def test_rejects_unsupported_input_without_partial_delivery(tmp_path, unsupported):
    src, out = tmp_path / "source.glb", tmp_path / "out"
    doc = _box(src, steps=1)
    prim = doc.gltf["meshes"][0]["primitives"][0]
    if unsupported == "skin":
        doc.gltf["skins"] = [{"joints": [0]}]
    elif unsupported == "morph":
        prim["targets"] = [{"POSITION": 0}]
    elif unsupported == "lines":
        prim["mode"] = 1
    elif unsupported == "uri":
        doc.gltf["images"] = [{"uri": "external.png"}]
    src.write_bytes(_dump_glb(doc) if unsupported != "invalid" else b"bad")
    with pytest.raises(Problem) as e:
        build_engine_lods(src, out, budget=1000)
    assert e.value.status == 422
    assert not list(out.iterdir())
