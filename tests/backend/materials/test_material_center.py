"""Project-local shader sources, reviewable edits and real Cycles channel dependencies."""
from copy import deepcopy
import io
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from glb_fixture import sample_glb

from core_daemon import ai, blender, glb_file, material_center as center, material_nodes as nodes, projects
from core_daemon.api import create_app
from core_daemon.store import Problem, Store
from core_daemon.workflow.edits import write_glb


def _graph():
    return {
        "nodes": [
            {"id": "coord", "type": "ShaderNodeTexCoord", "location": [-800, 0]},
            {"id": "field", "type": "ShaderNodeTexNoise", "location": [-600, 0], "inputs": [["Scale", 17]]},
            {"id": "r", "type": "ShaderNodeValToRGB", "location": [-320, 0],
             "ramp": [[.18, [.01, .012, .02, 1]], [.67, [.4, .18, .1, 1]]]},
            {"id": "b", "type": "ShaderNodeBump", "location": [0, -180], "inputs": [["Strength", .3]]},
            {"id": "m", "type": "ShaderNodeCombineColor", "location": [-30, 140], "inputs": [[2, .61]]},
        ],
        "links": [[["coord", "UV"], ["field", "Vector"]], [["field", 0], ["r", 0]],
                  [["field", 0], ["b", "Height"]], [["field", 0], ["m", 1]]],
        "outputs": {"baseColorTexture": ["r", 0], "normalTexture": ["b", "Normal"], "metallicRoughnessTexture": ["m", 0]},
    }


def _model(tmp_path, store, *, scale=.5):
    gltf, data, _ = glb_file.read(sample_glb())
    doc = glb_file.Document(gltf, data, True, [])
    raw = struct.pack("<6f", 0, 0, 1, 0, 0, 1)
    gltf["bufferViews"].append({"buffer": 0, "byteLength": len(raw), "byteOffset": doc.append(raw)})
    gltf["accessors"].append({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"})
    gltf["meshes"][0]["primitives"][0]["attributes"].update(TEXCOORD_0=3, TEXCOORD_1=3)
    gltf["nodes"].append({"mesh": 0})
    gltf["scenes"][0]["nodes"].append(1)
    raw = _image()
    gltf["bufferViews"].append({"buffer": 0, "byteLength": len(raw), "byteOffset": doc.append(raw)})
    gltf.update(images=[{"bufferView": 4, "mimeType": "image/png"}], textures=[{"source": 0}],
                extensionsUsed=["KHR_texture_transform"])
    transform = {"texCoord": 1, "scale": [scale, scale], "offset": [.125, .25]}
    gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {
        "index": 0, "extensions": {"KHR_texture_transform": transform}}
    model = store.import_bytes(write_glb(doc, tmp_path / "part.glb").read_bytes(), "Signal")
    return {"assetId": model["id"], "sha256": model["sha256"], "node": 1, "primitive": 0}


def _image():
    out = io.BytesIO()
    Image.new("RGB", (4, 4), (91, 22, 0)).save(out, "PNG")
    return out.getvalue()


def _author(store, graph, *, parent=None, surface=None):
    return center.bake(store, name="Layered", graph=graph, side=64, parent=parent, images=[], surface=surface,
                       prompt="Retain the existing surface.")


def test_changes_are_confined_to_upstream_dependencies():
    graph = _graph()
    original = nodes.dependencies(graph, {})
    graph["nodes"].reverse()
    graph["links"].reverse()
    graph["nodes"][1]["location"][0] += 20
    assert nodes.dependencies(graph, {}) == original
    graph["nodes"][2]["ramp"][1][1][1] = .62
    assert [k for k, v in nodes.dependencies(graph, {}).items() if v != original[k]] == ["baseColorTexture"]
    graph["nodes"][3]["inputs"][0][1] = 2
    assert all(v != original[k] for k, v in nodes.dependencies(graph, {}).items())


@pytest.mark.parametrize("invalid", [
    lambda g: g["nodes"].append(g["nodes"][0]),
    lambda g: g["links"].append([["b", 1], ["field", 0]]),
    lambda g: g["nodes"][2].update(ramp=[[1.2, [0, 0, 0, 1]]]),
    lambda g: g["nodes"][2].update(ramp=[[.2, [0, 0, 0]]]),
    lambda g: g["nodes"][1].update(inputs=[[[], 1]]),
    lambda g: g["outputs"].update(roughness=["m", 0]),
    lambda g: g["outputs"].update(normalTexture=["missing", 1]),
    lambda g: g["nodes"][0].update(type="ShaderNodeTexImage", image=[], colorSpace="sRGB"),
    lambda g: g["nodes"][0].update(type="ShaderNodeTexImage", image="not supplied", colorSpace="sRGB"),
])
def test_bad_graph_fails_before_render(invalid):
    graph = _graph()
    invalid(graph)
    with pytest.raises(ValueError):
        nodes.dependencies(graph, {})


def test_socket_repair_cannot_rewrite_the_design(monkeypatch):
    graph = _graph()
    graph["links"][0][0][1] = "unsupported"
    earlier = deepcopy(graph)
    report = {"path": ["links", 0, 0, 1], "allowed": [[2, "UV", "VECTOR"]]}
    monkeypatch.setattr(nodes, "_inspect", lambda _, g, __: {"issues": [report] if g["links"][0][0][1] != 2 else []})
    with pytest.raises(ai.Repair) as error:
        nodes._checked_graph(None, graph, {})
    for bad in ({"indices": [1]}, {"indices": [True]}, {"indices": [2], "nodes": []}, {}):
        with pytest.raises(ValueError):
            error.value.check(bad)
    corrected = error.value.check({"indices": [2]})
    assert graph == earlier
    earlier["links"][0][0][1] = 2
    assert corrected == earlier


def test_real_surface_scope_and_texture_transform(tmp_path):
    store = Store(tmp_path)
    surface = _model(tmp_path, store)
    stats = center.surface_facts(store, surface, bake=tmp_path / "mesh.npz", slots=_graph()["outputs"])
    assert stats["areaM2"] == pytest.approx(.5)
    with np.load(tmp_path / "mesh.npz") as mesh:
        assert "normalTexture" not in mesh
        assert np.allclose(mesh["baseColorTexture"], [[.125, .75], [.625, .75], [.125, .25]])
    with pytest.raises(ValueError):
        center.surface_facts(store, _model(tmp_path, store, scale=2), bake=tmp_path / "bad.npz", slots=["baseColorTexture"])


def test_project_and_authorization_cover_previews_sources_and_saves(tmp_path, monkeypatch):
    store = Store(tmp_path)
    surface = _model(tmp_path, store)
    item = center.archive_image(store, _image())["id"]
    args = dict(scope="instance", patch={"roughnessFactor": .36}, version_id=None, slots=[], snapshot=True)
    preview = center.preview(store, surface=surface, **args)
    assert preview["warnings"] and preview["snapshot"] is None
    with pytest.raises(Problem):
        center.edit_file(store, preview["id"], "blend")
    with pytest.raises(Problem):
        center.preview(store, surface={**surface, "sha256": "b" * 64}, **args)
    saved = center.commit(store, preview["id"], "second")["asset"]
    original = center.inventory(store, surface["assetId"])
    changed = center.inventory(store, saved["id"])
    edits = center.edited_from(store, saved["id"], surface["assetId"])
    assert [item["id"] for item in edits] == [preview["id"]]
    for other_id in (saved["id"], "unrelated"):
        with pytest.raises(Problem):
            center.edited_from(store, saved["id"], other_id)
    assert original["sha256"] == surface["sha256"] != changed["sha256"]
    assert [v["factors"]["roughnessFactor"] for v in changed["surfaces"]] == [1., .36]
    assert "snapshotEditId" not in changed
    assert all(v["factors"]["roughnessFactor"] == 1. for v in original["surfaces"])
    other = projects.create_project(store, name="Second project")
    with projects.use_project(other["id"]):
        for call in (lambda: center.model(store, surface["assetId"]), lambda: center.images_for(store, [item]),
                     lambda: center.commit(store, preview["id"], "foreign")):
            with pytest.raises(Problem):
                call()
    monkeypatch.setattr(store, "is_protected", lambda _id: True)
    with pytest.raises(Problem):
        center.edit_file(store, preview["id"], "glb")
    with pytest.raises(Problem):
        center.commit(store, preview["id"], "protected")


def test_extract_is_an_explicit_raw_channel_and_cannot_be_rebound(tmp_path, monkeypatch):
    store = Store(tmp_path)
    surface = _model(tmp_path, store)
    original = center.extract(store, surface, "baseColorTexture")
    source = {"surface": surface, "slot": "baseColorTexture", "imageId": original["id"]}
    assert original == center.archive_image(store, _image())
    paths = center.bound_images(store, [original["id"]], [source])
    assert Image.open(paths[original["id"]]).getpixel((1, 1)) == (91, 22, 0, 255)
    for invalid in ({"slot": "normalTexture"}, {"slot": "albedo"}, {"imageId": "a" * 64},
                    {"surface": {**surface, "sha256": "b" * 64}}):
        with pytest.raises(Problem):
            center.bound_images(store, [original["id"]], [{**source, **invalid}])
    monkeypatch.setattr(store, "is_protected", lambda _id: True)
    with pytest.raises(Problem):
        center.extract(store, surface, "baseColorTexture")


def test_api_checks_identifiers_and_never_commits_a_tampered_view(tmp_path):
    store = Store(tmp_path)
    token = "materials-integration"
    url = "/production/materials"
    surface = _model(tmp_path, store)
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as api:
        assert api.get(url).json()["items"] == []
        assert api.post(url + "/geometry", json={**surface, "node": True}).status_code == 422
        assert api.post(url + "/geometry", json=surface).json()["triangles"] == 1
        body = dict(surface=surface, scope="shared", patch={"metallicFactor": .42}, snapshot=False)
        assert api.post(url + "/preview", json={**body, "scope": "all"}).status_code == 422
        assert api.post(url + "/preview", json={**body, "versionId": "x", "slots": ["bad"]}).status_code == 422
        r = api.post(url + "/preview", json=body)
        assert r.status_code == 200, r.text
        key = r.json()["id"]
        assert len(r.json()["affected"]) == 2
        assert api.get(url + f"/edits/{key}/glb").content[:4] == b"glTF"
        center.edit_file(store, key, "glb").write_bytes(b"changed")
        assert api.post(url + f"/edits/{key}/save", json={"name": "changed"}).status_code == 409


@pytest.mark.blender
@pytest.mark.parametrize("bound", [False, True])
def test_cycles_snapshot_reuses_only_unchanged_channels(tmp_path, bound):
    store = Store(tmp_path)
    surface = _model(tmp_path, store)
    target = surface if bound else None
    original = _author(store, _graph(), surface=target)
    assert not center.library(store)["items"]
    center.accept(store, original["id"])
    assert center.library(store)["items"][0]["id"] == original["id"]
    graph = _graph()
    graph["nodes"][2]["ramp"][1][1][0] = .9
    second = _author(store, graph, parent=original["id"], surface=target)
    assert second["openedSnapshot"] and set(second["retainedNodes"]) == {"coord", "field", "b", "m"}
    assert set(second["reused"]) == {"normalTexture", "metallicRoughnessTexture"}
    assert second["baked"] == ["baseColorTexture"]
    for slot in second["reused"]:
        assert second["files"][slot] == original["files"][slot]
    assert second["files"]["baseColorTexture"] != original["files"]["baseColorTexture"]
    args = dict(surface=surface, patch={}, version_id=second["id"], slots=list(second["keys"]), snapshot=False)
    if bound:
        with pytest.raises(ValueError):
            center.preview(store, scope="shared", **args)
        with pytest.raises(ValueError):
            center.preview(store, scope="instance", **{**args, "surface": {**surface, "node": 0}})
    changed = center.preview(store, scope="instance", **args)
    local = center.commit(store, changed["id"], "local")["asset"]["id"]
    assert local != surface["assetId"]
    history = center.inventory(store, local)["sourceHistory"]
    assert len(history) == 1 and history[0]["editId"] == changed["id"]
    assert history[0]["surfaces"] == [{"node": surface["node"], "primitive": surface["primitive"]}]
    assert history[0]["version"]["id"] == second["id"] and history[0]["version"]["parent"] == original["id"]
    assert history[0]["slots"] == args["slots"] and center.inventory(store, surface["assetId"])["sourceHistory"] == []
    assert [row["id"] for row in center.library(store)["items"]] == [original["id"]]
    center.source_file(store, second["id"], "normalTexture").write_bytes(b"invalid")
    with pytest.raises(Problem):
        center.accept(store, second["id"])
    with pytest.raises(ValueError):
        _author(store, graph, parent=second["id"], surface=target)
    (center.source_file(store, second["id"], "blend").parent / "record.json").write_bytes(b"broken")
    inventory = center.inventory(store, local)
    assert inventory["warnings"] and not inventory["sourceHistory"] and inventory["surfaces"]


@pytest.mark.blender
def test_alpha_changes_rebake_only_base_color_and_keep_linear_coverage(tmp_path):
    store = Store(tmp_path)
    graph = _graph()
    graph["nodes"].append({"id": "mask", "type": "ShaderNodeValue", "location": [50, 100], "constants": [[0, .25]]})
    graph["alpha"] = ["mask", 0]
    with pytest.raises(ValueError, match="baseColorTexture"):
        nodes.dependencies({**graph, "outputs": {"normalTexture": ["b", 0]}}, {})
    with pytest.raises(ValueError, match="alpha"):
        nodes.dependencies({**graph, "alpha": ["missing", 0]}, {})
    first = _author(store, graph)
    graph["nodes"][-1]["constants"][0][1] = .75
    second = _author(store, graph, parent=first["id"])
    assert second["baked"] == ["baseColorTexture"] and second["openedSnapshot"]
    assert set(second["reused"]) == {"normalTexture", "metallicRoughnessTexture"}
    colors = []
    for version, expected in ((first, 64), (second, 191)):
        with Image.open(center.source_file(store, version["id"], "baseColorTexture")) as tex:
            assert tex.mode == "RGBA"
            assert abs(tex.getpixel((32, 32))[3] - expected) <= 1
            colors.append(tex.convert("RGB").tobytes())
    assert colors[0] == colors[1]
    del graph["alpha"]
    third = _author(store, graph, parent=second["id"])
    assert third["baked"] == ["baseColorTexture"]
    with Image.open(center.source_file(store, third["id"], "baseColorTexture")) as tex:
        assert tex.convert("RGBA").getpixel((32, 32))[3] == 255


@pytest.mark.blender
def test_real_rna_reports_repeated_socket_names_and_disallows_external_scripts(tmp_path):
    store = Store(tmp_path)
    g = _graph()
    g["links"][1][0][1] = "no such socket"
    with pytest.raises(ai.Repair) as question:
        nodes._checked_graph(store, g, {})
    assert question.value.check({"indices": [0]}) == _graph()
    g["nodes"][0]["type"] = "ShaderNodeScript"
    with pytest.raises(blender.BlenderError, match="self-contained shader node"):
        nodes._inspect(store, g, {})
