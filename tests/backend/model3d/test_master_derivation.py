"""Source integrity and real analytic mesh, atlas and atlas sampling through a fresh run."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from _workflow_model3d_helpers import run_context
from fastapi.testclient import TestClient
from glb_fixture import assert_glb_matches_except_licence, sample_glb
from PIL import Image
from worn_model import worn_glb

from core_daemon import blender, delivery_audit, finish_layers, model_masters, solid_surfaces, stage_quality
from core_daemon.api import create_app
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.model3d import (
    assemble,
    engineering,
    game_surface,
    master_source,
    module_lods,
)
from core_daemon.workflow.model3d import deliver_steps as ds


def _built(folder, finishes):
    """One prototype with a drum for each finish, placed twice."""
    recipe = {
        "size": [0.5, 0.5, 0.5],
        "density": 1024,
        "tileSize": 512,
        "purpose": "highpoly",
        "palette": solid_surfaces.validate_palette(finishes),
        "solids": [["cylinder", name, 0, 0, 0, 100 - 30 * i, 100, 100, {"bevel": 3}] for i, name in enumerate(finishes)],
    }
    proto, design = folder / "prototype.glb", folder / "prototype.json"
    proto.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), recipe["palette"], tile_size=512))
    design.write_text(json.dumps(recipe), encoding="utf8")
    placements = [{"id": f"drum_{i}", "centerYUp": [i, 0.25, 0], "sizeYUp": recipe["size"], "rotationYDeg": 0} for i in (1, 2)]
    return {
        "name": "M",
        "assetType": "rigid_assembly",
        "order": ["part"],
        "targetLength": 1.5,
        "inputKind": "concept",
        "components": {"part": {"id": "part", "label": "Drum", "placements": placements}},
        "modulePlan": {"titles": {"m": "Module"}},
        "built": {
            "part": {
                "glbPath": str(proto),
                "sha256": file_digest(proto),
                "constructionPath": str(design),
                "constructionSha256": file_digest(design),
            }
        },
    }


def _build(tmp_path, monkeypatch):
    # Only Blender's file writer is replaced. Exercise the actual glTF and map packers.
    def native(store, folder, scene):
        assert folder.parent == store.stage
        assert len(scene["components"]["part"]["copies"]) == 2
        assert (folder / "part_0.npz").is_file()
        result = folder / "source.blend"
        result.write_bytes(b"native-test-content")
        return result

    monkeypatch.setattr(engineering, "_run", native)
    store = Store(tmp_path / "catalogue")
    state = {**_built(tmp_path, {"coat": ["286ba1", 0.34, 0.22]}), "budget": {"category": "medium_prop"}}
    with run_context(store) as ctx:
        ctx.node_id = "join"
        state.update(assemble.join(state))
        ctx.node_id = "archive"
        state.update(ds.arc(state))
    return store, state


def test_rejected_remesh_retains_proven_game_derivative_and_gate_errors(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    source = Path(state["master"]["path"])
    with run_context(store) as ctx:
        ctx.node_id = "derive"
        state.update(ds.retopo(state))
        low = state["low"]
        assert low["method"] == "analytic"
        fault = {"check": "topology", "fix": "retopo", "what": "interior_faces", "part": "drum_1"}
        state.update(qa={"passed": False, "faults": [fault]}, interfaces={"ok": False})
        decision = ds.judge_qa(state)
        assert decision["action"] == "approve" and decision["formValues"]["passed"] is False
        assert decision["formValues"]["doubts"][0]["componentId"] == "drum_1"
        state["interfaces"]["ok"] = True
        assert ds.judge_qa(state)["action"] == "revise"
        low["sampleRepairs"] = {"part": {"repaired": False}}
        assert ds.judge_qa(state)["formValues"]["passed"] is False

        def unavailable(*args, **kwargs):
            raise blender.BlenderError("failed", code="quad_solve_failed")

        monkeypatch.setattr(blender, "run", unavailable)
        state.update(qaRound=1)
        retry = ds.retopo(state)
        assert retry["low"]["attempts"][-1]["solverFailed"]
        assert retry["low"]["reworkRejected"]
        assert retry["low"]["method"] == "analytic"
        assert retry["low"]["sha256"] == low["sha256"] == file_digest(Path(low["path"]))
        assert retry["low"]["path"] != str(source)
        assert ds.judge_qa({**state, **retry})["formValues"]["passed"] is False


def test_a_clean_master_is_counted_like_any_model_and_not_repaired(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    master = state["master"]
    path = Path(master["path"])
    normal = delivery_audit.audit_delivery(path)
    high = delivery_audit.audit_master_geometry(path)
    assert normal["degenerateTriangles"] == high["degenerateTriangles"]
    assert normal["triangles"] == high["triangles"]
    assert [(r["name"], r["pivot"]) for r in normal["nodes"]] == [(r["name"], r["pivot"]) for r in high["nodes"]]
    assert high["topology"]["metrics"]["triangleBudget"] is None
    with run_context(store) as ctx:
        ctx.node_id = "repair"
        result = ds.repair(state)
        assert result["repaired"]["skipped"]
        assert Path(result["repaired"]["path"]) == path
    assert file_digest(path) == master["sha256"]


def test_local_binding_replays_with_original_surface_order_and_proves_exact_bytes(tmp_path):
    original = _built(tmp_path, {"first": ["286ba1", 0.34, 0.22], "second": ["cccccc", 0.5, 0.2]})
    part = original["built"]["part"]
    source = json.loads(Path(part["constructionPath"]).read_bytes())
    keys = list(source["palette"])
    bindings = {"first": "z"}
    palette = {"second": source["palette"]["second"], "z": ["ff6633", 0.2, 0.8]}
    recipe = {**source, "palette": solid_surfaces.validate_palette(palette),
              "solids": solid_surfaces.rebind_solids(source["solids"], bindings)}
    edited = solid_surfaces.repaint_glb(Path(part["glbPath"]), source, recipe, keys, bindings=bindings)
    path = tmp_path / "local.glb"
    path.write_bytes(edited)
    modified = {**part, "glbPath": str(path), "sha256": file_digest(path), "finishIds": list(palette)}
    assert master_source._replay_bindings(modified, recipe) == ["z", "second"]
    assert path.read_bytes() == edited
    with pytest.raises(Problem):
        master_source._replay_bindings({**modified, "sha256": part["sha256"]}, recipe)
    with pytest.raises(Problem):
        master_source._replay_bindings({**modified, "finishIds": ["second"]}, recipe)


def test_rederive_from_archived_sources_without_worker_files(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    m = state["master"]
    key = m["assetId"]
    assert model_masters.describe(store, key)["available"]
    paths = {name: Path(m[name + "Path"]) for name in ("preview", "recipe", "engineering", "exchange")}
    original = {k: file_digest(p) for k, p in paths.items()}
    assert paths["engineering"].suffix == ".blend"
    assert paths["exchange"].suffix == ".glb"
    bundle = master_source.load_recipe(m, Path(m["path"]))
    assert "geometrySha256" in bundle["recipes"]["part"]
    contents = paths["exchange"].read_bytes()
    assert b"KHR_texture_basisu" not in contents
    for name, (at, length) in bundle["sourceAssets"]["views"].items():
        data = contents[at : at + length]
        assert sha256(data).hexdigest() + ".png" == name
        with Image.open(BytesIO(data)) as img:
            assert img.format == "PNG" and img.width == img.height == 1024
    for key1 in ("glbPath", "constructionPath"):
        Path(state["built"]["part"][key1]).unlink()
    Path(state["assembly"]["glbPath"]).unlink()
    Path(m["path"]).unlink()

    for platform in ("mobile", "pc"):
        x = {
            "inputKind": "model",
            "assetType": "rigid_assembly",
            "sourceAssetId": key,
            "deriveFromMaster": True,
            "platform": platform,
            "name": "Derived",
            "engines": ["generic"],
            "budget": {"category": "medium_prop"},
        }
        with run_context(Store(store.root)) as ctx:
            ctx.node_id = "restore_" + platform
            x.update(ds.arc(x))
            assert x["master"]["recipeSha256"] == m["recipeSha256"]
            x["repaired"] = {"path": x["master"]["path"]}
            from core_daemon.workflow.model3d import plan
            x.update(plan.budget(x))
            assert x["budget"]["source"] == "geometry"
            assert x["budget"]["maxTriangles"] == 2 * sum(x["budget"]["parts"].values())
            ctx.node_id = "derive_" + platform
            x.update(ds.retopo(x))
            assert x["low"]["method"] == "analytic"
            assert x["low"]["triangles"] < x["low"]["sourceTriangles"]
            for key2, step in (("uv", game_surface.low_uv), ("bake", ds.bake), ("paint", game_surface.paint)):
                ctx.node_id = key2 + platform
                x.update(step(x))
            assert len(x["baked"]["prototypes"]) == 1 and len(x["baked"]["parts"]) == 2
            glb = Path(x["baked"]["path"])
            doc = _load_glb(glb)
            assert all(material["normalTexture"]["texCoord"] == 1 for material in doc.gltf["materials"])
            assert stage_quality.check_uvs(glb, platform=platform)["metrics"]["bakeAtlases"][0]["ok"]
            assert not x["baked"]["pendingPaint"]
            assert original == {k: file_digest(p) for k, p in paths.items()}


def test_two_runs_that_take_in_the_same_model_go_on_with_one_project(tmp_path, monkeypatch):
    both = threading.Barrier(2)

    def native(_store, folder, _scene):
        both.wait(20)
        made = folder / "project.blend"
        made.write_bytes(os.urandom(64))  # Blender never writes the same file twice
        return made

    monkeypatch.setattr(engineering, "_run", native)
    store, source = Store(tmp_path / "studio"), tmp_path / "model.glb"
    source.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells({
        "size": [0.5, 0.5, 0.5], "density": 1024, "tileSize": 512, "purpose": "highpoly",
        "palette": (palette := solid_surfaces.validate_palette({"steel": ["#777777", 0.4, 1.0, {}]})),
        "solids": [["box", "steel", 0, 0, 0, 100, 100, 100]]}), palette, tile_size=512))
    with ThreadPoolExecutor(2) as pool:
        one, other = pool.map(lambda _: engineering.imported(store, tmp_path / "master", source), range(2))
    assert one == other and Path(one["engineeringPath"]).stat().st_size == 64
    assert engineering.imported(store, tmp_path / "master", source) == one


def test_invalid_ambiguous_or_overwritten_asset_cannot_be_silently_used(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    m = state["master"]
    root = Path(m["recipePath"]).parent
    raw = Path(m["recipePath"]).read_bytes() + b" "
    master_source._publish(root / (sha256(raw).hexdigest() + ".json"), raw)
    assert not model_masters.describe(store, m["assetId"])["available"]
    assert model_masters._read(root, m["recipeSha256"])[1] == m["recipeSha256"]
    with pytest.raises(Problem):
        model_masters._read(root, "0" * 64)
    resolved = master_source.archive({}, store, Path(m["path"]), m["sha256"], version=m["recipeSha256"])
    assert resolved["recipeSha256"] == m["recipeSha256"]
    immutable = Path(m["engineeringPath"])
    with pytest.raises(Problem):
        master_source._publish(immutable, b"do not replace")
    assert file_digest(immutable) == m["engineeringSha256"]
    immutable.write_bytes(b"damage")
    with pytest.raises(Problem) as exc:
        master_source.check_master(m)
    assert exc.value.code == "MASTER_INTEGRITY"
    with pytest.raises(Problem):
        master_source.source_root(store, "../escape")


def test_edited_revision_keeps_its_exact_master_and_both_exports_reopen(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    master = state["master"]
    source = Path(master["recipePath"])
    alternative = source.read_bytes() + b" "
    later = sha256(alternative).hexdigest()
    master_source._publish(source.with_name(later + ".json"), alternative)
    delivered = worn_glb()
    changed = worn_glb(tint=(0.41, 0.6, 0.75))
    operation = {"kind": "deliver_package", "masterId": master["assetId"], "masterVersion": master["recipeSha256"]}
    version = store.import_bytes(delivered, "one.glb", parent_id=master["assetId"], operation=operation)
    edited = store.import_bytes(changed, "two.glb", parent_id=version["id"], operation={"kind": "edit"})
    store.import_bytes(delivered, "three.glb", parent_id=master["assetId"], operation={**operation, "masterVersion": later})
    store = Store(store.root)
    assert model_masters.lookup(store, version["id"])["version"] == later
    assert model_masters.lookup(store, edited["id"])["version"] == master["recipeSha256"]
    base = "/assets/" + edited["id"]
    with TestClient(create_app(store, "test"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer test"}) as client:
        for route, raw in (("/file?export=1", changed), ("/masters/exchange", Path(master["exchangePath"]).read_bytes())):
            exported = client.get(base + route)
            assert exported.status_code == 200, exported.text
            assert_glb_matches_except_licence(exported.content, raw, "commercial", "perpetual")
            reopened = client.post("/assets?name=again.glb", content=exported.content, headers={"Content-Type": "model/gltf-binary"})
            assert reopened.status_code == 200, reopened.text
            assert client.get("/assets/" + reopened.json()["id"] + "/file").content == exported.content
        source.unlink()
        assert client.get(base + "/masters").status_code == 409
        assert client.get(base + "/masters/exchange").status_code == 409
        assert client.get(base + "/file").content == changed


def test_master_is_not_taken_from_a_replaced_descendant_or_unrelated_delivery(tmp_path, monkeypatch):
    store, state = _build(tmp_path, monkeypatch)
    master = state["master"]["assetId"]
    original = store.import_bytes(sample_glb(), "original.glb")
    store.import_bytes(store.asset_path(master).read_bytes(), "copy.glb", parent_id=original["id"], operation={"kind": "highpoly_master"})
    store.set_aside(master)
    assert any(r["asset"] == master and r["replaced"] for r in store.history(original["id"]))
    assert not model_masters.describe(store, original["id"])["available"]
    mislinked = store.import_bytes(worn_glb(), "branch.glb", parent_id=master,
                                  operation={"kind": "deliver_package", "masterId": original["id"]})
    with pytest.raises(Problem) as exc:
        model_masters.lookup(store, mislinked["id"])
    assert exc.value.code == "MASTER_INTEGRITY"


@pytest.mark.blender
def test_real_blender_archives_layered_structured_finishes(tmp_path, tmp_path_factory):
    finishes = {
        # Transmission and IOR without a volume, with render flags after the seventh entry.
        "pane": ["9fc4d8", 0.08, 0.0, {"layers": [["noise", 3, -2, [0.1, -0.05, 0], 0.1, 0.2, 0.05, 0.1]],
                                       "transmission": [0.8, 1.45]}, 0, 1, 1, {"doubleSided": True}],
        "gel": ["9fc4d8", 0.08, 0.0, {"layers": [["ridge", 2, 5, 0.1, 0.1, 0.2]],
                                      "transmission": [0.6, 1.3], "volume": ["ccddee", 0.5, 0.02]}, 0, 1, 1],
    }
    # Blender opens no path over 259 characters on Windows, and this test's own folder has a long name.
    library = tmp_path_factory.mktemp("lib")
    state = _built(tmp_path, finishes)
    with run_context(Store(library)) as ctx:
        ctx.node_id = "join"
        state.update(assemble.join(state))
        surfaced = tmp_path / "surface.glb"
        stats = finish_layers.write(Path(state["assembly"]["glbPath"]), surfaced, ctx.check_cancelled,
                                    joints=[], profile=finish_layers.PROFILE)
        state["assembly"] = {**state["assembly"], "glbPath": str(surfaced), "surfaceLayers": stats}
        ctx.node_id = "archive"
        state.update(ds.arc(state))
    (blend,) = library.rglob("*.blend")
    found = blender.result(blender.run_source(
        "import bpy, json, sys\n"
        "bpy.ops.wm.open_mainfile(filepath=json.load(open(sys.argv[-1], encoding='utf-8')))\n"
        "print('ASTUDIO_RESULT ' + json.dumps({'objects': len(bpy.data.objects), 'materials': {m.name: {"
        "'profile': m['assetstudio_profile'], 'culling': m.use_backface_culling,"
        " 'labels': [n.label for n in m.node_tree.nodes]} for m in bpy.data.materials if 'assetstudio_profile' in m}}))",
        str(blend), cwd=tmp_path, what="probe"))
    assert found["objects"] == 2 and set(found["materials"]) == set(finishes)
    for name, absorbs in (("pane", False), ("gel", True)):
        material = found["materials"][name]
        assert json.loads(material["profile"]) == solid_surfaces.validate_palette(finishes)[name], name
        assert material["culling"] is absorbs, name
        assert ("Absorption" in material["labels"]) is absorbs, name
