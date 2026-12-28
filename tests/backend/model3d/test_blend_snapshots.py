"""Local native revisions stay tied to the selected, unmodified source assembly."""

import asyncio
import json
from pathlib import Path
from time import perf_counter

import pytest
from _workflow_model3d_helpers import run_context

from core_daemon import blender, finish_layers, model_masters, solid_surfaces
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.model3d import assemble, deliver_steps, engineering, master_source, material_source, module_lods


def _design(folder, *, changed):
    folder.mkdir()
    state = {
        "name": "Assembly", "assetType": "rigid_assembly", "order": ["rim", "panel"], "targetLength": 1.5,
        "inputKind": "concept", "components": {}, "modulePlan": {"titles": {"m": "Module"}}, "built": {},
    }
    for i, cid in enumerate(state["order"]):
        recipe = {
            "size": [0.25] * 3, "density": 1024, "tileSize": 128, "purpose": "highpoly",
            "palette": solid_surfaces.validate_palette({cid: ["c7ad8d" if changed and not i else "4579ab", 0.3, 0.2]}),
            "solids": [["box", cid, 0, 0, 0, 100, 100, 100, {"bevel": 9 if changed and i else 2}]],
        }
        glb, spec = folder / (cid + ".glb"), folder / (cid + ".json")
        glb.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), recipe["palette"], tile_size=128))
        spec.write_text(json.dumps(recipe), encoding="utf8")
        state["built"][cid] = {
            "glbPath": str(glb), "sha256": file_digest(glb),
            "constructionPath": str(spec), "constructionSha256": file_digest(spec),
        }
        state["components"][cid] = {
            "id": cid, "label": cid, "assembly": "m",
            "placements": [{"id": f"{cid}_{j}", "centerYUp": [i, 0.125, j * (0.8 if changed else 0.5)], "sizeYUp": recipe["size"],
                            "rotationYDeg": 0} for j in range(1 if i else 2)],
        }
    return state


def _archive(store, folder, original=None, *, changed=False):
    state = _design(folder, changed=changed)
    with run_context(store) as ctx:
        ctx.node_id = "join_" + folder.name
        state.update(assemble.join(state))
        path = folder / "surface.glb"
        layers = finish_layers.write(Path(state["assembly"]["glbPath"]), path, ctx.check_cancelled,
                                     joints=[], profile=finish_layers.PROFILE)
        state["assembly"].update(glbPath=str(path), surfaceLayers=layers)
        if original:
            refs = {cid: {"componentId": cid, "baseline": part["sha256"]} for cid, part in original["built"].items()}
            state.update(inputKind="edit", sourceAssetId=original["master"]["assetId"],
                         editBaselines={"panel": refs.pop("panel")}, sheets=refs)
        ctx.node_id = "archive_" + folder.name
        start = perf_counter()
        state.update(deliver_steps.arc(state))
        print("Archive", state["inputKind"], perf_counter() - start, state["master"]["engineeringPath"])
    return state


def _small_pages(monkeypatch):
    # Keep the native file test independent of the workstation's texture budget.
    def plan(state, component, recipe, shells):
        return {"texturePages": {material_source.material_key(v): 512 for v in recipe["palette"].values()}}

    monkeypatch.setattr(material_source, "authoring_plan", plan)


def test_native_edit_rejects_mismatched_original_and_changed_project(tmp_path, monkeypatch):
    def native(store, folder, scene):
        path = folder / "source.blend"
        path.write_bytes(b"for resolution only")
        return path

    store = Store(tmp_path / "catalogue")
    _small_pages(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(engineering, "_run", native)
        original = _archive(store, tmp_path / "a")
    edit = {
        "inputKind": "edit", "sourceAssetId": original["master"]["assetId"], "order": original["order"],
        "sheets": {cid: {"componentId": cid, "baseline": part["sha256"]} for cid, part in original["built"].items()},
    }
    design = master_source.load_recipe(original["master"], Path(original["master"]["path"]))
    snapshot = master_source._edit_project(edit, store, design)
    assert snapshot["projectSha256"] == original["master"]["engineeringSha256"]
    assert set(snapshot["reuse"]) == set(original["order"])
    design["components"]["rim"]["placements"][0]["pivotYUp"] = [0.1, 0, 0]
    assert master_source._edit_project(edit, store, design)["reuse"] == ["panel"]
    edit["sheets"]["rim"]["baseline"] = "0" * 64
    with pytest.raises(Problem) as mismatch:
        master_source._edit_project(edit, store, design)
    assert mismatch.value.code == "MASTER_INTEGRITY"
    Path(snapshot["project"]).write_bytes(b"changed")
    monkeypatch.setattr(blender, "run", lambda *args, **kwargs: pytest.fail("tampered source opened"))
    with pytest.raises(Problem) as tamper:
        engineering._run(store, tmp_path, snapshot)
    assert tamper.value.code == "MASTER_INTEGRITY"


@pytest.mark.blender
def test_native_edit_reuses_objects_and_licensed_copy(tmp_path, tmp_path_factory, monkeypatch):
    _small_pages(monkeypatch)
    store = Store(tmp_path_factory.mktemp("lib"))
    original = _archive(store, tmp_path / "a")
    master = original["master"]
    newer = _archive(store, tmp_path / "b", original, changed=True)["master"]
    rebuilt = _archive(Store(tmp_path_factory.mktemp("new")), tmp_path / "c", changed=True)["master"]
    assert newer["sha256"] == rebuilt["sha256"] and newer["exchangeSha256"] == rebuilt["exchangeSha256"]
    assert newer["engineeringSha256"] != master["engineeringSha256"]
    response = model_masters.download(store, newer["assetId"], "engineering")
    try:
        result = blender.result(blender.run_source("""
import bpy, json, sys
bpy.ops.wm.open_mainfile(filepath=json.load(open(sys.argv[-1], encoding="utf8")), use_scripts=False)
scene = bpy.context.scene
instances = {o["assetstudio_instance"]: o for o in scene.objects}
mesh = instances["rim_0"].data
print("ASTUDIO_RESULT " + json.dumps({
    "master": scene["assetstudio_master"], "snapshot": json.loads(scene["assetstudio_snapshot"]),
    "granted": "assetstudio_licence" in scene, "count": len(instances),
    "linked": instances["rim_1"].data == mesh, "moved": instances["rim_1"].matrix_world.translation.y,
    "tint": [name in mesh.attributes for name in ("as_tint_0", "as_tint_1")],
    "color": json.loads(mesh.materials[0]["assetstudio_profile"])[0],
    "editable": all(o.modifiers[0].node_group and "as_operation" in o.data.attributes for o in instances.values()),
    "packed": all(n.image.packed_file for o in instances.values() for n in o.data.materials[0].node_tree.nodes
                  if n.type == "TEX_IMAGE"),
}))
""", str(response.path), cwd=tmp_path, what="snapshot probe"))
    finally:
        asyncio.run(response.background())
    assert result["master"] == newer["sha256"] and result["granted"]
    report = result["snapshot"]
    assert report["projectSha256"] == master["engineeringSha256"] and report["master"] == master["sha256"]
    assert [row["prototype"] for row in report["retainedMeshes"]] == ["rim"]
    assert result["count"] == 3 and result["linked"] and result["editable"] and result["packed"]
    assert result["moved"] == pytest.approx(-0.8)
    assert all(result["tint"]) and result["color"] == "c7ad8d"
    master_source.check_master(master)
    master_source.check_master(newer)
