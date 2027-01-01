"""The delivery steps of the 3D workflow (`deliver_steps.py`) on small real GLBs. Only Blender and the engine editors are fakes."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core_daemon import collider_decomp, deliver, delivery_audit, geometry_repair, material_process, stage_quality, texture_sets
from core_daemon import publish as publish_mod
from core_daemon.blender import BlenderError, Crashed, NotInstalled, TimedOut
from core_daemon.motion_edit import _dump_glb, _load_glb
from core_daemon.store import Problem, ProductionError, Store, file_digest
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import deliver_steps as ds
from core_daemon.workflow.model3d import module_lods
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import Cancelled

from _workflow_model3d_helpers import even_light, run_context, same_after_export
from stage_quality_helpers import box_part, make_checker_png, write_glb_parts
from workflow_fixture import finish


@pytest.fixture
def ctx(tmp_path):
    with run_context(Store(tmp_path / "store")) as ctx:
        yield ctx


def budget(triangles: int = 3000, category: str = "small_prop", platform: str = "pc") -> dict:
    return {"category": category, "platform": platform, "maxTriangles": triangles}


def box(path: Path, size=(0.8, 0.8, 0.8), *, subdiv: int = 1, name: str = "Crate", texture: int = 256, **node) -> Path:
    """A closed textured box that stands on the ground."""
    part = box_part(name, size, (0.0, size[1] / 2, 0.0), subdiv=subdiv, material=0, **node)
    return write_glb_parts(path, [part], images_png=[make_checker_png(texture, 8)])


def solid(*rgb: int) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (64, 64), rgb).save(data, format="PNG")
    return data.getvalue()


def chest(path: Path) -> Path:
    """A steel base with a thin antenna beside it, and a lid of ice on a hinge at the back that opens without touching."""
    steel = {"name": "Steel", "normalTexture": {"index": 1}, "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}, "metallicFactor": 0.7, "roughnessFactor": 0.35}}
    ice = {"name": "Ice", "alphaMode": "BLEND", "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.9}},
           "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "baseColorFactor": [0.8, 0.95, 1.0, 0.5],
                                    "metallicFactor": 0.0, "roughnessFactor": 0.1}}
    return write_glb_parts(path, [
        box_part("Base", (0.8, 0.5, 0.6), (0.0, 0.25, 0.0), subdiv=2, material=0),
        box_part("Lid", (0.78, 0.12, 0.58), (0.0, 0.06, 0.31), material=1, translation=[0.0, 0.52, -0.30]),
        box_part("Antenna", (0.02, 0.45, 0.02), (0.43, 0.225, 0.0), material=0),
    ], materials=[steel, ice], images_png=[make_checker_png(128, 8), solid(128, 210, 255), solid(255, 80, 190), solid(160, 220, 250)])


HINGE = {"type": "hinge", "parent": "Base", "axis": "X", "origin": [0.0, 0.52, -0.30], "range": [-90.0, 0.0]}


# ---------------------------------------------------------------- arc


@pytest.mark.blender
def test_the_master_is_archived_once_even_across_a_crash(ctx, tmp_path):
    source = box(tmp_path / "assembled.glb")
    digest = file_digest(source)
    state = {"name": "HeroCrate", "assetType": "rigid_assembly", "bestAssembly": {"glbPath": str(source)}}
    master = ds.arc(state)["master"]
    assert (master["version"], master["sha256"], master["assetId"]) == (1, digest, f"glb-{digest}")
    assert Path(master["path"]) != source and file_digest(Path(master["path"])) == file_digest(source) == digest
    stored = ctx.store.asset(master["assetId"])
    assert stored["sha256"] == digest and "v1" in stored["tags"] and stored["workflowIntermediate"] is True
    ctx.records = SimpleNamespace(once_done=lambda run_id, key, value: ctx.done.__setitem__(key, value))
    for unsure in (set(), {f"arc:{digest}"}):  # a repeated step, and a crash between the import and the note about it
        ctx.unsure = unsure
        if unsure:
            ctx.done.clear()
        assert ds.arc(state)["master"]["assetId"] == master["assetId"]
        assert ctx.store.list_assets() == [] and len(ctx.store.history(master["assetId"])) == 1
        assert f"arc:{digest}" in ctx.done


# ---------------------------------------------------------------- repair


def test_repair_leaves_a_clean_model_alone(ctx, tmp_path):
    clean = box(tmp_path / "clean.glb")
    repaired = ds.repair({"master": {"path": str(clean), "assetId": "glb-x"}})["repaired"]
    assert repaired["repaired"] is False and repaired["skipped"] is True and Path(repaired["path"]) == clean
    assert not (ctx.store.root / "runs").exists() and ctx.doubts == []


def test_repair_fixes_scale_and_duplicate_faces_in_a_copy(ctx, tmp_path):
    part = box_part("Crate", (0.5, 0.5, 0.5), (0.0, 0.25, 0.0), scale=[2.0, 2.0, 2.0])
    part["faces"] = np.vstack([part["faces"], part["faces"][:1]])
    broken = write_glb_parts(tmp_path / "broken.glb", [part])
    digest, before = file_digest(broken), delivery_audit.audit_delivery(broken)
    assert before["scalePivots"]["metrics"]["nonUnitNodes"] and before["topology"]["metrics"]["duplicateFaces"] == 1
    repaired = ds.repair({"master": {"path": str(broken), "assetId": "glb-bad"}})["repaired"]
    assert repaired["repaired"] is True and repaired["skipped"] is False
    after = delivery_audit.audit_delivery(Path(repaired["path"]))
    assert not after["scalePivots"]["metrics"]["nonUnitNodes"] and after["topology"]["metrics"]["duplicateFaces"] == 0
    assert [n["name"] for n in after["nodes"]] == [n["name"] for n in before["nodes"]]
    assert file_digest(broken) == digest and ctx.doubts == []


def test_a_repair_that_moves_a_pivot_or_renames_a_part_is_taken_back(ctx, tmp_path, monkeypatch):
    scaled = box(tmp_path / "scaled.glb", name="Chest", scale=[2.0, 2.0, 2.0])
    digest = file_digest(scaled)

    def renames(src, dst):
        box(dst, name="Other", translation=[0.5, 0.0, 0.0])
        return {"repaired": True, "path": str(dst), "repairs": [{"kind": "scale"}], "notices": []}

    monkeypatch.setattr(geometry_repair, "repair_glb_geometry", renames)
    repaired = ds.repair({"master": {"path": str(scaled), "assetId": "glb-s"}})["repaired"]
    assert repaired["repaired"] is False and repaired["reverted"] is True
    assert Path(repaired["path"]) != scaled and file_digest(Path(repaired["path"])) == file_digest(scaled) == digest
    assert len(ctx.doubts) == 1


# ---------------------------------------------------------------- retopo


@pytest.fixture
def blender(monkeypatch):
    """`blender.run(source, target)` stands in for the retopology; `blender.calls` are the settings it was given."""
    fake = SimpleNamespace(calls=[], run=shutil.copyfile)

    def refine(script, args, **kwargs):
        assert script.name == "blender_refine.py"
        fake.calls.append(json.loads(args[2]))
        fake.run(Path(args[0]), Path(args[1]))

    monkeypatch.setattr("core_daemon.blender.run", refine)
    return fake


def fails(error: Exception):
    def run(*args, **kwargs):
        raise error

    return run


def test_retopo_leaves_a_model_of_quads_within_the_budget_alone(ctx, tmp_path, blender):
    crate = box(tmp_path / "box.glb")
    low = ds.retopo({"repaired": {"path": str(crate), "repaired": False}, "budget": budget()})["low"]
    assert low["retopo"] is False and low["path"] == str(crate) and blender.calls == []
    assert low["triangles"] == 12 and low["quadRatio"] >= 0.99


def test_retopo_stops_at_once_without_blender(ctx, tmp_path, blender):
    blender.run = fails(NotInstalled("no Blender here"))
    with pytest.raises(Problem, match="no Blender here"):
        ds.retopo({"assetType": "rigid_assembly", "repaired": {"path": str(box(tmp_path / "dense.glb", subdiv=14))}, "budget": budget(1600)})
    assert len(blender.calls) == 1


@pytest.mark.parametrize("run, limit, flag, then", [
    pytest.param(fails(TimedOut("solve failed")), 1600, "timedOut", "approve", id="timeout"),
    pytest.param(fails(BlenderError("solve failed", code="quad_solve_failed")), 1600, "solverFailed", "approve", id="solver-failed"),
    pytest.param(shutil.copyfile, 1600, None, "revise", id="too-many-triangles"),
    pytest.param(shutil.copyfile, 150, None, "approve", id="too-many-at-the-smallest-target"),
])
def test_a_failed_retopology_keeps_the_source_and_never_repeats_a_target(ctx, tmp_path, blender, run, limit, flag, then):
    dense = box(tmp_path / "dense.glb", subdiv=14)
    blender.run = run
    state = {"assetType": "rigid_assembly", "repaired": {"path": str(dense)}, "budget": budget(limit)}
    low = ds.retopo(state)["low"]
    assert low["rejected"] and not low["retopo"] and low["path"] == str(dense) and len(ctx.doubts) == 1
    targets = [call["targetFaces"] for call in blender.calls]
    assert targets[0] <= max(500, limit // 2) and targets == sorted(set(targets), reverse=True)
    if flag:
        assert len(targets) == 1 and low["attempts"][0][flag]
    else:
        assert low["attempts"][0]["error"] == "triangle_budget"
    # The check goes back only while another target is left to try.
    fault = {"check": "topology", "what": "triangle_budget", "fix": "retopo"}
    decision = ds.judge_qa({**state, "low": low, "qa": {"passed": False, "faults": [fault]}})
    assert decision["action"] == then
    if then == "approve":
        assert decision["formValues"]["passed"] is False


def test_a_retopology_that_ended_in_a_crash_tells_nothing_about_the_model(ctx, tmp_path, blender):
    state = {"assetType": "rigid_assembly", "repaired": {"path": str(box(tmp_path / "dense.glb", subdiv=14))}, "budget": budget(1600)}
    crash = fails(Crashed("access violation"))
    blender.run = lambda *args: (shutil.copyfile if len(blender.calls) == 1 else crash)(*args)
    with pytest.raises(Problem, match="access violation"):
        ds.retopo(state)
    assert len(blender.calls) > 1 and ctx.doubts == []


def test_a_retopology_that_changes_the_silhouette_is_rejected(ctx, tmp_path, blender):
    corners = np.array([[0, 0, 0.5], [0.433, 0, -0.25], [-0.433, 0, -0.25], [0, 0.8, 0]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.uint32)
    triangles = write_glb_parts(tmp_path / "tet.glb", [{"name": "Tet", "positions": corners, "faces": faces}])
    blender.run = lambda source, target: box(target, name="Tet")
    low = ds.retopo({"repaired": {"path": str(triangles)}, "budget": budget()})["low"]
    assert blender.calls, "a model without quads is remeshed even within the budget"
    assert low["retopo"] is False and low["rejected"] is True and low["path"] == str(triangles)
    assert low["attempts"][0]["silhouetteIoUPct"]["front"] < 92


def test_each_round_of_the_check_tightens_the_next_retopology(ctx, tmp_path, blender):
    dense = box(tmp_path / "dense.glb", subdiv=14)
    digest = file_digest(dense)
    blender.run = lambda source, target: box(target, subdiv=2)
    over = {"check": "topology", "part": "Crate", "what": "triangle_budget: 900 > 800", "fix": "retopo"}
    open_ = {"check": "topology", "part": "Crate", "what": "non_manifold_edges: 2 edges", "fix": "retopo"}
    lows = [ds.retopo({"repaired": {"path": str(dense)}, "budget": budget(1600), "qaRound": number,
                       "qa": {"passed": False, "faults": faults}})["low"] for number, faults in enumerate(([], [over], [over, open_]))]
    assert all(low["retopo"] for low in lows) and file_digest(dense) == digest
    first, second, third = blender.calls
    assert first["op"] == "quad_retopo" and first["bakeMaps"] is False
    assert first["targetFaces"] > second["targetFaces"] > third["targetFaces"]
    assert [call["preserveSharp"] for call in blender.calls] == [True, True, False]
    assert lows[1]["usedFaults"] == [over] and any("tighten_budget" in a for a in lows[1]["adjustments"])
    assert "relax_preserve_sharp" in lows[2]["adjustments"]


# ---------------------------------------------------------------- bake


@pytest.mark.parametrize("category, platform, reduced, size", [
    ("medium_prop", "pc", False, 2048),
    ("medium_prop", "pc", True, 2048),
    ("small_prop", "mobile", True, 512),
])
def test_only_a_reduced_mesh_is_baked_at_the_size_its_budget_allows(ctx, tmp_path, monkeypatch, category, platform, reduced, size):
    high, low = box(tmp_path / "high.glb", (2.0, 1.0, 1.0), subdiv=6), box(tmp_path / "low.glb", (2.0, 1.0, 1.0))
    calls = []

    def bake(high_path, low_path, target, resolution, work_dir, **kwargs):
        calls.append((high_path, low_path, resolution))
        shutil.copyfile(low_path, target)
        return {"ok": True, "resolution": resolution, "parts": []}

    monkeypatch.setattr(ds, "_run_blender_high_to_low_bake", bake)
    model = low if reduced else high
    baked = ds.bake({"repaired": {"path": str(high)}, "low": {"path": str(model), "retopo": reduced},
                     "budget": budget(category=category, platform=platform)})["baked"]
    assert baked["baked"] is reduced and baked["skipped"] is not reduced and baked["resolution"] == size
    assert calls == ([(high, low, size)] if reduced else [])
    assert (baked["path"] == str(high)) is not reduced


def test_bake_never_matches_parts_by_position(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "_run_blender_high_to_low_bake", lambda *a, **k: pytest.fail("bad mesh pair"))
    with pytest.raises(ValueError, match="Window"):
        ds.bake({"budget": budget(), "master": {"path": str(box(tmp_path / "high.glb", name="Frame"))},
                 "low": {"path": str(box(tmp_path / "low.glb", name="Window")), "retopo": True}})


# ---------------------------------------------------------------- lod


def test_lod_checks_the_master_after_generation_even_without_colliders(ctx, tmp_path, monkeypatch):
    master = box(tmp_path / "master.glb")
    state = {"master": {"path": str(master), "sha256": file_digest(master)},
             "baked": {"path": str(box(tmp_path / "baked.glb"))},
             "budget": {**budget(), "includeColliders": False}}

    def changed(*args):
        master.write_bytes(b"changed during LOD generation")
        return {"lods": {}}

    monkeypatch.setattr(ds, "_lod_levels", changed)
    with pytest.raises(Problem) as exc:
        ds.lod(state)
    assert exc.value.code == "MASTER_INTEGRITY"
    assert master.read_bytes() == b"changed during LOD generation"


def test_the_far_lod_drops_thin_parts_and_every_lod_keeps_transparent_materials_apart(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(collider_decomp, "build_model_colliders", lambda parts: pytest.fail("the next step makes the colliders"))
    source = chest(tmp_path / "chest.glb")
    digest = file_digest(source)
    lods = ds.lod({"baked": {"path": str(source), "baked": False}, "budget": budget(), "components": {
        "base": {"thin": False, "placements": [{"id": "Base"}]}, "antenna": {"thin": True, "placements": [{"id": "Antenna"}]}}})["lods"]
    steel, ice = {"Base": ["Steel"], "Antenna": ["Steel"]}, {"Lid": ["Ice"]}
    found = []
    for path in lods["paths"]:
        gltf = _load_glb(Path(path)).gltf
        found.append({n["name"]: [gltf["materials"][p["material"]]["name"] for p in gltf["meshes"][n["mesh"]]["primitives"]]
                      for n in gltf["nodes"] if "mesh" in n})
    assert found == [steel | ice, steel | ice, {"Base": ["Steel"]} | ice]
    assert lods["droppedThinNodes"] == ["Antenna"]
    levels = [Path(p) for p in lods["paths"]]
    inventory = ds.game_bundle.bind_render_nodes(levels, {"colliders": []}, omitted_at_distance=lods["droppedThinNodes"])
    refs = {item["name"]: item["lodNodes"] for item in inventory["renderNodes"]}
    assert refs["Antenna"][2] is None and all(i is not None for i in refs["Base"] + refs["Lid"])
    with pytest.raises(ValueError, match="inventory"):
        ds.game_bundle.bind_render_nodes(levels, {"colliders": []})
    assert lods["transparentSeparated"] is True and lods["transparentMaterials"] == ["Ice"]
    counts = [level["triangles"] for level in lods["levels"]]
    assert counts[0] >= counts[1] >= counts[2] > 0 and file_digest(source) == digest


def test_levels_that_cannot_be_rebuilt_from_the_recipe_stop_instead_of_being_decimated(ctx, tmp_path, monkeypatch):
    state = {"assetType": "rigid_assembly", "budget": budget(), "modulePlan": {"titles": {}},
             "baked": {"path": str(box(tmp_path / "box.glb", subdiv=4))}}

    def broken(*args):
        raise ValueError("missing LOD prototype")

    monkeypatch.setattr(module_lods, "build", broken)
    with pytest.raises(Problem, match="missing LOD prototype") as error:
        ds.lod(state)
    assert error.value.code == "WORKFLOW_LOD_FAILED"
    # A model that was not built from recipes has none to rebuild from: reducing its mesh is the way by design.
    monkeypatch.setattr(module_lods, "build", lambda *args: None)
    assert len(ds.lod(state)["lods"]["paths"]) == 3


def test_materials_that_share_an_albedo_stay_apart_and_lost_transmission_is_reported(tmp_path):
    high = chest(tmp_path / "high.glb")
    doc = _load_glb(high)
    steel, ice = doc.gltf["materials"]
    del ice["extensions"], ice["alphaMode"]
    ice["pbrMetallicRoughness"] = dict(steel["pbrMetallicRoughness"])
    low = tmp_path / "low.glb"
    low.write_bytes(_dump_glb(doc))
    raw, _ = texture_sets.of_glb(low, tmp_path / "textures", "model")
    assert ["normal" in entry["files"] for entry in raw["sets"]] == [True, False]
    report = ds._inspect_transparent_separation(high, [low])
    assert not report["separated"] and any("Lid" in issue and "transmission" in issue for issue in report["issues"])


# ---------------------------------------------------------------- the files of the LODs between the steps


@pytest.fixture
def with_lods(ctx, tmp_path):
    model = box(tmp_path / "box.glb", subdiv=2)
    state = {"name": "crate", "assetType": "rigid_assembly", "budget": {**budget(), "texMax": 512},
             "baked": {"path": str(model), "sha256": file_digest(model), "pendingPaint": False}}
    return {**state, **ds.lod(state)}


def spoil(path) -> Path:
    path = Path(path)
    path.write_bytes(b"\x00" * path.stat().st_size)
    return path


def refused(step, state, code: str) -> None:
    with pytest.raises(Problem) as error:
        step(state)
    assert error.value.code == code


def test_a_damaged_lod_comes_back_from_its_verified_copy_or_stops_the_delivery(with_lods):
    lods = with_lods["lods"]
    digests = [level["sha256"] for level in lods["levels"]]
    far = spoil(lods["paths"][2])
    restored = ds.collider(with_lods)["lods"]
    assert restored["recoveredLevels"] == [2] and [level["sha256"] for level in restored["levels"]] == digests
    spoil(far.parent / "_base" / far.name)
    refused(ds.pack, with_lods, "LOD_INTEGRITY")
    # The model that was inspected is not the one that would be packed.
    checked = {"modelSha256": digests[0], "lodSha256": [*digests[:2], "0" * 64]}
    refused(ds.pack, {**with_lods, "lods": restored, "qa": checked}, "LOD_INTEGRITY")
    Path(restored["paths"][1]).unlink()
    refused(ds.pack, {**with_lods, "lods": restored}, "INCOMPLETE_LOD_CHAIN")


def test_an_old_checkpoint_gets_lod0_back_from_the_bake(with_lods):
    state = {**with_lods, "low": {"method": "analytic"}, "components": {"body": {"placements": []}}}
    old, baked = state["lods"], state["baked"]
    for level in old["levels"]:
        del level["sha256"]  # the older format only kept the digest of the bake
    broken = spoil(old["lod0Path"])
    (broken.parent / "_base" / broken.name).unlink()
    damage = file_digest(broken)
    restored = ds.collider(state)["lods"]
    assert restored["recoveredLevels"] == [0] and restored["levels"][0]["sha256"] == baked["sha256"]
    assert restored["dir"] != old["dir"] and restored["lod0Path"] == restored["paths"][0]
    assert all(level["path"] == path and file_digest(Path(path)) == level["sha256"]
               for path, level in zip(restored["paths"], restored["levels"], strict=True))
    assert file_digest(broken) == damage and file_digest(Path(baked["path"])) == baked["sha256"] and "sha256" not in old["levels"][0]
    spoil(baked["path"])
    for step in (ds.qa, ds.lod):
        refused(step, state, "LOD_INTEGRITY")


# ---------------------------------------------------------------- collider


def test_colliders_come_from_the_decomposition_or_stop_the_delivery_with_the_reason(ctx, tmp_path, monkeypatch):
    source = chest(tmp_path / "chest.glb")
    state = {"lods": {"lod0Path": str(source), "paths": [str(source)]}}
    exact = ds.collider(state)["colliders"]
    assert exact["pieceCount"] >= 3 and exact["quality"]["passed"] is True and ctx.doubts == []
    written = Path(exact["path"])
    assert json.loads(written.read_text(encoding="utf-8"))["colliders"] == exact["colliders"]

    def boom(parts):
        raise RuntimeError("qhull simplex failure")

    monkeypatch.setattr(collider_decomp, "build_model_colliders", boom)
    with pytest.raises(Problem, match="qhull simplex failure") as error:
        ds.collider(state)
    assert error.value.code == "WORKFLOW_COLLIDER_FAILED"
    assert ctx.doubts == [] and list(ctx.store.root.rglob("colliders.json")) == [written]


# ---------------------------------------------------------------- qa


def lost_in_export(*args, **kwargs) -> list[dict]:
    rows = same_after_export(*args, **kwargs)
    rows[0]["reimported"].update(triangles=rows[0]["expected"]["triangles"] // 2, names=["Other"])
    return rows


def seam_in_light(glb, folder, **kwargs) -> dict:
    return {"passed": False, "failures": ["uv seam visible under raking light"], "untexturedParts": ["Crate"]}


def no_blender(glb, folder, **kwargs) -> dict:
    raise NotInstalled("Blender executable not installed")


def too_large(glb, folder, **kwargs) -> dict:
    raise ValueError("more than two million triangles")


@pytest.fixture
def checkable(ctx, monkeypatch):
    """A model with its LODs and colliders; the two checks that need Blender find nothing."""
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", same_after_export)
    monkeypatch.setattr(material_process, "run_light_check", even_light)

    def state(model: Path, limit: int = 3000) -> dict:
        state = {"name": "Crate", "assetType": "rigid_assembly", "engines": ["unity"], "budget": budget(limit), "baked": {"path": str(model)},
                 "master": {"path": str(model)}}  # archived before the delivery begins
        state |= ds.lod(state)
        return state | ds.collider(state)

    return state


@pytest.mark.parametrize("probe, light, hit_ratio, faults, not_run", [
    pytest.param(same_after_export, even_light, 1.0, [], [], id="clean"),
    # A neutral normal map hides rays that missed the detailed model, so the projection is checked on its own.
    pytest.param(same_after_export, even_light, 0.7, ["Crate"], [], id="bake-missed-the-surface"),
    pytest.param(lost_in_export, even_light, 1.0, ["counts_preserved", "names_preserved"], [], id="lost-in-export"),
    pytest.param(same_after_export, seam_in_light, 1.0, ["uv seam"], [], id="visible-seam"),
    pytest.param(same_after_export, no_blender, 1.0, [], ["light_check"], id="not-possible-on-this-computer"),
    pytest.param(same_after_export, too_large, 1.0, [], ["light_check"], id="not-possible-with-this-model"),
])
def test_qa_passes_only_when_every_check_ran_and_found_nothing(
    checkable, tmp_path, monkeypatch, probe, light, hit_ratio, faults, not_run
):
    crate = box(tmp_path / "crate.glb", (0.3, 0.3, 0.3), subdiv=2, texture=1024)
    state = checkable(crate)
    quality = {"errorPixelRatio": 0, "activeUVPixels": 500, "projectionHitRatio": hit_ratio}
    state["baked"].update(baked=True, parts=[{"name": "Crate", "bakeQuality": quality}])
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", probe)
    monkeypatch.setattr(material_process, "run_light_check", light)
    state |= ds.qa(state)
    qa, decision = state["qa"], ds.judge_qa(state)
    assert qa["passed"] is (not faults and not not_run)
    found = [" ".join((f["check"], f["part"], f["what"])) for f in qa["faults"]]
    assert bool(found) is bool(faults) and all(any(word in text for text in found) for word in faults), found
    assert [item["check"] for item in qa["notRun"]] == not_run
    assert all(qa["checks"][name]["status"] == "not_run" for name in not_run)
    # Nothing here is repaired by another mesh, so the run goes on, and says so when the model did not pass.
    assert decision["action"] == "approve" and ds.route_qa(state) is None
    assert not any(option["action"] == "revise" for option in ds.review_qa(state)["options"])
    if not qa["passed"]:
        assert decision["formValues"]["passed"] is False
        assert len(decision["formValues"]["doubts"]) == len(qa["faults"]) + len(qa["notRun"])


@pytest.mark.parametrize("module, name, failure", [
    pytest.param(material_process, "run_light_check", Crashed("Blender ended unexpectedly"), id="crash"),
    pytest.param(ds, "_run_export_roundtrip_probe", TimedOut("too slow"), id="time-limit"),
    pytest.param(material_process, "run_light_check", BlenderError("no file was written"), id="no-result"),
    pytest.param(delivery_audit, "inspect_surfaces", MemoryError(), id="memory"),
    pytest.param(stage_quality, "check_uvs", KeyError("uv"), id="bug"),
    pytest.param(stage_quality, "check_topology", OSError("disk"), id="disk"),
])
def test_a_check_that_failed_to_run_stops_the_step_and_the_next_try_makes_it(checkable, ctx, tmp_path, monkeypatch, module, name, failure):
    state = checkable(box(tmp_path / "crate.glb", (0.3, 0.3, 0.3), subdiv=2, texture=1024))
    with monkeypatch.context() as broken:
        broken.setattr(module, name, fails(failure))
        with pytest.raises(type(failure)):
            ds.qa(state)
        assert ctx.doubts == []
    assert ds.qa(state)["qa"]["passed"] is True


def test_an_early_look_that_failed_leaves_no_verdict_for_the_real_check(ctx, tmp_path, monkeypatch):
    state = {"budget": budget(), "baked": {"path": str(box(tmp_path / "crate.glb"))}}
    monkeypatch.setattr(ds.delivery_checks, "levels", fails(OSError("disk")))
    monkeypatch.setattr(ds.delivery_checks, "collision", fails(MemoryError()))
    state |= ds.lod(state)
    assert state["lods"]["lodQuality"] is None and ds.collider(state)["colliders"]["quality"] is None


def test_qa_sends_mesh_faults_back_twice_and_then_goes_on_with_doubts(ctx, checkable, tmp_path):
    # No LOD can take a triangle from a plain box, so twenty of them stay above the budget.
    parts = [box_part(f"Block_{i}", (0.1, 0.1, 0.1), (0.0, 0.05, 0.0), translation=[i * 0.14, 0.0, 0.0], material=0) for i in range(20)]
    parts[0]["scale"] = [2.0, 2.0, 2.0]
    state = checkable(write_glb_parts(tmp_path / "heavy.glb", parts, images_png=[make_checker_png(512, 8)]), limit=150)
    state |= ds.qa(state) | {"history": []}
    faults = state["qa"]["faults"]
    assert state["qa"]["passed"] is False and all(set(f) == {"check", "part", "what", "fix"} for f in faults)
    assert {("topology", "retopo"), ("scale_pivots", "none")} <= {(f["check"], f["fix"]) for f in faults}
    assert any(option["action"] == "revise" for option in ds.review_qa(state)["options"])
    for number in (1, 2):
        decision = ds.judge_qa(state)
        state |= ds.apply_qa(state, decision)
        assert decision["action"] == "revise" and state["qaRound"] == number and ds.route_qa(state) == "retopo"
    ctx.doubts.clear()
    decision = ds.judge_qa(state)
    state |= ds.apply_qa(state, decision)
    assert decision["action"] == "approve" and state["passed"] is False and ds.route_qa(state) is None
    assert len(ctx.doubts) == len(faults) + len(state["qa"]["notRun"]) and {d["tried"] for d in ctx.doubts} == {2}


def test_roundtrip_probe_stages_its_script_and_rejects_a_partial_reply(tmp_path, monkeypatch):
    model = box(tmp_path / "crate.glb")
    status, stages = "ok", []

    def probe(source, config, *, cwd, what, writes, **kwargs):
        compile(source, "probe", "exec")
        stage, pairs = Path(config["work"]), config["pairs"]
        assert writes == [Path(config["out"])] and Path(config["source"]).parent == cwd
        assert pairs == [["unity", "fbx"], ["godot", "glb"]] and stage == cwd and stage.parent == output.resolve()
        stages.append(stage)
        (stage / "base.blend").write_bytes(b"scratch")
        for engine, fmt in pairs:
            (stage / f"{engine}_{fmt}").mkdir()
            (stage / f"{engine}_{fmt}" / f"lod0.{fmt}").write_bytes(fmt.encode())
        rows = [{"engine": engine, "format": fmt, "reimported": {"notices": [["fbx-no-ao", {"names": "Paint"}]] if fmt == "fbx" else []}} for engine, fmt in pairs]
        if status == "timeout":
            raise TimedOut(what)
        if status == "missing":
            raise BlenderError(what)  # as `blender.run` answers when a file of `writes` is not there
        Path(config["out"]).write_text(json.dumps({"ok": True, "rows": rows[:1] if status == "partial" else rows}))
        return ""

    monkeypatch.setattr("core_daemon.blender.run_source", probe)
    output = tmp_path / "fresh" / "roundtrip"
    unity, godot = ds._run_export_roundtrip_probe(model, output, ["unity", "godot"])
    assert "Paint。" in unity["reimported"]["notices"][0] and godot["reimported"]["notices"] == [], "what Blender names is said in words"
    assert (output / "roundtrip_probe.json").is_file() and not list(output.rglob("*.glb"))
    for status in ("partial", "timeout", "missing"):
        with pytest.raises(ProductionError):  # the reply of the earlier, good run is still there
            ds._run_export_roundtrip_probe(model, output, ["unity", "godot"])
    assert not any(stage.exists() for stage in stages)
    assert (output / "probe_work" / "unity_fbx" / "lod0.fbx").read_bytes() == b"fbx"


# ---------------------------------------------------------------- pack


def test_every_instance_of_a_moving_part_gets_its_own_parent_and_origin():
    joint = {"type": "hinge", "axis": "X", "origin": [1, 0, 0], "parent": "base", "range": [0, 85]}
    state = {
        "components": {"arm": {"joint": joint}},
        "assembly": {"owners": {"arm1": "arm", "arm2": "arm", "base1": "base", "base2": "base"}},
        "interfaces": {"joints": {"joints": [
            {"name": "arm2", "type": "hinge", "origin": [7, 2, 0], "parent": "base2", "range": [0, 32]}]}},
    }
    joints = ds._collect_declared_joints(state)
    # The narrower range measured on one instance is a collision to report, not a new declaration.
    assert joints["arm2"] == {**joint, "origin": [7, 2, 0], "parent": "base2"} and joints["arm1"]["origin"] == [1, 0, 0]


def test_pack_caps_each_atlas_at_source_resolution(tmp_path):
    sets = [{"sourceResolution": n, "files": {}} for n in (32, 256)]
    packed = deliver.pack_engine_textures({"sets": sets}, 128, tmp_path, ["generic"])["generic"]["sets"]
    for entry, size in zip(packed, (32, 128), strict=True):
        with Image.open(entry["files"]["albedo"]) as image:
            assert entry["resolution"] == size and image.size == (size, size)


def test_requested_physics_overlaps_inspection_and_resumes_only_for_its_actual_lod(ctx, with_lods, monkeypatch):
    import threading
    from core_daemon.workflow import runtime

    monkeypatch.setattr(runtime, "available_memory_gb", lambda: 10.0)
    monkeypatch.setattr(material_process, "run_light_check", even_light)
    actual = collider_decomp.build_model_colliders
    rendezvous = threading.Barrier(2, timeout=10)
    generated = []

    def geometry(*args, **kwargs):
        generated.append(True)
        rendezvous.wait()
        return actual(*args, **kwargs)

    def probe(*args, **kwargs):
        rendezvous.wait()
        return same_after_export(*args, **kwargs)

    monkeypatch.setattr(collider_decomp, "build_model_colliders", geometry)
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", probe)
    state = {**with_lods, "budget": {**with_lods["budget"], "includeColliders": True}}
    state.update(ds.collider(state))
    assert state["colliders"]["pending"] and ds.review_collider(state) is None
    with pytest.raises(Problem):
        ds.pack(state)
    with pytest.raises(Problem):
        ds.qa({**state, "colliders": {**state["colliders"], "modelSha256": "changed"}})
    result = ds.qa(state)
    assert result["qa"]["checks"]["collision"]["status"] == "passed"
    assert result["colliders"]["pieceCount"] and not result["colliders"].get("pending")
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", same_after_export)
    assert ds.qa(state)["colliders"] == result["colliders"]
    assert len(generated) == 1
    spoil(result["colliders"]["path"])
    with pytest.raises(Problem):
        ds.qa(state)


def test_physics_opt_out_keeps_visual_nodes_and_other_checks(ctx, tmp_path, monkeypatch):
    from zipfile import ZipFile

    model = box(tmp_path / "visual.glb", (0.3, 0.3, 0.3), subdiv=2, texture=1024)
    quality = {"errorPixelRatio": 0, "activeUVPixels": 500, "projectionHitRatio": 1.0}
    state = {
        "name": "Study", "assetType": "rigid_assembly", "engines": ["godot"],
        "budget": {**budget(), "includeColliders": False}, "master": {"path": str(model)},
        "baked": {"path": str(model), "baked": True, "parts": [{"name": "Crate", "bakeQuality": quality}]},
    }
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", same_after_export)
    monkeypatch.setattr(material_process, "run_light_check", even_light)
    monkeypatch.setattr(collider_decomp, "build_model_colliders", lambda *_: pytest.fail("unrequested hulls"))
    monkeypatch.setattr(ds.delivery_checks, "collision", lambda *_: pytest.fail("unrequested collision audit"))
    state |= ds.lod(state)
    state |= ds.collider(state)
    assert state["colliders"] == {"requested": False} and ds.review_collider(state) is None
    state |= ds.qa(state)
    checks = state["qa"]["checks"]
    assert checks["collision"]["status"] == "not_requested" and checks["lod"]["status"] == "passed"
    assert not state["qa"]["notRun"] and state["qa"]["passed"]
    package = ds.pack(state)["package"]
    assert package["deliverySpec"]["includeColliders"] is False
    with ZipFile(package["files"]["godot"]["bundle"]) as archive:
        data = json.loads(archive.read("colliders.json"))
        assert data["colliders"] == [] and data["requested"] is False
        assert [row["name"] for row in data["renderNodes"]] == ["Crate"]
    state["budget"].pop("includeColliders")
    failed = ds.qa(state)["qa"]
    assert not failed["passed"] and failed["checks"]["collision"]["status"] == "not_run"


def test_pack_writes_models_joints_textures_and_notes_for_every_engine(ctx, tmp_path):
    engines = ["unity", "unreal", "godot", "generic"]
    state = {
        "name": "IceChest", "assetType": "rigid_assembly", "engines": engines, "budget": budget(),
        "baked": {"path": str(chest(tmp_path / "chest.glb"))},
        "components": {"Base": {"placements": [{"id": "Base"}]}, "Lid": {"placements": [{"id": "Lid"}], "joint": dict(HINGE)}},
    }
    state |= ds.lod(state)
    state |= ds.collider(state)
    package = ds.pack(state)["package"]
    root, asset = Path(package["dir"]), package["assetId"]

    spec = package["deliverySpec"]
    assert (spec["category"], spec["platform"], spec["maxTriangles"], len(spec["lodLevels"])) == ("small_prop", "pc", 3000, 3)
    assert json.loads(Path(package["manifestPath"]).read_bytes())["deliverySpec"] == spec
    assert ctx.store.history(asset)[0]["operation"]["deliverySpec"] == spec
    # A package from before the spec was stored gets it from the state.
    for stored in (package, {"assetId": asset}):
        assert model_3d.digest({**state, "package": stored})["deliverySpec"] == spec
    assert "deliverySpec" not in model_3d.digest(state)

    joint, = json.loads(Path(package["jointsPath"]).read_text(encoding="utf-8"))["joints"]
    assert (joint["name"], joint["type"], joint["parent"], joint["axis"]) == ("Lid", "hinge", "Base", [1.0, 0.0, 0.0])

    assert set(package["engines"]) == set(engines)
    for engine in engines:
        files = package["files"][engine]
        assert len(files["lods"]) == 3 and files["materialNote"]
        assert all(Path(p).is_file() for p in (*files["lods"], files["colliders"], files["joints"], files["materialNotePath"]))
    for engine in engines[:3]:  # the engines share one copy of the models
        assert Path(package["files"][engine]["bundle"]).is_file() and not list((root / engine).glob("lod*.glb"))
        assert package["files"][engine]["lods"] == [str(root / "model" / f"lod{i}.glb") for i in range(3)]
    assert Path(package["files"]["generic"]["lod0"]).parent == root / "generic" and not list(root.glob("tex-*"))
    assert not (root / "model" / "lod0.glb").samefile(state["lods"]["lod0Path"])
    assert "URP" in package["materialNotes"]["unity"] and "Alpha Blend" in package["materialNotes"]["unity"]

    textures = package["textures"]
    assert len(textures["unity"]["sets"]) == 2, "the opaque and the transparent material keep their own textures"
    green = [int(np.asarray(Image.open(path))[0, 0, 1]) for path in (textures["unity"]["normal"], textures["unreal"]["normal_dx"])]
    assert abs(green[0] - 210) <= 2 and abs(green[1] - (255 - 210)) <= 2
    assert Image.open(textures["unity"]["metallic_smoothness"]).mode == "RGBA" and Image.open(textures["godot"]["orm"]).mode == "RGB"

    # Another range on the same mesh reuses the import, and the library still gets the new joint.
    assert len(ctx.store.joints(asset)) == 1
    state["components"]["Lid"]["joint"]["range"] = [-120.0, 0.0]
    assert ds.pack(state)["package"]["assetId"] == asset and ctx.store.joints(asset)[0]["range"] != joint["range"]
    del state["components"]["Lid"]["joint"]
    ds.pack(state)
    assert ctx.store.joints(asset) == []


def test_only_an_accepted_model_appears_in_the_library(ctx, with_lods):
    state = with_lods | ds.collider(with_lods)
    draft = ds.pack({**state, "passed": False})["package"]
    assert ctx.store.list_assets() == []
    final = ds.pack({**state, "passed": True})["package"]
    assert draft["assetId"] == final["assetId"] and [asset["id"] for asset in ctx.store.list_assets()] == [final["assetId"]]


@pytest.mark.parametrize("channel", ["in_app", "desktop_os", "autopilot", "mcp", "webhook"])
def test_what_a_person_keeps_appears_in_the_library_with_what_it_does_not_meet(ctx, with_lods, channel):
    state = with_lods | ds.collider(with_lods) | {"history": [], "qaRound": 2}
    files = [ds.file_digest(Path(path)) for path in state["lods"]["paths"]]
    state["qa"] = {"passed": False, "lodSha256": files, "notRun": [{"check": "light_check", "what": "no light"}], "checks": {},
                   "faults": [{"check": "topology", "part": "Crate", "what": "too dense", "fix": "none"}]}
    assert ds.review_qa(state)["personOnly"] is True
    assert ds.review_qa({**state, "qa": {**state["qa"], "passed": True}})["personOnly"] is False
    given = {**ds.judge_qa(state), "sourceChannel": channel, "interruptId": "asked"}
    state |= ds.apply_qa(state, given)
    assert state["passed"] is False
    package = ds.pack(state)["package"]
    listed = {asset["id"]: asset for asset in ctx.store.list_assets()}
    assert any("webhook" in row["what"] for row in ctx.doubts) is (channel == "webhook")  # who sent it learns what it did not do
    if channel in ("autopilot", "mcp", "webhook"):
        assert not listed
        return
    assert listed[package["assetId"]]["unmet"] == ["topology", "light_check"]
    assert not model_3d.digest({**state, "package": package})["passed"]
    # The decision is about the files that were shown, not about whatever takes their place.
    assert ds._released(state, state["qa"], files[::-1]) is None
    assert ds._released({**state, "history": [*state["history"], {"node": "qa", "decision": "revise"}]}, state["qa"], files) is None


@pytest.mark.parametrize("step, during, module, then", [
    pytest.param("lod", "engine_lods.build_engine_lods", ds, "_filter_glb_nodes", id="levels-built"),
    pytest.param("lod", "_inspect_transparent_separation", ds.delivery_checks, "levels", id="before-the-levels-are-compared"),
    pytest.param("pack", "fbx_artifact.stage", ds.fbx_artifact, "stage", id="before-the-next-engine"),
    pytest.param("pack", "fbx_artifact.stage", deliver, "pack_engine_textures", id="before-the-textures"),
    pytest.param("pack", "game_bundle.bundle_engines", ds.game_bundle, "bundle_engines", id="before-the-next-bundle"),
])
def test_a_stop_is_seen_between_the_pieces_of_a_long_step(ctx, with_lods, monkeypatch, step, during, module, then):
    stopped, engines = [], ["unity"] if then == "pack_engine_textures" else ["unity", "unreal"]
    owner = ds
    for name in during.split(".")[:-1]:
        owner = getattr(owner, name)
    work = getattr(owner, during.split(".")[-1])

    def once(*args, **kwargs):
        if stopped:
            pytest.fail("it went on after the stop")
        result = work(*args, **kwargs)
        stopped.append(1)
        return result

    def check():
        if stopped:
            raise Cancelled()

    if (module, then) != (owner, during.split(".")[-1]):
        monkeypatch.setattr(module, then, lambda *args, **kwargs: pytest.fail("it went on after the stop"))
    monkeypatch.setattr(owner, during.split(".")[-1], once)
    state = {**with_lods, "engines": engines, "components": {"box": {"thin": True, "placements": [{"id": "Box"}]}}}
    monkeypatch.setattr(ds, "_thin_node_names", lambda *args: {"Box"})
    if step == "pack":
        state |= ds.collider(state)
    monkeypatch.setattr(ctx, "check_cancelled", check)
    with pytest.raises(Cancelled):
        getattr(ds, step)(state)


# ---------------------------------------------------------------- engine

PROJECT_FILES = {"unity": "ProjectSettings/ProjectVersion.txt", "godot": "project.godot", "unreal": "Game.uproject"}


@pytest.fixture
def engine_run(ctx, tmp_path, monkeypatch):
    """Verify a package in a project of `engine`; `publish(target, engine, asset_id)` stands in for the editor."""
    monkeypatch.setattr(publish_mod, "editor_path", lambda name, store=None: f"/fake/{name}")

    def run(engine: str, publish, targets: list[str] | None = None, **state) -> dict:
        project = tmp_path / "game"
        for name in (PROJECT_FILES[engine], ".godot/cache.bin"):
            (project / name).parent.mkdir(parents=True, exist_ok=True)
            (project / name).write_text("{}", encoding="utf-8")
        monkeypatch.setattr(publish_mod, "publish", lambda store, asset, name, *, project_path, **kw: publish(Path(project_path), name, asset))
        given = {"engines": targets or [engine], "projectPath": str(project), "package": {"assetId": "glb-1"}, **state}
        result = ds.engine(given)["engine"]
        files = {path.relative_to(project).as_posix() for path in project.rglob("*") if path.is_file()}
        assert files == {PROJECT_FILES[engine], ".godot/cache.bin"}, "the user's project must not change"
        return result

    return run


def never(*args):
    pytest.fail("nothing may be imported")


def without(monkeypatch, name: str) -> None:
    """The editor of this engine is not installed, the others are."""
    def editor(engine, store=None):
        if engine == name:
            raise Problem(422, f"{engine} editor not found")
        return f"/fake/{engine}"

    monkeypatch.setattr(publish_mod, "editor_path", editor)


def test_a_package_is_imported_into_a_throwaway_copy_of_the_project(ctx, engine_run, tmp_path):
    seen = []

    def publish(target, engine, asset):
        seen.append(target)
        assert target != tmp_path / "game" and (target / "project.godot").is_file() and not (target / ".godot").exists()
        scene = target / "assets" / "imported.tscn"
        scene.parent.mkdir()
        scene.write_bytes(b"imported")
        return {"status": "succeeded", "target": engine, "assetId": asset, "path": str(scene), "meshes": 1,
                "files": {str(scene): file_digest(scene)}}

    result = engine_run("godot", publish)
    assert result["verified"] is True and result["scope"] == "lod0_import" and result["packageVerified"] is False
    assert len(seen) == 1 and not seen[0].exists() and ctx.doubts == []


def test_the_copy_an_ended_backend_left_is_removed_and_none_is_left_by_a_stop(ctx, engine_run):
    copies = []

    def imported(target, engine, asset):
        copies.append(target)
        assert not (target / "half").exists()
        if len(copies) == 1:
            raise Problem(503, "no plugin")
        raise Cancelled()

    engine_run("godot", imported)
    copies[0].mkdir(parents=True)
    (copies[0] / "half").write_text("a copy of the project", encoding="utf-8")
    ctx.doubts.clear()
    with pytest.raises(Cancelled):
        engine_run("godot", imported)
    assert len(copies) == 2 and not any(copy.exists() for copy in copies) and ctx.doubts == []
    # Emptying the caches in the settings frees what a run left that is never taken up again.
    assert copies[0].is_relative_to(ctx.store.stage)


def test_copying_a_large_project_ends_with_the_run(ctx, engine_run, monkeypatch):
    def check():
        if list(ctx.store.stage.iterdir()):
            raise Cancelled()

    monkeypatch.setattr(ctx, "check_cancelled", check)
    with pytest.raises(Cancelled):
        engine_run("godot", never)
    assert not list(ctx.store.stage.iterdir())


@pytest.mark.parametrize("state", [
    pytest.param({"projectPath": ""}, id="no-project"),
    pytest.param({"passed": False}, id="model-did-not-pass"),
])
def test_without_a_project_or_a_good_model_no_import_was_asked_for(ctx, engine_run, state):
    result = engine_run("unity", never, **state)
    assert result["verified"] is False and result["reason"] and ctx.doubts == []


@pytest.mark.parametrize("engine, targets, state, told", [
    pytest.param("unity", None, {"projectPath": "gone"}, "工程路径不存在", id="no-such-project"),
    pytest.param("unity", None, {"package": {}}, "缺少已打包的 LOD0 资产", id="no-package"),
    pytest.param("godot", None, {}, "godot editor not found", id="no-editor"),
    pytest.param("unity", None, {"free": -1}, "磁盘空间不足", id="no-room-for-the-copy"),
])
def test_an_import_check_that_was_configured_and_not_done_is_an_open_doubt(ctx, engine_run, tmp_path, monkeypatch, engine, targets, state, told):
    state = dict(state)
    if state.get("projectPath"):
        state["projectPath"] = str(tmp_path / state["projectPath"])
    if free := state.pop("free", None):
        monkeypatch.setattr(ds.storage.shutil, "disk_usage", lambda folder: SimpleNamespace(free=free))
    without(monkeypatch, "godot")
    result = engine_run(engine, never, targets, **state)
    assert result["verified"] is False and told in result["reason"]
    assert [(d["what"], d["nodeId"]) for d in ctx.doubts] == [(result["reason"], "engine")]


def test_an_editor_that_is_missing_among_several_is_not_passed_over(ctx, tmp_path, monkeypatch):
    plain = tmp_path / "plain"  # a folder that is a project of no engine
    plain.mkdir()
    without(monkeypatch, "godot")
    monkeypatch.setattr(publish_mod, "publish", lambda store, ident, target, **kw: {"status": "succeeded"})
    monkeypatch.setattr(ds, "_verify_import_receipt", lambda *a: None)
    given = {"projectPath": str(plain), "package": {"assetId": "a"}}
    result = ds.engine({**given, "engines": ["unity", "godot"]})["engine"]
    assert result["results"]["unity"]["verified"] and not result["verified"]
    assert "godot editor not found" in ctx.doubts[0]["what"]
    ctx.doubts.clear()
    result = ds.engine({**given, "engines": []})["engine"]
    assert "没有可本地验证的编辑器" in result["reason"] and [d["what"] for d in ctx.doubts] == [result["reason"]]


def test_the_reason_an_import_was_refused_for_is_told_with_the_run_and_does_not_fail_it(ctx, engine_run):
    calls = []

    def refused(target, engine, asset):
        calls.append(engine)
        raise Problem(503, "the Unreal import plugin is not there")

    result = engine_run("unreal", refused, ["unreal", "godot"])
    assert calls == ["unreal"] and not result["verified"] and not result["results"]["godot"]["verified"]
    assert "the Unreal import plugin is not there" in result["results"]["unreal"]["reason"]
    (doubt,) = ctx.doubts
    assert "the Unreal import plugin is not there" in doubt["what"] and doubt["nodeId"] == "engine"


# ---------------------------------------------------------------- a whole delivery


@pytest.mark.blender
def test_an_imported_model_goes_through_every_delivery_step(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", same_after_export)
    monkeypatch.setattr(material_process, "run_light_check", even_light)
    store = Store(tmp_path / "store")
    crate = box(tmp_path / "crate.glb", (0.3, 0.3, 0.3), subdiv=2, texture=1024)
    source = store.import_path(crate, source="local", name="crate.glb")["id"]
    runtime = WorkflowRuntime(store)
    try:
        state = {"inputKind": "model", "sourceAssetId": source, "assetType": "rigid_assembly", "engines": ["generic", "godot"],
                 "name": "Crate", "budget": {"category": "small_prop", "includeColliders": True}}
        run_id = runtime.start("model_3d.standard", state, policy={"mode": "auto"})["run_id"]
        run = finish(runtime, run_id, timeout=120)
        final = runtime._graph(runtime.records.run(run_id)).get_state(runtime._config(run_id)).values
        assert runtime.records.doubts(run_id) == []
    finally:
        runtime.close()
    assert final["budget"]["source"] == "geometry"
    assert final["budget"]["maxTriangles"] == final["low"]["triangles"] == 48
    assert final["master"]["version"] == 1 and final["repaired"]["skipped"] is True
    assert final["low"]["retopo"] is False and final["baked"]["skipped"] is True and final["colliders"]["pieceCount"] >= 1
    assert len(final["lods"]["paths"]) == 3 and final["qa"]["passed"] is True and final["passed"] is True
    assert Path(final["package"]["files"]["godot"]["bundle"]).is_file() and final["engine"]["verified"] is False
    assert run["final_asset_id"] == final["package"]["assetId"] in {asset["id"] for asset in store.list_assets()}
