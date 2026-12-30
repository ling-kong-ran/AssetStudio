"""Regression fixtures for mask provenance, placement edits, delivery evidence and version restore."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from _workflow_model3d_helpers import FakeStore, answered, reviewed_sheet, run_context
from core_daemon import glb_file, solid_surfaces
from core_daemon.inspection_rays import Inspector
from core_daemon.store import Problem, file_digest
from core_daemon.workflow import gates
from core_daemon.workflow.checkpointer import WorkflowSerializer
from core_daemon.workflow.model3d import assemble, blockout, inspection, outline_review, plan
from core_daemon.workflow.model3d.state import concept_context


def _plan():
    return {
        "order": ["a", "b", "c"], "targetLength": 4.0, "inputKind": "concept",
        "components": {name: {"id": name, "placements": [
            {"id": f"u{i}", "centerYUp": [i - 1, 1, 0], "sizeYUp": [1, 1, 1], "rotationYDeg": 0,
             "imageBox": [.1 + .25 * i, .3, .35 + .25 * i, .65]},
        ], "embedIn": []} for i, name in enumerate("abc")},
    }


def test_palette_alpha_holes_and_empty_foreground_survive_intake(tmp_path):
    image = Image.new("P", (128, 128), 0)
    draw = ImageDraw.Draw(image)
    draw.rectangle((15, 15, 113, 113), fill=1)
    draw.rectangle((35, 35, 89, 89), fill=0)
    source = tmp_path / "input.png"
    image.save(source, transparency=0)
    path = plan.save_concept(source, tmp_path)
    with Image.open(path) as im:
        raw, method = outline_review.foreground(im)
        mask, error = blockout.concept_mask(im)
    assert not error and method == "alpha" and np.array_equal(raw, mask)
    assert not raw[64, 64] and raw[17, 17] and not raw[2, 2]
    blank = Image.new("RGBA", image.size, (255, 255, 255, 0))
    ImageDraw.Draw(blank).ellipse((14, 14, 100, 100), fill=(0, 0, 0, 0))
    assert blockout.concept_mask(blank)[0] is None


def test_adjust_mask_does_not_bypass_bearings(tmp_path):
    state = _plan()
    item = state["components"]["b"]
    item["joint"] = {"type": "hinge", "parent": "a", "origin": [-.5, 1, 0], "axis": "Y", "range": [-25, 40]}
    item["placements"][0]["centerYUp"][0] = .25
    path = tmp_path / "input.png"
    im = Image.new("RGBA", (180, 100), (120, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((15, 26, 165, 74), fill=(120, 0, 0, 255))
    im.save(path)
    state["conceptPath"] = str(path)
    state["conceptSource"] = {"origin": "supplied", "sha256": file_digest(path)}
    with run_context(FakeStore(tmp_path)):
        state.update(blockout.blockout(state))
        first = state["blockout"]
        assert first["placements"][1]["gapsM"] == {"u0": .25}
        assert first["structural"] and "approve" not in [o["action"] for o in blockout.review_blockout(state)["options"]]
        with pytest.raises(Problem):
            blockout.apply_blockout(state, {"action": "approve"})
        fix = blockout.apply_blockout(state, {"action": "review", "formValues": {
            "strokes": [{"include": False, "radius": .09, "points": [[.5, .5]]}]}})
        assert blockout.route_blockout(fix) == "blockout"
        assert Path(fix["conceptPath"]) != path
        assert fix["conceptSource"] == {"origin": "supplied", "sha256": file_digest(Path(fix["conceptPath"])),
                                        "maskedFrom": file_digest(path)}
        assert "edited its foreground mask" in concept_context({**state, **fix})
        with pytest.raises(Problem):
            concept_context({**state, "conceptPath": fix["conceptPath"]})
        state.update(fix)
        rerun = blockout.blockout(state)
        assert rerun["blockout"]["structural"]
        assert rerun["blockout"]["foreground"]["version"] == 1
        assert rerun["blockout"]["foreground"]["sha256"] != first["foreground"]["sha256"]
        assert Image.open(path).getpixel((90, 50))[-1] == 255
        assert Image.open(state["conceptPath"]).getpixel((90, 50))[-1] == 0
        serde = WorkflowSerializer()
        assert serde.loads_typed(serde.dumps_typed(rerun)) == rerun


def test_local_proxy_is_explicit_and_invalidates_dependent_only(tmp_path):
    state = _plan()
    state["components"]["b"]["mountOn"] = ["a"]
    state["order"].reverse()
    state["built"] = {k: {"glbPath": "already-built"} for k in state["order"]}
    with run_context(FakeStore(tmp_path)) as ctx:
        result = outline_review.correct(state, {"formValues": {"placement": {
            "id": "u0", "centerYUp": [-1, 1, .12]}}}, ctx)
        assert result["built"] == {"a": None, "b": None}
        assert not result["sheets"] and not result["redraw"]
        assert result["rebuild"] == ["b", "a"]
        assert result["components"]["a"]["placements"][0]["centerYUp"] == [-1, 1, .12]
        assert state["components"]["a"]["placements"][0]["centerYUp"] == [-1, 1, 0]
        for patch in [{"id": "missing"}, {"id": "u0", "sizeYUp": [0, 1, 2]}, {"id": "u0", "jointParent": "u1"}]:
            with pytest.raises(Problem):
                outline_review.correct(state, {"formValues": {"placement": patch}}, ctx)
        state["components"]["c"]["dependsOn"] = ["b"]
        result = outline_review.correct(state, {"formValues": {"placement": {
            "id": "u0", "sizeYUp": [1, 1, .8]}}}, ctx)
        assert result["sheets"] == {"a": None} and result["redraw"] == ["a"]
        assert result["rebuild"] == ["c", "b", "a"]


def test_replanning_only_invalidates_work_that_uses_a_changed_finish():
    state = _plan()
    parts = state["components"]
    parts["a"]["material"] = "inside outer"
    parts["b"]["material"] = "inside"
    state["built"] = {"c": {"finishIds": ["outer"]}}
    state["modulePlan"] = {"palette": {"inside": [1], "outer": [2]}}
    design = {"palette": {"inside": [1], "outer": [3]}}
    assert plan.invalidated(state, parts, design) == ({}, {"a": None, "c": None})
    assert plan.invalidated(state, parts, {**design, "style": "new direction"}) == ({}, dict.fromkeys("abc"))


def test_same_camera_tracks_real_instances_and_openings(tmp_path):
    # An open frame and an opaque rectangle share their outer dimensions.
    frame = [{"id": key, "sizeYUp": size, "centerYUp": pos} for key, size, pos in [
        ("L", [.2, 2, .3], [-.9, 1, 0]), ("R", [.2, 2, .3], [.9, 1, 0]),
        ("T", [1.6, .2, .3], [0, 1.9, 0]), ("B", [1.6, .2, .3], [0, .1, 0]),
    ]]
    opened = blockout.boxes_glb(frame, tmp_path / "one.glb")
    closed = blockout.boxes_glb([{"id": "L", "centerYUp": [0, 1, 0], "sizeYUp": [2, 2, .3]}], tmp_path / "two.glb")
    owners = {"L": "a", "R": "a", "T": "b", "B": "b"}
    state = {"master": {"path": str(opened)}, "low": {"path": str(closed)}, "assembly": {"owners": owners}}
    with run_context(FakeStore(tmp_path)) as ctx:
        report = inspection.delivery(ctx, state, ctx.new_dir(), [closed])
        assert not ctx.doubts
        records = report["stages"]
        assert records["master"]["parts"]["a"]["triangles"] == 24
        assert records["low"]["missing"] == ["B", "R", "T"]
        assert records["low"]["views"]["front"]["master"]["extraPx"] > 1000
        assert records["LOD0"]["views"]["front"]["previous"]["iou"] == 1
        for path in records["low"]["views"]["front"]["images"].values():
            assert (ctx.run_dir / path).is_file()


def test_a_turn_reveals_the_thin_side_without_zoom_or_recentering(tmp_path):
    path = blockout.boxes_glb([
        {"id": "a", "centerYUp": [0, 1, 0], "sizeYUp": [7, .5, .2]},
        {"id": "b", "centerYUp": [2.8, 1.8, .4], "sizeYUp": [.9, 1.3, 1]},
    ], tmp_path / "asymmetric.glb")
    scene = Inspector(path)
    angles = np.arange(0, 360, 15)
    poses = list(scene.turntable(angles, 12))
    assert len(poses) == len(angles)
    assert len({p.span for p in poses}) == 1 and all(np.array_equal(p.centre, scene.anchor) for p in poses)
    masks = [scene.project(p, size=128).rgba[..., 3] > 0 for p in poses]
    for mask in masks:
        assert mask.any() and not mask[[0, -1]].any() and not mask[:, [0, -1]].any()
    assert np.ptp(np.where(masks[0])[1]) > 5 * np.ptp(np.where(masks[6])[1])
    assert scene.orbit(0, 12).span > 3 * scene.orbit(90, 12).span  # each still can fit separately


def test_surface_evidence_survives_a_failed_intermediate_stage_without_changing_baselines(tmp_path):
    from core_daemon.motion_edit import _load_glb, _dump_glb

    original = blockout.boxes_glb([{"id": "a", "centerYUp": [0, 1, 0], "sizeYUp": [1, 1, 1]}], tmp_path / "box.glb")
    doc = _load_glb(original)
    pbr = doc.gltf["materials"][0]["pbrMetallicRoughness"]
    pbr.update(roughnessFactor=.25, metallicFactor=1.)
    original.write_bytes(_dump_glb(doc))
    changed = tmp_path / "different.glb"
    pbr.update(roughnessFactor=.75, metallicFactor=0.)
    changed.write_bytes(_dump_glb(doc))
    state = {"master": {"path": str(original)}, "low": {"path": str(tmp_path / "gone.glb")}}
    with run_context(FakeStore(tmp_path)) as ctx:
        report = inspection.delivery(ctx, state, ctx.new_dir(), [changed, changed])
        assert len(ctx.doubts) == 1 and report["stages"]["low"]["error"]
        assert set(report["cameras"]) == set(assemble.ANGLES)
        stages = report["stages"]
        for name in assemble.ANGLES:
            view = stages["LOD0"]["views"][name]
            assert "previous" not in view and "previous" not in view["images"]
            assert view["master"]["iou"] == 1 and view["master"]["meanColorShift"] == 0
            assert view["master"]["roughnessShift"] == .5 and view["master"]["metallicShift"] == 1
            assert stages["LOD1"]["views"][name]["previous"]["roughnessShift"] == 0
            assert stages["LOD1"]["views"][name]["master"]["roughnessShift"] == .5
            for channel, value in (("roughness", 191), ("metallic", 0)):
                with Image.open(ctx.run_dir / view["images"][channel]) as image:
                    pixels = np.asarray(image.convert("RGBA"))
                assert set(pixels[..., 3].flat) == {0, 255}
                assert (pixels[pixels[..., 3] > 0, :3] == value).all()
            with Image.open(ctx.run_dir / view["images"]["normal"]) as image:
                assert image.getpixel((160, 160))[2] > 128


def test_restore_rechecks_and_rejects_changed_source(tmp_path):
    state = _plan()
    path = blockout.boxes_glb(state["components"]["a"]["placements"], tmp_path / "part.glb")
    built = {"a": {"glbPath": str(path), "sha256": file_digest(path), "review": {"accept": True}}}
    state["assembly"] = {"inspection": {"parts": {"a": {}}, "cameras": {}}}
    verdict = {"score": 7, "issues": [], "missing": []}
    for _ in range(2):
        state["inspectionVersions"] = inspection.version(state, verdict, built)
    state["built"] = {"b": {"glbPath": "untouched"}}
    form = {"version": 1, "componentId": "a"}
    update = assemble.apply_highpoly(state, {"action": "revise", "formValues": {"restore": form}})
    assert assemble.route_highpoly(update) == "join" and list(update["built"]) == ["a"]
    assert not update["built"]["a"]["review"] and not update["interfaces"]
    assert all("sources" not in row for row in inspection.public_versions(state))
    path.write_bytes(b"different")
    with pytest.raises(Problem):
        inspection.restore(state, form)


def test_a_person_sees_the_finishes_the_review_would_change_and_can_take_them(tmp_path, monkeypatch):
    from core_daemon import ai
    from core_daemon.workflow.model3d import module_build, module_lods
    from core_daemon.workflow.model3d.geometry_cache import mesh_digest

    state = _plan()
    # The earlier plan and the final assignments disagree. C uses the
    # shared finish on just one cap. B no longer uses it anywhere.
    for part, finish in zip("abc", ("glass", "skin", "trim")):
        state["components"][part].update(material=finish, assembly="m", details=[])
    state["components"]["a"]["label"] = "Hull"
    palette = solid_surfaces.validate_palette({"skin": ["445566", .55, .2, {}], "glass": ["88ccff", .1, 0, {}, 0, .7], "trim": ["222222", .4, 1], "spare": ["ffffff", .5, 0]})
    state["modulePlan"] = {"titles": {"m": "M"}, "palette": palette, "capacity": 1}
    state["assetType"] = "rigid_assembly"
    state["conceptPath"] = str(tmp_path / "concept.png")
    Image.new("RGB", (128, 96)).save(state["conceptPath"])
    store = FakeStore(tmp_path)
    drafts = {"members": {cid: {"component": comp} for cid, comp in state["components"].items()}, "round": 1}
    recipes = {cid: {"constructionVersion": 12, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
                     "tileSize": 128, "palette": palette, "solids": [["box", name, 0, 0, 0, 100, 100, 100, opts]]}
               for cid, name, opts in (("a", "skin", {}), ("b", "glass", {}), ("c", "trim", {"cap": "skin"}))}
    with run_context(store):
        state["built"] = module_build._compile_stage(drafts, "maps", recipes)["drafts"]
    listing = assemble.part_list(state)
    assert listing[2]["finishIds"] == ["skin", "trim"] and listing[1]["finishIds"] == ["glass"]
    assert 'actual finish IDs on faces: ["skin", "trim"]' in assemble._instruction(listing, False)
    assert inspection.proposed_finishes({**state, "verdict": {"issues": []}}) == []
    # As the review keeps it: whole entries. One is what the part has already, one is on no part.
    _, patch = solid_surfaces.apply_palette_patch(palette, {"skin": {"color": "aabbcc", "roughness": .25, "clearcoat": [.6, .1]},
                                                            "glass": {"opacity": .7}, "spare": {"roughness": .1}})
    state["verdict"] = {"accept": False, "missing": [], "palettePatch": patch, "issues": [{"componentId": "b", "from": "shape", "what": "too thin"}]}
    [skin] = inspection.proposed_finishes(state)
    assert skin["id"] == "skin" and skin["parts"] == [{"id": "a", "label": "Hull"}, {"id": "c", "label": "c"}]
    assert skin["changes"] == {"color": ["445566", "aabbcc"], "roughness": [.55, .25], "surface": [{}, {"clearcoat": [.6, .1]}]}
    # What the page sends for it paints those parts again and nothing else, not the part with the wrong shape.
    decision = {"action": "revise", "formValues": {"palettePatch": {"skin": skin["entry"]}},
                "selectedParts": [p["id"] for p in skin["parts"]]}
    # The panel identifies components, even when an unrelated placement has the same spelling.
    state["assembly"] = {"owners": {"a": "b", "u0": "a", "u2": "c"}}
    with pytest.raises(Problem, match="表面不匹配"):
        assemble.apply_highpoly(state, {**decision, "selectedParts": ["c"]})
    update = assemble.apply_highpoly(state, decision)
    assert update["modulePlan"]["palette"] == {**palette, "skin": patch["skin"]}
    assert update["buildFromByPart"] == {"a": "mat", "c": "mat"}
    assert update["repaint"] == {"skin": patch["skin"]}
    assert update["finishLocks"] == {"skin": patch["skin"]}
    assert update["rebuild"] == ["a", "c"]
    job, = plan.part_children({**state, **update})
    changed = job["input"]

    def no_design(*args, **kwargs):
        pytest.fail("Applying explicit material values must not ask an agent to redesign the part")

    monkeypatch.setattr(ai, "ask", no_design)
    with run_context(store) as ctx, monkeypatch.context() as fast:
        fast.setattr(module_build, "compile_member", no_design)
        ctx.node_id = "repaint"
        changed.update(module_build.module_shape(changed))
        changed.update(module_build.module_maps(changed))
    for cid in update["rebuild"]:
        after = changed["drafts"][cid]
        revised, bound = inspection.finish_recipe(cid, after)
        assert "skin" in bound and revised["palette"]["skin"] == patch["skin"]
        assert revised["constructionVersion"] == 12 and revised["solids"] == recipes[cid]["solids"]
        assert after["geometrySourceSha256"] == state["built"][cid]["sha256"]
        assert Path(after["glbPath"]).read_bytes() == module_build.compile_member(revised, "maps")[0]
        assert mesh_digest(module_lods.detail_shells(revised)) == mesh_digest(module_lods.detail_shells(recipes[cid]))
        assert after["sha256"] != state["built"][cid]["sha256"]
    # A distinct request must not be turned into an unconditional repaint.
    assert not assemble.apply_highpoly(state, {**decision, "note": "change the assignment as well"})["repaint"]
    with pytest.raises(Problem, match="表面不匹配"):
        assemble.apply_highpoly(state, {**decision, "formValues": {"palettePatch": {"spare": patch["spare"]}}})
    glb = Path(state["built"]["a"]["glbPath"])
    original = glb.read_bytes()
    glb.write_bytes(Path(state["built"]["b"]["glbPath"]).read_bytes())
    with run_context(store), pytest.raises(Problem, match="部件 a"):
        module_build.module_shape({**changed, "drafts": {}, "repaint": {}})
    glb.write_bytes(original)
    Path(state["built"]["c"]["constructionPath"]).write_bytes(b"replaced")
    with pytest.raises(Problem, match="部件 c"):
        assemble.apply_highpoly(state, decision)
    with run_context(store), pytest.raises(Problem, match="部件 c"):
        # Asking for a different correction must also stop before requesting an AI redesign.
        module_build.module_shape({**changed, "drafts": {}, "repaint": {}})
    shown = assemble.review_highpoly(state)
    assert not shown["data"]["finishes"] and "部件 c" in " ".join(shown["data"]["notes"])
    assert "revise" in [option["action"] for option in shown["options"]]


def test_local_finish_fork_rebinds_only_declared_surfaces_and_keeps_the_shared_source(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, part_views

    state = _plan()
    for cid, comp in state["components"].items():
        comp.update(label=cid, assembly="group", material="side", details=[])
    palette = solid_surfaces.validate_palette({"side": ["445566", .55, .2], "end": ["112233", .3, .1]})
    state.update(modulePlan={"titles": {"group": "Group"}, "palette": palette, "capacity": 1},
                 assetType="rigid_assembly", finishLocks={"end": palette["end"]}, verdict={"issues": []})
    store = FakeStore(tmp_path)
    drafts = {"members": {cid: {"component": comp} for cid, comp in state["components"].items()}, "round": 1}
    recipes = {cid: {"constructionVersion": 12, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
                     "tileSize": 128, "palette": palette, "solids": [["box", "side", 0, 0, 0, 100, 100, 100,
                                                                   {"cap": "end" if cid != "b" else "side"}]]}
               for cid in state["order"]}
    with run_context(store):
        state["built"] = module_build._compile_stage(drafts, "maps", recipes)["drafts"]
    fields = part_views._finish_fields(state, {"a"})
    rejected = {"a": {"viewReview": {"faults": [{"view": "left", "fix": "mat", "what": "adjust roughness"}]}}}
    def change(**extra):
        return part_views._change_finishes(state, rejected, {"a"}, fields,
                                           {"action": "approve", "sourceChannel": "in_app",
                                            "formValues": {"end.roughness": .7, **extra}})
    with pytest.raises(Problem):
        change(finishScope="other")
    with pytest.raises(Problem):
        change(**{"side.color": "#cccccc"})
    assert change(finishScope="shared")["rebuild"] == ["a", "c"]
    update = change(finishScope="local")
    assert update["rebuild"] == ["a"]
    assert update["finishLocks"]["end"] == palette["end"]
    key = update["finishBindings"]["a"]["end"]
    assert update["repaint"][key][1] == .7
    work = {**state, **update, "built": state["built"]}
    built = {}
    with run_context(store) as ctx, monkeypatch.context() as mp:
        ctx.node_id = "repaint"
        mp.setattr(module_build, "compile_member", lambda *args: pytest.fail("recompiled geometry"))
        assert plan._sync_sibling_palettes(work, built, work["modulePlan"]["palette"], {key}) == {"a"}
    assert built["a"]["geometrySourceSha256"] == state["built"]["a"]["sha256"]
    revised, used = inspection.finish_recipe("a", built["a"])
    assert used == {key, "side"} and revised["solids"][0][-1]["cap"] == key
    assert recipes["a"]["solids"][0][-1]["cap"] == "end"
    assert set(inspection.finish_recipe("c", state["built"]["c"])[1]) == {"end", "side"}
    # Only an actual transfer can attest to the original binding. A fresh build
    # from the revised operations must still have identical data and all other metadata.
    actual, buffers, extra = glb_file.read(Path(built["a"]["glbPath"]))
    origins = [m["extras"]["studioTile"].pop("shapeSlot") for m in actual["materials"]
               if m["extras"]["studioTile"]["finishId"] == key]
    assert origins == [{"original": "end", "finish": key}]
    assert (actual, buffers, extra) == glb_file.read(module_build.compile_member(revised, "maps")[0])
    assert inspection.static_layout(Path(built["a"]["glbPath"])) == inspection.static_layout(
        Path(state["built"]["a"]["glbPath"]))
    moved = {**recipes["a"], "size": [1, 2, 1]}
    target = tmp_path / "moved.glb"
    target.write_bytes(module_build.compile_member(moved, "maps")[0])
    assert inspection.static_layout(target) != inspection.static_layout(Path(built["a"]["glbPath"]))
    bad = {**revised, "density": 512}
    with pytest.raises(ValueError, match="UV recipe"):
        solid_surfaces.repaint_glb(Path(built["a"]["glbPath"]), revised, bad, list(used))


def test_procedural_bindings_ignore_display_names_and_reject_ambiguous_archives():
    from copy import deepcopy

    palette = solid_surfaces.validate_palette({"x": ["aabbcc", .3, .1], "y": ["aabbcc", .3, .1]})
    recipe = {"purpose": "highpoly", "density": 1024, "tileSize": 128, "palette": palette}
    slots = [{"name": "y", "extras": {"studioTile": {"finishId": key, "parameters": palette[key],
                                                    "size": 128, "metres": .125}}} for key in ("x", "y")]
    doc = {"meshes": [{"primitives": [{"material": 0}, {"material": 1}]}], "materials": slots}
    assert solid_surfaces.bound_tiles(doc, recipe, ["y", "x"]) == ["x", "y"]
    legacy = deepcopy(doc)
    del legacy["materials"][0]["extras"]["studioTile"]["finishId"]
    with pytest.raises(ValueError, match="incomplete"):
        solid_surfaces.bound_tiles(legacy, recipe, ["x", "y"])
    del legacy["materials"][1]["extras"]["studioTile"]["finishId"]
    with pytest.raises(ValueError, match="ambiguous"):
        solid_surfaces.bound_tiles(legacy, recipe, ["x", "y"])
    palette["y"][1] = .6
    legacy["materials"][1]["extras"]["studioTile"]["parameters"] = palette["y"]
    assert solid_surfaces.bound_tiles(legacy, recipe, ["y", "x"]) == ["x", "y"]


def test_finish_fork_does_not_infer_slots_from_equal_strings():
    row = ["box", "x", 0, 1, 0, 2, 2, 1, {"axis": "x", "rim": "x", "cap": "z", "facets": ["x", None],
           "bands": ["x", "z"], "inset": [[1, 2, 3, "x"]], "difference": [["cylinder", "x", 1, 2, 3, 4, 5, 6]]}]
    changed, = solid_surfaces.rebind_solids([row], {"x": "coat"})
    assert changed[1] == "coat" and row[1] == "x"
    assert changed[-1] == {"axis": "x", "rim": "coat", "cap": "z", "facets": ["coat", None],
                           "bands": ["coat", "z"], "inset": [[1, 2, 3, "coat"]],
                           "difference": [["cylinder", "coat", 1, 2, 3, 4, 5, 6]]}


def test_finish_comparison_validates_both_renders_and_both_models(tmp_path):
    from core_daemon.workflow.model3d import assembly_review

    def write(name):
        path = tmp_path / name
        path.write_bytes(name.encode())
        return path

    before, model, old, current = map(write, ("before.glb", "current.glb", "before.png", "current.png"))
    pair = {"source": {"path": str(before), "sha256": file_digest(before)}, "modelSha256": file_digest(model),
            "image": str(old), "imageSha256": file_digest(old), "viewerSha256": file_digest(current)}
    state = {"renders": {"viewerPbr": str(current)}, "assembly": {"glbPath": str(model), "finishComparison": pair}}
    assert assembly_review.baseline(state, {}) == old
    for path in (before, model, old, current):
        data = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(Problem):
            assembly_review.baseline(state, {})
        path.write_bytes(data)


def test_palette_only_design_answer_uses_verified_finished_surface_slots(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, module_lods

    comp = _plan()["components"]["a"]
    palette = solid_surfaces.validate_palette({"side": ["445566", .55, .2], "spare": ["335577", .2, .2]})
    recipe = {"constructionVersion": 12, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
              "tileSize": 128, "palette": palette, "solids": [["box", "side", 0, 0, 0, 100, 100, 100]]}
    with run_context(FakeStore(tmp_path)):
        draft = module_build._compile_stage({"members": {"a": {"component": comp}}, "round": 1},
                                            "maps", {"a": recipe})["drafts"]["a"]
    draft["checks"] = {"ok": True}
    row = {"component": comp, "previous": draft, "start": "mat", "assemblyRevision": 1}
    state = {"members": {"a": row}, "design": {"palette": palette}}
    monkeypatch.setattr(module_lods, "detail_shells", lambda *a: pytest.fail("recompiled geometry"))
    def apply(key):
        return module_build._validate_answer({"palettePatch": {key: {"roughness": .63}}},
                                              state, ["a"], {"a": recipe["solids"]})
    assert apply("side")["a"] == {**recipe, "palette": {**palette, "side": ["445566", .63, *palette["side"][2:]]}}
    with pytest.raises(ValueError, match="actual surface"):
        apply("spare")
    Path(draft["glbPath"]).write_bytes(b"changed")
    with pytest.raises(Problem):
        apply("side")


def test_an_indexed_shape_return_uses_only_its_bound_source_and_needs_fresh_views(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, part_views

    comp = _plan()["components"]["a"]
    palette = solid_surfaces.validate_palette({"edge": ["445566", .55, .2]})
    solids = [["box", "edge", -25, 0, 0, 30, 35, 50], ["box", "edge", 25, 0, 0, 35, 80, 30]]
    recipe = {"constructionVersion": 13, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
              "tileSize": 64, "palette": palette, "solids": solids}
    sheet = reviewed_sheet(tmp_path, comp)
    board = tmp_path / "board.png"
    Image.new("RGB", (32, 32)).save(board)
    with run_context(FakeStore(tmp_path)) as ctx:
        row = {"component": comp, "start": "shape", "sheet": sheet, "comparison": str(board)}
        state = {"members": {"a": row}, "design": {"palette": palette}}
        draft = module_build._compile_stage({**state, "round": 1}, "maps", {"a": recipe})["drafts"]["a"]
        views = {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS}
        views["front"] = {"status": "change", "fix": "shape", "note": "height"}
        report = {**part_views.verdict({"views": views}), "componentId": "a", "binding": sheet["binding"],
                  "sheetSha256": sheet["sha256"], "modelSha256": draft["sha256"], "studio": {"checked": True},
                  "comparison": str(board), "comparisonSha256": file_digest(board)}
        draft.update(checks={"ok": True}, viewReview=report)
        row.update(previous=draft, request=part_views.feedback(report["faults"]))
        source = {"sha256": draft["constructionSha256"], "solids": solids}
        proposal = {"shapePatch": {"edit": {"0": {"h": 60}}}}
        for wrong in ({"faults": []}, {"faults": [{"fix": "mat"}]}):
            with pytest.raises(ValueError):
                part_views._shape_proposal(proposal, source, wrong)
        for index in ("0", "12"):
            with pytest.raises(ValueError):
                part_views._shape_proposal({"shapePatch": {"edit": {index: {"h": 35}}}}, source, report)
        part_views._shape_proposal(proposal, source, report)
        assert report["passed"] is False
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("duplicate model call"))
        state["design"]["palette"] = {**palette, "peer": ["112233", .4, .1]}
        with monkeypatch.context() as mp:
            mp.setitem(report, "shapePatch", {"edit": {"0": {"h": 60, "finish": "peer"}}})
            assert not module_build._reviewed_shape(ctx, state, ["a"], {"a": solids})
        with monkeypatch.context() as mp:
            mp.setitem(state["design"]["palette"], "edge", ["223344", .4, .1])
            assert not module_build._reviewed_shape(ctx, state, ["a"], {"a": solids})
        compiled = module_build.module_shape(state)
        fresh = module_build.module_maps({**state, **compiled})["drafts"]["a"]
        assert fresh["sha256"] != draft["sha256"] and "viewReview" not in fresh
        changed = module_build.inspection.read_recipe("a", fresh, with_model=True)["solids"]
        assert changed[0][6] == 60 and changed[1] == solids[1]
        row["request"] = "new requirement"
        assert not module_build._reviewed_shape(ctx, state, ["a"], {"a": solids})
        row.update(request=part_views.feedback(report["faults"]))
        report["shapeSourceSha256"] = "wrong source"
        with pytest.raises(Problem):
            module_build._reviewed_shape(ctx, state, ["a"], {"a": solids})


def test_material_only_board_proposals_are_not_an_approval_or_a_second_design_job(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, module_lods, part_views

    components = _plan()["components"]
    palette = solid_surfaces.validate_palette({"side": ["445566", .55, .2], "spare": ["335577", .2, .2]})
    members = {cid: {"component": components[cid]} for cid in ("a", "b")}
    recipes = {cid: {"constructionVersion": 13, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
                     "tileSize": 64, "palette": palette, "solids": [["box", "side", 0, 0, 0, 100, 100, 100]]}
               for cid in members}
    with run_context(FakeStore(tmp_path)):
        drafts = module_build._compile_stage({"members": members, "round": 1}, "maps", recipes)["drafts"]
        views = {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS}
        views["front"] = {"status": "change", "fix": "mat", "note": "glare"}
        for cid, row in members.items():
            (tmp_path / cid).mkdir()
            sheet = reviewed_sheet(tmp_path / cid, row["component"])
            board = tmp_path / f"{cid}.png"
            Image.new("RGB", (32, 32)).save(board)
            draft = drafts[cid]
            report = {**part_views.verdict({"views": views}), "componentId": cid, "binding": sheet["binding"],
                      "sheetSha256": sheet["sha256"], "modelSha256": draft["sha256"], "studio": {"checked": True},
                      "comparison": str(board), "comparisonSha256": file_digest(board)}
            draft.update(checks={"ok": True}, viewReview=report)
            row.update(previous=draft, start="mat", sheet=sheet, comparison=str(board),
                       request=part_views.feedback(report["faults"]))
            editable = part_views._editable_finishes({}, draft, None)
            assert set(editable) == {"side"}
            assert not part_views._editable_finishes({}, draft, "user change")
            assert not part_views._editable_finishes({"finishLocks": palette}, draft, None)
            assert part_views._editable_finishes({"finishLocks": {"spare": palette["spare"]}}, draft, None) == editable
            patch = {"palettePatch": {"side": {"roughness": .63}}, "finishScope": "shared"}
            for wrong in ({"passed": True, "faults": []}, {"faults": [{"fix": "shape"}]}):
                with pytest.raises(ValueError):
                    part_views._finish_proposal(patch, editable, wrong, None)
            for bad in ({"spare": {"roughness": .63}}, {"side": {"roughness": .55}}):
                with pytest.raises(ValueError):
                    part_views._finish_proposal({"palettePatch": bad, "finishScope": "shared"}, editable, report, None)
            part_views._finish_proposal(patch, editable, report, None)
            assert report["passed"] is False
        state = {"members": members, "design": {"palette": palette}, "drafts": {}, "round": 0,
                 "finishLocks": {"spare": palette["spare"]}}
        assert not module_build._reviewed_finishes(
            {**state, "finishLocks": {"side": palette["side"]}}, list(members), module_build._sources(state, members))
        monkeypatch.setattr(module_lods, "detail_shells", lambda *a: pytest.fail("recompiled geometry"))
        monkeypatch.setattr(module_build.ai, "ask", lambda *a, **kw: pytest.fail("asked a second time"))
        state.update(module_build.module_shape(state))
        assert state["palettePatch"]["side"][1] == .63
        changes = module_build.module_maps(state)["drafts"]
        for cid, changed in changes.items():
            assert changed["geometrySourceSha256"] == drafts[cid]["sha256"]
            assert "viewReview" not in changed and drafts[cid]["sha256"] != changed["sha256"]
        drafts["b"]["viewReview"]["palettePatch"]["side"][1] = .82
        fresh = {**state, "drafts": {}, "round": 0, "design": {"palette": palette}}
        sources = module_build._sources(fresh, members)
        assert not module_build._reviewed_finishes(fresh, list(members), sources)
        Path(members["a"]["comparison"]).write_bytes(b"modified")
        with pytest.raises(Problem):
            module_build._reviewed_finishes(fresh, list(members), sources)


def test_a_revised_shape_checks_its_previous_fit_before_baking_only_against_bound_dependencies(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, part_views

    palette = solid_surfaces.validate_palette({"outer": ["304760", .45, .2]})
    comp, host = (_plan()["components"][cid] for cid in ("b", "a"))
    comp["dependsOn"] = ["a"]
    host["placements"][0].update(centerYUp=[0, .8, 0], sizeYUp=[.25, 1, .4])
    bars = [["box", "outer", x, 0, 0, 20, 100, 100] for x in (-40, 40)]
    sheet = reviewed_sheet(tmp_path, comp)
    board = tmp_path / "compare.png"
    Image.new("RGB", (32, 32)).save(board)
    members = {cid: {"component": obj} for cid, obj in (("a", host), ("b", comp))}
    records = {cid: {"constructionVersion": 13, "purpose": "highpoly", "size": obj["placements"][0]["sizeYUp"],
                     "density": 1024, "tileSize": 64, "palette": palette,
                     "solids": bars if cid == "b" else [["box", "outer", 0, 0, 0, 100, 100, 100]]}
               for cid, obj in (("a", host), ("b", comp))}
    with run_context(FakeStore(tmp_path)):
        drafts = module_build._compile_stage({"members": members, "round": 1}, "maps", records)["drafts"]
    views = {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS}
    views["front"] = {"status": "change", "fix": "shape", "note": "missing cross member"}
    review = {**part_views.verdict({"views": views}), "componentId": "b", "binding": sheet["binding"],
              "sheetSha256": sheet["sha256"], "modelSha256": drafts["b"]["sha256"],
              "comparison": str(board), "comparisonSha256": file_digest(board)}
    drafts["b"].update(checks={"ok": True, "dryRunContacts": {"ok": True, "checkedSiblings": ["a", "unrelated"]}},
                       viewReview=review)
    row = {"component": comp, "previous": drafts["b"], "dependencyViews": {"a": "dep.png"},
           "sheet": sheet, "comparison": str(board), "request": part_views.feedback(review["faults"]), "start": "shape"}
    state = {"members": {"b": row}, "layout": {"a": {"component": host}}, "design": {"palette": palette},
             "siblingBuilt": {"a": drafts["a"], "unrelated": {"glbPath": "absent", "sha256": "invalid"}}}

    def amend(y):
        raw = {"patches": {"b": {"append": [["box", "outer", 0, y, 0, 20, 20, 40]]}}}
        return module_build._validate_answer(raw, state, ["b"], {"b": bars})

    with pytest.raises(ValueError, match="penetrationPct") as exc:
        amend(0)
    assert "unrelated" not in str(exc.value) and "boundsM" in str(exc.value)
    assert amend(40)["b"]["solids"][-1][3] == 40
    comp["embedIn"] = ["a"]
    assert amend(0)["b"]["solids"][-1][3] == 0
    comp["embedIn"] = []
    drafts["a"]["sha256"] = "different"
    with pytest.raises(Problem):
        amend(40)
    row["request"] = "an independent edit"
    assert not module_build._interface_peers(state, row)


@pytest.mark.parametrize("source", ["a", "b"])
def test_approved_shared_finish_is_an_explicit_choice_when_a_peer_is_reworked(tmp_path, monkeypatch, source):
    from core_daemon.workflow.model3d import module_build, part_views, shared_finishes

    state = _plan()
    palette = solid_surfaces.validate_palette({"outer": ["304760", .45, .2], "inner": ["eeeeee", .4, .7]})
    revised, patch = solid_surfaces.apply_palette_patch(palette, {"outer": {"color": "155789"}})
    state.update(assetType="rigid_assembly", modulePlan={"palette": palette}, rebuild=["a"])
    components = state["components"]
    state["sheets"] = {cid: reviewed_sheet(tmp_path, comp) for cid, comp in components.items()}
    members = {cid: {"component": comp} for cid, comp in components.items()}
    records = {cid: {"constructionVersion": 13, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
                     "tileSize": 64, "palette": revised if cid == "a" else palette,
                     "solids": [["box", "inner", 0, 0, 0, 100, 100, 100, {"cap": "outer"} if cid != "c" else {}]]}
               for cid in components}
    board = tmp_path / "board.png"
    Image.new("RGB", (32, 32)).save(board)
    calls = []

    def decide(ctx, text, check, *, files, agent):
        assert agent and set(files) == {"views_a.png", "comparison_b.png"}
        facts = json.loads(text.splitlines()[-1])
        assert facts["proposals"]["outer"] == {"a": revised["outer"], "b": palette["outer"]}
        assert set(facts["approved"]) == {"b"}
        assert facts["approved"]["b"]["views"] == views
        assert facts["approved"]["b"]["comparisonSha256"] == file_digest(board)
        calls.append(text)
        return answered(check({"decisions": {"outer": {"source": source}}}))

    monkeypatch.setattr(shared_finishes.ai, "ask", decide)
    with run_context(FakeStore(tmp_path), receipts=True) as ctx:
        drafts = module_build._compile_stage({"members": members, "round": 1}, "maps", records)["drafts"]
        views = {key: {"status": "match", "note": "visible"} for key in part_views.VIEWS}
        for cid in ("b", "c"):
            sheet = state["sheets"][cid]
            review = {**part_views.verdict({"views": views}), "componentId": cid, "binding": sheet["binding"],
                      "sheetSha256": sheet["sha256"], "modelSha256": drafts[cid]["sha256"],
                      "comparison": str(board), "comparisonSha256": file_digest(board)}
            drafts[cid].update(checks={"ok": True}, viewReview=review)
        state["built"] = {cid: drafts[cid] for cid in ("b", "c")}
        edited = {"a": drafts["a"]}
        locked = {**state, "finishLocks": {"outer": palette["outer"]}}
        assert shared_finishes.merge(ctx, locked, edited, {"a": patch})[0] == palette
        assigned = {**state, "rebuild": ["a", "b"]}
        assert shared_finishes.merge(ctx, assigned, edited, {"a": patch})[0] == revised
        assert not calls
        updated, changed = shared_finishes.merge(ctx, state, edited, {"a": patch})
        assert len(calls) == 1 and updated == (revised if source == "a" else palette)
        assert plan._sync_sibling_palettes(state, edited, updated, set(changed)) == ({"b"} if source == "a" else {"a"})
        if source == "a":
            assert "viewReview" not in edited["b"] and edited["b"]["sha256"] != drafts["b"]["sha256"]
        else:
            assert "b" not in edited and edited["a"]["sha256"] == drafts["b"]["sha256"]
        board.write_bytes(b"other")
        with pytest.raises(Problem):
            shared_finishes.merge(ctx, state, edited if source == "b" else {"a": drafts["a"]}, {"a": patch})


def test_parallel_members_share_actual_finishes_and_review_conflicting_edits(tmp_path, monkeypatch):
    from core_daemon.workflow.model3d import module_build, shared_finishes

    state = _plan()
    palette = solid_surfaces.validate_palette({"coat": ["304760", .45, .2], "rim": ["eeeeee", .4, .7]})
    revised, patch = solid_surfaces.apply_palette_patch(palette, {"coat": {"color": "155789"}})
    state.update(assetType="rigid_assembly", conceptPath=str(tmp_path / "whole.png"),
                 modulePlan={"titles": {cid: cid for cid in state["order"]}, "palette": palette, "capacity": 3})
    Image.new("RGB", (64, 64)).save(state["conceptPath"])
    for cid, comp in state["components"].items():
        comp.update(material="rim", details=[], assembly=cid)
    state["sheets"] = {cid: reviewed_sheet(tmp_path, comp, file_digest(Path(state["conceptPath"])))
                       for cid, comp in state["components"].items()}
    jobs = plan.part_children(state)
    assert len(jobs) == 3
    contracts = {job["key"]: job["input"]["members"][job["key"]] for job in jobs}
    records = {cid: {"constructionVersion": 13, "purpose": "highpoly", "size": [1, 1, 1], "density": 1024,
                     "tileSize": 64, "palette": revised if cid == "a" else palette,
                     "solids": [["box", "rim", 0, 0, 0, 100, 100, 100, {"cap": "coat"} if cid != "c" else {}]]}
               for cid in state["order"]}
    calls = []

    def decide(ctx, text, check, *, files, agent):
        assert agent and set(files) == {"concept.png", "views_a.png", "views_b.png"}
        calls.append(text)
        return answered(check({"decisions": {"coat": {"source": "a", "patch": {"roughness": .31}}}}))

    monkeypatch.setattr(shared_finishes.ai, "ask", decide)
    with run_context(FakeStore(tmp_path), receipts=True) as ctx:
        drafts = module_build._compile_stage({"members": contracts, "round": 1}, "maps", records)["drafts"]
        contacts = {"ok": True, "conflicts": [], "checkedSiblings": ["a"]}
        drafts["b"].update(checks={"ok": True, "dryRunContacts": contacts}, attempts=4, review={"accept": True})
        ctx.node_id = "sync"
        outputs = {cid: {"key": cid, "status": "completed", "output": {"parts": {cid: draft}}}
                   for cid, draft in drafts.items()}
        outputs["a"]["output"]["palettePatch"] = patch
        monkeypatch.setattr(gates, "wait_children", lambda jobs: list(outputs.values()))
        result = plan.wait_parts(state)
        assert result["modulePlan"]["palette"] == revised
        fresh = result["built"]["b"]
        assert fresh["checks"]["ok"] and fresh["sha256"] == drafts["a"]["sha256"] != drafts["b"]["sha256"]
        assert fresh["checks"]["dryRunContacts"] == contacts and fresh["attempts"] == 4 and not fresh["review"]
        recipe, used = inspection.finish_recipe("b", fresh)
        assert used == {"coat", "rim"} and recipe["palette"] == revised
        assert result["built"]["c"] == drafts["c"]
        # A second answer cannot win just by being last in the job list.
        assert not calls
        other_palette, other = solid_surfaces.apply_palette_patch(palette, {"coat": {"color": "c14433"}})
        outputs["b"]["output"]["palettePatch"] = other
        # A proposal alone is not a conflicting surface. It must be in the
        # actual selected mesh. The first render of b still has the base coat.
        assert plan.wait_parts(state)["modulePlan"]["palette"] == revised and not calls

        def painted_b(values):
            source = {**records["b"], "palette": values}
            return module_build._compile_stage({"members": {"b": contracts["b"]}, "round": 1},
                                               "maps", {"b": source})["drafts"]["b"]

        conflicting = painted_b(other_palette)
        outputs["b"]["output"]["parts"]["b"] = conflicting
        for order in (["a", "b", "c"], ["c", "b", "a"]):
            monkeypatch.setattr(gates, "wait_children", lambda jobs: [outputs[cid] for cid in order])
            result = plan.wait_parts(state)
            assert result["modulePlan"]["palette"]["coat"][:2] == ["155789", .31]
            assert result["built"]["a"]["sha256"] == result["built"]["b"]["sha256"]
            assert result["built"]["c"] == drafts["c"]
            assert set(result["viewBatch"]) >= {"a", "b"}
        assert len(calls) == 1
        locked = plan.wait_parts({**state, "finishLocks": {"coat": palette["coat"]}})
        assert locked["modulePlan"]["palette"] == palette
        assert locked["built"]["a"]["sha256"] == drafts["b"]["sha256"]
        assert len(calls) == 1
        outputs["b"]["output"]["palettePatch"] = patch
        outputs["b"]["output"]["parts"]["b"] = painted_b(revised)
        unanimous = plan.wait_parts(state)
        assert unanimous["modulePlan"]["palette"] == revised and len(calls) == 1
        outputs["b"]["output"]["palettePatch"] = other
        # If a revision is discarded for failing checks, its proposal is discarded too.
        outputs["a"]["output"].pop("palettePatch")
        broken = {**conflicting, "checks": {"ok": False, "issues": ["bad map"]}}
        outputs["b"]["output"]["parts"]["b"] = broken
        previous = {**drafts["b"], "checks": {"ok": True}}
        kept = plan.wait_parts({**state, "built": {"b": previous}})
        assert "modulePlan" not in kept and ctx.doubts


@pytest.mark.parametrize("decisions", [
    {}, {"coat": {"source": "unknown"}}, {"coat": {"source": "a", "extra": 2}},
    {"coat": {"source": "b", "patch": {"roughness": 2}}}, {"coat": {"source": "a", "patch": {}}},
    {"coat": {"source": "a"}, "rim": {"source": "b"}},
])
def test_shared_finish_decision_rejects_unbound_or_incomplete_edits(decisions):
    from core_daemon.workflow.model3d import shared_finishes

    sources = {"a": ["304760", .45, .2], "b": ["ededed", .48, .4]}
    with pytest.raises(ValueError):
        shared_finishes._choices({"decisions": decisions}, {"coat": sources})


def test_assembly_geometry_uses_the_recorded_box_camera_and_authored_slots(tmp_path):
    from core_daemon.motion_edit import _load_glb, _dump_glb

    state = _plan()
    places = blockout.placements_of(state)
    path = blockout.boxes_glb(places, tmp_path / "actual.glb")
    doc = _load_glb(path)
    doc.gltf["materials"][0]["emissiveFactor"] = [.35, .25, .5]
    path.write_bytes(_dump_glb(doc))
    camera = {"target": [0, 1, 0], "distance": 20, "azimuthDeg": 0, "elevationDeg": 0,
              "image": {"aspect": [128, 128], "scale": .25, "offset": [.5, .5]}}
    state["conceptPath"] = str(tmp_path / "ref.png")
    pic = Image.new("RGBA", (128, 128))
    ImageDraw.Draw(pic).rectangle((14, 47, 114, 81), fill="white")
    pic.save(state["conceptPath"])
    with run_context(FakeStore(tmp_path)) as ctx:
        folder = ctx.new_dir()
        mask, kind = outline_review.foreground(pic)
        state["blockout"] = {"foreground": outline_review.save_mask(state, mask, kind, pic, folder),
                             "projection": camera, "box": {"iou": .625}, "placements": places}
        owners = {p["id"]: p["componentId"] for p in places}
        shot = inspection.preview(ctx, state, {"glbPath": str(path), "owners": owners}, folder, None)
        assert shot["outline"]["box"]["iou"] == .625
        # 128 × 0.25 px/m scaled by 20/19.5 to the front face.
        # Pixel centres span 98 × 32, inside the inclusive 101 × 35 reference.
        assert shot["outline"]["iou"] == round(98 * 32 / (101 * 35), 5)
        assert shot["outline"]["missingPx"] == 101 * 35 - 98 * 32
        assert shot["outline"]["extraPx"] == 0
        assert shot["parts"]["a"]["slots"][0]["emission"] == [.35, .25, .5]
        assert set(shot["outline"]["placements"]) == set(owners)
        image = ctx.run_dir / shot["views"]["front"]["images"]["emission"]
        assert np.max(np.asarray(Image.open(image))[..., :3]) > 0

        # A change of assembly frame must not be judged through the old
        # lens. Keep its distinct baseline in the history, including on resume.
        moved = {**camera, "target": [.5, 1., 0.]}
        prior = {k: v for k, v in shot["outline"].items() if k not in ("projection", "differenceSha256")}
        state.update(camera=moved, assembly={"glbPath": str(path), "inspection": {**shot, "outline": prior}})
        fresh = inspection.review_outline(ctx, state)
        assert fresh["box"]["iou"] == .625 and fresh["iou"] < shot["outline"]["iou"]
        assert fresh["projection"] == moved and prior["difference"] != fresh["difference"]
        assert state["blockout"]["projection"] == camera
        now = inspection._geometry(state, Inspector(path), ctx.new_dir(), ctx)
        assert now["iou"] == fresh["iou"] and now["differenceSha256"] == fresh["differenceSha256"]
        state["assembly"]["inspection"]["outline"] = now
        assert inspection.review_outline(ctx, state) == now
        with pytest.raises(Problem, match="复核图已改变"):
            inspection.review_outline(ctx, {**state, "camera": camera})
        (ctx.run_dir / now["difference"]).write_bytes(b"changed")
        with pytest.raises(Problem, match="复核图已改变"):
            inspection.review_outline(ctx, state)
