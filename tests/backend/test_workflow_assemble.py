"""join / iface / render / highpoly of the 3D graph with real GLB files; only the Agent CLI is a fake."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answer, install_cli, run_context
from core_daemon.ai import programs
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem
from core_daemon.workflow.model3d import assemble, blockout


@pytest.fixture
def store(tmp_path):
    # A real store: join files the assembly in the library.
    from core_daemon.store import Store

    return Store(tmp_path / "studio")


def box_part(tmp_path: Path, name: str) -> dict:
    glb = blockout.boxes_glb([{"id": name, "centerYUp": [0, 0, 0], "sizeYUp": [1, 1, 1]}], tmp_path / f"{name}.glb")
    return {"glbPath": str(glb)}


def place(pid, center, size):
    return {"id": pid, "centerYUp": center, "sizeYUp": size, "rotationYDeg": 0.0, "mirrorX": False}


def state_of(tmp_path, components, **extra):
    return {"components": components, "built": {cid: box_part(tmp_path, cid) for cid in components}, **extra}


WALL = {"id": "wall", "label": "wall", "material": "stone", "placements": [place("wall", [0, .5, 0], [4, 1, 1])]}


def skirt(center, size, embed=True):
    return {"id": "skirt", "label": "ice skirt", "material": "ice", "embedIn": ["wall"] if embed else [],
            "placements": [place("skirt", center, size)]}


def manifest_file(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"targetLengthM": 4.0, "components": [
        {"id": "wall", "interfaces": []},
        {"id": "skirt", "interfaces": [{"neighbourId": "wall", "source": "declared", "matingShape": "flat_seam",
                                        "clearanceToleranceM": 0.02}]}]}), encoding="utf-8")
    return str(path)


def joined(tmp_path, store, components, **extra):
    state = state_of(tmp_path, components, manifestPath=manifest_file(tmp_path), **extra)
    with run_context(store) as ctx:
        state.update(assemble.join(state))
        report = assemble.iface(state)["interfaces"]
    return state, report, ctx


def test_join_places_every_placement_by_name_and_never_leaves_a_part_out(tmp_path, store):
    twin = {"id": "twin", "label": "twin", "placements": [place("twin_1", [-1.5, .5, 0], [.5, 1, .5]),
                                                          place("twin_2", [1.5, .5, 0], [.5, 1, .5])]}
    state = state_of(tmp_path, {"wall": WALL, "twin": twin})
    with run_context(store) as ctx:
        out = assemble.join(state)["assembly"]
    names = {n["name"] for n in _load_glb(Path(out["glbPath"])).gltf["nodes"]}
    assert names == {"wall", "twin_1", "twin_2"}
    assert out["owners"] == {"wall": "wall", "twin_1": "twin", "twin_2": "twin"} and out["triangles"] == 36
    Path(state["built"]["twin"]["glbPath"]).unlink()
    with run_context(store) as ctx, pytest.raises(Problem, match="twin") as err:
        assemble.join(state)
    assert err.value.code == "WORKFLOW_PART_NOT_BUILT" and not ctx.doubts


def test_embedded_part_is_exempt_from_penetration_but_not_others(tmp_path, store):
    # The skirt sinks 40% of its height into the wall: penetration far above the 15% limit.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    sunk = ([0, .1, 0], [4.2, 1.0, 1.2])
    _, ok, _ = joined(tmp_path / "a", store, {"wall": WALL, "skirt": skirt(*sunk, embed=True)})
    _, strict, _ = joined(tmp_path / "b", store, {"wall": WALL, "skirt": skirt(*sunk, embed=False)})
    assert ok["ok"] is True
    assert strict["ok"] is False
    assert any("穿插" in m or "包含" in m for c in strict["interfaceChecks"] for m in c["mismatches"])


def test_fully_contained_part_is_exempt_only_when_embedded(tmp_path, store):
    inside = [0, .5, 0], [1, .5, .5]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, ok, _ = joined(tmp_path / "a", store, {"wall": WALL, "skirt": skirt(*inside, embed=True)})
    _, bad, _ = joined(tmp_path / "b", store, {"wall": WALL, "skirt": skirt(*inside, embed=False)})
    assert ok["ok"] is True
    assert bad["ok"] is False and bad["interfaceChecks"][0]["clearanceState"] == "contained"


def test_floating_embedded_part_is_still_an_error(tmp_path, store):
    _, report, _ = joined(tmp_path, store, {"wall": WALL, "skirt": skirt([0, 1.5, 0], [4, .4, 1], embed=True)})
    assert report["ok"] is False
    assert "间隙" in report["interfaceChecks"][0]["mismatches"][0] or "未接触" in report["interfaceChecks"][0]["mismatches"][0]


def test_diagnostic_view_fits_dense_geometry_without_raising_work_limits(tmp_path, store, monkeypatch):
    render = assemble.quality_render
    with run_context(store):
        out = assemble.join(state_of(tmp_path, {"wall": WALL}))
    scene = render.load_scene(Path(out["assembly"]["glbPath"]))[0]
    monkeypatch.setattr(render, "_MAX_RASTER_SAMPLES", 60000)
    with pytest.raises(ValueError, match="覆盖上限"):
        render.orbit_frame(scene, 0, 0, size=512)
    frame = render.orbit_frame(scene, 0, 0, size=512, fit_budget=True)
    assert 64 <= len(frame.rgba) < 512 and frame.rgba[:, :, 3].any()
    monkeypatch.setattr(render, "_MAX_RASTER_SAMPLES", 1)
    with pytest.raises(ValueError, match="覆盖上限"):
        render.orbit_frame(scene, 0, 0, size=512, fit_budget=True)


@pytest.fixture
def lights(monkeypatch):
    """Blender's lighting pass: writes the pictures it is told to, then raises what it is told to."""
    from core_daemon import blender

    shots = {"concept_lit.png": (21, 62, 124, 255), "studio_lit.png": (219, 61, 51, 255), "raises": None}

    def render(script, args, *, cwd, **_):
        wanted = ["concept_lit.png", *(["studio_lit.png"] if json.loads(args[2])["studioPreview"] else [])]
        for name in wanted:
            if shots[name]:
                Image.new("RGBA", (640, 640), shots[name]).save(cwd / name)
        if shots["raises"]:
            raise shots["raises"]

    monkeypatch.setattr(blender, "run", render)
    return shots


def test_render_makes_six_views_the_concept_camera_and_a_comparison(tmp_path, store, lights):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (300, 200), (255, 255, 255)).save(concept)
    state = state_of(tmp_path, {"wall": WALL, "skirt": skirt([0, 1.5, 0], [4, .4, 1])},
                     conceptPath=str(concept), camera={"azimuthDeg": 40.0, "elevationDeg": 35.0, "target": [0, .5, 0]})
    with run_context(store) as ctx:
        state.update(assemble.join(state))
        paths = assemble.render(state)["renders"]
    assert set(paths) == set(assemble.ANGLES) | {"conceptCamera", "compare"}
    for p in paths.values():
        assert Image.open(p).size[0] >= 300
    left_right = Image.open(paths["compare"]).size
    assert left_right[0] > Image.open(paths["conceptCamera"]).size[0]
    assert ctx.doubts == []
    # An edit has no concept camera: nothing is compared then, and nothing is missing.
    with run_context(store):
        assert set(assemble.render({**state, "camera": {}})["renders"]) == set(assemble.ANGLES)


def lit_state(tmp_path):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), (40, 50, 60)).save(concept)
    return state_of(tmp_path, {"wall": WALL}, conceptPath=str(concept), modulePlan={"style": "layered"},
                    camera={"azimuthDeg": 40., "elevationDeg": 30., "target": [0, .5, 0]})


def test_the_second_lighting_is_kept_beside_the_measured_frame(tmp_path, store, lights):
    state = lit_state(tmp_path)
    with run_context(store) as ctx:
        state.update(assemble.join(state))
        paths = assemble.render(state)["renders"]
    assert Image.open(paths["conceptCamera"]).getpixel((2, 2)) == (21, 62, 124)
    assert Image.open(paths["studioLight"]).getpixel((2, 2)) == (219, 61, 51) and ctx.doubts == []


def test_the_second_lighting_may_fail_with_a_doubt(tmp_path, store, lights):
    from core_daemon import blender

    lights.update({"studio_lit.png": None, "raises": blender.TimedOut("too slow")})
    state = lit_state(tmp_path)
    with run_context(store) as ctx:
        state.update(assemble.join(state))
        paths = assemble.render(state)["renders"]
    assert Image.open(paths["conceptCamera"]).getpixel((2, 2)) == (21, 62, 124) and "studioLight" not in paths
    (doubt,) = ctx.doubts
    assert doubt["nodeId"] == "render" and "too slow" in doubt["what"]


def test_no_lit_picture_from_the_concept_camera_stops_with_the_reason(tmp_path, store, lights):
    from core_daemon import blender

    lights.update({"concept_lit.png": None, "studio_lit.png": None, "raises": blender.TimedOut("too slow")})
    state = lit_state(tmp_path)
    with run_context(store):
        state.update(assemble.join(state))
        with pytest.raises(blender.BlenderError, match="too slow"):
            assemble.render(state)
        lights["raises"] = None  # it says that it is done, and there is no picture
        with pytest.raises(Problem) as err:
            assemble.render(state)
    assert err.value.code == "WORKFLOW_RENDER_FAILED"


# --- highpoly ---------------------------------------------------------------------------------------------------

def review_state(tmp_path, **extra):
    concept = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(concept)
    shot = tmp_path / "front.png"
    Image.new("RGB", (64, 64), (200, 200, 200)).save(shot)
    return {"conceptPath": str(concept), "components": {"wall": WALL, "skirt": skirt([0, .1, 0], [4, 1, 1])},
            "renders": {"front": str(shot), "compare": str(shot)},
            "assembly": {"glbPath": str(tmp_path / "a.glb"), "owners": {}}, **extra}


def write_result(data):
    def reply(instruction, work_dir):
        (Path(work_dir) / "result.json").write_text(json.dumps(data), encoding="utf-8")
        return "done"
    return reply


GOOD = {"parts": {"wall": {"seen": 1, "note": "ok"}, "skirt": {"seen": 1, "note": "ok"}}, "score": 7.5,
        "missing": [], "issues": []}


def test_placement_only_reuses_models_rechecks_interfaces_and_moves_pivots(tmp_path, store, monkeypatch):
    state = review_state(tmp_path, targetLength=5., inputKind="concept")
    state["components"]["skirt"]["joint"] = {"origin": [0., .2, 0.]}
    raw = {**GOOD, "issues": [{"componentId": "skirt", "what": "floating", "from": "placement"}],
           "changes": [{"id": "skirt", "centerYUp": [0., .05, 0.]}]}
    install_cli(monkeypatch, [write_result(raw)])
    with run_context(store):
        state.update(assemble.highpoly(state))
        decision = assemble.judge_highpoly(state)
        update = assemble.apply_highpoly(state, decision)
    assert update["rebuild"] == [] and update["reviewRound"] == 1
    assert update["components"]["skirt"]["joint"]["origin"] == pytest.approx([0, .15, 0])
    assert state["components"]["skirt"]["placements"][0]["centerYUp"] == [0., .1, 0.]
    assert assemble.route_highpoly(update) == "join"
    for bad in [[{"id": "wall", "rotationYDeg": 1}], [{"id": "skirt", "rotationYDeg": 40}],
                [{"id": "skirt", "sizeYUp": [1, 1, 1]}], [{"id": "skirt", "centerYUp": [0, 30, 1]}],
                [{"id": "skirt", "mirrorX": True}], raw["changes"] * 2]:
        with pytest.raises(ValueError):
            assemble._placement_updates(state, state["verdict"], bad)


def test_high_score_cannot_hide_missing_or_bad_interfaces(tmp_path):
    check = assemble.make_check(["wall", "skirt"])
    reported = check({**GOOD, "parts": {**GOOD["parts"], "wall": {"seen": 0}},
                      "issues": [{"componentId": "wall", "from": "placement", "what": "floating"}]})
    assert not reported["accept"] and not assemble._to_rebuild(reported)
    assert not assemble._checked_verdict({"interfaces": {"ok": False}}, check(GOOD))["accept"]
    assert [p["id"] for p in assemble.part_list(review_state(tmp_path, order=["wall"]))] == ["wall"]


def test_pivot_follows_repeated_mirrored_instances():
    left = place("l", [-1, 0, 0], [2, 1, 1])
    right = {**place("r", [1, 0, 0], [1, 1, 1]), "mirrorX": True}
    part = {"placements": [left, right], "joint": {"origin": [-2, 0, 0]}}
    assert assemble._placement_pivot(part, right) == [1.5, 0, 0]


def test_highpoly_asks_a_fresh_reviewer_and_checks_that_every_part_is_mentioned(tmp_path, store, monkeypatch):
    picked = []
    monkeypatch.setattr(programs, "another", lambda s, preferred: picked.append(preferred) or "other_cli")
    incomplete = {**GOOD, "parts": {"wall": {"seen": 1}}}
    fake = install_cli(monkeypatch, [write_result(incomplete), write_result(GOOD)])
    with run_context(store):
        out = assemble.highpoly(review_state(tmp_path, cli="builder_cli"))
    assert picked == ["builder_cli"] and {c["cli"] for c in fake.calls} == {"other_cli"}
    assert len(fake.calls) == 2 and "not mentioned" not in fake.calls[0]["instruction"]
    assert "skirt" in fake.calls[1]["instruction"] and "ice skirt" in fake.calls[0]["instruction"]
    assert {"concept.png", "compare.png", "front.png"} <= set(fake.calls[0]["files"])
    assert out["verdict"]["accept"] is True and out["verdict"]["score"] == 7.5
    assert out["bestAssembly"]["score"] == 7.5


def test_highpoly_refuses_bad_answers_and_fails_after_two_repeats(tmp_path, store, monkeypatch):
    from core_daemon.store import Problem

    bad = {**GOOD, "issues": [{"componentId": "wall", "what": "x", "from": "paint"}]}
    install_cli(monkeypatch, [write_result(bad)] * 3)
    with run_context(store), pytest.raises(Problem):
        assemble.highpoly(review_state(tmp_path))


def test_missing_part_means_not_accepted_even_with_a_good_score(tmp_path, store, monkeypatch):
    install_cli(monkeypatch, [write_result({**GOOD, "score": 9, "missing": ["skirt"]})])
    with run_context(store):
        out = assemble.highpoly(review_state(tmp_path))
    assert out["verdict"]["accept"] is False and out["verdict"]["missing"] == ["skirt"]


def test_restoring_best_assembly_restores_its_artifacts_and_interfaces(tmp_path, store, monkeypatch):
    from core_daemon.workflow.model3d.state import replace_artifacts

    first = review_state(tmp_path)
    first["built"] = {"wall": {"glbPath": "one.glb", "materials": {"side": "first"}, "others": [{}]}}
    first["interfaces"] = {"ok": True}
    install_cli(monkeypatch, [write_result({**GOOD, "score": 6})])
    with run_context(store):
        result = assemble.highpoly(first)
        later = {**first, **result, "interfaces": {"ok": False}, "reviewRound": 2,
                 "built": {"wall": {"glbPath": "two.glb", "review": {}}, "other": {}}}
        restored = assemble.apply_highpoly(later, {"action": "approve", "sourceChannel": "autopilot"})
    assert restored["interfaces"] == first["interfaces"]
    assert replace_artifacts(later["built"], restored["built"]) == {
        "wall": {"glbPath": "one.glb", "materials": {"side": "first"}}}


def test_best_assembly_is_kept_by_score(tmp_path, store, monkeypatch):
    first = review_state(tmp_path)
    install_cli(monkeypatch, [write_result({**GOOD, "score": 7}), write_result({**GOOD, "score": 5}),
                              write_result({**GOOD, "score": 8})])
    with run_context(store):
        a = assemble.highpoly(first)
        second = {**first, **a, "assembly": {"glbPath": "second.glb"}}
        b = assemble.highpoly(second)
        assert "bestAssembly" not in b and a["bestAssembly"]["assembly"]["glbPath"].endswith("a.glb")
        third = {**second, **b, "assembly": {"glbPath": "third.glb"}}
        c = assemble.highpoly(third)
    assert c["bestAssembly"]["assembly"]["glbPath"] == "third.glb"


def verdict(score, issues=(), missing=()):
    return {"score": score, "issues": list(issues), "missing": list(missing),
            "accept": score >= 6 and not missing}


def issue(cid, origin, what="bad"):
    return {"componentId": cid, "what": what, "from": origin}


def test_judge_accepts_and_reworks_only_named_parts_until_the_limit(tmp_path, store):
    base = review_state(tmp_path)
    assert assemble.judge_highpoly({**base, "verdict": verdict(7)}) == {"action": "approve"}
    bad = {**base, "verdict": verdict(4, [issue("skirt", "shape", "spikes are one cone"), issue("wall", "placement")])}
    with run_context(store, max_rework=2):
        decision = assemble.judge_highpoly(bad)
        assert decision == {"action": "revise", "selectedParts": ["skirt"]}
        update = assemble.apply_highpoly(bad, decision)
        assert update["rebuild"] == ["skirt"] and update["buildFeedback"] == {"skirt": "spikes are one cone"}
        assert update["buildFrom"] == "shape" and update["reviewRound"] == 1
        assert assemble.route_highpoly({**bad, "history": update["history"]}) == "wait_parts"
        assert assemble.judge_highpoly({**bad, "reviewRound": 2}) == {"action": "approve"}
        assert assemble.judge_highpoly({**bad, "reviewRound": 1})["action"] == "revise"


def test_mixed_rework_preserves_the_geometry_of_material_only_parts(tmp_path):
    from core_daemon.workflow.model3d import plan

    state = {**review_state(tmp_path), "assetType": "rigid_assembly", "verdict": verdict(4, [
        issue("skirt", "shape", "spikes missing"), issue("wall", "mat", "too dark"),
    ])}
    update = assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["skirt", "wall"], "note": "keep ice"})
    specs = plan.part_children({**state, **update})
    assert {child["key"]: child["input"]["start"] for child in specs} == {"skirt": "shape", "wall": "mat"}
    assert update["buildFeedback"]["wall"] == "too dark; keep ice"


def test_missing_part_is_rebuilt_and_material_issue_restarts_at_mat(tmp_path, store):
    base = review_state(tmp_path)
    with run_context(store):
        gone = {**base, "verdict": verdict(8, missing=["skirt"])}
        assert assemble.judge_highpoly(gone)["selectedParts"] == ["skirt"]
        dull = {**base, "verdict": verdict(5, [issue("wall", "mat", "too shiny")])}
        update = assemble.apply_highpoly(dull, assemble.judge_highpoly(dull))
    assert update["buildFrom"] == "mat" and update["rebuild"] == ["wall"]


def test_exhausted_rework_keeps_the_best_assembly_marks_failed_and_writes_doubts(tmp_path, store):
    best = {"score": 6.5, "assembly": {"glbPath": "best.glb"}, "verdict": verdict(6.5, [issue("wall", "placement")]),
            "renders": {"front": "x.png"}}
    state = {**review_state(tmp_path), "verdict": verdict(4, [issue("skirt", "shape", "floats")], ["wall"]),
             "reviewRound": 2, "bestAssembly": best}
    with run_context(store, max_rework=2) as ctx:
        decision = assemble.judge_highpoly(state)
        assert decision == {"action": "approve"}
        update = assemble.apply_highpoly(state, {**decision, "sourceChannel": "autopilot"})
    assert update["passed"] is False and update["assembly"] == {"glbPath": "best.glb"}
    assert {d["componentId"] for d in ctx.doubts} == {"skirt", "wall"}
    assert assemble.route_highpoly({**state, "history": update["history"]}) is None


def test_a_person_gets_the_assembly_that_they_approved(tmp_path, store):
    best = {"score": 6.5, "assembly": {"glbPath": "best.glb"}, "verdict": verdict(6.5), "renders": {}}
    state = {**review_state(tmp_path), "verdict": verdict(4, [issue("skirt", "shape", "floats")]), "bestAssembly": best}
    with run_context(store) as ctx:
        update = assemble.apply_highpoly(state, {"action": "approve", "sourceChannel": "in_app"})
    assert "assembly" not in update and "built" not in update and update["passed"] is False
    assert [d["what"] for d in ctx.doubts] == ["floats"], "what the review found in this very model stays in sight"


@pytest.mark.parametrize("accepted", [True, False])
def test_the_best_assembly_is_not_restored_without_a_part_accepted_since(tmp_path, store, accepted):
    best = {"score": 6.5, "assembly": {"glbPath": "best.glb"}, "verdict": verdict(6.5), "renders": {}, "interfaces": {"ok": True},
            "built": {"wall": {"glbPath": "one.glb"}}}
    state = {**review_state(tmp_path), "verdict": verdict(4, [issue("skirt", "shape", "floats")]), "bestAssembly": best,
             "built": {"wall": {"glbPath": "two.glb", "accepted": accepted}, "gone": None}}
    with run_context(store):
        update = assemble.apply_highpoly(state, {"action": "approve", "sourceChannel": "autopilot"})
    assert ("assembly" in update, "built" in update) == (not accepted, not accepted)


def test_an_assembly_from_before_a_change_a_person_asked_for_is_no_longer_the_best(tmp_path, store, monkeypatch):
    best = {"score": 9, "round": 0, "assembly": {"glbPath": "before.glb"}, "verdict": verdict(9), "renders": {}}
    state = {**review_state(tmp_path), "verdict": verdict(4, [issue("skirt", "shape", "floats")]), "bestAssembly": best, "reviewRound": 1}
    install_cli(monkeypatch, [write_result({**GOOD, "score": 3})])
    with run_context(store):
        assert assemble.apply_highpoly(state, {"action": "approve", "sourceChannel": "autopilot"})["assembly"] == best["assembly"]
        state["personRound"] = 1
        assert "assembly" not in assemble.apply_highpoly(state, {"action": "approve", "sourceChannel": "autopilot"})
        assert assemble.highpoly(state)["bestAssembly"]["round"] == 1, "whatever it scores"


def test_accepted_model_passes_and_review_lists_renders(tmp_path):
    state = {**review_state(tmp_path), "verdict": verdict(8)}
    assert assemble.apply_highpoly(state, {"action": "approve"})["passed"] is True
    request = assemble.review_highpoly(state)
    assert request["kind"] == "viewport_review" and len(request["items"]) == 2


# --- touch-up ops -----------------------------------------------------------------------------------------------

class FakeRecords:
    def __init__(self, ops):
        self.ops = ops

    def edits(self, run_id):
        assert run_id == "run1"
        return self.ops


def install_edits(monkeypatch, calls):
    import shutil
    import sys
    import types

    from core_daemon import workflow

    def apply_to_glb(src, ops, out_dir):
        calls.append([op["id"] for op in ops])
        target = Path(out_dir) / "edited.glb"
        shutil.copyfile(src, target)
        return {"path": str(target), "applied": ["e1"], "reconfirm": ["e2"], "notes": ["moved the left tower"]}

    module = types.ModuleType("core_daemon.workflow.edits")
    module.apply_to_glb = apply_to_glb
    monkeypatch.setitem(sys.modules, "core_daemon.workflow.edits", module)
    monkeypatch.setattr(workflow, "edits", module, raising=False)


def test_join_applies_enabled_touch_ups_and_turns_reconfirm_into_doubts(tmp_path, store, monkeypatch):
    calls: list = []
    install_edits(monkeypatch, calls)
    ops = [{"id": "e1", "tool": "part", "enabled": True, "target": {"part": "wall"}, "params": {"mirrorCopy": True}},
           {"id": "e2", "tool": "part", "enabled": True, "target": {"part": "skirt"}, "params": {}},
           {"id": "e3", "tool": "part", "enabled": False, "target": {"part": "wall"}, "params": {}}]
    state = state_of(tmp_path, {"wall": WALL, "skirt": skirt([0, 1.5, 0], [4, .4, 1])})
    with run_context(store) as ctx:
        ctx.records = FakeRecords(ops)
        out = assemble.join(state)["assembly"]
    assert calls == [["e1", "e2"]]
    assert out["glbPath"].endswith("edited.glb") and Path(out["glbPath"]).is_file()
    assert out["owners"]["wall_mirror"] == "wall"
    from core_daemon.workflow import applied_edits
    assert [op["id"] for op in applied_edits.applied(out)] == ["e1", "e2"]
    assert applied_edits.base_model(out) not in (None, out["glbPath"])
    assert ctx.logs == ["moved the left tower"]
    assert [(d["componentId"], d["nodeId"]) for d in ctx.doubts] == [("skirt", "join")]
    assert "手工修改" in ctx.doubts[0]["what"]


def test_join_without_enabled_ops_does_not_touch_the_model(tmp_path, store, monkeypatch):
    calls: list = []
    install_edits(monkeypatch, calls)
    state = state_of(tmp_path, {"wall": WALL})
    with run_context(store) as ctx:
        ctx.records = FakeRecords([{"id": "e3", "tool": "part", "enabled": False}])
        out = assemble.join(state)["assembly"]
    assert not calls and out["glbPath"].endswith("assembly.glb")


def test_joint_ops_become_declared_joints_in_the_interface_check(tmp_path, store):
    state, _, _ = joined(tmp_path, store, {"wall": WALL, "skirt": skirt([0, 1.5, 0], [4, .4, 1])})
    op = {"id": "j1", "tool": "joint", "enabled": True, "target": {"part": "skirt"},
          "params": {"type": "hinge", "axis": [1, 0, 0], "range": [0, 40], "parent": "wall"}}
    manifest = assemble.interface_manifest(state, [op])
    skirt_row = next(r for r in manifest["components"] if r["id"] == "skirt")
    assert skirt_row["interfaces"][-1]["joint"]["type"] == "hinge"
    assert skirt_row["interfaces"][-1]["neighbourId"] == "wall"
    with run_context(store) as ctx:
        ctx.records = FakeRecords([op, {**op, "id": "j2", "enabled": False}])
        report = assemble.iface(state)["interfaces"]
    assert report["joints"]["joints"] and report["joints"]["joints"][0]["name"] == "skirt"


def test_a_person_selects_placements_and_their_part_types_are_rebuilt(tmp_path, store):
    from core_daemon.store import Problem

    base = review_state(tmp_path)
    owners = {"wall": "wall", "skirt_1": "skirt", "skirt_2": "skirt"}
    state = {**base, "assembly": {**(base.get("assembly") or {}), "owners": owners},
             "verdict": verdict(7)}
    with run_context(store):
        update = assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["skirt_2", "skirt_1"],
                                                 "note": "make the spikes sharper"})
        assert update["rebuild"] == ["skirt"] and update["buildFeedback"] == {"skirt": "make the spikes sharper"}
        with pytest.raises(Problem):
            assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["ground_plane"]})
        with pytest.raises(Problem):
            assemble.apply_highpoly(state, {"action": "revise", "selectedParts": []})


def test_join_stores_the_assembly_in_the_library_and_a_rework_is_its_next_version(tmp_path, store):
    def join(sub, components, **extra):
        (tmp_path / sub).mkdir()
        with run_context(store):
            return assemble.join(state_of(tmp_path / sub, components, **extra))["assembly"]

    first = join("a", {"wall": WALL})
    assert first["assetId"] and store.asset(first["assetId"])
    assert join("b", {"wall": WALL})["assetId"] == first["assetId"]
    moved = {**WALL, "placements": [{**WALL["placements"][0], "centerYUp": [0.3, 0.5, 0]}]}
    second = join("c", {"wall": moved}, assembly=first)["assetId"]
    assert second != first["assetId"]
    assert {row["asset"] for row in store.history(second)} == {first["assetId"], second}


@pytest.mark.parametrize("stage", ["join", "iface", "render"])
def test_draft_assembly_inspectable_without_library_pollution(tmp_path, store, stage):
    file=Path(box_part(tmp_path,stage)["glbPath"])
    with run_context(store) as ctx:
        draft=assemble.save_stage(ctx,{},file,stage)
        assert store.asset(draft["id"])["workflowIntermediate"]
        assert not store.list_assets()
        final=store.import_path(file,source="local",name="final.glb")
        assert draft["id"]==final["id"]
        assemble.save_stage(ctx,{},file,stage)
    assert [r["id"] for r in store.list_assets()]==[final["id"]]
    assert not store.asset(final["id"]).get("workflowIntermediate")
