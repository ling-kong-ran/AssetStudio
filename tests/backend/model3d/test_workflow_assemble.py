"""join / iface / render / highpoly of the 3D graph with real GLB files; only the Agent CLI is a fake."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from PIL import Image

from _workflow_model3d_helpers import apertured_mesh, assert_shown, given_pictures, install_cli, measured_drawings, run_context
from core_daemon import ai
from core_daemon.ai import programs
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem, Store
from core_daemon.workflow import applied_edits
from core_daemon.workflow.model3d import assemble, blockout


@pytest.fixture(autouse=True)
def nobody_watches_it_turn(monkeypatch):
    """Who looks at an assembly that turns round: tests/backend/workflow/test_media_review.py."""
    monkeypatch.setattr(ai, "media_types", lambda ctx, **_: frozenset())


@pytest.fixture
def store(tmp_path):
    # A real store: join files the assembly in the library.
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


SUNK, INSIDE, FLOATING = ([0, .1, 0], [4.2, 1.0, 1.2]), ([0, .5, 0], [1, .5, .5]), ([0, 1.5, 0], [4, .4, 1])


@pytest.mark.parametrize("where, embed, mismatch", [
    pytest.param(SUNK, True, None, id="sunk-and-embedded"),
    pytest.param(SUNK, False, "穿插|包含", id="sunk"),
    pytest.param(INSIDE, True, None, id="inside-and-embedded"),
    pytest.param(INSIDE, False, "包含", id="inside"),
    pytest.param(FLOATING, True, "间隙|未接触", id="floating-though-embedded"),
])
def test_only_an_embedded_part_may_sink_into_its_neighbour_and_none_may_float(tmp_path, store, where, embed, mismatch):
    _, report, _ = joined(tmp_path, store, {"wall": WALL, "skirt": skirt(*where, embed=embed)})
    found = " ".join(m for check in report["interfaceChecks"] for m in check["mismatches"])
    assert report["ok"] is (mismatch is None), found
    assert mismatch is None or re.search(mismatch, found), found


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


GOOD = {"visualPass": True, "parts": {"wall": {"seen": 1, "note": "ok"}, "skirt": {"seen": 1, "note": "ok"}}, "score": 7.5,
        "missing": [], "issues": []}


@pytest.mark.parametrize("source", ["concept", "text"])
def test_placement_only_reuses_models_rechecks_interfaces_and_moves_pivots(tmp_path, store, monkeypatch, source):
    state = review_state(tmp_path, targetLength=5., inputKind=source, prompt="Match the seam on the hidden side.")
    state["components"]["skirt"]["joint"] = {"origin": [0., .2, 0.]}
    raw = {**GOOD, "issues": [{"componentId": "skirt", "what": "floating", "from": "placement"}],
           "changes": [{"id": "skirt", "centerYUp": [0., .05, 0.]}]}
    reviewer = install_cli(monkeypatch, [write_result(raw)])
    with run_context(store):
        state.update(assemble.highpoly(state))
        assert state["prompt"] in reviewer.calls[0]["instruction"]
        decision = assemble.judge_highpoly(state)
        update = assemble.apply_highpoly(state, decision)
    assert update["rebuild"] == [] and update["reviewRound"] == 1
    assert update["components"]["skirt"]["joint"]["origin"] == pytest.approx([0, .15, 0])
    assert state["components"]["skirt"]["placements"][0]["centerYUp"] == [0., .1, 0.]
    assert assemble.route_highpoly(update) == "join"
    for bad in [[{"id": "wall", "rotationYDeg": 1}], [{"id": "skirt", "centerYUp": [0, 30, 1]}],
                [{"id": "skirt", "mirrorX": True}], raw["changes"] * 2]:
        with pytest.raises(ValueError):
            assemble._placement_updates(state, state["verdict"], bad)
    # The reviewer sees the picture: how far a piece has to turn or grow is the reviewer's to say.
    wide = assemble._placement_updates(state, state["verdict"], [{"id": "skirt", "rotationYDeg": 40, "sizeYUp": [1, 1, 1]}])
    [placed] = wide["skirt"]["placements"]
    assert placed["rotationYDeg"] == 40 and placed["sizeYUp"] == [1, 1, 1]


def test_high_score_cannot_hide_missing_or_bad_interfaces(tmp_path):
    check = assemble.make_check(["wall", "skirt"])
    reported = check({**GOOD, "parts": {**GOOD["parts"], "wall": {"seen": 0}},
                      "issues": [{"componentId": "wall", "from": "placement", "what": "floating"}]})
    assert not reported["accept"] and not assemble._to_rebuild(reported)
    assert not assemble._checked_verdict({"interfaces": {"ok": False}}, check(GOOD))["accept"]
    said_missing = check({**GOOD, "score": 9, "missing": ["skirt"]})
    assert said_missing["accept"] is False and said_missing["missing"] == ["skirt"]
    with pytest.raises(ValueError, match='"from"'):
        check({**GOOD, "issues": [{"componentId": "wall", "what": "x", "from": "paint"}]})
    assert [p["id"] for p in assemble.part_list(review_state(tmp_path, order=["wall"]))] == ["wall"]


def test_highpoly_explains_when_a_passing_score_still_needs_a_person(tmp_path, store, monkeypatch):
    monkeypatch.setattr(assemble, "_max_rework", lambda: 2)
    verdict = {**GOOD, "accept": False,
               "issues": [{"componentId": "wall", "from": "shape", "what": "visible mismatch"}]}
    state = review_state(tmp_path, order=["wall", "skirt"], verdict=verdict)
    with run_context(store):
        first = assemble.review_highpoly(state)
        assert not first["personOnly"] and "reworkLimitReached" not in first["data"]["reviewDetails"]
        ordinary = assemble.review_highpoly({**state, "reviewRound": 1})
        assert ordinary["personOnly"] and ordinary["data"]["reviewDetails"]["reworkLimitReached"] == 1
        critical = {**verdict, "issues": [{**verdict["issues"][0], "priority": "critical"}]}
        assert not assemble.review_highpoly({**state, "reviewRound": 1, "verdict": critical})["personOnly"]
        last = assemble.review_highpoly({**state, "reviewRound": 2})
        assert last["personOnly"]
        details = last["data"]["reviewDetails"]
        assert details["visualPass"] is True and "threshold" not in details
        assert details["reworkLimitReached"] == 2 and details["problems"]["shape"] == 1
        passed = assemble.review_highpoly({**state, "reviewRound": 2, "verdict": {**GOOD, "accept": True}})
        assert not passed["personOnly"] and "reworkLimitReached" not in passed["data"]["reviewDetails"]


def test_stationary_pivot_retains_exact_coordinates_after_numeric_round_trip():
    first = {"id": "unit", "centerYUp": [.3, 0, 0], "sizeYUp": [.4, 1, 1]}
    origin = [.1, 0, 0]
    part = {"joint": {"origin": origin}, "placements": [first]}
    resized = {**first, "centerYUp": [.5, 0, 0], "sizeYUp": [.8, 1, 1]}
    assert assemble._placement_pivot(part, resized) == origin
    moved = {**resized, "centerYUp": [.51, 0, 0]}
    assert assemble._placement_pivot(part, moved) == pytest.approx([.11, 0, 0])
    assert assemble._placement_pivot(part, {**moved, "pivotYUp": [.2, 0, 0]}) == [.2, 0, 0]


def test_pivot_follows_repeated_mirrored_instances():
    left = place("l", [-1, 0, 0], [2, 1, 1])
    right = {**place("r", [1, 0, 0], [1, 1, 1]), "mirrorX": True}
    part = {"placements": [left, right], "joint": {"origin": [-2, 0, 0]}}
    assert assemble._placement_pivot(part, right) == [1.5, 0, 0]


def test_highpoly_asks_a_fresh_reviewer_and_checks_that_every_part_is_mentioned(tmp_path, store, monkeypatch):
    picked = []
    monkeypatch.setattr(programs, "another", lambda s, builder=None: picked.append(builder) or "other_cli")
    incomplete = {**GOOD, "parts": {"wall": {"seen": 1}}}
    fake = install_cli(monkeypatch, [write_result(incomplete), write_result(GOOD)])
    with run_context(store):
        out = assemble.highpoly(review_state(tmp_path, cli="builder_cli"))
    assert set(picked) == {None} and {c["cli"] for c in fake.calls} == {"other_cli"}
    assert len(fake.calls) == 2 and "not mentioned" not in fake.calls[0]["instruction"]
    assert "skirt" in fake.calls[1]["instruction"] and "ice skirt" in fake.calls[0]["instruction"]
    assert {"concept.png", "compare.png", "front.png"} <= set(fake.calls[0]["files"])
    assert out["verdict"]["accept"] is True and out["verdict"]["score"] == 7.5
    assert out["bestAssembly"]["score"] == 7.5


def test_a_part_that_went_on_with_open_faults_keeps_the_whole_from_being_approved(tmp_path, store, monkeypatch):
    install_cli(monkeypatch, [write_result(GOOD)])
    fault = {"view": "top", "fix": "shape", "what": "lid too flat", "priority": "major"}
    state = review_state(tmp_path, built={"wall": {"viewReview": {"passed": False, "handedOn": True, "faults": [fault]}},
                                          "skirt": {"viewReview": {"passed": True, "minor": [{**fault, "what": "soft edge"}]}}},
                         reworks={"wall": 2})
    with run_context(store, max_rework=2) as ctx:
        state.update(assemble.highpoly(state))
        opened, = state["verdict"]["issues"]
        assert (opened["componentId"], opened["what"], opened["source"]) == ("wall", "lid too flat", "partReview")
        assert not state["verdict"]["accept"]
        assemble.apply_highpoly({**state, "verdict": {**GOOD, "accept": True}}, {"action": "approve"})
        assert ["soft edge" in row["what"] for row in ctx.doubts if row["componentId"] == "skirt"] == [True]


def test_the_reviewer_of_the_whole_sees_what_the_person_gave_besides(tmp_path, store, monkeypatch):
    given = given_pictures(tmp_path)
    fake = install_cli(monkeypatch, [write_result({**GOOD, "parts": {}}), write_result(GOOD)])
    with run_context(store):
        assemble.highpoly(review_state(tmp_path, pictures=given))
    assert len(fake.calls) == 2
    for call in fake.calls:  # also when its first answer goes back
        assert_shown(call, given)


def test_a_reviewer_repairing_only_the_material_evidence_keeps_the_brief_and_photographs(tmp_path, store, monkeypatch):
    from core_daemon.workflow.model3d import assembly_review

    brief = "Leave both sides unchanged. Do not add markings."
    given = given_pictures(tmp_path)
    axes = assembly_review.AXES
    notes = {k: {"note": "visible contours", "view": "front"} for k in ("score", *axes)}
    notes["brief"] = {"status": "met", "note": "sides match", "view": "front"}
    notes["materials"] = {"view": "viewerPbr"}
    notes["lighting"]["view"] = "viewerPbr"
    first = {**GOOD, "assessment": notes, "grades": dict.fromkeys(axes, 7)}
    repair = {"assessment": {"materials": {"note": "plain surface"}}}
    fake = install_cli(monkeypatch, [write_result(first), write_result(repair)])
    with run_context(store) as ctx:
        state = review_state(ctx.new_dir(), prompt=brief, pictures=given, modulePlan={"reviewMode": assembly_review.MODE})
        state["order"] = list(state["components"])
        state["renders"]["viewerPbr"] = state["renders"]["front"]
        out = assemble.highpoly(state)
    assert len(fake.calls) == 2
    for call in fake.calls:
        assert brief in call["instruction"] and "viewerPbr.png" in call["files"]
        assert_shown(call, given)
    assert "partial correction" in fake.calls[1]["instruction"]
    assert out["verdict"]["score"] == GOOD["score"] and out["verdict"]["grades"] == first["grades"]
    assert out["verdict"]["assessment"]["materials"] == {"view": "viewerPbr", "note": "plain surface"}


def test_assembly_review_explains_only_bound_reference_conflicts_without_assuming_a_mesh_fault(tmp_path, store, monkeypatch):
    sheet = measured_drawings(tmp_path, "wall", apertured_mesh(tmp_path), other_mesh=apertured_mesh(tmp_path, False))
    fake = install_cli(monkeypatch, [write_result(GOOD)])
    with run_context(store):
        out = assemble.highpoly(review_state(tmp_path, sheets={"wall": sheet, "retired": sheet}))
    text = fake.calls[0]["instruction"]
    assert '"wall": {"front/back"' in text and '"enclosedIoU": 0.0' in text and "retired" not in text
    assert "between the references" in text and out["verdict"]["accept"]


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
            "visualPass": not issues and not missing, "accept": not issues and not missing}


def issue(cid, origin, what="bad"):
    return {"componentId": cid, "what": what, "from": origin}


def test_verified_placement_at_the_limit_requires_an_explicit_recheck(tmp_path, store, monkeypatch):
    from core_daemon.workflow.model3d import assembly_review

    local = {"before": {"iou": .81}, "after": {"iou": .9}}
    changes = {"skirt": skirt([.1, .1, 0], [4, 1, 1])}
    state = review_state(tmp_path, reviewRound=2, verdict={
        **verdict(7, [issue("skirt", "placement")]), "accept": False,
        "placementUpdates": changes, "localFit": local, "evidence": {"modelSha256": "reviewed"},
    })
    action = {"action": "revise", "formValues": {"applyPlacements": True}}
    with run_context(store, max_rework=2):
        question = assemble.review_highpoly(state)
        assert question["personOnly"] and question["data"]["placementFit"]["after"] == .9
        with pytest.raises(Problem, match="高模"):
            assemble.validate_highpoly(action, state)
        with pytest.raises(Problem):
            assemble.validate_highpoly({**action, "action": "approve"}, state)
        monkeypatch.setattr(assembly_review, "still_current", lambda _, proof: proof["modelSha256"] == "reviewed")
        assemble.validate_highpoly(action, state)
        updated = assemble.apply_highpoly(state, action)
        assert not updated["rebuild"] and updated["components"] == changes
        assert "passed" not in updated and "built" not in updated
        assert updated["history"][-1]["localFit"] == local
        assert assemble.route_highpoly(updated) == "join"


def test_judge_accepts_and_reworks_only_named_parts_until_the_limit(tmp_path, store):
    base = review_state(tmp_path)
    good = {**base, "verdict": verdict(8)}
    assert assemble.judge_highpoly(good) == {"action": "approve"}
    assert assemble.apply_highpoly(good, {"action": "approve"})["passed"] is True
    request = assemble.review_highpoly(good)
    assert request["kind"] == "viewport_review" and len(request["items"]) == 2
    bad = {**base, "verdict": verdict(4, [issue("skirt", "shape", "spikes are one cone"), issue("wall", "placement")])}
    with run_context(store, max_rework=2):
        decision = assemble.judge_highpoly(bad)
        assert decision == {"action": "revise", "selectedParts": ["skirt"]}
        update = assemble.apply_highpoly(bad, decision)
        assert update["rebuild"] == ["skirt"] and update["buildFeedback"] == {"skirt": "spikes are one cone"}
        assert update["buildFrom"] == "shape" and update["reviewRound"] == 1
        assert assemble.route_highpoly({**bad, "history": update["history"]}) == "wait_parts"
        assert assemble.judge_highpoly({**bad, "reviewRound": 2}) == {"action": "approve"}
        # One round for what can be seen, the second only for what no model may have.
        assert assemble.judge_highpoly({**bad, "reviewRound": 1}) == {"action": "approve"}
        hole = {**issue("skirt", "shape", "open back"), "priority": "critical"}
        again = {**base, "reviewRound": 1, "verdict": verdict(4, [hole, issue("wall", "mat", "too dark")])}
        assert assemble.judge_highpoly(again) == {"action": "revise", "selectedParts": ["skirt"]}
        assert assemble.judge_highpoly({**again, "reviewRound": 2}) == {"action": "approve"}
        # Both reviews draw on the same count. What a person asks for starts it anew.
        by_itself = {**decision, "sourceChannel": "autopilot"}
        assert assemble.apply_highpoly(bad, by_itself)["reworks"] == {"skirt": 1}
        counted = {**bad, "reworks": {"skirt": 1, "wall": 2}}
        assert assemble.apply_highpoly(counted, by_itself)["reworks"] == {"skirt": 2, "wall": 2}
        assert assemble.apply_highpoly(counted, {"action": "revise", "selectedParts": ["wall"]})["reworks"] == {"skirt": 1, "wall": 0}
        gone = {**base, "verdict": verdict(8, missing=["skirt"])}
        assert assemble.judge_highpoly(gone)["selectedParts"] == ["skirt"]
        dull = {**base, "verdict": verdict(5, [issue("wall", "mat", "too shiny")])}
        update = assemble.apply_highpoly(dull, assemble.judge_highpoly(dull))
        assert update["buildFrom"] == "mat" and update["rebuild"] == ["wall"]


def test_mixed_rework_preserves_the_geometry_of_material_only_parts(tmp_path):
    from core_daemon.workflow.model3d import plan

    state = {**review_state(tmp_path), "assetType": "rigid_assembly", "verdict": verdict(4, [
        issue("skirt", "shape", "spikes missing"), issue("wall", "mat", "too dark"),
    ])}
    update = assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["skirt", "wall"], "note": "keep ice"})
    specs = plan.part_children({**state, **update})
    assert {child["key"]: child["input"]["start"] for child in specs} == {"skirt": "shape", "wall": "mat"}
    assert update["buildFeedback"]["wall"] == "too dark; keep ice"
    # Words on one of the pictures count as those in the box do, and a picture that is only marked takes nothing away.
    for note, wanted in (("greener", "too dark; - left: greener"), ("", "too dark")):
        update = assemble.apply_highpoly(state, {"action": "revise", "selectedParts": ["wall"], "itemDecisions": {"left": {"accept": False, "note": note}}})
        assert update["buildFeedback"]["wall"] == wanted


def test_what_a_person_circles_on_the_model_reaches_whoever_builds_the_part_again(tmp_path, store):
    from core_daemon.workflow.model3d import plan

    views = []
    for number, shade in enumerate((60, 180)):
        Image.new("RGB", (80, 60), (shade, 0, 0)).save(tmp_path / f"snip-{number}.png")
        views.append(str(tmp_path / f"snip-{number}.png"))
    state = {**review_state(tmp_path), "assetType": "rigid_assembly", "verdict": verdict(4, [issue("wall", "shape", "too low")])}
    said = {"action": "revise", "selectedParts": ["wall"], "note": "here"}
    with run_context(store):
        update = assemble.apply_highpoly(state, {**said, "viewportSnips": views})
        silent = assemble.apply_highpoly({**state, **update}, said)
    (again,) = plan.part_children({**state, **update})
    assert again["input"]["circled"] == views
    # The next round is about something else: what was circled before goes with it no more.
    assert not silent["circled"] and "circled" not in plan.part_children({**state, **update, **silent})[0]["input"]
    # Nobody would look at it when no part is built again, and that is said.
    assemble.validate_highpoly({**said, "viewportSnips": views}, state)
    for other in ({"action": "approve"}, {"action": "revise", "formValues": {"restore": {}}}):
        with pytest.raises(Problem, match="圈出的画面"):
            assemble.validate_highpoly({**other, "viewportSnips": views}, state)


def test_turntable_notes_follow_the_chosen_part_and_the_exact_previous_version(store, tmp_path):
    import numpy as np
    from core_daemon.vfx import film
    from core_daemon.workflow.model3d import plan, surface

    state = state_of(tmp_path, {"wall": WALL, "skirt": skirt(*SUNK)}, assetType="rigid_assembly")
    with run_context(store, mode="manual") as ctx:
        state.update(assemble.join(state))
        state.update(assemble.render(state))
        # The person still gets all frames when the AI accepts no media.
        seen = assemble._turntable(ctx, state, {})
        assert seen["decision"] == "skipped"
        assert assemble._turntable(ctx, state, {}) == seen
        state["verdict"] = {**verdict(9, []), "mediaReview": seen}
        shown = assemble.review_highpoly(state)["data"]
        assert shown["clip"]["version"] == 1 and shown["previousClip"] is None
        assert shown["frameTargets"] == [{"id": "wall", "label": "wall"}, {"id": "skirt", "label": "ice skirt · skirt"}]
        assert shown["frames"] == [0, 15, 30, 45]
        screen = ctx.run_dir / shown["clip"]["src"]
        marks = [{"frame": 0, "target": "skirt", "note": "不要改颜色"},
                 {"frame": 15, "target": "wall", "note": "leave size unchanged"}]
        answer = {"action": "revise", "formValues": {"frameNotes": marks}}
        assemble.validate_highpoly(answer, state)
        update = assemble.apply_highpoly(state, answer)
        assert update["rebuild"] == ["skirt", "wall"]
        parts = {j["key"]: j["input"] for j in plan.part_children({**state, **update})}
        expected = film.picked(screen, [0, 15])
        for this, other in (marks, marks[::-1]):
            part = parts[this["target"]]
            assert this["note"] in part["request"] and other["note"] not in part["request"]
            only = f"orbit_{this['frame']}.png"
            assert list(part["orbitPictures"]) == [only] and only in part["request"]
            files = {}
            assert only in surface.add_faulty(part, files)
            with Image.open(files[only]) as picture:
                np.testing.assert_array_equal(picture, expected[this["frame"]])
        assert not np.array_equal(expected[0], expected[15])
        after = assemble.review_highpoly({**state, **update})["data"]
        assert after["previousClip"] == seen["clip"] and after["frameNotes"] == marks
        # A later answer without notes must not send old frames on a new assignment.
        later = assemble.apply_highpoly({**state, **update}, {"action": "revise", "selectedParts": ["skirt"], "note": "new"})
        job, = plan.part_children({**state, **update, **later})
        assert "orbitPictures" not in job["input"] and job["input"]["request"] == "new"
        wrong = {**state, "assembly": {**state["assembly"], "glbPath": state["built"]["wall"]["glbPath"]}}
        with pytest.raises(Problem, match="模型已变更"):
            assemble.apply_highpoly(wrong, answer)
        screen.write_bytes(b"replaced")
        with pytest.raises(Problem, match="审片文件已变更"):
            assemble.apply_highpoly(state, answer)


@pytest.mark.parametrize("row", [
    {"frame": 0, "note": "no target"}, {"frame": 0, "note": "unknown", "target": "not_in_this_version"},
    {"frame": 0, "note": "removed", "target": "skirt"}, {"frame": 60, "note": "past end", "target": "wall"},
])
def test_bad_orbit_notes_never_trigger_an_unrelated_rework(tmp_path, row):
    state = review_state(tmp_path, order=["wall"], verdict={"mediaReview": {"clip": {"src": "x.webm", "count": 60}}})
    with pytest.raises(Problem) as error:
        assemble.validate_highpoly({"action": "revise", "formValues": {"frameNotes": [row]}}, state)
    assert error.value.status == 422
    valid = {"frameNotes": [{"frame": 0, "target": "wall", "note": "something"}]}
    with pytest.raises(Problem, match="视频批注"):
        assemble.validate_highpoly({"action": "revise", "formValues": valid}, {**state, "verdict": {}})
    with pytest.raises(Problem, match="单独提交"):
        assemble.validate_highpoly({"action": "revise", "formValues": {**valid, "restore": {}}}, state)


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
    assert [op["id"] for op in applied_edits.applied(out)] == ["e1", "e2"]
    assert applied_edits.base_model(out) not in (None, out["glbPath"])
    assert ctx.logs == ["moved the left tower"]
    assert [(d["componentId"], d["nodeId"]) for d in ctx.doubts] == [("skirt", "join")]
    assert "手工修改" in ctx.doubts[0]["what"]

    with run_context(store) as ctx:
        ctx.records = FakeRecords([ops[2]])
        untouched = assemble.join(state)["assembly"]
    assert len(calls) == 1 and untouched["glbPath"].endswith("assembly.glb")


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


def test_draft_assembly_inspectable_without_library_pollution(tmp_path, store):
    file = Path(box_part(tmp_path, "join")["glbPath"])
    with run_context(store) as ctx:
        draft = assemble.save_stage(ctx, {}, file, "join")
        assert store.asset(draft["id"])["workflowIntermediate"]
        assert not store.list_assets()
        final = store.import_path(file, source="local", name="final.glb")
        assert draft["id"] == final["id"]
        assemble.save_stage(ctx, {}, file, "join")
    assert [r["id"] for r in store.list_assets()] == [final["id"]]
    assert not store.asset(final["id"]).get("workflowIntermediate")
