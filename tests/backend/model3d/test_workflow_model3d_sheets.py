"""Drawing child graph: draw, sheetcheck, blueprint, with the real component_sheets checks; only the CLI and the
image channel are fakes."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import (answer, assert_shown, camera_checks, fake_sheet_png, given_pictures,
                                       install_cli, run_context, sheet_observations)
from core_daemon import ai
from core_daemon.ai import agent_pictures, channels, programs
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import sheet_camera, sheets
from core_daemon.workflow.model3d.state import replace_sheets
from image_channel import painter

SIZE = [2.0, 1.0, 1.0]


def component(**extra):
    return {
        "id": "tower", "label": "Tower", "description": "a round tower", "details": ["roof", "door"],
        "placements": [{"id": "t1", "centerYUp": [0, 0.5, 0], "sizeYUp": SIZE}], "cropBox": [0.1, 0.1, 0.5, 0.5],
        **extra,
    }


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "catalog")


@pytest.fixture
def concept(tmp_path):
    """A grey picture with one clear dark shape."""
    path = tmp_path / "concept.png"
    image = Image.new("RGB", (400, 300), (200, 200, 200))
    image.paste((10, 50, 20), (50, 35, 190, 110))
    image.save(path)
    return str(path)


def test_planned_parallel_handoff_respects_global_outline_and_existing_interrupts(store, concept, monkeypatch):
    from core_daemon.workflow import registry

    registry.load_builtin()
    parts = {k: component(id=k, material="base", drawingMethod="projection") for k in ("box", "frame")}
    state = {"inputKind": "text", "order": list(parts), "components": parts, "conceptPath": concept,
             "modulePlan": {"palette": {"base": []}}, "pipelineDrawings": True}

    def barrier(*args, **kwargs):
        raise RuntimeError("separate drawing wait")

    monkeypatch.setattr(gates, "wait_children", barrier)
    monkeypatch.setattr(gates, "answering", lambda: False)
    with drawing(store, mode="auto"):
        assert [job["key"] for job in sheets.wait_sheets(state)["drawingJobs"]] == list(parts)
        pending = {**state, "blockout": {"pendingOutline": "registered"}}
        handoff = sheets.wait_sheets(pending)
        assert [job["key"] for job in handoff["drawingJobs"]] == list(parts)
        assert sheets.route_wait_sheets({**pending, **handoff}) is None
        assert sheets.route_wait_sheets(pending) == "blockout"
        monkeypatch.setattr(gates, "answering", lambda: True)
        with pytest.raises(RuntimeError, match="separate drawing wait"):
            sheets.wait_sheets(state)
    monkeypatch.setattr(gates, "answering", lambda: False)
    with drawing(store, mode="every"):
        with pytest.raises(RuntimeError, match="separate drawing wait"):
            sheets.wait_sheets(pending)


def test_parallel_mesh_candidates_must_return_to_the_exact_drawing_check_before_join():
    from core_daemon.workflow.model3d import assemble, blockout, plan

    block = {"pendingOutline": "proof", "builtDuringDrawings": True}
    state = {"blockout": block, "order": ["one"], "sheets": {"one": {"sha256": "original"}}}
    assert plan.route_wait_parts(state) == "blockout"
    with pytest.raises(Problem, match="轮廓复测"):
        assemble.join(state)
    incomplete = {**state, "sheets": {}, "blockout": {**block, "hull": {"drawings": {"one": None}},
                                                        "pendingOutline": None, "verifyGeometry": True}}
    with pytest.raises(Problem, match="轮廓复测"):
        assemble.join(incomplete)
    del block["pendingOutline"]
    block.update(hull={"drawings": {"one": "other"}}, passed=False, verifyGeometry=True, layout={"focus": ["one"]})
    with pytest.raises(Problem, match="轮廓复测"):
        assemble.join(state)
    block["hull"]["drawings"]["one"] = "original"
    with pytest.raises(Problem, match="轮廓复测"):
        assemble.highpoly(state)  # Missing final projection stops before the orbit review session.
    assert blockout.judge_blockout(state) == {"action": "fallback"}
    assert blockout.route_blockout(state) == "wait_views"
    assert plan.route_wait_parts(state) is None
    block["layout"]["blockers"] = ["opening"]
    with pytest.raises(Problem, match="轮廓复测"):
        blockout.route_blockout(state)
    with pytest.raises(Problem, match="轮廓复测"):
        assemble.join(state)
    state["history"] = [{"node": "blockout", "decision": "replan"}]
    assert blockout.route_blockout(state) == "split"


def drawing(store, **kwargs):
    return run_context(store, receipts=True, **kwargs)


class Channel:
    """The image model: returns the pictures it is told to (an exception is raised), records what it was asked."""

    def __init__(self, monkeypatch, pictures):
        self.pictures = list(pictures)
        self.prompts: list[str] = []
        self.refs: list[list[bytes]] = []
        monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: {
            "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})
        painter(monkeypatch, self.draw)

    def draw(self, prompt, refs):
        self.prompts.append(prompt)
        self.refs.append(refs)
        picture = self.pictures.pop(0) if len(self.pictures) > 1 else self.pictures[0]
        if isinstance(picture, BaseException):
            raise picture
        return picture


def no_channel(monkeypatch):
    monkeypatch.setattr(channels, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: (cli or "claude", "mock"))


def blank_png():
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (240, 240, 250)).save(buffer, format="PNG")
    return buffer.getvalue()


def ask(monkeypatch, *answers):
    """The person's answers, in order. Returns the questions."""
    asked, left = [], list(answers)
    monkeypatch.setattr(gates, "ask_person", lambda question: (asked.append(question), {"action": left.pop(0)})[1])
    monkeypatch.setattr(gates, "task_id", lambda: "t")
    return asked


def test_draw_crops_enlarges_and_draws_a_checked_sheet(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    with drawing(store):
        update = sheets.draw({"component": component(), "conceptPath": concept})
    sheet = update["sheet"]
    assert Path(sheet["path"]).is_file() and len(sheet["sha256"]) == 64 and update["round"] == 1
    assert sheet["check"]["ok"] is True
    assert min(Image.open(sheet["cropPath"]).size) >= sheets.CROP_MIN_SIDE
    assert "a round tower" in channel.prompts[0] and "roof" in channel.prompts[0]
    assert "front pointing down" in channel.prompts[0] and "top view 2.00" in channel.prompts[0]
    assert sheets.component_sheets.oblique_camera() in channel.prompts[0]
    assert "isometric perspective" not in channel.prompts[0]
    assert len(channel.prompts) == 1


def test_a_sheet_drawn_smaller_than_asked_for_is_said_with_its_part(store, concept, monkeypatch):
    with Image.open(io.BytesIO(fake_sheet_png(SIZE))) as drawn:
        width, height = drawn.size
    assert width * height < 2048 * 2048, "the channel is asked for 2048 × 2048"
    Channel(monkeypatch, [fake_sheet_png(SIZE)])
    with drawing(store) as ctx:
        sheets.draw({"component": component(), "conceptPath": concept})
    (doubt,) = ctx.doubts
    assert doubt["componentId"] == "tower" and f"{width} × {height}" in doubt["what"] and "2048 × 2048" in doubt["what"]


def test_the_drawing_and_its_check_show_what_the_person_gave_besides(store, concept, monkeypatch, tmp_path):
    channel, given = Channel(monkeypatch, [fake_sheet_png(SIZE)]), given_pictures(tmp_path)
    cli = install_cli(monkeypatch, [answer(CHECKLIST)] * 2)
    state = {"component": component(), "conceptPath": concept, "pictures": given}
    with drawing(store):
        for note in (None, "a taller roof"):  # the first drawing, and the one after a person sent it back
            if note:
                state.update(sheets.apply_blueprint(state, {"action": "revise", "note": note}))
            state.update(sheets.draw(state))
            assert channel.refs[-1][-3:] == [Path(row["path"]).read_bytes() for row in given]
            assert f"Reference {len(channel.refs[-1])} is the moment at 1.5 s of a video the person gave." in channel.prompts[-1]
            state.update(sheets.sheetcheck(state))
            state.update(sheets.blueprint(state))
            assert_shown(cli.calls[-1], given)
    (spec,) = sheets.sheet_children({"components": {"tower": component()}, "order": ["tower"], "conceptPath": concept, "pictures": given})
    assert spec["input"]["pictures"] == given


def test_a_wrong_sheet_fails_the_program_check_and_is_drawn_again_with_the_reason(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE, wrong_top=True)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        state.update(sheets.draw(state))
        assert len(channel.prompts) == 1  # drawing it again is up to the check that follows, not to this step
        state.update(sheets.sheetcheck(state))
        check = state["sheet"]["check"]
        assert check["ok"] is False and check["reasons"]
        judged = sheets.judge_sheetcheck(state)
        assert judged["action"] == "revise" and judged["note"]
        state.update(sheets.apply_sheetcheck(state, judged))
        assert sheets.route_sheetcheck(state) == "draw"
        channel.pictures, channel.prompts, refused = [fake_sheet_png(SIZE)], [], Path(state["sheet"]["path"]).read_bytes()
        state.update(sheets.draw(state))
    assert len(channel.prompts) == 1 and judged["note"] in channel.prompts[0]
    assert len(channel.refs[0]) == 3 and channel.refs[1][:2] == channel.refs[0][:2], "the concept and the crop as before"
    assert channel.refs[1][2:] == [refused, channel.refs[0][-1]] and "Reference 3 is the last drawing of this sheet" in channel.prompts[0]
    assert state["round"] == 2 and state["sheet"]["attempts"] == 2 and state["sheet"]["feedback"] is None
    assert state["sheet"]["check"]["ok"] is True


def test_an_agent_that_draws_gets_the_concept_the_crop_and_only_this_parts_feedback(store, concept, monkeypatch, agent_draws):
    no_channel(monkeypatch)
    calls = []

    def draws(ctx, by, prompt, refs):
        calls.append((prompt, refs))
        return fake_sheet_png(SIZE)

    monkeypatch.setattr(agent_pictures, "picture", draws)
    state = {"component": component(), "conceptPath": concept, "round": 1, "sheet": {}}
    with drawing(store) as ctx:
        state.update(sheets.apply_blueprint(state, {"action": "revise", "note": "same scale", "itemDecisions": {
            "other": {"note": "remove pipes"}, "tower": {"note": "move door to left"}}}))
        update = sheets.draw(state)
    (prompt, refs), = calls
    assert "same scale" in prompt and "move door to left" in prompt and "remove pipes" not in prompt
    assert str(SIZE) in prompt and refs[0] == Path(concept) and len(refs) == 3 and refs[2].name == "cameras.png"
    assert ai.drawn(ctx, "sheet:tower:2") is not None and update["sheet"]["check"]["ok"] is True
    assert Path(update["sheet"]["path"]).is_file() and not ctx.doubts
    assert update["sheet"]["componentId"] == "tower"


@pytest.mark.parametrize("mode", ["auto", "key"])
def test_visible_primitive_still_has_a_sheet_before_any_build(store, concept, monkeypatch, mode):
    comp = component(primitive="box", label="A", details=["flat face"])
    comp["placements"][0]["imageBox"] = comp.pop("cropBox")
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    with drawing(store, mode=mode):
        update = sheets.draw({"component": comp, "conceptPath": concept})
    item = update["sheet"]
    assert Path(item["cropPath"]).is_file() and Path(item["path"]).is_file()
    assert not item.get("approved") and not item.get("verified") and len(channel.prompts) == 1


@pytest.mark.parametrize("extra, mode", [
    ({"primitive": None}, "auto"), ({"joint": {"type": "hinge"}}, "auto"), ({"inferred": ["back"]}, "auto"),
    ({"backend": "tripo"}, "auto"), ({"cropBox": [0, 0, 0.005, 0.05]}, "auto"), ({}, "key"),
])
def test_draw_keeps_complex_tiny_online_and_reviewed_parts(store, concept, monkeypatch, extra, mode):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    with drawing(store, mode=mode):
        update = sheets.draw({"component": {**component(primitive="box"), **extra}, "conceptPath": concept})
    assert len(channel.prompts) == 1 and not update["sheet"].get("direct")


@pytest.mark.parametrize("modular", [False, True])
def test_draws_even_clear_parts_and_reuses_only_real_sheets(store, concept, monkeypatch, modular):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    state = {
        "inputKind": "concept", "conceptPath": concept,
        "modulePlan": {"titles": {"frame": "Frame"}} if modular else None,
        "components": {"tower": component(primitive="box", details=["flat face"])}, "order": ["tower"],
        "sheets": {"tower": {"direct": True, "approved": True}},
    }

    def draw_children(specs):
        assert [s["key"] for s in specs] == ["tower"]
        result = {**specs[0]["input"], **sheets.draw(specs[0]["input"])}
        result["sheet"].update(verdict=sheet_observations(result["component"]), verified=True, approved=True)
        return [{"key": "tower", "output": sheets.sheet_output(result)}]

    monkeypatch.setattr(gates, "wait_children", draw_children)
    monkeypatch.setattr(gates, "answering", lambda: False)
    with drawing(store):
        result = sheets.wait_sheets(state)
        sheet = result["sheets"]["tower"]
        assert Path(sheet["path"]).is_file() and len(channel.prompts) == 1
        sheet["approved"] = True
        assert not sheets.sheet_children({**state, "sheets": result["sheets"]})


def test_a_drawn_sheet_is_used_again_when_the_step_runs_again(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        first = sheets.draw(state)
        again = sheets.draw(state)
    assert again["sheet"]["sha256"] == first["sheet"]["sha256"] and len(channel.prompts) == 1


def test_a_failed_drawing_stops_with_the_reason_of_the_provider_and_the_retry_draws_it(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [Problem(402, "quota used up", code="IMAGE_QUOTA"), fake_sheet_png(SIZE)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store) as ctx:
        with pytest.raises(Problem) as err:
            sheets.draw(state)
        assert "quota used up" in str(err.value) and not ctx.doubts
        assert Path(sheets.draw(state)["sheet"]["path"]).is_file()
    assert len(channel.prompts) == 2


def test_a_picture_that_is_no_sheet_is_asked_for_again_by_the_retry(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [*[blank_png()] * 3, fake_sheet_png(SIZE)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        with pytest.raises(Problem, match="tower") as err:
            sheets.draw(state)
        assert err.value.code == "WORKFLOW_DRAW_FAILED" and len(channel.prompts) == 3
        assert Path(sheets.draw(state)["sheet"]["path"]).is_file()
    assert len(channel.prompts) == 4


@pytest.mark.parametrize("ending, told", [(Problem(503, "cut off", code="CHANNEL_UNUSABLE"), Problem), (KeyboardInterrupt("cut off"), KeyboardInterrupt)], ids=repr)
def test_a_drawing_that_was_cut_off_is_asked_for_again_without_a_question(store, concept, monkeypatch, ending, told):
    channel = Channel(monkeypatch, [ending, ending, fake_sheet_png(SIZE)])
    asked = ask(monkeypatch)
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        for _ in range(2):
            with pytest.raises(told, match="cut off"):
                sheets.draw(state)
        update = sheets.draw(state)
    assert not asked and Path(update["sheet"]["path"]).is_file() and len(channel.prompts) == 3


def test_nobody_to_draw_stops_the_part_and_makes_no_sheet(store, concept, monkeypatch):
    no_channel(monkeypatch)
    with drawing(store) as ctx:
        with pytest.raises(Problem) as err:
            sheets.draw({"component": component(), "conceptPath": concept})
    assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and err.value.status == 422 and "生图渠道" in str(err.value)
    assert not ctx.doubts
    assert not sheets.accepted({"approved": True, "verdict": {"accept": True}}, component(), "")
    assert not sheets.accepted(None, component(), "")


def test_the_run_stops_before_the_first_sheet_when_nobody_can_draw(store, concept, monkeypatch):
    no_channel(monkeypatch)
    started = []

    def wait(specs):
        started.append([s["key"] for s in specs])
        return [{"key": s["key"], "status": "completed",
                 "output": {"sheet": {"direct": True, "approved": True, "cropPath": "c.png"}, "cropPath": "c.png"}} for s in specs]

    monkeypatch.setattr(gates, "wait_children", wait)
    monkeypatch.setattr(gates, "answering", lambda: False)
    parts = {"box": component(id="box", primitive="box", details=[]), "tower": component(), "gate": component(id="gate")}
    state = {"components": parts, "order": list(parts), "conceptPath": concept, "inputKind": "concept"}
    with drawing(store):
        with pytest.raises(Problem) as err:
            sheets.wait_sheets(state)
        assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "3 个零件" in str(err.value) and not started
        for extra in ({}, {"modulePlan": {"titles": {"a": "A"}}}):
            with pytest.raises(Problem) as err:
                sheets.wait_sheets({**state, "order": ["box"], **extra})
            assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and not started
        # A whole assembly cannot stand in for the independent drawings.
        with pytest.raises(Problem) as err:
            sheets.wait_sheets({**state, "inputKind": "sheet", "sheetPath": "given.png"})
        assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and not started
    with drawing(store, mode="key"), pytest.raises(Problem) as err:
        sheets.wait_sheets(state)
    assert "3 个零件" in str(err.value)  # whoever reviews the sheets gets one for every part


def test_the_start_of_a_run_says_that_nobody_can_draw(store, concept, monkeypatch):
    no_channel(monkeypatch)
    with drawing(store) as ctx:
        sheets.warn_undrawn(ctx, {"inputKind": "sheet", "sheetPath": "given.png"})
        assert ctx.logs == []
        sheets.warn_undrawn(ctx, {"inputKind": "concept"})
        assert len(ctx.logs) == 1 and "画四视图" in ctx.logs[0]
        Channel(monkeypatch, [])
        sheets.warn_undrawn(ctx, {"inputKind": "concept"})
        assert len(ctx.logs) == 1


def test_a_new_drawing_replaces_the_old_one_whole():
    prior = {"tower": {"path": "bad.png", "verdict": {"accept": False}}, "wall": {"path": "keep.png"}}
    merged = replace_sheets(prior, {"tower": {"path": "new.png"}})
    assert merged == {"tower": {"path": "new.png"}, "wall": {"path": "keep.png"}}
    assert replace_sheets(merged, {"tower": None}) == {"wall": prior["wall"]}


def test_sheetcheck_of_a_sheet_given_by_the_user(store, tmp_path):
    given = tmp_path / "given.png"
    given.write_bytes(fake_sheet_png(SIZE))
    state = {"component": component(), "sheet": {"path": str(given), "sha256": sheets._file_sha(given)}}
    assert sheets.enter_sheet(state) == "sheetcheck"
    assert sheets.enter_sheet({"component": component()}) == "draw"
    with run_context(store):
        update = sheets.sheetcheck(state)
    assert update["sheet"]["check"]["ok"] is True and len(update["sheet"]["sha256"]) == 64


CHECKLIST = {
    "copies": {"iso": 1, "top": 1, "front": 1, "right": 1},
    "cameras": camera_checks(),
    "direction": {"status": "yes", "note": ""}, "isolated": {"status": "yes", "note": ""},
    "details": [{"id": 1, "status": "yes", "note": "visible in top"}, {"id": 2, "status": "unsure", "note": "small"}],
}


def blueprint_state(tmp_path):
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(fake_sheet_png(SIZE))
    return {"component": component(), "sheet": {"path": str(sheet), "sha256": sheets._file_sha(sheet), "check": {"ok": True, "reasons": []}},
            "conceptPath": str(tmp_path / "c.png")}


def test_measured_fitted_origin_respects_independent_instance_axes_and_does_not_move_them():
    from copy import deepcopy

    from core_daemon import solid_model
    from core_daemon.workflow.model3d import assemble

    size = [2, 1, 1]
    shells = solid_model.construct([["box", "finish", 20, 0, 0, 80, 100, 100]], size)
    frame = solid_model.construction_frame(shells, size)
    assert frame["originFraction"] == pytest.approx([-.25, 0, 0])
    assert frame["scale"] == pytest.approx([1.25, 1, 1])
    a = {"id": "instanceA", "sizeYUp": size, "centerYUp": [5, 6, 7]}
    b = dict(a, id="instanceB", sizeYUp=[4, 1, 1], rotationYDeg=90, mirrorX=True)
    state = {"components": {"p": {"placements": [a, b]}, "q": {"placements": [dict(a, id="other")]}},
             "built": {"p": {"constructionFrame": frame}, "q": {}}}
    before = deepcopy(state)
    result = assemble._review_instances(state)
    assert result["p"][0]["operationOriginOffsetYUp"] == pytest.approx([-.5, 0, 0])
    assert result["p"][1]["operationOriginOffsetYUp"] == pytest.approx([0, 0, -1])
    straight, mirrored = (np.array(p["operationPercentPerWorldMM"]) for p in result["p"])
    np.testing.assert_allclose(straight, np.diag([.04, .1, .1]))
    np.testing.assert_allclose(mirrored @ [0, 0, 10], [.2, 0, 0], atol=1e-12)
    assert "operationOriginOffsetYUp" not in result["q"][0]
    assert "operationPercentPerWorldMM" not in result["q"][0]
    assert state == before


@pytest.mark.parametrize("width", [1.25, 1.2500004])
def test_resizing_a_verified_drawing_reuses_only_its_operations_not_its_approval(store, concept, monkeypatch, width):
    import json

    from core_daemon.workflow.model3d import assembly_review, drawing_draft, inspection, module_build, plan, sheet_camera

    comp = component(drawingMethod="projection", material="stone")
    palette = {"stone": ["737373", .4, .2]}
    solids = [["box", "stone", 0, 0, 0, 100, 100, 100]]
    approved = {**CHECKLIST, "details": [dict(d, status="yes", note="confirmed") for d in CHECKLIST["details"]],
                "copies": {**CHECKLIST["copies"], "back": 1},
                "cameras": {**camera_checks(), "back": {"status": "yes", "note": "confirmed"}}}
    cli = install_cli(monkeypatch, [answer({"solids": solids, "extraViews": ["back"]}), answer(approved),
                                    answer(approved)])
    shared = {"components": {"tower": comp}, "order": ["tower"], "conceptPath": concept,
              "modulePlan": {"style": "unpolished", "palette": palette}, "prompt": "not painted"}
    with drawing(store):
        child = sheets.sheet_children(shared)[0]["input"]
        child.update(sheets.draw(child))
        child.update(sheets.sheetcheck(child))
        child.update(sheets.blueprint(child))
        child.update(sheets.apply_blueprint(child, sheets.judge_blueprint(child)))
        old = child["sheet"]
        assert sheets.verified(old, comp)
        shared["sheets"] = {"tower": old}
        updated = {**comp, "placements": [dict(comp["placements"][0], sizeYUp=[width, 1., 1.])]}
        changed, _ = plan.invalidated(shared, {"tower": updated}, shared["modulePlan"])
        assert set(changed) == {"tower"}
        revision = {**shared, "components": {"tower": updated}, "sheets": {},
                    "projectionSeeds": sheets.projection_seeds(shared, changed)}
        revision = json.loads(json.dumps(revision))
        assert sheets.pending_sheets(revision) == ["tower"]
        new_palette = {"stone": ["238090", .6, .3]}
        revised = {**revision, "modulePlan": {**revision["modulePlan"], "palette": new_palette}}
        changed_job = sheets.sheet_children(revised)[0]["input"]
        assert changed_job["projectionSeed"]["sha256"] == old["sha256"]
        changed_job.update(sheets.draw(changed_job))
        new_recipe = drawing_draft.read(changed_job["sheet"], "tower")
        assert new_recipe["solids"] == solids and new_recipe["palette"] == new_palette
        assert not sheets.verified(changed_job["sheet"]) and len(cli.calls) == 2
        revised["modulePlan"]["style"] = "updated"
        assert "projectionSeed" not in sheets.sheet_children(revised)[0]["input"]
        for incompatible in (dict(revision, prompt="different requirement"),
                             dict(revision, components={"tower": dict(updated, description="changed")})):
            assert "projectionSeed" not in sheets.sheet_children(incompatible)[0]["input"]
        job = sheets.sheet_children(revision)[0]["input"]
        assert job["projectionSeed"]["sha256"] == old["sha256"] and not job["sheet"]
        job.update(sheets.draw(job))
        sheet = job["sheet"]
        assert sheet["check"]["ok"] and len(cli.calls) == 2
        assert sheet["sha256"] != old["sha256"] and sheet["binding"] != old["binding"]
        assert set(sheet["extraViews"]) == {"back"}
        assert not sheets.verified(sheet, updated) and not sheet.get("verdict")
        with pytest.raises(Problem):
            sheets.apply_blueprint(job, {"action": "approve"})
        job.update(sheets.sheetcheck(job))
        job.update(sheets.blueprint(job))
        job.update(sheets.apply_blueprint(job, sheets.judge_blueprint(job)))
        assert len(cli.calls) == 3 and sheets.accepted(job["sheet"], updated, sheets._source(revision))
        sheet = job["sheet"]
        assert drawing_draft.read(old, "tower")["size"] == SIZE
        assert drawing_draft.read(job["sheet"], "tower")["size"] == [width, 1., 1.]
        batch = dict(revision, members={"tower": job}, design=shared["modulePlan"])
        drawings = module_build._drawing_sources(batch, ["tower"], {})
        assert drawings == {"tower": solids}
        # Checkpoints made with the old writer rounded the contract but not the board.
        legacy = {"schemaVersion": 1, "id": "tower", "sheetSha256": sheet["sha256"],
                  "bounds": {"sizeYUp": [round(width, 6), 1., 1.]}}
        current = dict(legacy, schemaVersion=2, bounds={"sizeYUp": [width, 1., 1.]})

        def resume(contract, part=updated):
            member = dict(job, component=part, contract=contract)
            return module_build._drawing_sources(dict(batch, members={"tower": member}), ["tower"], {})

        assert resume(legacy) == resume(current) == drawings
        # The contract can be published before this member's job has returned.
        # Only an unbound slot can be completed. The provisional checkpoint stays unchanged.
        pending = dict(current, sheetSha256=None)
        assert plan.bind_pending_sheet(batch, pending, updated, sheet) == current
        assert pending["sheetSha256"] is None
        for wrong in (dict(pending, id="other"), dict(pending, bounds={}),
                      dict(pending, sourceSheetPath="different.png")):
            with pytest.raises(Problem, match="四视图与当前设计不符"):
                plan.bind_pending_sheet(batch, wrong, updated, sheet)
        for unreviewed in (dict(sheet, approved=False), dict(sheet, componentId="other"), dict(sheet, binding="other")):
            with pytest.raises(Problem, match="四视图与当前设计不符"):
                plan.bind_pending_sheet(batch, pending, updated, unreviewed)
        pinned = dict(current, sheetSha256="changed")
        assert plan.bind_pending_sheet(batch, pinned, updated, sheet) is pinned
        with pytest.raises(Problem):
            resume(pinned)
        # Exercise actual dispatch, including the provisional on-disk manifest.
        work = dict(revision, assetType="rigid_assembly", targetLength=width, inputKind="text",
                    modulePlan=None, sheets={})
        _, provisional = plan._master_contract(gates.context(), work)
        dispatched = dict(work, manifestPath=str(provisional), sheets={"tower": sheet})
        spec, = plan.part_children(dispatched)
        assert spec["input"]["contract"]["sheetSha256"] == sheet["sha256"]
        assert plan._part_contracts(dispatched)["tower"]["sheetSha256"] is None
        _, completed = plan._master_contract(gates.context(), dispatched)
        assert completed != provisional
        assert plan._part_contracts(dict(dispatched, manifestPath=str(completed)))["tower"]["sheetSha256"] == sheet["sha256"]
        # The design and the primary board have already been checked. Build the final mesh
        # without a second design session, but do not inherit any review from the drawing.
        member = dict(job, component=updated, contract=current, start="shape")
        initial = dict(batch, members={"tower": member}, drafts={}, round=0,
                       design=dict(batch["design"], reviewMode=assembly_review.MODE))
        if width == round(width, 6):
            # A child interrupted after dispatch but before it ever compiled can be recovered
            # from its verified inputs, without buying another design session.
            initial["members"] = {"tower": dict(member, contract=pending)}
            with monkeypatch.context() as patch:
                patch.setattr(gates, "retrying", lambda: True)
                initial.update(module_build.module_shape(initial))
            assert initial["members"]["tower"]["contract"] == current
        else:
            initial.update(module_build.module_shape(initial))
        built = module_build.module_maps(initial)["drafts"]["tower"]
        recipe = inspection.read_recipe("tower", built, with_model=True)
        assert built["constructionFrame"] == drawing_draft.read(sheet, "tower")["constructionFrame"]
        assert built["constructionFrame"]["originFraction"] == pytest.approx([0, 0, 0])
        assert recipe["drawingSourceSha256"] == sheet["draftSource"]["sha256"]
        assert recipe["solids"] == solids and "viewReview" not in built
        assert not sheet_camera.from_draft(sheet, built["sha256"])
        assert len(cli.calls) == 3
        assert module_build._dimensions(dict(job, contract=legacy)) == [width, 1., 1.]
        for bad in (dict(legacy, id="other"), dict(legacy, sheetSha256="changed"), dict(current, bounds={}),
                    dict(legacy, bounds={"sizeYUp": [1.250001, 1., 1.]}),
                    dict(current, bounds={"sizeYUp": [width + 1e-8, 1., 1.]})):
            with pytest.raises(Problem, match="四视图与当前设计不符"):
                resume(bad)
        with pytest.raises(Problem, match="四视图与当前设计不符"):
            resume(legacy, dict(updated, placements=[dict(updated["placements"][0], sizeYUp=[width + 1e-8, 1., 1.])]))
        if width != round(width, 6):
            with pytest.raises(Problem, match="四视图与当前设计不符"):
                resume(dict(legacy, schemaVersion=2))
        assert not module_build._drawing_sources(batch, ["tower"], {"tower": solids})
        for patch in ({}, {"edit": {"0": {"cx": 2}}}):
            made = module_build._validate_answer({"drawingPatches": {"tower": patch}}, batch,
                                                 ["tower"], {}, drawings)["tower"]
            assert made["drawingSourceSha256"] == sheet["draftSource"]["sha256"]
            assert made["solids"][0][2] == (2 if patch else 0)
        for bad in ({"drawingPatches": {"other": {}}}, {"drawingPatches": {"tower": {}}, "members": drawings}):
            with pytest.raises(ValueError, match="drawingPatches"):
                module_build._validate_answer(bad, batch, ["tower"], {}, drawings)
        assert drawings == {"tower": [["box", "stone", 0, 0, 0, 100, 100, 100]]}
        with pytest.raises(Problem, match="投影草稿"):
            drawing_draft.read(dict(sheet, draftSource=old["draftSource"]), "tower")
        Path(sheet["draftSource"]["path"]).write_text("{}", encoding="utf8")
        with pytest.raises(Problem, match="投影草稿"):
            module_build._drawing_sources(batch, ["tower"], {})


def test_draft_reuse_respects_revisions_and_does_not_hide_invalid_high_mesh(store, monkeypatch):
    from core_daemon.workflow.model3d import assembly_review, module_build

    row = {"component": component(), "contract": {"id": "tower"}, "sheet": {"draftSource": {"sha256": "source"}}}
    state = {"members": {"tower": row}, "design": {"reviewMode": assembly_review.MODE,
                                                    "palette": {"stone": ["737373", .4, .2]}}}
    drawings = {"tower": [["box", "stone", 0, 0, 0, 100, 100, 100]]}
    with drawing(store) as ctx:
        for delta in ({"round": 1}, {"corrections": {"tower": "revise"}}, {"circled": ["tower"]}):
            assert not module_build._approved_drafts(ctx, {**state, **delta}, drawings)
        for key in ("request", "previous", "circled", "assemblyRevision"):
            edited = {**state, "members": {"tower": dict(row, **{key: "change"})}}
            assert not module_build._approved_drafts(ctx, edited, drawings)
        assert not ctx.doubts
        assert not module_build._approved_drafts(ctx, state, {"tower": [["box", "absent", 0, 0, 0, 100, 100, 100]]})
        assert len(ctx.doubts) == 1 and ctx.doubts[0]["componentId"] == "tower"
        assert "absent" in ctx.doubts[0]["what"]
        monkeypatch.setattr(module_build.gates, "retrying", lambda: True)
        assert not module_build._approved_drafts(ctx, state, drawings)


@pytest.mark.parametrize("case", ["auto", "manual", "changed", "unbuildable"])
def test_rejected_projection_can_be_patched_locally_but_needs_fresh_evidence(store, concept, monkeypatch, case):
    from core_daemon.workflow.model3d import drawing_draft

    comp = component(id="fold", description="panel", details=["slot", "flat edge"], drawingMethod="projection", material="body")
    palette = {"body": ["324789", .7, .1]}
    slot = ["box", "body", 22, 7, 0, 20, 55, 130]
    box = ["box", "body", 0, 0, 0, 100, 100, 100]
    fix = {"edit": {"0": {"difference": [slot]}}} if case != "unbuildable" else {"edit": {"0": {"w": -1}}}
    refusal = {**CHECKLIST, "details": [{"id": 1, "status": "no", "note": "front lacks slot"}],
               "drawingMethod": "projection", "shapePatch": fix}
    accepted = {**CHECKLIST, "details": [{"id": 1, "status": "yes", "note": "front slot"}]}
    positive = {"id": 2, "status": "yes", "note": "straight edge on the right"}
    refusal["details"].append(positive)
    accepted["details"].append({"id": 2, "confirm": True} if case == "auto" else positive)
    redesign = {"solids": [[*box, {"difference": [slot]}]]}
    cli = install_cli(monkeypatch, [answer({"solids": [box]}), answer(refusal),
                                    *([] if case == "auto" else [answer(redesign)]), answer(accepted)])
    shared = {"components": {"fold": comp}, "order": ["fold"], "conceptPath": concept,
              "prompt": "retain the aperture", "modulePlan": {"style": "flat", "palette": palette}}
    with drawing(store):
        state = sheets.sheet_children(shared)[0]["input"]
        state.update(sheets.draw(state))
        state.update(sheets.sheetcheck(state))
        state.update(sheets.blueprint(state))
        old = state["sheet"]
        assert "geometry.json" in cli.calls[1]["files"] and not sheets.verified(old)
        assert old["verdict"]["shapeSourceSha256"] == old["draftSource"]["sha256"]
        decision = sheets.judge_blueprint(state)
        assert decision["action"] == "revise"
        if case != "manual":
            decision["sourceChannel"] = "autopilot"
        state.update(sheets.apply_blueprint(state, decision))
        if case == "changed":
            state["prompt"] = "change the requested opening"
        state.update(sheets.draw(state))
        assert len(cli.calls) == (2 if case == "auto" else 3)
        assert drawing_draft.read(state["sheet"], "fold")["solids"] == redesign["solids"]
        assert drawing_draft.read(old, "fold")["solids"] == [box]
        assert old["sha256"] != state["sheet"]["sha256"] and state["round"] == 2
        assert ("revisionEvidence" in state["sheet"]) == (case == "auto")
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        state.update(sheets.sheetcheck(state))
        state.update(sheets.blueprint(state))
        state.update(sheets.apply_blueprint(state, sheets.judge_blueprint(state)))
        assert sheets.verified(state["sheet"]) and len(cli.calls) == (3 if case == "auto" else 4)
        result = state["sheet"]["verdict"]
        if case == "auto":
            assert result["confirmedDetails"] == [2] and result["priorSheetSha256"] == old["sha256"]
            assert "changedPixels" in cli.calls[-1]["instruction"]
        assert result["details"][1]["note"] == positive["note"]


def test_an_unverified_or_missing_detail_cannot_be_confirmed_by_reference():
    prior = {2: "flat edge"}
    for invalid in (1, True, 3):
        with pytest.raises(ValueError, match="prior positive"):
            sheets._confirmed_details({"details": [{"id": invalid, "confirm": True}]}, prior)
    for rows in ([], [{"id": 2, "confirm": True}] * 2):
        with pytest.raises(ValueError):
            sheets.check_blueprint(["a", "b"])(sheets._confirmed_details({**CHECKLIST, "details": rows}, prior))


@pytest.mark.parametrize("extra", [[], ["underside", "reverse"], ["back", "left", "bottom"]])
def test_projection_draws_one_independent_design_in_all_cameras_before_construction(store, concept, monkeypatch, tmp_path, extra):
    from joint_fixtures import box, write_glb

    from core_daemon import solid_model, solid_surfaces
    from core_daemon.workflow.model3d import edit_views, module_build, part_views, surface

    given = given_pictures(tmp_path)
    comp = component(id="fold", description="panel", details=["slit"], drawingMethod="projection", material="body edge")
    palette = {"body": ["324789", .7, .1], "edge": ["ffae58", .4, .9]}
    solids = [["box", "body", 0, 0, 0, 100, 100, 100,
               {"difference": [["box", "edge", 22, 7, 0, 20, 55, 130]]}]]
    approved = {**CHECKLIST, "details": [{"id": 1, "status": "yes", "note": "offset opening"}],
                "copies": {**CHECKLIST["copies"], **dict.fromkeys(extra, 1)},
                "cameras": {**camera_checks(), **{key: {"status": "yes", "note": f"observed {key}"} for key in extra}}}
    projected = {"solids": solids, **({"extraViews": extra} if extra else {})}
    observed = {key: {"status": "match", "note": f"opening and outline of {key}"} for key in approved["cameras"]}
    cli = install_cli(monkeypatch, [answer(projected), answer(approved), answer({"views": observed})])
    monkeypatch.setattr(sheets.pictures, "drawer", lambda ctx: None)
    monkeypatch.setattr(ai, "draw", lambda *a, **kw: pytest.fail("an image channel is not used for projection"))
    shared = {"components": {"fold": comp}, "order": ["fold"], "conceptPath": concept, "pictures": given,
              "prompt": "retain the aperture", "modulePlan": {"style": "coloured edges",
              "palette": {**palette, "unrelated": ["000000", 0., .7]}}}
    with drawing(store) as ctx:
        (spec,) = sheets.sheet_children(shared)
        state = spec["input"]
        state.update(sheets.draw(state))
        sheet = state["sheet"]
        assert sheet["check"]["ok"] and sheet["drawingMethod"] == "projection"
        assert not sheet.get("verified") and not sheet.get("approved")
        assert not list(Path(sheet["path"]).parent.rglob("*.glb"))
        assert set(sheet).isdisjoint({"solids", "constructionPath", "glbPath"})
        first = cli.calls[0]
        assert {"concept.png", "crop.png"} <= set(first["files"])
        assert_shown(first, given)
        assert "retain the aperture" in first["instruction"] and "unrelated" not in first["instruction"]
        assert "ffae58" in first["instruction"] and "coloured edges" in first["instruction"]
        measured = {}
        for name, (_, mask) in sheets.component_sheets.fixed_views(sheet["path"]).items():
            y, x = np.nonzero(mask)
            measured[name] = (np.ptp(x) + 1, np.ptp(y) + 1)
        assert measured["front"][1] == pytest.approx(measured["side"][1], abs=1)
        assert measured["front"][0] == pytest.approx(2 * measured["side"][0], abs=2)
        assert measured["front"] == pytest.approx(measured["top"], abs=1)
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        state.update(sheets.sheetcheck(state))
        state.update(sheets.blueprint(state))
        state.update(sheets.apply_blueprint(state, sheets.judge_blueprint(state)))
        assert len(cli.calls) == 2 and "sheet.png" in cli.calls[1]["files"]
        if "back" in extra:
            opposite = state["sheet"]["oppositeViews"]
            assert set(opposite) == {"front/back", "top/bottom", "right/left"}
            assert opposite["front/back"]["enclosedIoU"] > .96
            assert opposite["right/left"]["enclosedIoU"] is None
            assert "front/back" in cli.calls[1]["instruction"]
            assert "segmentation" in cli.calls[1]["instruction"]
        else:
            assert "oppositeViews" not in state["sheet"]
        assert_shown(cli.calls[1], given)
        assert sheets.verified(state["sheet"])
        assert list(sheet.get("extraViews", {})) == extra
        card = sheets.review_blueprint(state)["items"][0]
        assert card["meta"]["drawingMethod"] == "projection"
        assert len(card["meta"].get("views", [])) == (1 + len(extra) if extra else 0)
        for view in card["meta"].get("views", []):
            assert (ctx.run_dir / view["path"]).is_file()
        per_part = surface.reference_files(state)
        for_module = module_build._sources_for_cli({"conceptPath": concept, "members": {"fold": state}}, ["fold"])
        for angle in extra:
            assert f"projection_{angle}.png" in cli.calls[1]["files"]
            assert per_part[f"projection_{angle}.png"] == for_module[f"projection_{angle}_fold.png"]
            with pytest.raises(ValueError):
                sheets.check_blueprint(["slit"], extra)({**approved, "cameras": camera_checks()})
        monkeypatch.setattr(gates, "wait_children", lambda jobs: [
            {"key": "fold", "output": sheets.sheet_output(state)}])
        done = sheets.wait_sheets(shared)
        assert done["sheets"]["fold"]["sha256"] == sheet["sha256"]
        shared["components"]["fold"]["drawingMethod"] = "picture"
        assert sheets.sheet_children({**shared, "sheets": done["sheets"]}) == []
        mesh = tmp_path / "reused.glb"
        shells = solid_model.construct(solids, SIZE, construction_version=solid_model.CONSTRUCTION_VERSION)
        mesh.write_bytes(solid_surfaces.export_glb(shells, palette, stage="mat"))
        assert sheet["draftSha256"] == sheets._file_sha(mesh)
        with pytest.raises(Problem, match="草稿"):
            part_views.compare(ctx, "fold", state["sheet"], {"glbPath": str(mesh), "sha256": sheets._file_sha(mesh)},
                               tmp_path / "bad.png")
        # Independently built from metre coordinates rather than the discarded operations.
        outer = box((-1., -.5, -.5), (1., .5, .5))
        aperture = box((.24, -.205, -.75), (.64, .345, .75))
        candidate = write_glb(tmp_path / "built.glb", {"piece": (outer - aperture, (0, 0, 0))})
        part = {"glbPath": str(candidate), "sha256": sheets._file_sha(candidate)}
        job = {**state, "part": part}
        from _workflow_model3d_helpers import mock_materials
        mock_materials(monkeypatch)
        report = part_views.inspect(ctx, job)
        assert report["measurements"]["front"]["enclosedIoU"] > .95
        assert "enclosedIoU" in cli.calls[2]["instruction"]
        assert part_views.checked_report("fold", job, report)["passed"]
        assert list(report["overlap"]) == [*part_views.VIEWS, *extra]
        assert min(report["overlap"].values()) > .96
        part["viewReview"] = {**report, "binding": sheet["binding"]}
        (proof,) = part_views.require_complete({**shared, "sheets": done["sheets"], "built": {"fold": part}})
        assert proof["angles"] == [*part_views.VIEWS, *extra]
        if extra:
            assert proof["extraSha256"] == report["extraSha256"]
            with pytest.raises(Problem):
                part_views.checked_report("fold", job, {**report, "extraSha256": {}})
            with pytest.raises(Problem):
                part_views.checked_report("fold", job, {**report, "views": {k: observed[k] for k in part_views.VIEWS}})
            asset = store.import_path(candidate, source="test")["id"]
            edited = edit_views.inventory(ctx, asset, "candidate")["parts"]["candidate_0"]
            measured = part_views.compare(ctx, "fold", state["sheet"], {**edited, "assetId": asset}, tmp_path / "edit.png")
            for key in extra:
                assert measured[key] == report["overlap"][key]
            Path(sheet["extraViews"][extra[0]]["path"]).write_bytes(b"changed")
            with pytest.raises(Problem):
                part_views.require_complete({**shared, "sheets": done["sheets"], "built": {"fold": part}})


@pytest.mark.parametrize("bad", [["front"], ["reverse", "reverse"], ["Underside"], [None], "reverse", None])
def test_extra_cameras_must_be_explicit_and_distinct(bad):
    with pytest.raises(ValueError, match="extraViews"):
        sheet_camera.extra_angles(bad)


def test_sheet_card_preserves_sub_decimetre_sizes():
    assert sheets.size_text([{"sizeYUp": [.018, .14, .021]}]) == "0.018 × 0.14 × 0.021 m"


def test_visual_review_can_add_a_missing_angle_without_replacing_the_accepted_panels(store, concept, monkeypatch, tmp_path):
    missing = {**CHECKLIST, "drawingMethod": "picture", "extraViews": ["reverse"], "keepPanels": True}
    passed = {**CHECKLIST, "copies": {**CHECKLIST["copies"], "reverse": 1},
              "cameras": {**camera_checks(), "reverse": {"status": "yes", "note": "rear plane is visible"}},
              "details": [dict(row, status="yes", note="visible on back") for row in reversed(CHECKLIST["details"])]}
    given = given_pictures(tmp_path)
    state = {"component": component(drawingMethod="picture"), "conceptPath": concept, "pictures": given}
    extra = io.BytesIO()
    image = Image.new("RGBA", (256, 256))
    image.paste((8, 55, 122, 255), (25, 24, 117, 212))
    image.save(extra, format="PNG")
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE), extra.getvalue()])
    cli = install_cli(monkeypatch, [answer(missing), answer(passed)])
    with drawing(store):
        state.update(sheets.draw(state))
        state.update(sheets.blueprint(state))
        original = state["sheet"]
        choice = sheets.judge_blueprint(state)
        assert choice["action"] == "revise" and "reverse" in choice["note"]
        state.update(sheets.apply_blueprint(state, {**choice, "sourceChannel": "autopilot"}))
        state.update(sheets.draw(state))
        assert len(channel.prompts) == 2 and "camera is reverse" in channel.prompts[1]
        assert channel.refs[1][0] == Path(original["path"]).read_bytes()
        assert channel.refs[1][-3:] == [Path(row["path"]).read_bytes() for row in given]
        assert state["sheet"]["sha256"] == original["sha256"] and state["sheet"]["path"] == original["path"]
        assert not sheets.verified(state["sheet"])
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        state.update(sheets.sheetcheck(state))
        state.update(sheets.blueprint(state))
        assert "projection_reverse.png" in cli.calls[1]["files"]
        state.update(sheets.apply_blueprint(state, sheets.judge_blueprint(state)))
        assert sheets.verified(state["sheet"])
        old = {**state["sheet"], "extraViews": {}}
        assert not sheets.verified(old)
        verify = sheets.check_blueprint(["roof", "door"])
        for change in [{"direction": {"status": "no", "note": "reversed"}},
                       {"copies": {**CHECKLIST["copies"], "right": 2}},
                       {"details": [CHECKLIST["details"][0], dict(CHECKLIST["details"][1], status="no")]},
                       {"extraViews": []}, {"drawingMethod": ""}]:
            with pytest.raises(ValueError, match="keepPanels|drawingMethod"):
                verify({**missing, **change})


@pytest.mark.parametrize("full", [False, True])
def test_explicit_retry_of_a_failed_legacy_draw_can_project_the_missing_camera(store, concept, monkeypatch, full):
    from core_daemon import solid_model, solid_surfaces
    from core_daemon.workflow.model3d import part_views

    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    refusal = sheets.verdict_of(sheets.check_blueprint(["roof", "door"])(CHECKLIST))
    choice = {"drawingMethod": "projection", "extraViews": ["back"], "keepPanels": not full}
    data = {"solids": [["box", "body", 0, 0, 0, 100, 100, 100, {"bevel": 9}]],
            "palette": {"body": ["184a85", .7, .3]}, "extraViews": ["back"]}
    approved = {**CHECKLIST, "copies": {**CHECKLIST["copies"], "back": 1},
                "cameras": {**camera_checks(), "back": {"status": "yes", "note": "rear visible"}},
                "details": [dict(row, status="yes", note="visible on rear") for row in CHECKLIST["details"]]}
    cli = install_cli(monkeypatch, [answer(choice), answer(data), answer(approved)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        state.update(sheets.draw(state))
        prior = state["sheet"]
        prior.pop("drawingMethod")
        prior.update(verdict=refusal, feedback="unseen rear detail", redrawViews=[])
        # No choice flag exists in an old drawing that had already passed its retry gate.
        monkeypatch.setattr(gates, "retrying", lambda: True)
        monkeypatch.setattr(ai, "draw", lambda *a, **kw: pytest.fail("a technical projection uses no image calls"))
        state.update(sheets.draw(state))
        sheet = state["sheet"]
        assert len(channel.refs) == 1 and len(cli.calls) == 2
        assert "person retried" in cli.calls[0]["instruction"] and "unseen rear detail" in cli.calls[0]["instruction"]
        assert ("remain fixed" in cli.calls[1]["instruction"]) is not full
        assert (sheet["path"] == prior["path"]) is not full and (sheet["sha256"] == prior["sha256"]) is not full
        assert sheet["drawingMethod"] == ("projection" if full else "picture")
        extra = sheet["extraViews"]["back"]
        assert extra["drawingMethod"] == "projection" and len(extra["draftSha256"]) == 64
        assert (Path(extra["path"]).parent / "sheet.png").exists() is full
        assert not list(Path(extra["path"]).parent.rglob("*.glb"))
        assert "verdict" not in sheet and not sheets.verified(sheet)
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        with pytest.raises(Problem):
            sheets._verify_file({**sheet, "extraViews": {"back": {**extra, "draftSha256": ""}}}, "tower")
        copy = Path(concept).with_name("draft.glb")
        shape = solid_model.construct(data["solids"], SIZE, construction_version=solid_model.CONSTRUCTION_VERSION)
        copy.write_bytes(solid_surfaces.export_glb(shape, data["palette"], stage="mat"))
        with pytest.raises(Problem, match="草稿"):
            part_views.compare(gates.context(), "tower", sheet, {"glbPath": str(copy), "sha256": sheets._file_sha(copy)},
                               copy.with_suffix(".png"))
        state.update(sheets.sheetcheck(state))
        state.update(sheets.blueprint(state))
        assert "projection_back.png" in cli.calls[2]["files"] and "Independent projection for" in cli.calls[2]["instruction"]
        state.update(sheets.apply_blueprint(state, sheets.judge_blueprint(state)))
        assert sheets.verified(state["sheet"])
        assert "独立投影" in sheets._sheet_item(state)["meta"]["views"][1]["label"]


@pytest.mark.parametrize("legacy", [False, True])
def test_only_a_refused_part_can_switch_to_a_projected_sheet(store, concept, monkeypatch, legacy):
    prompt = {"palette": {"edge": ["c05018", .62, .12]},
              "solids": [["tube", "edge", 0, 0, 0, 100, 100, 100, {"n": 16, "hole": 55, "axis": "z"}]]}
    cli = install_cli(monkeypatch, ([answer({"drawingMethod": "projection"})] if legacy else []) + [answer(prompt)])
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    refused = {**CHECKLIST, "cameras": {**camera_checks(), "iso": {"status": "no", "note": "perspective"}},
               "details": [{**d, "status": "yes"} for d in CHECKLIST["details"]]}
    if not legacy:
        refused["drawingMethod"] = "projection"
    with drawing(store, max_rework=0 if legacy else 2):
        state = {"component": component(**({} if legacy else {"drawingMethod": "picture"})), "conceptPath": concept}
        state.update(sheets.draw(state))
        original = state["sheet"]["sha256"]
        if legacy:
            state["sheet"].pop("drawingMethod")
        state["sheet"]["verdict"] = sheets.verdict_of(sheets.check_blueprint(["roof", "door"])(refused))
        if legacy:
            with pytest.raises(Problem):
                sheets.judge_blueprint(state)
            monkeypatch.setattr(gates, "retrying", lambda: True)
        decision = {**sheets.judge_blueprint(state), "sourceChannel": "autopilot"}
        state.update(sheets.apply_blueprint(state, decision))
        state.update(sheets.draw(state))
        assert len(channel.refs) == 1 and len(cli.calls) == (2 if legacy else 1)
        assert "refused.png" in cli.calls[-1]["files"] and "perspective" in cli.calls[-1]["instruction"]
        changed = state["sheet"]
        assert changed["drawingMethod"] == "projection" and changed["sha256"] != original
        assert changed["check"]["ok"] and "verdict" not in changed and not changed.get("approved")
        with pytest.raises(ValueError, match="drawingMethod"):
            sheets.check_blueprint(["roof", "door"])({**refused, "drawingMethod": "a render"})


def test_blueprint_asks_a_checklist_with_a_fresh_reviewer_and_keeps_unsure_apart(store, tmp_path, monkeypatch):
    Image.new("RGB", (40, 40)).save(tmp_path / "c.png")
    monkeypatch.setattr(programs, "another", lambda s: "not mine")
    cli = install_cli(monkeypatch, [answer(CHECKLIST)] * 2)
    with run_context(store):
        update = sheets.blueprint(blueprint_state(tmp_path))
    verdict = update["sheet"]["verdict"]
    assert verdict["accept"] is False and verdict["issues"] == [] and verdict["unsure"] == ["detail unclear: door: small"]
    assert sheets.component_sheets.oblique_camera() in cli.calls[0]["instruction"]
    with run_context(store):
        assert sheets.judge_blueprint({**update, "component": component()}) == {"action": "revise", "note": "detail unclear: door: small"}
    assert cli.calls[0]["cli"] == "not mine"
    assert cli.calls[0]["files"] == ["aligned.png", "cameras.png", "concept.png", "sheet.png"]
    with run_context(store, program="mine"):  # the person has named one for the whole run
        sheets.blueprint(blueprint_state(tmp_path))
    assert cli.calls[1]["cli"] == "mine"


def test_blueprint_rejects_wrong_counts_missing_details_and_sends_a_broken_checklist_back(store, tmp_path, monkeypatch):
    Image.new("RGB", (40, 40)).save(tmp_path / "c.png")
    bad = {**CHECKLIST, "copies": {"iso": 1, "top": 2, "front": 1, "right": 1},
           "details": [{"id": 1, "status": "no", "note": "flat in front"}, CHECKLIST["details"][1]]}
    broken = {**CHECKLIST, "details": [CHECKLIST["details"][0]]}
    cli = install_cli(monkeypatch, [answer(broken), answer(bad)])
    with run_context(store):
        verdict = sheets.blueprint(blueprint_state(tmp_path))["sheet"]["verdict"]
    assert "one entry per listed detail" in cli.calls[1]["instruction"]
    assert verdict["accept"] is False
    assert any("copies" in i for i in verdict["issues"]) and "detail mismatch: roof: flat in front" in verdict["issues"]


def test_detail_ids_preserve_the_designers_text_and_are_unique_complete_and_order_independent():
    details = ["long text " * 30 + "a", "long text " * 30 + "b"]
    check = sheets.check_blueprint(details)
    first, second = CHECKLIST["details"]
    assert check({**CHECKLIST, "details": [second, first]})["details"] == [
        {"detail": details[0], "status": "yes", "note": "visible in top"},
        {"detail": details[1], "status": "unsure", "note": "small"},
    ]
    for bad in [[], [first], [first, first], [first, second, second],
                [first, {**second, "id": 3}], [first, {**second, "id": "2"}], [{**first, "id": True}, second],
                [{**first, "note": "  "}, second], [{**first, "detail": details[1]}, second]]:
        with pytest.raises(ValueError):
            check({**CHECKLIST, "details": bad})


def test_camera_retry_locks_the_other_cells_without_inheriting_approval(store, concept, tmp_path, monkeypatch):
    first = fake_sheet_png(SIZE)
    fresh = np.asarray(Image.open(io.BytesIO(first))).copy()
    fresh[fresh[:, :, 0] < 128] = [50, 80, 140]
    out = io.BytesIO()
    Image.fromarray(fresh).save(out, format="PNG")
    channel = Channel(monkeypatch, [first, out.getvalue()])
    provisional = {**CHECKLIST, "cameras": {**camera_checks(), "iso": {"status": "no", "note": "converging edges"}},
                   "details": [{**d, "status": "yes"} for d in CHECKLIST["details"]]}
    with drawing(store):
        state = {"component": component(), "conceptPath": concept}
        state.update(sheets.draw(state))
        original = Path(state["sheet"]["path"])
        state["sheet"]["verdict"] = sheets.verdict_of(sheets.check_blueprint(["roof", "door"])(provisional))
        choice = sheets.judge_blueprint(state)
        state.update(sheets.apply_blueprint(state, {**choice, "sourceChannel": "autopilot"}))
        assert state["sheet"]["redrawViews"] == ["iso"]
        state.update(sheets.draw(state))
        assert "converging edges" in channel.prompts[-1] and "Only these cells" in channel.prompts[-1]
        assert "reconstruction" in channel.prompts[-1] and channel.refs[0][-1] != channel.refs[1][-1]
        assert not state["sheet"].get("verified") and not state["sheet"].get("approved")
        locked = np.asarray(Image.open(original))
        changed = np.asarray(Image.open(state["sheet"]["path"]))
        mask = sheets.component_sheets.selected_views(*locked.shape[:2], ["iso"])
        assert np.array_equal(locked[~mask], changed[~mask])
        assert np.array_equal(fresh[mask], changed[mask]) and not np.array_equal(fresh, changed)
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        # The guide ignores the rejected oblique view. Changing that panel cannot alter its reconstruction.
        new_guide = tmp_path / "frame.png"
        sheet_camera.frame(SIZE, new_guide, draft=Path(state["sheet"]["path"]))
        assert new_guide.read_bytes() == channel.refs[1][-1]


@pytest.mark.parametrize("legacy", [False, True])
def test_recovered_camera_corrections_and_extra_view_keep_only_verified_pixels(store, concept, monkeypatch, legacy):
    first = fake_sheet_png(SIZE)
    refresh = []
    for rgb in ((75, 55, 80), (65, 130, 90)):
        tile = np.asarray(Image.open(io.BytesIO(first))).copy()
        tile[tile[:, :, 0] < 128] = rgb
        out = io.BytesIO()
        Image.fromarray(tile).save(out, format="PNG")
        refresh.append(out.getvalue())
    extra = io.BytesIO()
    image = Image.new("RGBA", (256, 256))
    image.paste((80, 40, 12, 255), (25, 24, 117, 212))
    image.save(extra, format="PNG")
    channel = Channel(monkeypatch, [first, refresh[0], extra.getvalue(), refresh[1]])
    choice = {"drawingMethod": "picture", "extraViews": ["back"]}
    findings = {**CHECKLIST, "cameras": {**camera_checks(), "top": {"status": "no", "note": "depth"},
                                         "right": {"status": "unsure", "note": "occluded edge"}}}
    approved = {**CHECKLIST, "copies": {**CHECKLIST["copies"], "back": 1},
                "cameras": {**camera_checks(), "back": {"status": "yes", "note": "exposed rear panel"}},
                "details": [dict(row, status="yes", note="on back") for row in reversed(CHECKLIST["details"])]}
    again = {**approved, "drawingMethod": "picture",
             "cameras": {**approved["cameras"], "right": {"status": "no", "note": "height"}}}
    cli = install_cli(monkeypatch, ([answer(choice)] if legacy else []) + [answer(again), answer(approved)])
    with drawing(store, max_rework=3):
        state = {"component": component(), "conceptPath": concept}
        state.update(sheets.draw(state))
        original = np.asarray(Image.open(state["sheet"]["path"]))
        if legacy:
            state["sheet"].pop("drawingMethod")
            monkeypatch.setattr(gates, "retrying", lambda: True)
        else:
            findings.update(choice)
        state["sheet"]["verdict"] = sheets.verdict_of(sheets.check_blueprint(["roof", "door"])(findings))
        decision = {**sheets.judge_blueprint(state), "sourceChannel": "autopilot"}
        state.update(sheets.apply_blueprint(state, decision))
        state.update(sheets.draw(state))
        assert len(channel.refs) == 3 and "top, right" in channel.prompts[1]
        if legacy:
            # The explicit retry belongs to the failed node only, not to the subsequent drawing.
            monkeypatch.setattr(gates, "retrying", lambda: False)
        assert "camera is back" in channel.prompts[2] and "azimuth 180" in channel.prompts[2]
        assert '"orthographicWidthHeight": {"top": [2.0, 1.0], "front": [2.0, 1.0], "right": [1.0, 1.0]}' in channel.prompts[1]
        current = state["sheet"]
        mask = sheets.component_sheets.selected_views(*original.shape[:2], ["top", "right"])
        pixels = np.asarray(Image.open(current["path"]))
        assert np.array_equal(pixels[~mask], original[~mask]) and not np.array_equal(pixels[mask], original[mask])
        with pytest.raises(Problem):
            sheets.apply_blueprint(state, {"action": "approve"})
        state.update(sheets.blueprint(state))
        decision = {**sheets.judge_blueprint(state), "sourceChannel": "autopilot"}
        state.update(sheets.apply_blueprint(state, decision))
        assert state["sheet"]["redrawViews"] == ["right"]
        state.update(sheets.draw(state))
        assert state["sheet"]["extraViews"] == current["extraViews"] and len(channel.refs) == 4
        assert not sheets.verified(state["sheet"])
        state.update(sheets.blueprint(state))
        assert all("projection_back.png" in call["files"] for call in cli.calls[-2:])
        state.update(sheets.apply_blueprint(state, sheets.judge_blueprint(state)))
        assert sheets.verified(state["sheet"])


def test_supplementary_axes_match_the_actual_camera_and_keep_one_real_set_of_dimensions():
    from core_daemon import quality_render

    for key, (az, el) in sheet_camera.EXTRA.items():
        assert np.allclose(sheet_camera._screen(key), quality_render.orbit_axes(az, el) * [1, -1, 1])
    part = component(placements=[{"id": "a", "sizeYUp": [1, .2, .3]}, {"id": "b", "sizeYUp": [.5, 3, .7]}])
    assert sheets.size_of(part) == [.5, 3., .7]
    assert sheets._sheet_item({"component": part})["meta"]["size"] == "0.5 × 3.0 × 0.7 m"
    assert '"orthographicWidthHeight": {"top": [0.5, 0.7], "front": [0.5, 3.0], "right": [0.7, 3.0]}' in sheets._registration(part)


def test_camera_retry_preserves_saved_findings_but_not_a_bad_detail(store, concept, monkeypatch):
    Channel(monkeypatch, [fake_sheet_png(SIZE)])
    wrong = {**CHECKLIST, "cameras": {**camera_checks(), "iso": {"status": "no", "note": "converging edges"}}}
    with drawing(store):
        state = {"component": component(), "conceptPath": concept}
        state.update(sheets.draw(state))
        stored = sheets.verdict_of(sheets.check_blueprint(["roof", "door"])(wrong))
        state["sheet"]["verdict"] = {**stored, "unsure": ["detail unclear: door"]}
        choice = sheets.judge_blueprint(state)
        assert "door: small" in choice["note"] and "converging edges" in choice["note"]
        state.update(sheets.apply_blueprint(state, {**choice, "sourceChannel": "autopilot"}))
        assert sheet_camera.sources(state["sheet"]) == sheet_camera.ORTHO and not state["sheet"]["redrawViews"]
        state["component"]["details"] = ["other"]
        with pytest.raises(Problem, match="设计不符"):
            sheets.draw(state)


def test_diagram_coordinates_and_real_dimensions():
    assert np.array_equal(sheet_camera._screen("top")[:, :2], [[1, 0], [0, 0], [0, 1]])
    assert np.array_equal(sheet_camera._screen("front")[:, :2], [[1, 0], [0, -1], [0, 0]])
    assert np.array_equal(sheet_camera._screen("right")[:, :2], [[0, 0], [0, -1], [-1, 0]])
    iso = sheet_camera._screen("iso")
    assert iso[0, 0] > 0 and iso[2, 0] < 0 and iso[1, 1] < 0 and np.all(iso[:, 2] > 0)
    assert np.allclose(iso.T @ iso, np.eye(3))
    with pytest.raises(Problem, match="sizeYUp"):
        sheets.size_of(component(placements=[]))
    assert sheets.size_of(component(placements=[{"sizeYUp": [.0002, 1, 2]}])) == [.0002, 1, 2]


@pytest.mark.parametrize("missing", sheet_camera.ORTHO)
def test_outer_bound_does_not_use_a_rejected_camera_and_respects_its_axes(missing, tmp_path):
    """Two separate asymmetric boxes have different spans along all three axes."""
    cells = np.zeros((32, 32, 32), bool)  # XYZ, +Z toward the front camera
    cells[0:8, 0:14, 0:6] = True
    cells[20:32, 23:32, 17:32] = True
    views = {"front": cells.any(axis=2).T[::-1], "right": cells.any(axis=0)[::-1, ::-1], "top": cells.any(axis=1).T}
    selected = {k: (None, m) for k, m in views.items() if k != missing}
    name, (_, allowed) = sheet_camera._envelope(selected, [1, 1, 1])
    assert name == missing
    indices = np.floor((np.arange(allowed.shape[0]) + .5) * 32 / allowed.shape[0]).astype(int)
    np.testing.assert_array_equal(allowed, views[name][np.ix_(indices, indices)])
    images = {}
    for i, color in enumerate(("yellow", "red")):
        path = tmp_path / f"draft{i}.png"
        with Image.open(io.BytesIO(fake_sheet_png(SIZE))) as im:
            panel = sheets.component_sheets.VIEWS.index(missing)
            im.paste(color, (256 * (panel % 2), 256 * (panel // 2), 256 * (panel % 2 + 1), 256 * (panel // 2 + 1)))
            im.save(path)
        assert sheets.component_sheets.fixed_views(path)["side" if missing == "right" else missing][1].shape == (256, 256)
        out = tmp_path / f"guide{i}.png"
        sheet_camera.frame(SIZE, out, draft=path, sources=tuple(selected))
        images[i] = out.read_bytes()
    assert images[0] == images[1]


def test_opposite_orthographic_views_distinguish_outer_shape_and_enclosed_background(tmp_path):
    from core_daemon.workflow.model3d import part_views

    mask = np.zeros((128, 128), dtype=bool)
    mask[20:92, 12:116] = True
    mask[20:48, 12:37] = False
    outer = mask.copy()
    mask[51:66, 72:90] = False
    rgb = np.full((128, 128, 3), (48, 41, 84), dtype=np.uint8)
    sheet = {"path": tmp_path / "drawing.png", "extraViews": {}}
    part_views.write_sheet(dict.fromkeys(part_views.VIEWS, (rgb, mask)), sheet["path"])
    for key, axis in (("back", 1), ("bottom", 0), ("left", 1)):
        path = tmp_path / f"{key}.png"
        part_views.panel((rgb, np.flip(mask, axis))).save(path)
        sheet["extraViews"][key] = {"path": path}
    measured = part_views.opposite_checks(sheet)
    assert measured["top/bottom"]["reflection"] == "vertical"
    for row in measured.values():
        assert row["outerIoU"] == row["foregroundIoU"] == row["enclosedIoU"] == 1.
    # An opening moved, an opening filled and a camera with incorrect direction.
    moved = outer.copy()
    moved[51:66, 28:46] = False
    part_views.panel((rgb, moved[:, ::-1])).save(sheet["extraViews"]["back"]["path"])
    part_views.panel((rgb, outer[::-1])).save(sheet["extraViews"]["bottom"]["path"])
    part_views.panel((rgb, mask)).save(sheet["extraViews"]["left"]["path"])
    measured = part_views.opposite_checks(sheet)
    assert measured["front/back"]["outerIoU"] == 1. and measured["front/back"]["enclosedIoU"] == 0.
    assert measured["top/bottom"]["outerIoU"] == 1. and measured["top/bottom"]["enclosedArea"][1] == 0
    assert measured["right/left"]["outerIoU"] < .9


def sheet_state(*, ok=True, accept=True, round_=1, issues=()):
    return {"component": component(), "round": round_,
            "sheet": {"path": "s.png", "check": {"ok": ok, "reasons": ["bad top"] if not ok else []},
                      "verdict": {**sheet_observations(component()), "accept": accept, "issues": list(issues)}}}


@pytest.mark.parametrize("ok, accept, round_, limit, action", [
    pytest.param(True, True, 1, 2, "approve", id="both-checks-pass"),
    pytest.param(False, True, 1, 2, "revise", id="program-check-failed"),
    pytest.param(True, False, 1, 2, "revise", id="reviewer-found-issues"),
    pytest.param(True, False, 2, 2, "revise", id="last-redraw"),
    pytest.param(True, False, 3, 2, "stop", id="redraws-used-up"),
    pytest.param(True, False, 1, 0, "stop", id="no-redraw-allowed"),
    pytest.param(True, False, 4, 4, "revise", id="higher-limit"),
])
def test_unattended_judge_redraws_a_bad_sheet_up_to_the_limit_of_the_policy(store, ok, accept, round_, limit, action):
    with run_context(store, max_rework=limit):
        if action == "stop":
            with pytest.raises(Problem, match="未通过"):
                sheets.judge_blueprint(sheet_state(ok=ok, accept=accept, round_=round_, issues=["x"]))
            return
        decision = sheets.judge_blueprint(sheet_state(ok=ok, accept=accept, round_=round_, issues=[] if accept else ["x"]))
    assert decision["action"] == action


def test_revise_sets_feedback_and_routes_back_to_draw_only_this_part(store):
    state = sheet_state(accept=False, issues=["door on the wrong side"])
    with run_context(store) as ctx:
        decision = sheets.judge_blueprint(state)
        state.update(sheets.apply_blueprint(state, decision))
        assert sheets.route_blueprint(state) == "draw"
        assert state["sheet"]["feedback"] == "door on the wrong side"
        assert ctx.doubts == []
        rejected = {"action": "approve", "itemDecisions": {"tower": {"accept": False, "note": "taller"}}}
        assert sheets.apply_blueprint(sheet_state(), rejected)["sheet"]["feedback"] == "taller"


def test_approval_cannot_turn_a_failed_check_into_a_verified_sheet(store):
    for state in (sheet_state(ok=False), sheet_state(accept=False), {"component": component(), "sheet": {}}):
        with run_context(store), pytest.raises(Problem, match="未通过"):
            sheets.apply_blueprint(state, {"action": "approve"})


def test_only_the_exact_verified_sheet_is_reused(tmp_path, concept):
    comps = {c: component(id=c) for c in "abcd"}
    sheet = tmp_path / "a.png"
    sheet.write_bytes(fake_sheet_png(SIZE))
    approved = {"componentId": "a", "binding": sheets.binding(comps["a"], sheets._file_sha(Path(concept))),
                "path": str(sheet), "sha256": sheets._file_sha(sheet), "check": {"ok": True},
                "verdict": sheet_observations(comps["a"]), "approved": True, "verified": True}
    state = {"components": comps, "order": list(comps), "conceptPath": concept, "sheets": {
        "a": approved, "b": {**approved, "verified": False}, "c": approved, "d": {"direct": True, "approved": True}}}
    assert [s["key"] for s in sheets.sheet_children(state)] == ["b", "c", "d"]
    comps["a"]["placements"].append({**comps["a"]["placements"][0], "id": "another"})
    assert sheets.pending_sheets(state) == ["b", "c", "d"]
    sheet.write_bytes(b"damaged")
    with pytest.raises(Problem, match="已改变"):
        sheets.sheet_children(state)


def test_given_sheet_can_identify_a_single_component_only_and_is_still_reviewed(store, concept, tmp_path, monkeypatch):
    given = tmp_path / "given.png"
    given.write_bytes(fake_sheet_png(SIZE))
    state = {"components": {"tower": component()}, "order": ["tower"], "inputKind": "sheet",
             "sheetPath": str(given), "conceptPath": concept}
    (job,) = sheets.sheet_children(state)
    data = job["input"]
    assert data["sheet"]["given"] and sheets.enter_sheet(data) == "sheetcheck"
    cli = install_cli(monkeypatch, [answer({**CHECKLIST, "details": [dict(v, status="yes") for v in CHECKLIST["details"]]})])
    with drawing(store):
        data.update(sheets.sheetcheck(data))
        assert data["sheet"]["check"]["ok"]
        data.update(sheets.blueprint(data))
        assert "copies" in cli.calls[0]["instruction"]
        data.update(sheets.apply_blueprint(data, sheets.judge_blueprint(data)))
        assert data["sheet"]["verified"] and data["sheet"]["path"] == str(given)
        revised = sheets.apply_blueprint(data, {"action": "revise", "note": "a new drawing"})
        assert sheets.route_blueprint(revised) == "draw" and given.read_bytes() == fake_sheet_png(SIZE)
    state["components"]["tower"]["placements"].append({**component()["placements"][0], "id": "t2"})
    (job,) = sheets.sheet_children(state)
    assert not job["input"]["sheet"] and job["input"]["sheetPath"] == str(given)
    assert sheets.enter_sheet(job["input"]) == "draw"


@pytest.mark.parametrize("angle, status, note", [
    ("iso", "no", "perspective convergence"), ("top", "no", "repeated front face"),
    ("front", "unsure", "no visible datum"), ("right", "no", "front points right"),
])
def test_camera_judgment_requires_all_four_projections(store, angle, status, note):
    check = sheets.check_blueprint(["roof", "door"])
    angles = camera_checks()
    with pytest.raises(ValueError, match="cameras"):
        check({**CHECKLIST, "cameras": {k: v for k, v in angles.items() if k != angle}})
    with pytest.raises(ValueError, match="note"):
        check({**CHECKLIST, "cameras": {**angles, angle: {"status": "yes", "note": ""}}})
    angles[angle] = {"status": status, "note": note}
    result = sheets.verdict_of(check({**CHECKLIST, "cameras": angles,
                                      "details": [dict(v, status="yes") for v in CHECKLIST["details"]]}))
    assert not result["accept"]
    state = sheet_state()
    state["sheet"]["verdict"] = result
    with run_context(store):
        reply = sheets.judge_blueprint(state)
        assert reply["action"] == "revise" and note in reply["note"] and angle in reply["note"]
        with pytest.raises(Problem, match="未通过"):
            sheets.apply_blueprint(state, {"action": "approve"})


@pytest.mark.parametrize("fault", ["copies", "cameras", "direction", "isolated", "details", "requirement", "missing", "unsure"])
def test_a_previous_sheet_without_camera_evidence_can_be_rechecked_but_not_used(tmp_path, concept, fault):
    from _workflow_model3d_helpers import reviewed_sheet

    comp = component()
    old = reviewed_sheet(tmp_path, comp, sheets._file_sha(Path(concept)))
    old.update(drawingMethod="projection", draftSha256="a" * 64)
    if fault == "requirement":
        old["verdict"]["details"][1]["detail"] = "other"
    elif fault == "missing":
        old["verdict"]["details"].pop()
    elif fault == "unsure":
        old["verdict"]["details"][0]["status"] = "unsure"
    else:
        old["verdict"].pop(fault)
    state = {"order": [comp["id"]], "conceptPath": concept, "components": {comp["id"]: comp}, "sheets": {comp["id"]: old}}
    job, = sheets.sheet_children(state)
    given = job["input"]
    assert given["sheet"]["path"] == old["path"] and sheets.enter_sheet(given) == "sheetcheck"
    assert not {"approved", "verified", "check", "verdict"}.intersection(given["sheet"])
    assert given["sheet"]["draftSha256"] == old["draftSha256"] and given["sheet"]["drawingMethod"] == "projection"
    assert not sheets.verified(old, comp)


def test_one_drawing_that_is_no_sheet_is_drawn_anew_and_ends_nothing(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [blank_png(), fake_sheet_png(SIZE)])
    with drawing(store):
        sheet = sheets.draw({"component": component(), "conceptPath": concept})["sheet"]
    assert sheet["check"]["ok"] is True and channel.prompts == channel.prompts[:1] * 2


# ---------------------------------------------------------------- the review cards as the UI reads them


def test_gallery_card_of_a_sheet(store, tmp_path):
    inside = store.root / "workflow_runs" / "run1" / "draw" / "tower" / "1"
    inside.mkdir(parents=True)
    (inside / "crop.png").write_bytes(b"x")
    state = {**sheet_state(accept=False, issues=["door missing"]), "conceptPath": str(tmp_path / "c.png")}
    state["sheet"]["cropPath"] = str(inside / "crop.png")
    state["sheet"]["verdict"]["unsure"] = ["roof"]
    with run_context(store):
        request = sheets.review_blueprint(state)
    (item,) = request["items"]
    assert request["kind"] == "gallery_review" and item["id"] == "tower" and item["status"] == "error"
    assert item["meta"]["size"] == "2.0 × 1.0 × 1.0 m" and item["meta"]["qty"] == 1
    assert item["meta"]["warnings"] == ["核对图纸：door missing", "不确定：roof"]
    assert item["meta"]["backendOptions"] == [{"id": "blender", "label": "Blender AI 建模"},
                                              {"id": "tripo", "label": "Tripo"}, {"id": "meshy", "label": "Meshy"}]
    assert "recommended" not in item["meta"]
    assert request["data"]["referenceUrl"] == "draw/tower/1/crop.png"
    with run_context(store):
        chosen = sheets.review_blueprint({**state, "component": component(backend="tripo")})["items"][0]
    assert chosen["meta"]["recommended"] == "tripo" and chosen["editableFields"] == {"backend": "tripo"}


def test_the_person_can_pick_the_backend_on_the_card(store):
    state = sheet_state()
    with run_context(store):
        update = sheets.apply_blueprint(state, {"action": "approve", "itemDecisions": {"tower": {"accept": True, "backend": "meshy"}}})
    assert update["component"]["backend"] == "meshy" and update["component"]["backendChoice"]["by"] == "user"
    update["sheet"]["cropPath"] = "c.png"
    output = sheets.sheet_output({**state, **update})
    assert (output["backend"], output["sheet"]["path"], output["cropPath"]) == ("meshy", "s.png", "c.png")


def handed(tmp_path, details, **changed):
    state = blueprint_state(tmp_path)
    state["sheet"]["drawingMethod"] = "projection"
    rows = [{"id": i, "status": status, "note": f"note {i}"} for i, status in enumerate(details, 1)]
    state["sheet"]["verdict"] = sheets.verdict_of(
        sheets.check_blueprint(["roof", "door"], projection=True)({**CHECKLIST, "details": rows, **changed}))
    return state


def test_a_missing_finish_does_not_send_a_projection_back(store, tmp_path):
    with drawing(store):
        state = handed(tmp_path, ("yes", "surface"))
        decision = sheets.judge_blueprint(state)
        assert decision["action"] == "approve"
        state.update(sheets.apply_blueprint(state, {**decision, "sourceChannel": "autopilot"}))
        assert sheets.verified(state["sheet"], component()) and gates.context().doubts
        told = sheet_camera.surface_reference(state["sheet"])
        assert "door" in told and "note 2" in told and "roof" not in told
        with pytest.raises(ValueError):  # a picture can be drawn in any colour
            sheets.check_blueprint(["roof", "door"])({**CHECKLIST, "details": [
                {"id": 1, "status": "yes", "note": "x"}, {"id": 2, "status": "surface", "note": "x"}]})


@pytest.mark.parametrize("details", [("yes", "no"), ("unsure", "yes")])
def test_after_the_last_attempt_only_listed_details_may_stay_open(store, tmp_path, details):
    with drawing(store, max_rework=2):
        state = handed(tmp_path, details)
        assert sheets.judge_blueprint(state)["action"] == "revise"  # attempts are left
        state["round"] = 3
        decision = {**sheets.judge_blueprint(state), "sourceChannel": "autopilot"}
        with pytest.raises(Problem):  # a person who approves says so of a drawing that is complete
            sheets.validate_blueprint({**decision, "sourceChannel": "in_app"}, state)
        sheets.validate_blueprint(decision, state)
        done = sheets.apply_blueprint(state, decision)["sheet"]
        assert done["verdict"]["accept"] is False and sheets.verified(done, component())
        assert not sheets.verified({**done, "drawingMethod": "picture"}, component())
        for broken in ({"copies": {**CHECKLIST["copies"], "top": 2}}, {"isolated": {"status": "unsure", "note": "x"}},
                       {"direction": {"status": "no", "note": "x"}},
                       {"cameras": {**camera_checks(), "iso": {"status": "no", "note": "x"}}}):
            bad = {**handed(tmp_path, details, **broken), "round": 3}
            with pytest.raises(Problem):
                sheets.judge_blueprint(bad)
            bad["sheet"]["verdict"]["handedOn"] = True
            assert not sheets.verified({**bad["sheet"], "approved": True, "verified": True}, component())
