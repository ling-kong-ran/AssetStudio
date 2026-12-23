"""Drawing child graph: draw, sheetcheck, blueprint, with the real component_sheets checks; only the CLI and the
image channel are fakes."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, answer, fake_sheet_png, install_cli, run_context
from core_daemon import ai_keys
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates
from core_daemon.workflow.model3d import agent_step, sheets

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
    path = tmp_path / "concept.png"
    Image.new("RGB", (400, 300), (200, 200, 200)).save(path)
    return str(path)


def drawing(store, **kwargs):
    return run_context(store, receipts=True, **kwargs)


class Channel:
    """The image model: returns the pictures it is told to (an exception is raised), records what it was asked."""

    def __init__(self, monkeypatch, pictures):
        self.pictures = list(pictures)
        self.prompts: list[str] = []
        monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: {
            "id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"})
        monkeypatch.setattr(ai_keys, "generate_conditioned_image", self.generate)

    def generate(self, store, prompt, refs, **kwargs):
        self.prompts.append(prompt)
        picture = self.pictures.pop(0) if len(self.pictures) > 1 else self.pictures[0]
        if isinstance(picture, Exception):
            raise picture
        return {"imageBytes": picture, "channelName": "fake", "model": "fake"}


def no_channel(monkeypatch):
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda s, p=None: None)
    monkeypatch.setattr(sheets.media.agent_cli, "resolve_cli", lambda store, cli=None: (cli or "claude", "mock"))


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


def test_a_wrong_sheet_fails_the_program_check_and_goes_back_to_draw(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE, wrong_top=True)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        state.update(sheets.draw(state))
        update = sheets.sheetcheck(state)
    check = update["sheet"]["check"]
    assert len(channel.prompts) == 1  # drawing it again is up to the check that follows, not to this step
    assert check["ok"] is False and check["reasons"]
    state.update(update)
    judged = sheets.judge_sheetcheck(state)
    assert judged["action"] == "revise" and judged["note"]
    state.update(sheets.apply_sheetcheck(state, judged))
    assert sheets.route_sheetcheck(state) == "draw"


def test_redraw_gives_the_feedback_to_the_image_model(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    state = {"component": component(), "conceptPath": concept, "round": 1,
             "sheet": {"path": "old.png", "feedback": "the door is on the wrong side"}}
    with drawing(store):
        update = sheets.draw(state)
    assert "the door is on the wrong side" in channel.prompts[0]
    assert update["round"] == 2 and update["sheet"]["attempts"] == 2 and update["sheet"]["feedback"] is None


def test_cli_receives_only_this_parts_feedback_plus_common_note(store, concept, monkeypatch):
    from core_daemon.flow_media import codex
    no_channel(monkeypatch)
    monkeypatch.setattr(sheets.media.agent_cli, "resolve_cli", lambda store, cli=None: ("codex", "mock"))
    calls = []

    def draws(ctx, prompt, refs, task):
        calls.append((prompt, refs, task))
        target = ctx.new_dir() / "sheet.png"
        target.write_bytes(fake_sheet_png(SIZE))
        return target

    monkeypatch.setattr(codex, "picture", draws)
    state = {"component": component(), "conceptPath": concept, "round": 1, "sheet": {}, "cli": "codex"}
    with drawing(store):
        state.update(sheets.apply_blueprint(state, {
            "action": "revise", "note": "same scale", "itemDecisions": {
                "other": {"note": "remove pipes"}, "tower": {"note": "move door to left"},
            },
        }))
        sheets.draw(state)
    prompt = calls[0][0]
    assert "same scale" in prompt and "move door to left" in prompt and "remove pipes" not in prompt
    assert "front pointing down" in prompt and "[2.0, 1.0, 1.0]" in prompt


def test_clear_crop_needs_explicit_evidence_and_no_hidden_complexity(concept):
    path = Path(concept)
    with Image.open(path) as image:
        image.paste((10, 50, 20), (50, 35, 190, 110))
        image.save(path)
    comp = component(primitive=None, details=["flat face"], cropSufficient=True, thin=False)
    box = [0., 0., 1., 1.]
    assert sheets._can_build_directly(comp, path, box, path)
    assert not sheets._can_build_directly(comp, path, [0., 0., .12, .12], path)
    for extra in ({"cropSufficient": False}, {"thin": True}, {"inferred": ["back"]}):
        assert not sheets._can_build_directly({**comp, **extra}, path, box, path)


def test_simple_visible_primitive_uses_the_crop_without_drawing_or_review(store, concept, monkeypatch):
    with Image.open(concept) as image:
        image.paste((10, 50, 20), (50, 35, 190, 110))
        image.save(concept)
    comp = component(primitive="box", label="A", details=["flat face"])
    comp["placements"][0]["imageBox"] = comp.pop("cropBox")
    cli = install_cli(monkeypatch, [])
    channel = Channel(monkeypatch, [])
    with run_context(store) as ctx:
        update = sheets.draw({"component": comp, "conceptPath": concept})
    sheet = update["sheet"]
    assert sheet["direct"] and sheet["approved"] and Path(sheet["cropPath"]).is_file()
    assert sheets.route_draw(update) == "__end__" and sheets.accepted(sheet)
    assert not cli.calls and not channel.prompts and not ctx.doubts


@pytest.mark.parametrize("extra, mode", [
    ({"primitive": None}, "auto"), ({"joint": {"type": "hinge"}}, "auto"), ({"inferred": ["back"]}, "auto"),
    ({"backend": "tripo"}, "auto"), ({"cropBox": [0, 0, 0.005, 0.05]}, "auto"), ({}, "key"),
])
def test_draw_keeps_complex_tiny_online_and_reviewed_parts(store, concept, monkeypatch, extra, mode):
    with Image.open(concept) as image:
        image.paste((10, 50, 20), (50, 35, 190, 110))
        image.save(concept)
    channel = Channel(monkeypatch, [fake_sheet_png(SIZE)])
    with drawing(store, mode=mode):
        update = sheets.draw({"component": {**component(primitive="box"), **extra}, "conceptPath": concept})
    assert len(channel.prompts) == 1 and not update["sheet"].get("direct")


def test_a_drawn_sheet_is_not_paid_for_again_when_the_step_runs_again(store, concept, monkeypatch):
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
    channel = Channel(monkeypatch, [blank_png(), fake_sheet_png(SIZE)])
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        with pytest.raises(Problem):
            sheets.draw(state)
        assert Path(sheets.draw(state)["sheet"]["path"]).is_file()
    assert len(channel.prompts) == 2


def test_a_drawing_with_an_unknown_outcome_is_put_to_the_person_and_never_counts_as_a_sheet(store, concept, monkeypatch):
    channel = Channel(monkeypatch, [TimeoutError("cut off"), fake_sheet_png(SIZE)])
    asked = ask(monkeypatch, "approve")
    state = {"component": component(), "conceptPath": concept}
    with drawing(store):
        with pytest.raises(TimeoutError):
            sheets.draw(state)
        assert not asked
        update = sheets.draw(state)
    (question,) = asked
    assert question["personOnly"] and "可能已经计费" in question["summary"] and "Tower" in question["summary"]
    assert [o["action"] for o in question["options"]] == ["approve", "abort"]
    assert Path(update["sheet"]["path"]).is_file() and len(channel.prompts) == 2


def test_nobody_to_draw_stops_the_part_and_makes_no_sheet(store, concept, monkeypatch):
    no_channel(monkeypatch)
    with drawing(store) as ctx:
        with pytest.raises(Problem) as err:
            sheets.draw({"component": component(), "conceptPath": concept})
    assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and err.value.status == 422 and "生图渠道" in str(err.value)
    assert not ctx.doubts
    assert not sheets.accepted({"approved": True, "verdict": {"accept": True}}) and not sheets.accepted(None)


def test_the_run_stops_before_the_first_sheet_when_nobody_can_draw(store, concept, monkeypatch):
    with Image.open(concept) as image:
        image.paste((10, 50, 20), (50, 35, 190, 110))
        image.save(concept)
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
        assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED" and "2 个零件" in str(err.value) and not started
        # A part that is built from its crop by design needs nobody to draw.
        out = sheets.wait_sheets({**state, "order": ["box"]})
        assert started == [["box"]] and out["sheets"]["box"]["direct"]
        # The person's own drawing is only looked at.
        sheets.wait_sheets({**state, "inputKind": "sheet", "sheetPath": "given.png"})
        assert started[1] == list(parts)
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
    from core_daemon.workflow.model3d.state import replace_sheets

    prior = {"tower": {"path": "bad.png", "verdict": {"accept": False}}, "wall": {"path": "keep.png"}}
    merged = replace_sheets(prior, {"tower": {"path": "new.png"}})
    assert merged == {"tower": {"path": "new.png"}, "wall": {"path": "keep.png"}}
    assert replace_sheets(merged, {"tower": None}) == {"wall": prior["wall"]}


def test_sheet_uses_shared_agent_image_and_preserves_feedback(store, concept, monkeypatch):
    from core_daemon.flow_media import codex
    no_channel(monkeypatch)
    monkeypatch.setattr(sheets.media.agent_cli, "resolve_cli", lambda store, cli=None: (cli, "mock"))
    calls = []

    def draws(ctx, prompt, refs, task):
        calls.append((prompt, refs, task))
        target = ctx.new_dir() / "sheet.png"
        target.write_bytes(fake_sheet_png(SIZE))
        return target

    monkeypatch.setattr(codex, "picture", draws)
    with drawing(store) as ctx:
        update = sheets.draw({"component": component(), "conceptPath": concept, "cli": "codex",
                              "sheet": {"feedback": "fix the door"}, "round": 1})
    assert len(calls) == 1 and "fix the door" in calls[0][0]
    assert calls[0][1][0] == Path(concept) and len(calls[0][1]) == 2
    assert calls[0][2] == "sheet:tower:2:0"
    assert update["sheet"]["check"]["ok"] is True
    assert Path(update["sheet"]["path"]).is_file() and not ctx.doubts
    assert sheets.route_draw(update) is None


def test_sheetcheck_of_a_sheet_given_by_the_user(store, tmp_path):
    given = tmp_path / "given.png"
    given.write_bytes(fake_sheet_png(SIZE))
    state = {"component": component(), "sheet": {"path": str(given)}}
    assert sheets.enter_sheet(state) == "sheetcheck"
    assert sheets.enter_sheet({"component": component()}) == "draw"
    with run_context(store):
        update = sheets.sheetcheck(state)
    assert update["sheet"]["check"]["ok"] is True and len(update["sheet"]["sha256"]) == 64


CHECKLIST = {
    "copies": {"iso": 1, "top": 1, "front": 1, "right": 1},
    "direction": {"status": "yes", "note": ""}, "isolated": {"status": "yes", "note": ""},
    "details": [{"detail": "roof", "status": "yes", "note": ""}, {"detail": "door", "status": "unsure", "note": "small"}],
}


def blueprint_state(tmp_path):
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(fake_sheet_png(SIZE))
    return {"component": component(), "sheet": {"path": str(sheet), "check": {"ok": True, "reasons": []}},
            "conceptPath": str(tmp_path / "c.png")}


def test_blueprint_asks_a_checklist_with_a_fresh_reviewer_and_keeps_unsure_apart(store, tmp_path, monkeypatch):
    Image.new("RGB", (40, 40)).save(tmp_path / "c.png")
    monkeypatch.setattr(agent_step, "pick_reviewer_cli", lambda s, preferred: "other-cli")
    cli = install_cli(monkeypatch, [answer(CHECKLIST)])
    with run_context(store):
        update = sheets.blueprint({**blueprint_state(tmp_path), "cli": "mine"})
    verdict = update["sheet"]["verdict"]
    assert verdict["accept"] is True and verdict["issues"] == [] and verdict["unsure"] == ["detail unclear: door"]
    assert cli.calls[0]["cli"] == "other-cli"
    assert "Do NOT judge whether it looks similar" in cli.calls[0]["instruction"]
    assert cli.calls[0]["files"] == ["concept.png", "sheet.png"]


def test_blueprint_rejects_wrong_counts_missing_details_and_sends_a_broken_checklist_back(store, tmp_path, monkeypatch):
    Image.new("RGB", (40, 40)).save(tmp_path / "c.png")
    bad = {**CHECKLIST, "copies": {"iso": 1, "top": 2, "front": 1, "right": 1},
           "details": [{"detail": "roof", "status": "no", "note": ""}, CHECKLIST["details"][1]]}
    broken = {**CHECKLIST, "details": [CHECKLIST["details"][0]]}
    cli = install_cli(monkeypatch, [answer(broken), answer(bad)])
    with run_context(store):
        verdict = sheets.blueprint(blueprint_state(tmp_path))["sheet"]["verdict"]
    assert "one entry per listed detail" in cli.calls[1]["instruction"]
    assert verdict["accept"] is False
    assert any("copies" in i for i in verdict["issues"]) and "detail missing: roof" in verdict["issues"]


def sheet_state(*, ok=True, accept=True, round_=1, issues=()):
    return {"component": component(), "round": round_,
            "sheet": {"path": "s.png", "check": {"ok": ok, "reasons": ["bad top"] if not ok else []},
                      "verdict": {"accept": accept, "issues": list(issues), "unsure": []}}}


@pytest.mark.parametrize("ok, accept, round_, action", [
    (True, True, 1, "approve"),    # sheetcheck passes and blueprint finds nothing: take it
    (False, True, 1, "revise"),    # sheetcheck failed: redraw that one
    (True, False, 1, "revise"),    # blueprint found issues: redraw that one
    (True, False, 2, "revise"),    # second redraw is still allowed
    (True, False, 3, "approve"),   # redraws used up (maxRework 2): keep it, doubts follow
])
def test_unattended_judge_follows_the_design_table(store, ok, accept, round_, action):
    with run_context(store, max_rework=2):
        decision = sheets.judge_blueprint(sheet_state(ok=ok, accept=accept, round_=round_, issues=["x"]))
    assert decision["action"] == action


def test_judge_respects_the_policy_limit(store):
    with run_context(store, max_rework=0):
        assert sheets.judge_blueprint(sheet_state(accept=False, round_=1, issues=["x"]))["action"] == "approve"
    with run_context(store, max_rework=4):
        assert sheets.judge_blueprint(sheet_state(accept=False, round_=4, issues=["x"]))["action"] == "revise"


def test_revise_sets_feedback_and_routes_back_to_draw_only_this_part(store):
    state = sheet_state(accept=False, issues=["door on the wrong side"])
    with run_context(store) as ctx:
        decision = sheets.judge_blueprint(state)
        state.update(sheets.apply_blueprint(state, decision))
        assert sheets.route_blueprint(state) == "draw"
        assert state["sheet"]["feedback"] == "door on the wrong side"
        assert ctx.doubts == []


def test_a_person_can_reject_through_item_decisions(store):
    state = sheet_state()
    with run_context(store):
        update = sheets.apply_blueprint(state, {"action": "approve", "itemDecisions": {"tower": {"accept": False, "note": "taller"}}})
    assert update["sheet"]["feedback"] == "taller"


def test_forced_approval_of_a_failing_sheet_writes_doubts_and_marks_it_approved(store):
    state = sheet_state(ok=False, accept=False, round_=3, issues=["door missing"])
    with run_context(store) as ctx:
        update = sheets.apply_blueprint(state, {"action": "approve"})
    assert update["sheet"]["approved"] is True and not update["sheet"].get("feedback")
    assert update["sheet"]["verified"] is False
    assert {d["what"] for d in ctx.doubts} == {
        "Tower 的四视图：bad top，请过目", "Tower 的四视图：door missing，请过目"}
    assert sheets.route_blueprint({**state, **update}) is None


def test_only_rejected_or_missing_sheets_are_redrawn():
    comps = {c: {"id": c, "label": c.upper()} for c in "abcd"}
    state = {
        "components": comps, "order": list("abcd"), "conceptPath": "c.png", "prompt": "fort",
        "sheets": {
            "a": {"path": "a.png", "verdict": {"accept": True}},
            "b": {"path": "b.png", "verdict": {"accept": False}},
            "c": {"path": "c.png", "verdict": {"accept": False}, "approved": True},
            "d": {"direct": True, "approved": True},
        },
    }
    assert sheets.pending_sheets(state) == ["b"]
    (spec,) = sheets.sheet_children(state)
    assert spec["graph"] == "sheet" and spec["key"] == "b" and spec["required"] and spec["input"]["component"] is comps["b"]
    assert spec["input"]["sheet"] == {} and spec["input"]["round"] == 0
    state["sheets"] = {}
    assert [s["key"] for s in sheets.sheet_children(state)] == list("abcd")


def test_a_ready_sheet_skips_drawing_for_every_component():
    state = {"components": {"a": {"id": "a"}}, "order": ["a"], "inputKind": "sheet", "sheetPath": "given.png"}
    (spec,) = sheets.sheet_children(state)
    assert spec["input"]["sheet"] == {"path": "given.png", "given": True}
    assert sheets.enter_sheet(spec["input"]) == "sheetcheck"


def test_child_output_carries_sheet_and_crop():
    out = sheets.sheet_output({"sheet": {"path": "s.png", "cropPath": "c.png"}})
    assert out == {"sheet": {"path": "s.png", "cropPath": "c.png"}, "cropPath": "c.png", "backend": None,
                   "backendChoice": None}


# ---------------------------------------------------------------- the user's own sheet of the whole model

GIVEN = {
    "visible": {"status": "yes", "note": ""},
    "details": [{"detail": "roof", "status": "no", "note": "not drawn"}, {"detail": "door", "status": "unsure", "note": ""}],
}


def test_children_of_a_given_sheet_are_marked_given_and_carry_the_cli():
    state = {"components": {"a": {"id": "a"}}, "order": ["a"], "inputKind": "sheet", "sheetPath": "given.png",
             "cli": "codex"}
    (spec,) = sheets.sheet_children(state)
    assert spec["input"]["sheet"] == {"path": "given.png", "given": True} and spec["input"]["cli"] == "codex"
    assert sheets.sheet_children({**state, "inputKind": "concept"})[0]["input"]["sheet"] == {}


def test_a_given_sheet_is_never_judged_as_one_part_and_never_redrawn(store, tmp_path, monkeypatch):
    given = tmp_path / "given.png"
    given.write_bytes(fake_sheet_png([3.0, 2.0, 1.0]))
    cli = install_cli(monkeypatch, [answer(GIVEN)])
    state = {"component": component(), "sheet": {"path": str(given), "given": True}, "round": 0,
             "conceptPath": str(tmp_path / "c.png")}
    with run_context(store, max_rework=2) as ctx:
        state.update(sheets.sheetcheck(state))
        assert state["sheet"]["check"]["ok"] is True and sheets.judge_sheetcheck(state)["action"] == "approve"
        state.update(sheets.blueprint(state))
        verdict = state["sheet"]["verdict"]
        assert verdict["accept"] is False and verdict["issues"] == ["detail not visible in your sheet: roof"]
        # the question is only "is it visible", not "exactly one copy / only this part"
        assert "copies" not in cli.calls[0]["instruction"] and "WHOLE model" in cli.calls[0]["instruction"]
        decision = sheets.judge_blueprint(state)
        assert decision["action"] == "approve"
        state.update(sheets.apply_blueprint(state, decision))
        assert sheets.route_blueprint(state) is None and sheets.route_sheetcheck(state) is None
        assert state["sheet"]["approved"] is True and state["sheet"]["path"] == str(given)
        assert [d["what"] for d in ctx.doubts] == [
            "Tower 的四视图：detail not visible in your sheet: roof，请过目",
            "Tower 的四视图：detail unclear in your sheet: door，请过目"]


def test_a_person_cannot_send_a_given_sheet_back_to_draw(store):
    state = {"component": component(), "sheet": {"path": "g.png", "given": True, "verdict": {"accept": False}}}
    with run_context(store):
        update = sheets.apply_blueprint(state, {"action": "revise", "note": "again"})
    assert not update["sheet"].get("feedback") and sheets.route_blueprint({**state, **update}) is None


def test_a_given_sheet_checklist_must_list_every_detail(store, tmp_path, monkeypatch):
    given = tmp_path / "g.png"
    given.write_bytes(fake_sheet_png([3.0, 2.0, 1.0]))
    cli = install_cli(monkeypatch, [answer({"visible": {"status": "yes"}, "details": []}), answer(GIVEN)])
    with run_context(store):
        sheets.blueprint({"component": component(), "sheet": {"path": str(given), "given": True}})
    assert "one entry per listed detail" in cli.calls[1]["instruction"]


def test_the_cli_of_the_run_reaches_the_drawing_helpers(store, tmp_path, monkeypatch):
    Image.new("RGB", (40, 40)).save(tmp_path / "c.png")
    cli = install_cli(monkeypatch, [answer(CHECKLIST)])
    with run_context(store):
        sheets.blueprint({**blueprint_state(tmp_path), "cli": "codex"})
    assert cli.calls[0]["cli"] != "mine"
    assert sheets.sheet_children({"components": {"a": {"id": "a"}}, "order": ["a"], "cli": "codex"})[0]["input"]["cli"] == "codex"


def test_drawing_failures_are_shown_in_chinese(store, concept, monkeypatch):
    Channel(monkeypatch, [blank_png()])
    with drawing(store):
        with pytest.raises(Problem) as err:
            sheets.draw({"component": component(), "conceptPath": concept})
    assert err.value.code == "WORKFLOW_DRAW_FAILED" and str(err.value).startswith("画 tower 的四视图失败")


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
    assert sheets.sheet_output({**state, **update})["backend"] == "meshy"
