"""The steps in which an agent works with the tools of a workshop: the same in every workshop, inside its one workflow, with the
agent's session as the body of the step. The agent is replaced by a function that uses the library as its tools do."""

from __future__ import annotations

import base64
import dataclasses
import functools
import io
import json
import site
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import (
    agent_files, ai, designing, live_turns, motion_edit, motion_library, projects, scenes, skill_store, turn_work, ui_vector,
)
from core_daemon.ai.agent import Reply
from core_daemon.ai.programs import save_cli_settings
from core_daemon.ai.work import Helper
from core_daemon.api import create_app
from core_daemon.motion_design.rig import STANDARD, read_clip, write_clip
from core_daemon.sound_design import library as sounds, make
from core_daemon.store import Passing, Problem
from core_daemon.vfx import review
from core_daemon.workflow import api as workflow_api, gates, open_work, registry, workshop_steps

from _skill_versions import install_version
from joint_fixtures import box, chest, write_glb
from motion_designs import plain_pictures
from other_programs import installed
from places import ROOT
from scene_fixtures import FIGURE, actor, effect, scene as whole_scene
from workflow_fixture import WORKFLOW as DEMO, counter, finish, rt, wait_for  # noqa: F401  (fixtures)

registry.load_builtin()
AT_THE_CHECK = {"mode": "custom", "stops": {"check": True}}


@pytest.fixture(autouse=True)
def no_design_work(monkeypatch):
    """The designing models of motions and effects leave every request of these tests to the agent with the tools."""
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(designing, "ask_once", lambda _ctx, _instruction, **_: {"tools": "Rigging, not a movement."})
    monkeypatch.setattr(review, "moments", lambda *_: [])


def _sound(store, name: str) -> str:
    bell = {"seconds": 0.2, "loop": False, "loudness": -24, "layers": [{"name": "bell", "gain": 0, "source": {"type": "tone", "pitch": 800}}]}
    return make.save(store, bell, {}, name=name, category="sfx")[0]["id"]


@pytest.fixture
def save(monkeypatch, tmp_path):
    """Lets the workshop of motions take any library entry for its result, and the check find what `save(store, name,
    *codes)` said is wrong with it: these tests are about the steps, not about motions."""
    wrong: dict[str, tuple[str, ...]] = {}

    def saved(store, name: str, *codes: str) -> str:
        ident = store.import_path(write_glb(tmp_path / "made.glb", {name: (box((0, 0, 0), (1, 1, 1)), (0, 0, 0))}),
                                  source="mcp", name=name)["id"]
        wrong[ident] = codes
        return ident

    def check(_ctx, ids, _state):
        return {"checked": True, "problems": [{"code": code, "text": f"wrong: {code}"} for code in wrong[ids[0]]],
                "items": [{"id": ident, "label": f"clip {ident}", "status": "pending"} for ident in ids]}

    monkeypatch.setitem(workshop_steps.WORKSHOPS, "motion", dataclasses.replace(
        workshop_steps.WORKSHOPS["motion"], check=check,
        made=lambda store, turn: workshop_steps._present(turn_work.of(store, turn, "asset"), store.asset)))
    return saved


class Agent:
    """Stands for the command-line agent: one function per session, called in turn."""

    def __init__(self) -> None:
        self.sessions: list[Callable[..., str]] = []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, ctx, instruction, **kw):
        """In place of `ai.run_agent`."""
        kw |= {"cli": ctx.program, "cancel": ctx.cancel}
        self.calls.append({"instruction": instruction, **kw})
        act = self.sessions[min(len(self.calls), len(self.sessions)) - 1]
        with turn_work.use(kw["turn"]):  # as mcp_compact does around every tool call of the turn
            reply = act(ctx.store, kw)
        return Reply(reply, Helper("program", ctx.program or "claude", "Agent"), [])


@pytest.fixture
def agent(monkeypatch):
    fake = Agent()
    installed(monkeypatch, "claude", "codex")
    monkeypatch.setattr(ai, "run_agent", fake)
    return fake


@pytest.fixture
def model_reviews(monkeypatch):
    """The original has two meshes. Edits may omit a part or leave additional work in the file."""
    from _workflow_model3d_helpers import answered
    from core_daemon.workflow.model3d import part_views

    def review(ctx, instruction, check, *, files, **kw):
        if ctx.node_id == "edit_plan":
            assert {"original.png", "original_0.png", "original_1.png"} <= files.keys()
            answer = {"goals": {f"goal{i}": {"source": f"original_{i}", "draw": False, "description": "as requested",
                                               "details": []} for i in range(2)}, "remove": []}
        elif ctx.node_id == "edit_match":
            answer = {"pairs": {"goal0": "candidate_0"}, "missing": [], "extra": []}
            if "candidate_1.png" in files:
                answer["pairs"]["goal1"] = "candidate_1"
                answer["extra"] = [f"candidate_{i}" for i in range(2, 6) if f"candidate_{i}.png" in files]
            else:
                answer["missing"] = ["goal1"]
        else:
            assert ctx.node_id == "compare_views" and "comparison.png" in files and "ORIGINAL" in instruction
            answer = {"views": {key: {"status": "match", "note": "same outline"} for key in part_views.VIEWS}}
        return answered(check(answer))

    monkeypatch.setattr(ai, "ask", review)


@pytest.mark.parametrize("sunk, wrong", [(0.0, []), (0.3, ["leftFoot", "rightFoot"])])
def test_the_check_of_a_motion_measures_the_clip(rt, agent, monkeypatch, sunk, wrong) -> None:
    plain_pictures(monkeypatch)
    clip = read_clip(motion_library.load_preset_glb_bytes("casual_idle_breath"))
    clip.hips[:, 1] -= sunk
    agent.sessions = [lambda store, _kw: store.import_bytes(write_clip(clip, "a clip"), "a clip", source="motion", skeleton_standard=STANDARD) and "好了"]
    done = _digest(finish(rt, rt.start("motion.standard", {"prompt": "站着"}, policy={"mode": "auto", "maxRework": 0})["run_id"], timeout=60))
    assert (done["passed"], [reason.split()[0] for reason in done.get("reasons") or []]) == (not wrong, wrong)


def _digest(run: dict[str, Any]) -> dict[str, Any]:
    return run["output"]["digest"]


def test_every_workshop_has_one_workflow_and_the_agents_steps_are_the_same_in_all_of_them() -> None:
    registry.load_builtin()
    built_in = [flow for flow in registry.all() if flow.id != DEMO]
    assert sorted(flow.id for flow in built_in) == sorted(f"{domain}.standard" for domain in ("model_3d", "motion", "vfx", "sfx", "ui", "scene"))
    for domain, shop in workshop_steps.WORKSHOPS.items():
        make, check = (registry.of(domain).node(name) for name in ("make", "check"))
        routes = ("make", "edit_plan") if domain == "model_3d" else ("make",)
        assert make.skills == shop.skills and (make.stage, check.stage) == ("make", "look") and check.routes == routes, domain
    assert {workflow for workflow, _ in REQUESTS} == {flow.id for flow in built_in if flow.prepare}, "a workflow is left out of REQUESTS"


def test_what_the_agent_made_is_the_result_whatever_else_appears_meanwhile(rt, agent, save) -> None:
    ids = {}

    def work(store, _kw):
        ids["mine"] = save(store, "bell")
        store.delete_asset(save(store, "thrown away"))
        with turn_work.use(""):
            save(store, "someone else's")
        return "做好了一口钟\n细节在这里"

    agent.sessions = [work]
    run = rt.start("motion.standard", {"prompt": "敲钟", "cli": "codex"})
    done = _digest(finish(rt, run["run_id"]))
    assert (done["assetId"], done["resultId"], done["passed"]) == (ids["mine"], ids["mine"], True)
    assert done["reply"].startswith("做好了一口钟") and done["summary"] == "做好了一口钟"
    call = agent.calls[0]
    assert call["cli"] == "codex" and call["scope"] == "motion" and call["native_skills"] is False
    assert "createNew=True" in call["instruction"]
    assert 0 < call["instruction"].index("\n# Motion workshop") < call["instruction"].index("User request: 敲钟")  # the skill of the step
    turn = live_turns.get(call["turn"], store=rt.store)
    assert turn["status"] == "completed" and turn["meta"]["runId"] == run["run_id"] and turn["assetId"] == ids["mine"]
    assert turn["meta"]["skills"] == list(workshop_steps.WORKSHOPS["motion"].skills)
    assert turn["canRetry"] is False


@pytest.mark.parametrize("words", ["给角色绑骨", "不要绑骨，设计一段走路"])
def test_the_answer_of_the_designing_model_sends_a_request_to_the_agent_and_the_words_do_not(rt, agent, save, words) -> None:
    """The same words with a design as the answer: test_workflow_motion_design."""
    agent.sessions = [lambda store, _kw: save(store, "rigged") and "好了"]
    run_id = rt.start("motion.standard", {"prompt": words})["run_id"]
    done = _digest(finish(rt, run_id))
    assert done["passed"] and len(agent.calls) == 1 and any("Rigging, not a movement." in said for said in done["notices"])
    # What the run did not come to is not shown as waiting.
    assert [node["id"] for node in rt.detail(run_id)["nodes"] if node["status"] != "skipped"] == ["design", "make", "check"]


@pytest.mark.parametrize("strange", ["a skeleton nobody knows", "no motion"])
def test_a_marked_asset_that_is_no_motion_the_designer_can_read_goes_to_the_agent(rt, agent, save, tmp_path, strange) -> None:
    if strange == "no motion":
        given = rt.store.import_path(write_glb(tmp_path / "still.glb", {"stone": (box((0, 0, 0), (1, 1, 1)), (0, 0, 0))}), source="motion", name="Walk")
    else:
        data = motion_library.load_preset_glb_bytes("punch_jab")
        gltf = motion_edit._load_glb(data)
        for index, node in enumerate(gltf.gltf["nodes"]):
            node["name"] = f"thing{index}"
        given = rt.store.import_bytes(motion_edit._dump_glb(gltf), "Walk", source="motion")
    agent.sessions = [lambda store, _kw: save(store, "walk") and "好了"]
    done = _digest(finish(rt, rt.start("motion.standard", {"prompt": "slower", "context": {"assetId": given["id"]}})["run_id"], timeout=60))
    assert len(agent.calls) == 1 and given["id"] in agent.calls[0]["instruction"]
    assert any("Walk" in said for said in done["notices"]), done["notices"]


def test_what_the_check_finds_goes_back_to_the_agent_and_then_is_told(rt, agent, save) -> None:
    made = []

    def work(store, _kw):
        made.append(save(store, f"try {len(made)}", "too_long"))
        return "好了"

    agent.sessions = [work]
    run = rt.start("motion.standard", {"prompt": "敲钟"}, policy={"mode": "auto", "maxRework": 1})
    done = _digest(finish(rt, run["run_id"]))
    assert len(agent.calls) == 2 and len({c["turn"] for c in agent.calls}) == 2
    second = agent.calls[1]["instruction"]
    assert f"assetId={made[0]}" in second and "previous result" in second and "Explicit intent" not in second
    assert done["passed"] is False and done["assetId"] == made[1] and len(done["reasons"]) == 1


def test_an_agent_that_corrects_its_work_sees_the_pictures_of_it(rt, agent, save, monkeypatch, tmp_path) -> None:
    """A note is about a picture the person looked at. Without that picture the agent would only read the note."""
    judged = tmp_path / "at_the_landing.png"
    Image.new("RGB", (70, 40), "#806040").save(judged)
    shop = workshop_steps.WORKSHOPS["motion"]
    monkeypatch.setitem(workshop_steps.WORKSHOPS, "motion", dataclasses.replace(shop, check=lambda *a: {
        **shop.check(*a), "items": [{"id": "m", "label": "0.40 秒", "imagePath": str(judged), "status": "pending"}, {"id": "n", "label": "no picture"}]}))
    folders = []

    def work(store, kw):
        folders.append({path.name: Image.open(path).size for path in kw["folder"].iterdir()})
        return save(store, "a jump", "too_long") and "好了"

    agent.sessions = [work]
    picture = _file(rt.store, "pose.png", io.BytesIO(base64.b64decode(_picture().split(",")[1])).getvalue(), "image")
    finish(rt, rt.start("motion.standard", {"prompt": "跳", "attachments": [picture]}, policy={"mode": "auto", "maxRework": 1})["run_id"])
    first, second = folders
    assert set(first) == {"attachment_1.png"} and set(second) == {"attachment_1.png", "judged_1.png"} and second["judged_1.png"] == (70, 40)
    for call, names in zip(agent.calls, folders):
        assert all(str(call["folder"] / name) in call["instruction"] for name in names)
    assert "0.40 秒: " in agent.calls[1]["instruction"]


def test_an_edit_does_not_answer_for_what_was_wrong_before(rt, agent, save) -> None:
    old = save(rt.store, "old", "too_long")
    agent.sessions = [lambda store, _kw: save(store, "new", "too_long") and "改好了"]
    done = _digest(finish(rt, rt.start("motion.standard", {"prompt": "更重一点", "context": {"assetId": old}})["run_id"]))
    assert done["passed"] is True and len(agent.calls) == 1 and done["assetId"] != old
    assert len(done["notices"]) == 3  # the reply, why the agent did it, and the old problem by name
    agent.sessions = [lambda store, _kw: save(store, "worse", "too_long", "stops_dead") and "改好了"]
    run = rt.start("motion.standard", {"prompt": "更重一点", "context": {"assetId": old}}, policy={"mode": "auto", "maxRework": 0})
    done = _digest(finish(rt, run["run_id"]))
    assert done["passed"] is False and len(done["reasons"]) == 1


def test_an_agent_that_only_answers_is_not_sent_back(rt, agent) -> None:
    agent.sessions = [lambda *_: "你想要哪种材质？"]
    done = _digest(finish(rt, rt.start("motion.standard", {"prompt": "?"}, policy=AT_THE_CHECK)["run_id"]))
    assert len(agent.calls) == 1
    assert done["passed"] is False and done["assetId"] is None and done["reply"] == "你想要哪种材质？" and done["reasons"]


def test_a_check_that_broke_down_says_nothing_and_is_repeated_alone(rt, agent, save, monkeypatch) -> None:
    whole, broken = workshop_steps.WORKSHOPS["motion"], [Problem(409, "窗口没有打开"), RuntimeError("体检工具坏了")]

    def check(*given):
        if broken:
            raise broken.pop()
        return whole.check(*given)

    agent.sessions = [lambda store, _kw: save(store, "bell") and "好了"]
    monkeypatch.setitem(workshop_steps.WORKSHOPS, "motion", dataclasses.replace(whole, check=check))
    run = rt.start("motion.standard", {"prompt": "x"})
    for reason in ("体检工具坏了", "窗口没有打开"):
        assert reason in finish(rt, run["run_id"], "failed")["error"]
        rt.recover(run["run_id"])
    assert _digest(finish(rt, run["run_id"]))["passed"] is True and len(agent.calls) == 1


def test_a_result_that_cannot_be_checked_is_not_a_pass_and_costs_no_second_session(rt, agent, save, monkeypatch) -> None:
    def refuses(*_):
        raise Problem(422, "这种骨架量不了")

    agent.sessions = [lambda store, _kw: save(store, "bell") and "好了"]
    monkeypatch.setitem(workshop_steps.WORKSHOPS, "motion",
                        dataclasses.replace(workshop_steps.WORKSHOPS["motion"], check=refuses))
    done = _digest(finish(rt, rt.start("motion.standard", {"prompt": "x"})["run_id"]))
    assert len(agent.calls) == 1 and done["passed"] is False and done["assetId"]
    assert "没能检查结果" in done["reasons"][0]


@pytest.fixture
def breaks_once(monkeypatch):
    """The check of motions breaks down the first time. After that it reads what it is about, as the real one does."""
    whole, tries = workshop_steps.WORKSHOPS["motion"], []

    def check(ctx, ids, state):
        tries.append(ids)
        if len(tries) == 1:
            raise RuntimeError("体检工具坏了")
        ctx.store.asset(ids[0])
        return whole.check(ctx, ids, state)

    monkeypatch.setitem(workshop_steps.WORKSHOPS, "motion", dataclasses.replace(whole, check=check))
    return tries


def test_an_original_that_was_deleted_since_is_compared_with_nothing(rt, agent, save, breaks_once) -> None:
    ids = {"old": save(rt.store, "old", "bad", "worse")}
    agent.sessions = [lambda store, _kw: ids.update(new=save(store, "new", "bad")) or "好了"]
    run = rt.start("motion.standard", {"prompt": "x", "context": {"assetId": ids["old"]}}, policy={"mode": "auto", "maxRework": 0})
    finish(rt, run["run_id"], "failed")
    rt.store.delete_asset(ids["old"])
    rt.recover(run["run_id"])
    done = _digest(finish(rt, run["run_id"]))
    assert (done["assetId"], done["passed"], done["reasons"]) == (ids["new"], False, ["wrong: bad"])
    assert breaks_once == [[ids["new"]], [ids["new"]]] and len(agent.calls) == 1


def test_marked_parts_of_an_original_that_was_deleted_since_cannot_be_compared_and_that_is_said(rt, agent, monkeypatch, tmp_path, model_reviews) -> None:
    whole, broken = workshop_steps.WORKSHOPS["model_3d"], [RuntimeError("体检工具坏了")]

    def check(*given):
        if broken:
            raise broken.pop()
        return whole.check(*given)

    monkeypatch.setitem(workshop_steps.WORKSHOPS, "model_3d", dataclasses.replace(whole, check=check))
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")["id"]
    agent.sessions = [lambda store, _kw: store.import_path(chest(tmp_path / "b.glb", extra=True), source="mcp", name="Better") and "好了"]
    run = rt.start("model_3d.standard", {"prompt": "加粗", "context": {"assetId": old}, "parts": ["Lid"]}, policy={"mode": "auto", "maxRework": 0})
    finish(rt, run["run_id"], "failed")
    rt.store.delete_asset(old)
    rt.recover(run["run_id"])
    done = _digest(finish(rt, run["run_id"]))
    assert done["assetId"] and len(agent.calls) == 1
    assert any("修改前的那一份已经从资产库里删除" in said for said in done["notices"]), done["notices"]


def test_a_result_that_was_deleted_since_is_not_checked_and_can_be_made_again(rt, agent, save, breaks_once) -> None:
    made = []
    agent.sessions = [lambda store, _kw: made.append(save(store, "new")) or "好了"]
    run = rt.start("motion.standard", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    rt.store.delete_asset(made[0])
    rt.recover(run["run_id"])
    done = _digest(finish(rt, run["run_id"]))
    assert done["passed"] is False and done["assetId"] is None and len(agent.calls) == 1
    assert "没有检查" in done["reasons"][0] and registry.get("motion.standard").node("make").label in done["reasons"][0]
    rt.rollback(run["run_id"], node_id="make")
    wait_for(lambda: len(agent.calls) == 2)
    done = _digest(finish(rt, run["run_id"]))
    assert done["passed"] is True and done["assetId"] == made[1]


def test_continuing_goes_on_with_the_same_session_and_going_back_opens_a_new_one(rt, agent, save) -> None:
    made = []

    def breaks(_store, kw):
        (kw["folder"] / "half.txt").write_text("half")
        raise Problem(503, "断线了")

    def goes_on(store, kw):
        assert (kw["folder"] / "half.txt").read_text() == "half"
        made.append(save(store, "bell"))
        return "好了"

    def starts_over(store, kw):
        assert not (kw["folder"] / "half.txt").exists()
        return save(store, "another bell") and "好了"

    agent.sessions = [breaks, goes_on, starts_over]
    run = rt.start("motion.standard", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    turn = live_turns.get(agent.calls[0]["turn"], store=rt.store)
    assert turn["status"] == "failed" and turn["canRetry"] and "断线了" in turn["error"]
    rt.recover(run["run_id"])
    assert _digest(finish(rt, run["run_id"]))["passed"] is True
    first, second = agent.calls
    assert second["turn"] == first["turn"] and second["folder"] == first["folder"]
    assert "Retry notice" in second["instruction"]

    rt.rollback(run["run_id"], node_id="make")
    wait_for(lambda: len(agent.calls) == 3)
    assert _digest(finish(rt, run["run_id"]))["passed"] is True
    third = agent.calls[2]
    assert third["turn"] != first["turn"] and third["folder"] != first["folder"] and made[0] not in third["instruction"]


def test_a_session_whose_service_broke_off_in_the_middle_goes_on_by_itself(rt, agent, save, monkeypatch) -> None:
    monkeypatch.setattr(gates, "PAUSES", (0.0, 0.0))
    half = []

    def breaks(store, _kw):
        half.append(save(store, "half a bell"))
        raise Passing(502, "Overloaded", code="AGENT_FAILED", begun=True)

    agent.sessions = [breaks, lambda *_: "好了"]
    run = rt.start("motion.standard", {"prompt": "x"})
    assert _digest(finish(rt, run["run_id"]))["assetId"] == half[0]
    first, second = agent.calls
    assert second["turn"] == first["turn"] and "Retry notice" in second["instruction"] and f"asset: {half[0]}" in second["instruction"]
    assert live_turns.get(first["turn"], store=rt.store)["status"] == "completed"


def test_a_session_that_goes_on_is_told_what_it_made_without_what_was_thrown_away(rt, agent, save) -> None:
    """Told that something is there and not to make it again, it would end without any."""
    ids = {}

    def breaks(store, _kw):
        ids.update(kept=save(store, "one"), deleted=save(store, "two"), sound=_sound(store, "bell"), silent=_sound(store, "dull"))
        turn_work.note(store, "workspace", "scene")
        raise Problem(503, "断线了")

    agent.sessions = [breaks, lambda *_: "好了"]
    run = rt.start("motion.standard", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    rt.store.delete_asset(ids["deleted"])
    sounds.delete(rt.store, ids["silent"])
    rt.recover(run["run_id"])
    finish(rt, run["run_id"])
    told = agent.calls[1]["instruction"]
    assert {name: ident in told for name, ident in ids.items()} == {"kept": True, "deleted": False, "sound": True, "silent": False}
    assert "workspace: scene" in told


def test_the_skills_of_a_step_are_the_ones_in_effect_when_its_run_starts(rt, agent, save) -> None:
    """Only those the step declares, as the user changed them and as the owner published them. A run that goes on after its
    session broke off keeps the text it began with."""
    skill = "assetstudio-character-assembly"

    def text(title: str) -> str:
        return f"---\nname: {skill}\ndescription: Figures.\n---\n\n# {title}\n"

    def breaks(_store, _kw):
        raise Problem(503, "断线了")

    agent.sessions = [breaks, lambda store, _kw: save(store, "bell") and "好了"]
    skill_store.save_override(rt.store, skill, "SKILL", text("My figures"))
    run = rt.start("motion.standard", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    skill_store.save_override(rt.store, skill, "SKILL", text("My figures, again"))
    rt.recover(run["run_id"])
    finish(rt, run["run_id"])
    finish(rt, rt.start("motion.standard", {"prompt": "x"})["run_id"])
    skill_store.reset_override(rt.store, skill, "SKILL")
    install_version(rt.store, skill, 2, {"SKILL.md": text("Figures, v2")})
    finish(rt, rt.start("motion.standard", {"prompt": "x"})["run_id"])
    titles = ("# My figures\n", "# My figures\n", "# My figures, again\n", "# Figures, v2\n")
    assert all(title in call["instruction"] for title, call in zip(titles, agent.calls, strict=True))


def test_stopping_the_run_stops_the_session(rt, agent) -> None:
    started = threading.Event()

    def long(_store, kw):
        started.set()
        assert kw["cancel"].wait(20)
        raise Problem(409, "stopped", code="TURN_CANCELLED")

    agent.sessions = [long]
    run = rt.start("motion.standard", {"prompt": "x"})
    assert started.wait(20)
    rt.cancel(run["run_id"])
    assert finish(rt, run["run_id"], "cancelled")
    wait_for(lambda: live_turns.get(agent.calls[0]["turn"], store=rt.store)["status"] == "cancelled")


def test_a_person_can_pick_ask_for_changes_or_accept_what_the_check_dislikes(rt, agent, save) -> None:
    made = []

    def work(store, _kw):
        made.append([save(store, f"a{len(made)}", "stops_dead"), save(store, f"b{len(made)}")])
        return "两个"

    agent.sessions = [work]
    run_id = rt.start("motion.standard", {"prompt": "x"}, policy=AT_THE_CHECK)["run_id"]
    finish(rt, run_id, "waiting_human")
    asked = rt.records.pending_interrupts(run_id)[0]["payload"]
    assert asked["kind"] == "gallery_review" and [i["id"] for i in asked["items"]] == [made[0][1], made[0][0]]
    with pytest.raises(Problem):
        rt.resume(run_id, {"action": "revise"}, "app")
    with pytest.raises(Problem):
        rt.resume(run_id, {"action": "approve", "itemDecisions": {"nothing": {"pick": True}}}, "app")
    rt.resume(run_id, {"action": "revise", "itemDecisions": {made[0][0]: {"note": "再低沉一点"}}}, "app")
    wait_for(lambda: len(agent.calls) == 2)
    finish(rt, run_id, "waiting_human")
    assert f"clip {made[0][0]}: 再低沉一点" in agent.calls[1]["instruction"]
    rt.resume(run_id, {"action": "approve", "itemDecisions": {made[1][0]: {"pick": True}}}, "app")
    done = _digest(finish(rt, run_id))
    assert done["assetId"] == made[1][0] and done["passed"] is True


def test_the_scene_is_compared_with_how_it_was(rt, agent, monkeypatch) -> None:
    clip = _sound(rt.store, "bell")
    sound = {"name": "gone", "url": "/sounds/gone.wav", "startFrame": 0, "durationSec": 1, "volume": 1, "muted": False, "category": "sfx"}
    scene = whole_scene(audioClips=[{**sound, "id": "c1", "audioId": "feedfeedfeedfeed"}])
    reads = []
    monkeypatch.setattr(open_work, "read", lambda _ctx, place: reads.append(place) or {"scene": scene, "currentRevision": "a"})

    def stages(store, _kw):
        scene["audioClips"].append({**sound, "id": "c2", "name": "also gone", "audioId": "beefbeefbeefbeef"})
        turn_work.note(store, "workspace", "scene")
        return "放好了"

    def repairs(store, _kw):
        scene["audioClips"][1]["audioId"] = clip
        turn_work.note(store, "workspace", "scene")
        return "换成了库里有的声音"

    agent.sessions = [stages, repairs]
    done = _digest(finish(rt, rt.start("scene.standard", {"prompt": "加个声音"})["run_id"]))
    assert len(agent.calls) == 2
    assert "- c2: " in agent.calls[1]["instruction"] and "- c1: " not in agent.calls[1]["instruction"]
    assert done["passed"] is True and len(done["notices"]) == 2
    assert reads == ["scene", *["scene", "vfx", "scene"] * 2]  # looked at, then twice where both stand before the agent and what it did


@pytest.mark.parametrize("what", ["actor", "sound", "effect"])
def test_what_cannot_be_read_just_now_is_no_fault_of_the_scene(rt, agent, monkeypatch, what) -> None:
    away = []
    place, name = {"actor": (type(rt.store), "read_asset_bytes"), "sound": (sounds, "path"), "effect": (scenes, "bake_item")}[what]
    real = getattr(place, name)

    def read(*given, **options):
        if away:
            raise Problem(503, "云端暂时连不上", code="ONLINE_REQUIRED")
        return real(*given, **options)

    monkeypatch.setattr(place, name, read)
    clip = {"id": "c", "name": "bell", "url": "/bell.wav", "startFrame": 0, "durationSec": 1, "volume": 1, "muted": False, "category": "sfx"}
    scene = whole_scene(**{
        "actor": lambda: {"actors": [actor("hero", rt.store.import_path(FIGURE)["id"])]},
        "sound": lambda: {"audioClips": [{**clip, "audioId": _sound(rt.store, "bell")}]},
        "effect": lambda: {"items": [effect("spark")]}}[what]())
    monkeypatch.setattr(open_work, "read", lambda _ctx, _place: {"scene": scene, "currentRevision": "a"})

    def stages(store, _kw):
        turn_work.note(store, "workspace", "scene")
        away.append(True)
        return "放好了"

    agent.sessions = [stages]
    run = rt.start("scene.standard", {"prompt": "x"})
    assert "云端暂时连不上" in finish(rt, run["run_id"], "failed")["error"]
    away.clear()
    rt.recover(run["run_id"])
    assert _digest(finish(rt, run["run_id"]))["passed"] is True and len(agent.calls) == 1


def test_the_open_scene_is_read_and_changed_through_the_window(rt) -> None:
    class Ctx:
        store = rt.store

        def check_cancelled(self):
            pass

    def window():
        for _ in range(2):
            job = wait_for(lambda: rt.store.claim("window-1"))
            data = {"data": {"target": job["command"]["target"]}} if job["command"]["type"] == "workspace.read" else {}
            rt.store.ack(job["id"], "window-1", job["lease"], {"ok": True, "revision": "r1", **data})  # a change is answered without data

    thread = threading.Thread(target=window)
    thread.start()
    assert open_work.read(Ctx(), "vfx") == {"target": "vfx"}
    assert open_work.answer(Ctx(), {"type": "item.update", "target": "vfx", "id": "a", "patch": {}}) is None
    thread.join()


def test_a_stopped_run_leaves_no_question_for_a_window_that_opens_later(rt, agent, monkeypatch) -> None:
    asked, submit = threading.Event(), rt.store.submit
    monkeypatch.setattr(rt.store, "submit", lambda *given, **how: (submit(*given, **how), asked.set())[0])
    run_id = rt.start("scene.standard", {"prompt": "x"})["run_id"]
    assert asked.wait(20)
    rt.cancel(run_id)
    wait_for(lambda: not rt._active)
    assert rt.store.claim("window-1") is None


def test_without_a_window_the_scene_run_stops_before_the_agent(rt, agent, monkeypatch) -> None:
    monkeypatch.setattr(open_work, "WINDOW_WAIT_S", 0.1)
    run = finish(rt, rt.start("scene.standard", {"prompt": "x"})["run_id"], "failed")
    assert not agent.calls and "窗口" in run["error"]


def _picture() -> str:
    out = io.BytesIO()
    Image.new("RGB", (160, 160), (200, 30, 30)).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_a_model_edit_hands_over_the_circled_pictures_and_again_when_started_again(rt, agent, tmp_path, model_reviews) -> None:
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")
    seen = []

    def carves(store, kw):
        seen.append({p.name: p.read_bytes() for p in kw["folder"].glob("*.png")})
        return store.import_path(chest(tmp_path / "b.glb", extra=True), source="mcp", name="Better")["id"]

    agent.sessions = [carves]
    data = {"prompt": "加粗", "context": {"assetId": old["id"]}, "parts": ["Lid"], "imageBase64": _picture(),
            "snips": [{"label": "红圈1", "image": _picture()}]}
    run_id = rt.start("model_3d.standard", data, policy={"mode": "auto", "maxRework": 0})["run_id"]
    done = _digest(finish(rt, run_id))
    assert done["assetId"] not in (None, old["id"]) and set(seen[0]) == {"reference.png", "snip_1.png", "goal_1.png", "goal_2.png"}
    assert not done["passed"] and any("candidate_3" in reason for reason in done["reasons"])
    assert any("ground" in reason for reason in done["reasons"])  # the new version sinks into the floor, the old one did not
    said = agent.calls[0]["instruction"]
    assert f"Active viewport asset ID: {old['id']}" in said and "marked: Lid." in said and "红圈1" in said
    assert "base64" not in str(rt.records.run(run_id)["input"])  # kept as files, not in the run's record
    finish(rt, rt.start_again(run_id)["run_id"])
    assert len(seen) == 2 and seen[0] == seen[1]


def test_a_change_goes_over_to_another_program_and_is_started_again_with_it(rt, agent, monkeypatch, tmp_path, model_reviews) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "gpt-6.3-astra"', encoding="utf-8")
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")

    def tired(_store, _kw):
        raise RuntimeError("it has no quota left")

    agent.sessions = [tired, lambda store, _kw: store.import_path(chest(tmp_path / "b.glb", extra=True), source="mcp", name="Better") and "改好了"]
    given = {"prompt": "加粗", "context": {"assetId": old["id"]}, "cli": "claude"}
    run_id = rt.start("model_3d.standard", given, policy={"mode": "auto", "maxRework": 0})["run_id"]
    finish(rt, run_id, "failed")
    rt.recover(run_id, "codex")
    finish(rt, run_id)
    again = rt.start_again(run_id)["run_id"]
    finish(rt, again)
    assert [call["cli"] for call in agent.calls] == ["claude", "codex", "codex"]
    assert {rt.records.run(each)["input"]["cliModel"] for each in (run_id, again)} == {"gpt-6.3-astra"}


def _file(store, name: str, data: bytes, kind: str) -> dict[str, str]:
    path = store.root / "agent_attachments" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "name": name, "kind": kind}


class World:
    """A library in which each request finds what it names; `gone` takes one of these things away again."""

    def __init__(self, store) -> None:
        self.store, self.gone = store, []

    def target_body(self) -> str:
        from scene_fixtures import FIGURE

        ident = self.store.import_path(FIGURE, source="test", skeleton_standard="assetstudio_mannequin")["id"]
        self.gone.append(functools.partial(self.store.delete_asset, ident))
        return ident

    def model(self, name: str = "Chest") -> str:
        ident = self.store.import_path(chest(self.store.root / f"{name}.glb", extra=name != "Chest"), source="test", name=name)["id"]
        self.gone.append(functools.partial(self.store.delete_asset, ident))
        return ident

    def sound(self) -> str:
        ident = _sound(self.store, "bell")
        self.gone.append(functools.partial(sounds.delete, self.store, ident))
        return ident

    def artboard(self) -> dict[str, str]:
        new = functools.partial(ui_vector.create_project, self.store, width=640, height=360)
        new(name="one that stays")
        doc = new(name="HUD")["document"]
        self.gone.append(functools.partial(ui_vector.delete_project, self.store, doc["projectId"]))
        return {"projectId": doc["projectId"], "artboardId": doc["artboards"][0]["id"]}

    def scene(self) -> str:
        ident = scenes.save_scene(self.store, name="Square", scene=whole_scene([actor("a", "m1")]))["id"]
        self.gone.append(functools.partial(scenes.delete_scene, self.store, ident))
        return ident

    def pictures(self) -> list[dict[str, str]]:
        """Two that differ: the page shows more than one on a sheet."""
        png = [io.BytesIO() for _ in range(2)]
        for shade, out in enumerate(png):
            Image.new("RGB", (64, 48), (90 * shade, 80, 60)).save(out, format="PNG")
        return [_file(self.store, f"{i}.png", out.getvalue(), "image") for i, out in enumerate(png)]


REQUESTS: list[tuple[str, Callable[[World], dict[str, Any]]]] = [
    ("model_3d.standard", lambda w: {"prompt": "a chair", "imageBase64": _picture(), "maxTriangles": 5000, "category": "small_prop", "engines": ["unity"]}),
    ("model_3d.standard", lambda w: {"prompt": "thicker", "inputKind": "edit", "sourceAssetId": w.model(), "parts": ["Lid"]}),
    ("model_3d.standard", lambda w: {"sourceAssetId": w.model(), "maxTriangles": 5000, "category": "small_prop", "assetType": "rigid_assembly"}),
    ("model_3d.standard", lambda w: {"prompt": "thicker", "context": {"assetId": w.model()}, "parts": ["Lid"], "imageBase64": _picture(),
                                 "snips": [{"label": "1", "image": _picture()}], "attachments": w.pictures()}),
    ("motion.standard", lambda w: {"prompt": "wave", "cli": "codex", "attachments": w.pictures(), "context": {"targetModelId": w.target_body()}}),
    ("motion.standard", lambda w: {"prompt": "slower", "attachments": w.pictures(), "context": {
        "assetId": w.model(), "assetName": "Wave", "currentTime": 0.1, "targetModelId": w.target_body()}}),
    ("motion.standard", lambda w: {"deliver": {"assetId": w.model(), "modelId": w.target_body(), "export": {"format": "fbx"}}}),
    ("sfx.standard", lambda w: {"prompt": "", "attachments": [*w.pictures(), _file(w.store, "a.wav", b"RIFF", "audio")], "takes": 2, "seed": 7}),
    ("sfx.standard", lambda w: {"prompt": "deeper", "context": {"assetId": w.sound(), "layer": "bell"}}),
    ("vfx.standard", lambda w: {"prompt": "", "attachments": w.pictures(), "engines": ["unity", "unity"], "color": "#ff8800"}),
    ("vfx.standard", lambda w: {"prompt": "rain", "attachments": w.pictures(), "engines": ["godot"], "category": "环境特效"}),
    ("vfx.standard", lambda w: {"prompt": "larger", "attachments": w.pictures(), "context": {"itemId": "a", "frame": 3}}),
    ("ui.standard", lambda w: {"prompt": "", "attachments": w.pictures(), "context": {"projectId": w.artboard()["projectId"]}}),
    ("ui.standard", lambda w: {"prompt": "a bag", "context": {**w.artboard(), "artboardName": "HUD"}}),
    ("scene.standard", lambda w: {"prompt": "a square", "attachments": w.pictures()}),
    ("scene.standard", lambda w: {"deliver": {
        "actors": [{"assetId": w.model()}], "audioIds": [w.sound()], "target": "godot", "description": "a square", "fps": 24}}),
    ("scene.standard", lambda w: {"deliver": {"assetId": w.model(), "audioId": w.sound(), "sampleFrames": [4, 0], "target": "godot"}}),
    ("scene.standard", lambda w: {"deliver": {"sceneId": w.scene(), "target": "blender"}}),
    ("scene.standard", lambda w: {"deliver": {"scene": whole_scene([actor("a", "m1")]), "name": "Square", "target": "godot"}}),
]


def _files(value: Any) -> set[Path]:
    """The files a prepared input rests on. The sheet for the page is drawn anew each time."""
    if isinstance(value, dict):
        return set().union(*(_files(v) for k, v in value.items() if k != "referencesPath"))
    if isinstance(value, list):
        return set().union(*map(_files, value))
    return {Path(value)} if isinstance(value, str) and Path(value).is_absolute() else set()


@pytest.mark.parametrize("workflow, request_in", REQUESTS)
def test_every_workflow_takes_its_stored_input_again_and_checks_it_like_a_new_one(tmp_path, monkeypatch, workflow, request_in) -> None:
    from core_daemon.store import Store

    monkeypatch.setattr("core_daemon.blender.executable", lambda _store=None: Path("blender"))

    def stored(name: str) -> tuple[World, dict[str, Any]]:
        world = World(Store(tmp_path / name))
        return world, json.loads(json.dumps(prepare(world.store, request_in(world))))

    registry.load_builtin()
    prepare = registry.get(workflow).prepare
    world, first = stored("kept")
    assert json.loads(json.dumps(prepare(world.store, first))) == first
    if "cli" in first:  # the person went over to Codex: its model goes along (`runtime._handed_over`)
        first |= {"cli": "codex", "cliModel": "gpt-6.3-astra"}
        assert json.loads(json.dumps(prepare(world.store, first))) == first
        with pytest.raises(Problem):
            prepare(world.store, {**first, "cli": "claude"})
    files = _files(first)
    assert bool(files) == ("attachments" in request_in(World(world.store)) or "imageBase64" in request_in(World(world.store)))
    for path in files:
        data = path.read_bytes()
        path.unlink()
        with pytest.raises(Problem):
            prepare(world.store, first)
        path.write_bytes(data)
    for i in range(len(stored("all")[0].gone)):
        world, first = stored(f"without {i}")
        world.gone[i]()
        with pytest.raises(Problem):
            prepare(world.store, first)


MARKED = {
    # The workshop: what a new item needs beside the words, the mark, and the step each run begins with.
    "model_3d": ({"engines": ["unity"]}, lambda w: {"assetId": w.model()}, "intake", "edit_plan"),
    "motion": ({}, lambda w: {"assetId": w.model()}, "design", "open_sources"),
    "vfx": ({}, lambda _w: {"itemId": "placed"}, "concept", "open_effect"),
    "sfx": ({}, lambda w: {"assetId": w.sound()}, "design", "open_sources"),
    "ui": ({}, lambda w: w.artboard(), "open", "open"),
    "scene": ({}, None, "look", "look"),
}


@pytest.mark.parametrize("domain", MARKED)
def test_the_mark_decides_between_new_and_change_and_the_words_never_do(tmp_path, domain) -> None:
    from core_daemon.store import Store

    world, flow = World(Store(tmp_path / "lib")), registry.of(domain)
    more, mark, new, change = MARKED[domain]
    marked = mark and {"context": mark(world)}

    def began(words: str, given: dict[str, Any]) -> tuple[str, str]:
        main, state = flow.graphs["main"], flow.prepare(world.store, {"prompt": words, **given})
        first = (main.enter(state) if main.enter else None) or main.entry
        assert flow.kind(state) == flow.kind(given) and flow.kind(given) in flow.node(first).when
        return flow.kind(given), first

    assert (flow.target is None) == (mark is None)
    for words in ("做一个新的，不要改现在这个", "只改现在这个", "Chest.glb"):
        assert began(words, more) == ("new", new), words
        assert mark is None or began(words, marked) == ("change", change), words
    # A field nobody knows is refused, also when it is empty.
    for given in (more, marked):
        for value in ("", "x") if given is not None else ():
            with pytest.raises(Problem, match="nobodyKnows") as err:
                flow.prepare(world.store, {"prompt": "x", **given, "nobodyKnows": value})
            assert err.value.status == 422


def test_starting_again_goes_on_only_with_what_is_still_there(rt, agent, save, monkeypatch) -> None:
    old = save(rt.store, "old")
    agent.sessions = [lambda store, _kw: save(store, "new") and "改好了"]
    seen = base64.b64decode(_picture().partition(",")[2])
    picture = _file(rt.store, "a.png", seen, "image")
    home = projects.create_project(rt.store, name="Bells")["id"]
    first = finish(rt, rt.start("motion.standard", {"prompt": " 慢一点 ", "attachments": [picture], "context": {"assetId": old}},
                                title="Bell", policy={"mode": "auto", "maxRework": 0}, locale="en", project=home)["run_id"])
    keys = ("title", "project_id", "policy", "locale", "input", "workflow_version")

    def refused(status: int) -> str:
        with pytest.raises(Problem) as told:
            rt.start_again(first["run_id"])
        assert told.value.status == status and len(rt.records.runs()) == 2 and len(agent.calls) == 2
        return told.value.code

    again = finish(rt, rt.start_again(first["run_id"])["run_id"])
    assert again["run_id"] != first["run_id"] and [again[key] for key in keys] == [first[key] for key in keys]
    Path(picture["path"]).unlink()
    assert refused(422) == "ATTACHMENTS"
    Path(picture["path"]).write_bytes(seen)

    now = registry.get("motion.standard")
    later = functools.partial(dataclasses.replace, now, version=now.version + 1)
    monkeypatch.setitem(registry._definitions, now.id, later(input_since=now.version + 1))
    assert rt.summary(first)["restartable"] is False and refused(409) == "WORKFLOW_VERSION_CHANGED"
    monkeypatch.setitem(registry._definitions, now.id, later())
    assert rt.summary(first)["restartable"] is True
    rt.records.move_project(home, "prj_gone")  # deleted by a version of the app that left its runs behind
    third = finish(rt, rt.start_again(first["run_id"])["run_id"])
    assert (third["workflow_version"], third["project_id"]) == (now.version + 1, projects.resolve_write_project(rt.store))
    rt.store.delete_asset(old)
    with pytest.raises(Problem):
        rt.start_again(first["run_id"])


def test_an_edit_of_something_that_is_gone_by_now_costs_no_session(rt, agent, save, monkeypatch) -> None:
    """It can go between the check of the request and the step: a run waits for its turn or for an answer, or is continued
    days later."""
    old = save(rt.store, "old")

    def breaks(_store, _kw):
        rt.store.delete_asset(old)
        raise Problem(503, "断线了")

    agent.sessions = [breaks]
    run_id = rt.start("motion.standard", {"prompt": "x", "context": {"assetId": old}})["run_id"]
    finish(rt, run_id, "failed")
    rt.recover(run_id)
    wait_for(lambda: "断线了" not in (rt.records.run(run_id)["error"] or "断线了"))
    assert finish(rt, run_id, "failed") and len(agent.calls) == 1

    made = []
    agent.sessions = [lambda store, _kw: made.append(save(store, "new")) or "好了"]
    run_id = rt.start("motion.standard", {"prompt": "x"}, policy=AT_THE_CHECK)["run_id"]
    finish(rt, run_id, "waiting_human")
    rt.store.delete_asset(made[0])
    rt.resume(run_id, {"action": "revise", "note": "慢一点"}, "app")
    assert finish(rt, run_id, "failed") and len(agent.calls) == 2

    monkeypatch.setattr(open_work, "read", lambda _ctx, place: {"scene": {"items": [{"id": "kept"}]}})
    run = finish(rt, rt.start("vfx.standard", {"prompt": "x", "context": {"itemId": "taken away"}})["run_id"], "failed")
    assert len(agent.calls) == 2 and "特效工坊的资产库" in run["error"]  # where it can be opened


@pytest.mark.parametrize("left, corrected", [({"old", "new"}, "new"), ({"old"}, "old"), (set(), None)])
def test_a_correction_is_about_a_result_that_is_still_placed(rt, agent, monkeypatch, left, corrected) -> None:
    """An agent changes one effect, tries another beside it and may take either away again before it is done."""
    placed = {"old", "new"}
    monkeypatch.setattr(open_work, "read", lambda _ctx, place: {"scene": {"items": [{"id": i, "name": i} for i in placed]}, "currentRevision": "a"})

    def tries(store, _kw):
        for ident in ("old", "new"):
            turn_work.note(store, "vfx_item", ident)
        placed.intersection_update(left)
        return "好了"

    agent.sessions = [tries, lambda _store, _kw: "慢了一些"]
    run_id = rt.start("vfx.standard", {"prompt": "x", "context": {"itemId": "old"}}, policy=AT_THE_CHECK)["run_id"]
    if corrected:
        finish(rt, run_id, "waiting_human")
        rt.resume(run_id, {"action": "revise", "note": "慢一点"}, "app")
        wait_for(lambda: len(agent.calls) == 2)
        finish(rt, run_id, "waiting_human")
        assert f"itemId={corrected}" in agent.calls[1]["instruction"]
        rt.resume(run_id, {"action": "approve"}, "app")
    assert _digest(finish(rt, run_id))["resultId"] == corrected


def test_a_part_of_a_run_cannot_be_started_again_alone(rt) -> None:
    run_id = rt.start(DEMO, {})["run_id"]
    finish(rt, run_id)
    part = rt.records.children(run_id)[0]
    with pytest.raises(Problem) as refused:
        rt.start_again(part["run_id"])
    assert (refused.value.status, refused.value.code) == (409, "WORKFLOW_RUN_BUSY")
    assert len(rt.records.runs()) == 1


NO_PICTURE = "data:image/png;base64,!!!"


WRONG = [
    ("motion.standard", {"prompt": " "}, "提示词"),
    ("motion.standard", {"prompt": "x", "context": {"selectedBone": "Hips"}}, "输入框附带"),
    ("motion.standard", {"prompt": "x", "voice": 1}, "voice"),
    # What is picked inside an item needs the item.
    ("motion.standard", {"prompt": "x", "context": {"joints": ["hips"]}}, "assetId"),
    ("ui.standard", {"prompt": "x", "context": {"artboardId": "ab"}}, "projectId"),
    # A file of this computer that was not handed in as an attachment.
    ("motion.standard", {"prompt": "x", "attachments": [{"path": __file__}]}, "附件"),
    ("model_3d.standard", {"prompt": "x", "context": {"assetId": "nope"}}, "模型"),
    ("model_3d.standard", {"prompt": "x", "imageBase64": NO_PICTURE}, "图"),
    ("model_3d.standard", {"prompt": "x", "context": {"assetId": "old"}, "snips": [{"label": "a", "image": NO_PICTURE}]}, "图"),
    ("model_3d.standard", {"prompt": "x", "context": {"assetId": "old"}, "referencePath": __file__}, "图"),
    # The place circled on a model needs the model.
    ("model_3d.standard", {"prompt": "x", "snips": [{"label": "a", "image": NO_PICTURE}]}, "snips"),
    ("model_3d.standard", {"prompt": "x", "parts": ["Lid"]}, "assetId"),
    ("model_3d.standard", {"prompt": "x", "context": []}, "assetId"),
    ("scene.standard", {"prompt": ["x"]}, "提示词"),
    ("model_3d.make", {"prompt": "x"}, "model_3d.make"),
]


def test_what_the_box_sends_is_checked_before_a_run_exists(rt, agent, save, subtests) -> None:
    old = save(rt.store, "old")
    for workflow, data, text in WRONG:
        with subtests.test(workflow=workflow, data=data):
            if data.get("context") == {"assetId": "old"}:
                data = {**data, "context": {"assetId": old}}
            with pytest.raises(Problem) as refused:
                rt.start(workflow, data)
            assert refused.value.status in (404, 422) and text in str(refused.value)
    assert not rt.records.runs() and not agent.calls


def test_the_session_list_continues_and_stops_the_run_itself(tmp_path, agent) -> None:
    from core_daemon.store import Store

    store = Store(tmp_path / "data")
    client = TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000), headers={"Authorization": "Bearer tok"})
    runtime = workflow_api.services(store).runtime
    started = threading.Event()

    def breaks(*_):
        raise Problem(503, "断线了")

    def long(_store, kw):
        started.set()
        kw["cancel"].wait(20)
        raise Problem(409, "stopped", code="TURN_CANCELLED")

    agent.sessions = [breaks, long]
    try:
        run_id = runtime.start("motion.standard", {"prompt": "x"})["run_id"]
        finish(runtime, run_id, "failed")
        turn_id = agent.calls[0]["turn"]
        again = client.post(f"/production/agent-cli/turns/{turn_id}/retry")
        assert again.status_code == 200 and again.json()["turn"]["status"] == "running" and again.json()["turn"]["retryCount"] == 1
        assert started.wait(20)
        assert client.post(f"/production/agent-cli/turns/{turn_id}/retry").status_code == 409
        assert client.delete(f"/production/agent-cli/turns/{turn_id}").json()["turn"]["status"] == "cancelled"
        finish(runtime, run_id, "cancelled")

        old, _ = live_turns.create("以前的", store=store, scope="motion", retry_spec={"kind": "workshop"})
        live_turns.finish(old["id"], status="failed", error="x")
        assert live_turns.get(old["id"], store=store)["canRetry"] is False
        assert client.post(f"/production/agent-cli/turns/{old['id']}/retry").status_code == 409
        assert client.delete(f"/production/agent-cli/turns/{turn_id}/record").json()["removed"] is True
    finally:
        runtime.close()


def test_a_real_command_line_session_streams_and_is_resumed(rt, tmp_path, model_reviews) -> None:
    """The whole way with a process: it fails half-way, the app restarts, and continuing finds its files again."""
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")
    # The resumed session delivers both declared parts, so it can be distinguished from
    # a subsequent correction session (which has its own folder and comparison sheets).
    new = write_glb(tmp_path / "new.glb", {
        "Body": (box((-.3, 0, -.2), (.3, .3, .2)), (0, 0, 0)),
        "Lid": (box((-.3, .3, -.2), (.3, .365, .2)), (0, .3, -.2)),
    })
    script = tmp_path / "cli.py"
    script.write_text(textwrap.dedent(f"""\
        import json, os, sys, urllib.parse
        from pathlib import Path
        sys.path[:0] = {[str(ROOT), *site.getsitepackages()]!r}  # it is started outside of the venv
        from core_daemon import turn_work
        from core_daemon.store import Store
        assert os.environ["ASSETSTUDIO_MCP_SCOPE"] == "model_3d"
        assert Path("snip_1.png").is_file()
        print(json.dumps({{"event": "init", "conversation_id": "conv_77"}}), flush=True)
        if not Path("half.txt").exists():
            Path("half.txt").write_text("half")
            print(json.dumps({{"event": "error", "error": "half-way"}}), flush=True)
            sys.exit(1)
        print(json.dumps({{"event": "thought", "text": "thinking"}}), flush=True)
        print(json.dumps({{"event": "tool_call", "tool": "model_3d", "arguments": {{"action": "refine"}}}}), flush=True)
        turn = urllib.parse.parse_qs(urllib.parse.urlparse(os.environ["ASSETSTUDIO_MCP_URL"]).query)["turn"][0]
        with turn_work.use(turn):
            Store(Path({str(rt.store.root)!r})).import_path(Path({str(new)!r}), source="mcp", name="New")
        print(json.dumps({{"event": "tool_result", "tool": "model_3d", "ok": True}}), flush=True)
        print(json.dumps({{"event": "result", "response": "done"}}), flush=True)
        """), encoding="utf-8")
    save_cli_settings(rt.store, preferred_cli="custom", allow_unrestricted={"custom": True},
                      custom_cli_name="CLI", custom_cli_command=sys.executable, custom_cli_args=f'"{script}" --prompt {{prompt}}')
    run = rt.start("model_3d.standard", {"prompt": "x", "context": {"assetId": old["id"]},
                                     "snips": [{"label": "红圈1", "image": _picture()}]})
    finish(rt, run["run_id"], "failed", 60)
    turn = live_turns.list_turns(rt.store, scope="model_3d")[0]
    assert turn["status"] == "failed" and turn["resumeId"] == "conv_77" and turn["hasContext"]
    assert not list(rt.store.root.rglob(agent_files.TASK_FILE))
    with live_turns._LOCK:
        live_turns._TURNS.clear()
        live_turns._CANCELS.clear()
    rt.recover(run["run_id"])
    done = _digest(finish(rt, run["run_id"], timeout=60))
    assert done["assetId"] not in (None, old["id"])
    turn = live_turns.get(turn["id"], store=rt.store)
    assert turn["status"] == "completed" and {"thought", "tool"} <= {e["kind"] for e in turn["events"]}
    folder = rt.store.root / "agent_turns" / turn["id"]
    assert not (folder / "work").exists() and (folder / "turn.json").is_file()
