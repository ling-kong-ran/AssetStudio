"""The workflows in which an agent works in a workshop: every workshop has the same steps on the same base, and an
agent's session is the body of its step. The agent is replaced by a function that uses the library as its tools do."""

from __future__ import annotations

import base64
import dataclasses
import io
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_cli, planner, sfx_engine, skill_store, turn_work, ui_vector
from core_daemon.api import create_app
from core_daemon.store import Problem
from core_daemon.workflow import api as workflow_api, registry, workshop_steps
from core_daemon.workflow.graphs import workshops as _workshops  # noqa: F401  (registers them)

from _skill_versions import install_version
from joint_fixtures import box, chest, write_glb
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)

GOOD = {"pass": True, "failures": [], "measures": {}}


def _bad(*codes: str) -> dict[str, Any]:
    return {"pass": False, "failures": [{"code": c, "value": 0, "limit": 1} for c in codes], "measures": {}}


def _sound(store, name: str, gate: dict[str, Any] = GOOD) -> str:
    tone = np.sin(np.linspace(0, 400, 4410))[:, None].repeat(2, axis=1) * 0.3
    return sfx_engine._persist(store, audio=tone, sr=44100, name=name, prompt=name, category="sfx", sound_class="impact",
                               seed=1, layers=[], params={}, loop=False, tags=[], source="sfx_recipe",
                               render={"gate": gate, "soundClass": "impact"})["id"]


class Agent:
    """Stands for the command-line agent: one function per session, called in turn."""

    def __init__(self) -> None:
        self.sessions: list[Callable[..., str]] = []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, store, instruction, **kw):
        self.calls.append({"instruction": instruction, **kw})
        act = self.sessions[min(len(self.calls), len(self.sessions)) - 1]
        with turn_work.use(kw["turn_id"]):  # as mcp_compact does around every tool call of the turn
            reply = act(store, kw)
        return {"cli": kw["cli"], "label": "Agent", "reply": reply, "toolLogs": [], "resumed": False}


@pytest.fixture
def agent(monkeypatch):
    fake = Agent()
    monkeypatch.setattr(agent_cli, "run_mcp_turn", fake)
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda _store, req=None, **_: (req or "claude", sys.executable))
    monkeypatch.setattr(agent_cli, "active_cli_label", lambda _store, _cli=None: "Agent")
    return fake


def _digest(run: dict[str, Any]) -> dict[str, Any]:
    return run["output"]["digest"]


def test_every_workshop_has_these_steps_and_its_own_skills() -> None:
    registry.load_builtin()
    for domain, shop in workshop_steps.WORKSHOPS.items():
        flows = [f for starts in ("prompt", "edit") for f in registry.of(domain, starts)]
        assert flows and all(sum(f.default for f in registry.of(domain, s)) <= 1 for s in ("prompt", "edit")), domain
        made_here = [f for f in flows if f.node("make")]
        assert made_here and all(f.node("make").skills == shop.skills for f in made_here), domain


def test_what_the_agent_made_is_the_result_whatever_else_appears_meanwhile(rt, agent) -> None:
    ids = {}

    def work(store, _kw):
        ids["mine"] = _sound(store, "bell")
        with turn_work.use(""):
            ids["other"] = _sound(store, "someone else's")
        return "做好了一个钟声\n细节在这里"

    agent.sessions = [work]
    run = rt.start("sfx.make", {"prompt": "钟声", "cli": "codex"})
    done = _digest(finish(rt, run["run_id"]))
    assert (done["assetId"], done["resultId"], done["passed"]) == (ids["mine"], ids["mine"], True)
    assert done["reply"].startswith("做好了一个钟声") and done["summary"] == "做好了一个钟声"
    call = agent.calls[0]
    assert call["cli"] == "codex" and call["skills"] == workshop_steps.WORKSHOPS["sfx"].skills and call["scope"] == "sfx"
    assert "createNew=True" in call["instruction"] and "User request: 钟声" in call["instruction"]
    turn = agent_cli.get_live_turn(call["turn_id"], store=rt.store)
    assert turn["status"] == "completed" and turn["meta"]["runId"] == run["run_id"] and turn["assetId"] == ids["mine"]
    assert turn["canRetry"] is False


def test_what_the_check_finds_goes_back_to_the_agent_and_then_is_told(rt, agent) -> None:
    made = []

    def work(store, _kw):
        made.append(_sound(store, f"try {len(made)}", _bad("tail_not_silent")))
        return "好了"

    agent.sessions = [work]
    run = rt.start("sfx.make", {"prompt": "钟声"}, policy={"mode": "auto", "maxRework": 1})
    done = _digest(finish(rt, run["run_id"]))
    assert len(agent.calls) == 2 and len({c["turn_id"] for c in agent.calls}) == 2
    second = agent.calls[1]["instruction"]
    assert f"assetId={made[0]}" in second and "previous result" in second and "Explicit intent" not in second
    assert done["passed"] is False and done["assetId"] == made[1] and len(done["reasons"]) == 1


def test_an_edit_does_not_answer_for_what_was_wrong_before(rt, agent) -> None:
    old = _sound(rt.store, "old", _bad("tail_not_silent"))
    agent.sessions = [lambda store, _kw: _sound(store, "new", _bad("tail_not_silent")) and "改好了"]
    done = _digest(finish(rt, rt.start("sfx.edit", {"prompt": "更重一点", "context": {"assetId": old}})["run_id"]))
    assert done["passed"] is True and len(agent.calls) == 1 and done["assetId"] != old
    assert len(done["notices"]) == 2  # the reply, and the old problem by name
    agent.sessions = [lambda store, _kw: _sound(store, "worse", _bad("tail_not_silent", "clipped")) and "改好了"]
    run = rt.start("sfx.edit", {"prompt": "更重一点", "context": {"assetId": old}}, policy={"mode": "auto", "maxRework": 0})
    done = _digest(finish(rt, run["run_id"]))
    assert done["passed"] is False and len(done["reasons"]) == 1


def test_an_agent_that_only_answers_is_not_sent_back(rt, agent) -> None:
    agent.sessions = [lambda *_: "你想要哪种材质？"]
    done = _digest(finish(rt, rt.start("sfx.make", {"prompt": "?"}, policy={"mode": "every"})["run_id"]))
    assert len(agent.calls) == 1
    assert done["passed"] is False and done["assetId"] is None and done["reply"] == "你想要哪种材质？" and done["reasons"]


def test_an_attempt_the_agent_threw_away_is_not_the_result(rt, agent) -> None:
    kept = []

    def work(store, _kw):
        kept.append(_sound(store, "kept"))
        sfx_engine.delete_audio(store, _sound(store, "thrown away"))
        return "好了"

    agent.sessions = [work]
    assert _digest(finish(rt, rt.start("sfx.make", {"prompt": "x"})["run_id"]))["assetId"] == kept[0]


def test_a_check_without_a_result_is_not_a_pass_and_costs_no_second_session(rt, agent, monkeypatch) -> None:
    def broken(_store, _ident):
        raise Problem(500, "体检工具坏了")

    agent.sessions = [lambda store, _kw: _sound(store, "bell") and "好了"]
    monkeypatch.setitem(workshop_steps.WORKSHOPS, "sfx",
                        dataclasses.replace(workshop_steps.WORKSHOPS["sfx"], check=broken))
    done = _digest(finish(rt, rt.start("sfx.make", {"prompt": "x"})["run_id"]))
    assert len(agent.calls) == 1 and done["passed"] is False and done["assetId"]
    assert "没能检查结果" in done["reasons"][0]


def test_continuing_goes_on_with_the_same_session(rt, agent) -> None:
    def breaks(_store, kw):
        agent_cli.set_live_turn_resume_id(kw["turn_id"], "conv-7")
        (kw["work_dir_override"] / "half.txt").write_text("half")
        raise Problem(503, "断线了")

    def goes_on(store, kw):
        assert (kw["work_dir_override"] / "half.txt").read_text() == "half"
        _sound(store, "bell")
        return "好了"

    agent.sessions = [breaks, goes_on]
    run = rt.start("sfx.make", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    turn = agent_cli.get_live_turn(agent.calls[0]["turn_id"], store=rt.store)
    assert turn["status"] == "failed" and turn["canRetry"] and "断线了" in turn["error"]
    rt.recover(run["run_id"])
    assert _digest(finish(rt, run["run_id"]))["passed"] is True
    first, second = agent.calls
    assert second["turn_id"] == first["turn_id"] and second["resume_id_override"] == "conv-7"
    assert "Retry notice" in second["instruction"]


def test_the_skills_of_a_step_are_the_ones_in_effect_when_its_session_starts(rt, monkeypatch) -> None:
    """Only those the step declares, as the user changed them and as the owner published them; also when the step goes on
    in the folder of a session that broke off."""
    sound = "assetstudio-sfx"
    published = {"SKILL.md": f"---\nname: {sound}\ndescription: Sounds.\n---\n\n# Sounds, v2\n", "layering-and-foley.md": "# Layers, v2\n"}
    seen: list[dict[str, dict[str, str]]] = []

    def session(cmd, *, cwd, **_):
        seen.append({d.name: {f.name: f.read_text(encoding="utf-8") for f in d.iterdir()} for d in (Path(cwd) / ".claude" / "skills").iterdir()})
        if len(seen) == 1:
            return 1, b'{"type":"result","is_error":true,"result":"half-way"}', b"", False
        return 0, b'{"type":"result","is_error":false,"result":"done"}', b"", False

    monkeypatch.setattr(agent_cli, "resolve_cli", lambda _store, req=None, **_: (req or "claude", sys.executable))
    monkeypatch.setattr(planner, "run_subprocess_bounded", session)
    skill_store.save_override(rt.store, sound, "layering-and-foley", "# My layers\n")
    run = rt.start("sfx.make", {"prompt": "x"})
    finish(rt, run["run_id"], "failed")
    install_version(rt.store, sound, 2, published)
    skill_store.save_override(rt.store, sound, "layering-and-foley", "# My layers, again\n")
    rt.recover(run["run_id"])
    finish(rt, run["run_id"])
    first, second = seen
    assert set(first) == set(second) == set(registry.get("sfx.make").node("make").skills)
    assert first[sound]["layering-and-foley.md"] == "# My layers\n" and "reference-sound-classes.md" in first[sound]
    assert second[sound] == {**published, "layering-and-foley.md": "# My layers, again\n"}


def test_going_back_to_the_step_opens_a_new_session(rt, agent) -> None:
    agent.sessions = [lambda store, _kw: _sound(store, "bell") and "好了"]
    run = rt.start("sfx.make", {"prompt": "x"})
    finish(rt, run["run_id"])
    rt.rollback(run["run_id"], node_id="make")
    wait_for(lambda: len(agent.calls) == 2)
    finish(rt, run["run_id"])
    assert agent.calls[0]["turn_id"] != agent.calls[1]["turn_id"] and agent.calls[1]["resume_id_override"] is None


def test_stopping_the_run_stops_the_session(rt, agent) -> None:
    started = threading.Event()

    def long(_store, kw):
        started.set()
        assert kw["cancel_event"].wait(20)
        raise Problem(409, "stopped", code="TURN_CANCELLED")

    agent.sessions = [long]
    run = rt.start("sfx.make", {"prompt": "x"})
    assert started.wait(20)
    rt.cancel(run["run_id"])
    assert finish(rt, run["run_id"], "cancelled")
    wait_for(lambda: agent_cli.get_live_turn(agent.calls[0]["turn_id"], store=rt.store)["status"] == "cancelled")


def test_a_person_can_pick_ask_for_changes_or_accept_what_the_check_dislikes(rt, agent) -> None:
    made = []

    def work(store, _kw):
        made.append([_sound(store, f"a{len(made)}", _bad("clipped")), _sound(store, f"b{len(made)}")])
        return "两个"

    agent.sessions = [work]
    run_id = rt.start("sfx.make", {"prompt": "x"}, policy={"mode": "every"})["run_id"]
    finish(rt, run_id, "waiting_human")
    asked = rt.records.pending_interrupts(run_id)[0]["payload"]
    assert asked["kind"] == "audio_review" and [i["id"] for i in asked["items"]] == [made[0][1], made[0][0]]
    with pytest.raises(Problem):
        rt.resume(run_id, {"action": "revise"}, "app")
    with pytest.raises(Problem):
        rt.resume(run_id, {"action": "approve", "itemDecisions": {"nothing": {"pick": True}}}, "app")
    rt.resume(run_id, {"action": "revise", "itemDecisions": {made[0][0]: {"note": "再低沉一点"}}}, "app")
    wait_for(lambda: len(agent.calls) == 2)
    finish(rt, run_id, "waiting_human")
    assert "再低沉一点" in agent.calls[1]["instruction"]
    rt.resume(run_id, {"action": "approve", "itemDecisions": {made[1][0]: {"pick": True}}}, "app")
    done = _digest(finish(rt, run_id))
    assert done["assetId"] == made[1][0] and done["passed"] is True


def test_the_scene_is_compared_with_how_it_was(rt, agent, monkeypatch) -> None:
    clip = _sound(rt.store, "bell")
    scene = {"durationFrames": 180, "actors": [], "items": [], "audioClips": [
        {"id": "c1", "name": "gone", "audioId": "feedfeedfeedfeed", "startFrame": 0}]}
    reads = []
    monkeypatch.setattr(workshop_steps, "read_workspace", lambda _ctx, place: reads.append(place) or scene)

    def stages(store, _kw):
        scene["audioClips"].append({"id": "c2", "name": "also gone", "audioId": "beefbeefbeefbeef", "startFrame": 0})
        turn_work.note(store, "workspace", "scene")
        return "放好了"

    def repairs(store, _kw):
        scene["audioClips"][1]["audioId"] = clip
        turn_work.note(store, "workspace", "scene")
        return "换成了库里有的声音"

    agent.sessions = [stages, repairs]
    done = _digest(finish(rt, rt.start("scene.make", {"prompt": "加个声音"})["run_id"]))
    assert len(agent.calls) == 2
    assert "- c2: " in agent.calls[1]["instruction"] and "- c1: " not in agent.calls[1]["instruction"]
    assert done["passed"] is True and set(reads) == {"scene"} and len(done["notices"]) == 2


def test_the_open_scene_is_read_through_the_window(rt) -> None:
    class Ctx:
        store = rt.store

        def check_cancelled(self):
            pass

    def window():
        job = wait_for(lambda: rt.store.claim("window-1"))
        rt.store.ack(job["id"], "window-1", job["lease"], {"ok": True, "data": {"target": job["command"]["target"]}})

    thread = threading.Thread(target=window)
    thread.start()
    assert workshop_steps.read_workspace(Ctx(), "vfx") == {"target": "vfx"}
    thread.join()


def test_without_a_window_the_scene_run_stops_before_the_agent(rt, agent, monkeypatch) -> None:
    monkeypatch.setattr(workshop_steps, "WINDOW_WAIT_S", 0.1)
    run = finish(rt, rt.start("scene.make", {"prompt": "x"})["run_id"], "failed")
    assert not agent.calls and "窗口" in run["error"]


def test_an_artboard_is_drawn_and_exported(rt, agent) -> None:
    doc = ui_vector.create_project(rt.store, name="HUD", template_id="combat_hud", theme_id=next(iter(ui_vector.UI_THEMES)))["document"]
    board = doc["artboards"][0]
    target = {"projectId": doc["projectId"], "artboardId": board["id"]}

    def paints(store, _kw):
        now = ui_vector.load_document(store, doc["projectId"])
        now["artboards"][0]["name"] = "背包"
        ui_vector.save_document(store, now)
        return "改名了"

    agent.sessions = [paints]
    done = _digest(finish(rt, rt.start("ui.edit", {"prompt": "改名", "context": target})["run_id"]))
    assert done["passed"] is True, done
    assert (done["projectId"], done["artboardId"], done["assetId"]) == (doc["projectId"], board["id"], None)
    assert workshop_steps.edit_context("ui", done["resultId"]) == target


def _picture() -> str:
    out = io.BytesIO()
    Image.new("RGB", (160, 160), (200, 30, 30)).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_a_model_edit_hands_over_the_circled_pictures_and_starts_over_from_its_own_input(rt, agent, tmp_path) -> None:
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")
    seen = []

    def carves(store, kw):
        seen.append(sorted(p.name for p in kw["work_dir_override"].glob("*.png")))
        return store.import_path(chest(tmp_path / "b.glb", extra=True), source="mcp", name="Better")["id"]

    agent.sessions = [carves]
    data = {"prompt": "加粗", "context": {"assetId": old["id"]}, "parts": ["Lid"], "imageBase64": _picture(),
            "snips": [{"label": "红圈1", "image": _picture()}]}
    once = {"mode": "auto", "maxRework": 0}
    run = rt.start("model_3d.edit", data, policy=once)
    done = _digest(finish(rt, run["run_id"]))
    assert done["assetId"] not in (None, old["id"]) and seen == [["reference.png", "snip_1.png"]]
    assert any("ground" in reason for reason in done["reasons"])  # the new version sinks into the floor, the old one did not
    said = agent.calls[0]["instruction"]
    assert f"Active viewport asset ID: {old['id']}" in said and "Highlighted parts: Lid" in said and "红圈1" in said
    stored = rt.records.run(run["run_id"])["input"]
    assert "base64" not in str(stored)  # kept as files, not in the run's record
    finish(rt, rt.start("model_3d.edit", stored, policy=once)["run_id"])
    assert seen[1] == seen[0]


@pytest.mark.parametrize("workflow, data, text", [
    ("sfx.make", {"prompt": " "}, "指令"),
    ("sfx.make", {"prompt": "x", "context": {"assetId": "a"}}, "输入框附带"),
    ("sfx.make", {"prompt": "x", "voice": 1}, "voice"),
    ("sfx.edit", {"prompt": "x"}, "assetId"),
    ("sfx.edit", {"prompt": "x", "context": {"assetId": "feedfeedfeedfeed"}}, "音效"),
    ("ui.edit", {"prompt": "x", "context": {"artboardId": "ab"}}, ""),
    ("motion.make", {"prompt": "x", "attachments": [{"path": "C:/Windows/win.ini"}]}, "附件"),
    ("model_3d.edit", {"prompt": "x", "context": {"assetId": "nope"}}, ""),
    ("model_3d.make", {"prompt": "x"}, ""),
])
def test_what_the_box_sends_is_checked_before_a_run_exists(rt, agent, workflow, data, text) -> None:
    with pytest.raises(Problem) as refused:
        rt.start(workflow, data)
    assert text in str(refused.value) and not rt.records.runs() and not agent.calls


def test_unreadable_pictures_are_refused(rt, tmp_path) -> None:
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")
    for extra in ({"imageBase64": "data:image/png;base64,!!!"}, {"snips": [{"label": "a", "image": "data:image/png;base64,!!!"}]},
                  {"referencePath": str(tmp_path / "a.glb")}):
        with pytest.raises(Problem) as refused:
            rt.start("model_3d.edit", {"prompt": "x", "context": {"assetId": old["id"]}, **extra})
        assert refused.value.status == 422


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
        kw["cancel_event"].wait(20)
        raise Problem(409, "stopped", code="TURN_CANCELLED")

    agent.sessions = [breaks, long]
    try:
        run_id = runtime.start("sfx.make", {"prompt": "x"})["run_id"]
        finish(runtime, run_id, "failed")
        turn_id = agent.calls[0]["turn_id"]
        again = client.post(f"/production/agent-cli/turns/{turn_id}/retry")
        assert again.status_code == 200 and again.json()["turn"]["status"] == "running" and again.json()["turn"]["retryCount"] == 1
        assert started.wait(20)
        assert client.post(f"/production/agent-cli/turns/{turn_id}/retry").status_code == 409
        assert client.delete(f"/production/agent-cli/turns/{turn_id}").json()["turn"]["status"] == "cancelled"
        finish(runtime, run_id, "cancelled")

        old, _ = agent_cli.create_live_turn("以前的", store=store, scope="motion", retry_spec={"kind": "workshop"})
        agent_cli.finish_live_turn(old["id"], status="failed", error="x")
        assert agent_cli.get_live_turn(old["id"], store=store)["canRetry"] is False
        assert client.post(f"/production/agent-cli/turns/{old['id']}/retry").status_code == 409
        assert client.delete(f"/production/agent-cli/turns/{turn_id}/record").json()["removed"] is True
    finally:
        runtime.close()


def test_a_real_command_line_session_streams_and_is_resumed(rt, tmp_path) -> None:
    """The whole way with a process: it fails half-way, the app restarts, and continuing finds its files again."""
    old = rt.store.import_path(chest(tmp_path / "a.glb"), source="test", name="Chest")
    new = write_glb(tmp_path / "new.glb", {"Block": (box((0, 0, 0), (1, 1, 1)), (0, 0, 0))})
    script = tmp_path / "cli.py"
    script.write_text(textwrap.dedent(f"""\
        import json, os, sys, urllib.parse
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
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
    agent_cli.save_cli_settings(rt.store, preferred_cli="custom", allow_unrestricted={"custom": True},
                                custom_cli_name="CLI", custom_cli_command=sys.executable,
                                custom_cli_args=f'"{script}" --prompt {{prompt}}')
    run = rt.start("model_3d.edit", {"prompt": "x", "context": {"assetId": old["id"]},
                                     "snips": [{"label": "红圈1", "image": _picture()}]})
    finish(rt, run["run_id"], "failed", 60)
    turn = agent_cli.list_live_turns(rt.store, scope="model_3d")[0]
    assert turn["status"] == "failed" and turn["resumeId"] == "conv_77" and turn["hasContext"]
    with agent_cli._LIVE_TURNS_LOCK:
        agent_cli._LIVE_TURNS.clear()
        agent_cli._LIVE_TURN_CANCELS.clear()
    rt.recover(run["run_id"])
    done = _digest(finish(rt, run["run_id"], timeout=60))
    assert done["assetId"] not in (None, old["id"])
    turn = agent_cli.get_live_turn(turn["id"], store=rt.store)
    assert turn["status"] == "completed" and {"thought", "tool"} <= {e["kind"] for e in turn["events"]}
    folder = rt.store.root / "agent_turns" / turn["id"]
    assert not (folder / "work").exists() and (folder / "turn.json").is_file()
