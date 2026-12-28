"""The assistant: which agent program or model it is, its tools, and what it does with answers it cannot use."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from core_daemon import ai, live_turns, studio_agent
from core_daemon.ai import agent, channels, events
from core_daemon.sound_design import make
from core_daemon.store import Problem, Store

from ai_stand_ins import in_place_of_the_network
from other_programs import chosen_script, installed
from sound_designs import PLATE


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def test_one_agent_program_answers_questions_and_is_the_assistant(store: Store, tmp_path: Path) -> None:
    chosen_script(store, tmp_path, "UniversalCLI", """\
        import json, os
        if os.environ.get("ASSETSTUDIO_MCP_URL"):
            print(json.dumps({"event": "tool_call", "tool": "vfx", "ok": True}))
            print(json.dumps({"event": "result", "response": "已通过全局 MCP 完成特效与动作编排"}))
        else:
            print(json.dumps({"name": "cli_jump", "fps": 30}))
        """)
    assert ai.ask(ai.Outside(store), "plan a jump", dict).value["name"] == "cli_jump"

    res = studio_agent.run_studio_agent(store, message="帮我添加一个火焰特效并生成跳跃动作",
                                        context={"workspaceSummary": {"tab": "vfx", "frame": 0, "items": []}})
    assert res["ok"] is True and res["mode"] == "program" and res["provider"]["name"] == "UniversalCLI"
    assert "全局 MCP" in res["reply"] and res["toolLogs"][0]["tool"] == "vfx"


def test_the_assistant_without_a_provider_says_so(store: Store, monkeypatch) -> None:
    installed(monkeypatch)
    for ask in (studio_agent.run_studio_agent, studio_agent.start_studio_agent_turn):
        with pytest.raises(Problem) as err:
            ask(store, message="添加特效")
        assert err.value.code == "AGENT_NOT_CONFIGURED"
    # A program that is there and may not run is another matter: the person is told what to switch on.
    installed(monkeypatch, "cursor")
    with pytest.raises(Problem) as err:
        studio_agent.start_studio_agent_turn(store, message="添加特效")
    assert err.value.code == "AGENT_CLI_UNRESTRICTED" and live_turns.list_turns(store) == []


def test_the_assistants_tools_refuse_missing_or_unknown_arguments(store: Store, monkeypatch) -> None:
    first_only = {"workspaceSummary": {"items": [{"id": "fx-first"}], "selectedItemId": None}}
    selected = {"workspaceSummary": {"selectedItemId": "fx-first"}}
    layer = {"layerId": "glow", "field": "opacity", "value": "0.5"}
    commands: list[dict] = []

    def use(tool: str, args: dict, context: dict | None = None) -> dict:
        return studio_agent._exec_tool(store, tool, args, context or {}, commands, [])

    for tool, args, context in (
        ("update_vfx_item", {"scale": 2.0}, first_only),  # the first effect is not the one that was meant
        ("set_vfx_layer", layer, first_only),
        ("set_vfx_layer", {**layer, "value": "half"}, selected),
        ("add_scene_actor", {"assetId": "a1"}, None),
        ("add_sound", {"startFrame": 3}, None),
        ("add_sound", {"audioId": "feedfeedfeedfeed"}, None),
        ("start_sound_task", {"prompt": " "}, None),
        ("list_catalog", {"scope": "unknown"}, None),
        ("scene_control", {"action": "bogus"}, None),
        ("scene_control", {"action": "seek"}, None),
        ("scene_control", {"action": "switch_tab", "tab": "bogus"}, None),
        ("scene_control", {"action": "rename_scene", "name": "   "}, None),
    ):
        assert use(tool, args, context)["ok"] is False and commands == [], (tool, args)

    use("set_vfx_layer", {"layerId": "glow", "field": "motion.gravity", "value": "[0, -9.8, 0]"}, selected)
    assert commands == [{"type": "vfx.layer.set", "id": "fx-first", "layerId": "glow", "field": "motion.gravity", "value": [0, -9.8, 0]}]
    assert use("add_scene_actor", {"assetId": "a1", "role": "prop"})["ok"] and commands[-1]["actor"]["role"] == "prop"
    bell, = make.save(store, PLATE, {}, name="Bell", category="sfx", prompt="a bell in a tower")
    listed, = studio_agent._exec_tool(store, "list_catalog", {"scope": "sounds"}, {}, [], [])["sounds"]
    assert (listed["id"], listed["description"]) == (bell["id"], "a bell in a tower")
    assert use("add_sound", {"audioId": bell["id"], "volume": 0.5}, {"workspaceSummary": {"frame": 24}})["ok"]
    placed = commands[-1]["audio"]
    assert commands[-1]["type"] == "audio.add" and (placed["audioId"], placed["startFrame"], placed["volume"]) == (bell["id"], 24, 0.5)


def test_the_assistant_passes_a_broken_catalogue_on(store: Store, monkeypatch) -> None:
    def broken(_family):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(studio_agent.library, "rows", broken)
    with pytest.raises(RuntimeError, match="catalog down"):
        studio_agent._system_prompt(store, {})
    listed = studio_agent._exec_tool(store, "list_catalog", {"scope": "models"}, {}, [], [])
    assert listed["ok"] is False and "catalog down" in listed["error"]


def test_a_reply_the_assistant_cannot_use_is_an_error(store: Store, monkeypatch) -> None:
    channel = {"id": "own", "name": "Own", "protocol": "openai", "baseUrl": "http://127.0.0.1:9999", "apiKey": "k", "model": "m"}
    # Arguments that are no JSON are told to the model as an error of the tool instead of running it with {}.
    call = {"id": "tc-1", "type": "function", "function": {"name": "add_scene_actor", "arguments": "{broken json"}}
    replies = iter([{"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}]},
                    {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "noted"}}]}])
    sent: list[dict] = []

    def provider(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=next(replies))

    in_place_of_the_network(monkeypatch, provider)
    monkeypatch.setattr(channels, "get_active_llm_config", lambda *a, **k: channel)
    done = studio_agent.run_studio_agent(store, message="place actor")
    assert done["reply"] == "noted" and done["workspaceCommands"] == []
    log, = done["toolLogs"]
    assert log["ok"] is False and "Invalid JSON" in log["summary"]
    answer, = [m for m in sent[1]["messages"] if m.get("role") == "tool"]
    assert json.loads(answer["content"])["ok"] is False

    # An answer without an answer in it is an error, not a success.
    for protocol, empty in (("openai", {"choices": []}), ("gemini", {"candidates": []})):
        replies = iter([empty])
        monkeypatch.setattr(channels, "get_active_llm_config", lambda *a, protocol=protocol, **k: {**channel, "protocol": protocol})
        with pytest.raises(Problem) as err:
            studio_agent.run_studio_agent(store, message="hi")
        assert (err.value.status, err.value.code) == (503, "CHANNEL_UNUSABLE"), empty


def test_global_assistant_session_persistence_and_reset(store: Store, tmp_path: Path) -> None:
    chosen_script(store, tmp_path, "SessionCLI", """\
        import json
        from pathlib import Path
        marker = Path.cwd() / "turn_count.txt"
        n = int(marker.read_text()) + 1 if marker.exists() else 1
        marker.write_text(str(n))
        print(json.dumps({"event": "result", "conversation_id": "conv_abc123", "response": f"turn={n}"}))
        """)

    def turn(text: str) -> str:
        return studio_agent.run_studio_agent(store, message=text, session_id="sid_test_1")["reply"]

    try:
        assert turn("第一轮") == "turn=1"
        assert turn("第二轮") == "turn=2"
        assert agent.reset_session("sid_test_1") is True
        assert turn("清空后第一轮") == "turn=1"
    finally:
        agent.reset_session("sid_test_1")


def test_antigravity_step_updates_are_read() -> None:
    su_text = events.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "agent_response", "state": "ACTIVE", "text_delta": "正在修改炮台"},
    }))
    assert su_text == [{"kind": "message", "text": "正在修改炮台", "append": True}]
    su_tool = events.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "write_file", "duration_seconds": 1.2, "tool_info": {"name": "write_file", "parameters": {"Path": "/tmp/build.py"}}},
    }))
    assert su_tool and su_tool[0]["kind"] == "tool" and su_tool[0]["ok"] is True and "build.py" in su_tool[0]["text"]
    assert su_tool[0]["seconds"] == 1.2
