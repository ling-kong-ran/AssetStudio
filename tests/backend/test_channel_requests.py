"""What every AI channel sends when a person adds a key and changes nothing: the address, the key's place and the body, against
what the provider documents (read on 2026-12-23).

Nothing leaves this computer: the fake providers below answer in place of the network and refuse what the real ones refuse.
"""
import asyncio
import base64
import email
import io
import json
import os
import stat
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ai_stand_ins import in_place_of_the_network
from core_daemon import blueprint_vision, mcp_workflows, media, studio_agent, vfx_model
from core_daemon.ai import channels, chat
from core_daemon.api import create_app
from core_daemon.const import const
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store

# Switched off, or with a date set, on the providers' pages of retired models.
RETIRED = {
    "gpt-image-1", "gpt-image-1.5", "gpt-image-2", "gpt-4o", "gpt-4o-mini", "gemini-2.5-flash-image-preview", "gemini-2.5-flash",
    "gemini-2.5-pro", "claude-3-7-sonnet-latest", "claude-sonnet-4-20250514", "deepseek-chat", "deepseek-reasoner", "qwen-plus",
    "qwen2.5-vl-72b-instruct", "glm-4-plus",
}
OWN_KEY = "sk-local-channel-test-1234"
SAMPLING = {"temperature", "top_p", "top_k"}


@pytest.mark.parametrize("key", ["sk-secret\nabcdef", "sk-secret\u200babcdef", "密钥sk-secret"])
def test_a_key_that_cannot_be_sent_is_refused_when_it_is_saved(tmp_path, key):
    store = Store(tmp_path / "library")
    add = lambda text: channels.configure_ai_provider(  # noqa: E731
        store, "own", name="Own", protocol="openai", capability="dialogue", base_url="https://own.example.invalid", model="m", api_key=text)
    with pytest.raises(Problem, match="请重新复制") as refused:
        add(key)
    assert refused.value.status == 422 and "secret" not in str(refused.value)
    add(f" {OWN_KEY}\n")  # around it nothing matters
    assert channels.get_active_llm_config(store)["apiKey"] == OWN_KEY


def picture(side=64):
    out = io.BytesIO()
    Image.new("RGB", (side, side), "#5080a0").save(out, "PNG")
    return out.getvalue()


SKETCH, DRAWN = picture(32), picture(2048)


@pytest.fixture(autouse=True)
def no_keys_of_this_computer(monkeypatch):
    for spec in (*channels.DEFAULT_CHANNELS, *channels._LEGACY_META.values()):
        if spec["envKey"]:
            monkeypatch.delenv(spec["envKey"], raising=False)
    for name in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "DASHSCOPE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


def every_channel(*capabilities):
    """Every channel a person can pick, as (kind, spec): a built-in one, a template, one of the earlier ids."""
    rows = [("builtin", spec["id"], spec) for spec in channels.DEFAULT_CHANNELS]
    rows += [("template", spec["templateId"], spec) for spec in channels.CHANNEL_TEMPLATES]
    rows += [("earlier", name, spec) for name, spec in channels._LEGACY_META.items()]
    return [pytest.param(kind, name, id=f"{kind}-{name}") for kind, name, spec in rows
            if spec["capability"] in capabilities and spec["protocol"] != "mcp_image"]


def add(store, kind, name):
    """Saves the channel the way the settings page does when only a key was typed in."""
    if kind == "template":
        spec = next(t for t in channels.CHANNEL_TEMPLATES if t["templateId"] == name)
        channels.configure_ai_provider(store, "own", name="Own", capability=spec["capability"], protocol=spec["protocol"],
                                      base_url=spec["baseUrl"], model=spec["model"], api_key="sk-test", enabled=True, set_active=True)
        name = "own"
    else:
        channels.configure_ai_provider(store, name, api_key="sk-test", enabled=True, set_active=True)
    return next(p for p in channels.list_ai_providers(store)["providers"] if p["id"] == name)


@pytest.fixture
def provider(monkeypatch):
    """Answers what is posted with `answer(request, body)` and keeps it. A picture is fetched as DRAWN."""
    seen = SimpleNamespace(requests=[], bodies=[], answer=None)

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, content=DRAWN)
        kind = request.headers.get("content-type", "")
        body = json.loads(request.content) if kind.startswith("application/json") else form(kind, request.content)
        seen.requests.append(request)
        seen.bodies.append(body)
        answered = seen.answer(request, body)
        return answered if isinstance(answered, httpx.Response) else httpx.Response(200, json=answered)

    in_place_of_the_network(monkeypatch, handle)
    return seen


def said(text):
    """A finished answer, for whichever protocol asked."""
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]}


def form(kind, content):
    parts = email.message_from_bytes(b"Content-Type: " + kind.encode() + b"\r\n\r\n" + content).get_payload()
    return [(part.get_param("name", header="content-disposition"), part.get_payload(decode=True)) for part in parts]


# --- the dialogue channels, with a tool, a picture and something said before ---------------------------------------------

def chat_completions(request, body):
    assert set(body) <= {"model", "messages", "tools", "tool_choice"}
    assert body["tool_choice"] == "auto" and body["tools"][0]["function"]["parameters"]
    turns = [m for m in body["messages"] if m["role"] == "assistant"]
    # DeepSeek answers 400 to a turn of the model without its reasoning, once the request has tools.
    assert all("reasoning_content" in turn for turn in turns)
    if not turns:
        return {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "add_vfx", "arguments": '{"assetId": "spark"}'}}]}}]}
    assert body["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'}
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "placed"}}]}


def responses(request, body):
    """OpenAI refuses tools together with thinking in /chat/completions, and sampling values where a model thinks."""
    assert set(body) == {"model", "instructions", "input", "tools", "store"} and body["store"] is False
    assert all(tool["type"] == "function" and tool["name"] and tool["strict"] is False for tool in body["tools"])
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "sealed"}
    call = {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "add_vfx", "arguments": '{"assetId": "spark"}'}
    if len(body["input"]) == 1:
        words, shown = body["input"][0]["content"]
        assert words["type"] == "input_text" and shown["type"] == "input_image" and shown["image_url"].startswith("data:image/png;base64,iVBOR")
        return {"status": "completed", "output": [reasoning, call]}
    assert body["input"][1:] == [reasoning, call, {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'}]
    return {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "placed"}]}]}


def anthropic(request, body):
    assert set(body) == {"model", "max_tokens", "system", "tools", "messages"} and body["max_tokens"] >= 16000
    assert request.headers["anthropic-version"]
    turn = [{"type": "thinking", "thinking": "", "signature": "sealed"},
            {"type": "tool_use", "id": "c1", "name": "add_vfx", "input": {"assetId": "spark"}}]
    if len(body["messages"]) == 1:
        return {"stop_reason": "tool_use", "content": turn}
    assert body["messages"][1] == {"role": "assistant", "content": turn}
    assert body["messages"][2]["content"] == [{"type": "tool_result", "tool_use_id": "c1", "content": '{"ok": true}'}]
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "placed"}]}


def gemini(request, body):
    assert set(body) == {"systemInstruction", "contents", "tools"}
    turn = [{"functionCall": {"id": "c1", "name": "add_vfx", "args": {"assetId": "spark"}}, "thoughtSignature": "sealed"}]
    if len(body["contents"]) == 1:
        return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": turn}}]}
    assert body["contents"][1] == {"role": "model", "parts": turn}
    assert body["contents"][2]["parts"] == [{"functionResponse": {"id": "c1", "name": "add_vfx", "response": {"ok": True}}}]
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "placed"}]}}]}


BEARER = ("authorization", "Bearer sk-test")
DIALOGUE = {  # model: address, header with the key, provider
    "deepseek-flash": ("https://api.deepseek.com/v1/chat/completions", BEARER, chat_completions),
    "Qwen/Qwen2.5-72B-Instruct": ("https://api.siliconflow.cn/v1/chat/completions", BEARER, chat_completions),
    "qwen3.7-plus": ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", BEARER, chat_completions),
    "glm-5.4": ("https://open.bigmodel.cn/api/paas/v4/chat/completions", BEARER, chat_completions),
    "anthropic/claude-opus-5.6": ("https://openrouter.ai/api/v1/chat/completions", BEARER, chat_completions),
    "gpt-6-luna": ("https://api.openai.com/v1/responses", BEARER, responses),
    "claude-opus-5-6": ("https://api.anthropic.com/v1/messages", ("x-api-key", "sk-test"), anthropic),
    "gemini-helium": ("https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
                      ("x-goog-api-key", "sk-test"), gemini),
    "qwen2.5:14b": ("http://127.0.0.1:11434/v1/chat/completions", BEARER, chat_completions),
}


@pytest.mark.parametrize("kind,name", every_channel("dialogue"))
def test_a_dialogue_channel_talks_calls_a_tool_and_ends(store, provider, monkeypatch, kind, name):
    channel = add(store, kind, name)
    address, (header, key), provider.answer = DIALOGUE[channel["model"]]
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True)
    (folder / "box.png").write_bytes(picture())
    ran, prompts = [], iter(range(9))
    monkeypatch.setattr(studio_agent, "_exec_tool", lambda store, tool, args, *rest: (ran.append((tool, args)), {"ok": True})[1])
    # What the prompt lists can change while a turn runs. A prompt that changes makes Claude refuse its own thinking.
    monkeypatch.setattr(studio_agent, "_system_prompt", lambda *_: f"prompt {next(prompts)}")

    answer = studio_agent.run_studio_agent(
        store, message="put a spark here",
        history=[{"role": "assistant", "content": "Welcome back"}, {"role": "user", "content": "I build a forge"}],
        context={"attachments": [{"name": "box.png", "path": str(folder / "box.png"), "kind": "image"}]})

    assert answer["reply"] == "placed" and ran == [("add_vfx", {"assetId": "spark"})]
    assert [str(r.url) for r in provider.requests] == [address] * 2
    assert all(r.headers[header] == key for r in provider.requests)
    first, second = provider.bodies
    assert first.get("model", channel["model"]) == channel["model"] and not SAMPLING & set(first)
    for field in ("system", "instructions", "systemInstruction", "tools"):
        assert first.get(field) == second.get(field)
    said = json.dumps(first)
    for part in ("Welcome back", "I build a forge", "put a spark here", base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()[:10]):
        assert part in said


@pytest.mark.parametrize("address,openai", [
    ("https://api.openai.com/v1", True), ("https://eu.api.openai.com/v1", True), ("https://api.deepseek.com/v1", False),
    ("https://relay.example.com/api.openai.com/v1", False), ("https://notapi.openai.com.example.com/v1", False), ("", False)])
def test_only_openai_itself_is_asked_in_its_own_way(address, openai):
    assert chat.is_openai(address) is openai


@pytest.mark.parametrize("kind,name", every_channel("dialogue"))
def test_a_single_question_of_a_workshop_is_one_the_provider_takes(store, provider, kind, name):
    channel = add(store, kind, name)

    def answer(request, body):
        assert set(body) <= {"model", "messages", "contents", "max_tokens"}
        if "max_tokens" in body:
            assert request.url.host == "api.anthropic.com" and body["max_tokens"] >= 16000, "thinking counts too"
        text = '{"ok": true}'
        return said(text)

    provider.answer = answer
    config = channels.get_active_llm_config(store)
    assert config["id"] == channel["id"]
    assert vfx_model.request(config, "judge this", study_png=picture(), store=store) == {"ok": True}


# --- a turn that does not end well ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,answer,reason", [
    ("anthropic", {"stop_reason": "max_tokens", "content": [{"type": "tool_use", "id": "c1", "name": "add_vfx", "input": {}}]}, "max_tokens"),
    ("anthropic", {"stop_reason": "refusal", "content": []}, "refusal"),
    ("openai", {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "function_call", "call_id": "c1", "name": "add_vfx", "arguments": '{"asse'}]}, "max_output_tokens"),
    ("openai", {"status": "failed", "error": {"code": "server_error", "message": "try later"}, "output": []}, "try later"),
    ("anthropic", {"stop_reason": "model_context_window_exceeded", "content": [{"type": "text", "text": "I will place the la"}]},
     "model_context_window_exceeded"),
    *(("openai_compatible", {"choices": [{"finish_reason": end, "message": {"content": "I will place the la", "tool_calls": [
        {"id": "c1", "function": {"name": "add_vfx", "arguments": '{"assetId": "spark"}'}}]}}]}, end)
      for end in ("length", "content_filter", "insufficient_system_resource", "error", "sensitive")),
    ("openai_compatible", {"choices": [{"message": {"content": "I will place the la"}}]}, "finish_reason: null"),
    *(("gemini", {"candidates": [{"finishReason": end, "content": {"parts": [{"text": "I will place the la"}]}}]}, end)
      for end in ("MAX_TOKENS", "SAFETY", "MALFORMED_FUNCTION_CALL", "OTHER")),
])
def test_an_answer_that_was_cut_off_runs_no_tool_and_is_an_error(store, provider, monkeypatch, name, answer, reason):
    dialogue(store, name)
    provider.answer = lambda request, body: answer
    monkeypatch.setattr(studio_agent, "_exec_tool", lambda *a: pytest.fail("a tool call that may be cut off"))
    with pytest.raises(Problem) as stopped:
        studio_agent.run_studio_agent(store, message="put a spark here")
    assert (stopped.value.status, stopped.value.code) == (502, "ANSWER_CUT_OFF")
    assert reason in str(stopped.value) and len(provider.requests) == 1


@pytest.mark.parametrize("name,answer", [
    ("openai_compatible", {"choices": [{"finish_reason": "stop", "message": {"content": None, "reasoning_content": "hm"}}]}),
    ("openai", {"status": "completed", "output": [{"type": "reasoning", "id": "rs_1"}]}),
    ("anthropic", {"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": ""}]}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": {"parts": []}}]}),
])
def test_an_empty_answer_is_not_reported_as_done(store, provider, name, answer):
    dialogue(store, name)
    provider.answer = lambda request, body: answer
    with pytest.raises(Problem, match="返回结果为空") as stopped:
        studio_agent.run_studio_agent(store, message="put a spark here")
    assert (stopped.value.status, stopped.value.code) == (503, "CHANNEL_UNUSABLE")


CALL = {"name": "add_vfx", "arguments": '{"assetId": "spark"}'}
ASKS_FOR_A_TOOL = {
    "openai_compatible": {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [{"id": "c1", "function": CALL}]}}]},
    "openai": {"status": "completed", "output": [{"type": "function_call", "call_id": "c1", **CALL}]},
    "anthropic": {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "c1", "name": "add_vfx", "input": {"assetId": "spark"}}]},
    "gemini": {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"functionCall": {"name": "add_vfx", "args": {"assetId": "spark"}}}]}}]},
}


def dialogue(store, name):
    add(store, "builtin" if name == "openai_compatible" else "earlier", name)


@pytest.fixture
def placed(monkeypatch):
    """What the tool put into the scene."""
    done = []

    def run(store, tool, args, context, commands, logs):
        done.append(args)
        commands.append({"type": "vfx.add", **args})
        logs.append({"tool": tool, "ok": True, "summary": "spark"})
        return {"ok": True}

    monkeypatch.setattr(studio_agent, "_exec_tool", run)
    return done


@pytest.mark.parametrize("name,answer,reason", [
    ("openai_compatible", {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}, "length"),
    ("openai", {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []}, "content_filter"),
    ("anthropic", {"stop_reason": "model_context_window_exceeded", "content": [{"type": "text", "text": "Now the la"}]},
     "model_context_window_exceeded"),
    ("gemini", {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {}}]}, "MALFORMED_FUNCTION_CALL"),
])
def test_an_answer_that_breaks_off_after_a_tool_is_not_reported_as_done(store, provider, placed, name, answer, reason):
    """The person asked for a spark and a lamp. The spark is there, the lamp is not."""
    dialogue(store, name)
    answers = iter([ASKS_FOR_A_TOOL[name], answer])
    provider.answer = lambda request, body: next(answers)
    told = studio_agent.run_studio_agent(store, message="put a spark and a lamp here")
    assert "没有做完" in told["reply"] and reason in told["reply"]
    assert len(placed) == len(told["workspaceCommands"]) == len(told["toolLogs"]) == 1, "what was done is handed over"


@pytest.mark.parametrize("ok", [True, False])
def test_a_provider_that_fails_after_a_tool_does_not_lose_what_the_tool_did(store, provider, monkeypatch, ok):
    dialogue(store, "openai_compatible")

    def tool(store, name, args, context, commands, logs):
        logs.append({"tool": name, "ok": ok, "summary": "spark"})
        return {"ok": ok}

    def answer(request, body):
        if len(provider.requests) == 1:
            return ASKS_FOR_A_TOOL["openai_compatible"]
        raise Problem(502, "HTTP 503: try later")

    monkeypatch.setattr(studio_agent, "_exec_tool", tool)
    provider.answer = answer
    if ok:
        assert "HTTP 503" in studio_agent.run_studio_agent(store, message="put a spark here")["reply"]
    else:
        with pytest.raises(Problem, match="HTTP 503"):  # there is nothing to keep
            studio_agent.run_studio_agent(store, message="put a spark here")


@pytest.mark.parametrize("name", ASKS_FOR_A_TOOL)
def test_a_model_that_still_wants_tools_at_the_end_has_not_finished(store, provider, placed, name):
    dialogue(store, name)
    provider.answer = lambda request, body: ASKS_FOR_A_TOOL[name]
    answer = studio_agent.run_studio_agent(store, message="put a spark on every anvil")
    most = const("again.tools")
    assert "没有做完" in answer["reply"] and str(most) in answer["reply"]
    assert len(placed) == len(provider.requests) == len(answer["workspaceCommands"]) == most, "what was done is kept"


def test_siliconflow_names_the_normal_end_eos(store, provider):
    dialogue(store, "openai_compatible")
    provider.answer = lambda request, body: {"choices": [{"finish_reason": "eos", "message": {"content": "hello"}}]}
    assert studio_agent.run_studio_agent(store, message="hello")["reply"] == "hello"


def test_a_turn_stopped_while_the_model_thinks_runs_no_tool(store, provider, monkeypatch):
    add(store, "earlier", "anthropic")
    stop = threading.Event()

    def answer(request, body):
        stop.set()
        return anthropic(request, body)

    provider.answer = answer
    monkeypatch.setattr(studio_agent, "_exec_tool", lambda *a: pytest.fail("the person had stopped it"))
    with pytest.raises(Problem) as stopped:
        studio_agent.run_studio_agent(store, message="put a spark here", cancel_event=stop)
    assert stopped.value.code == "TURN_CANCELLED"


# --- the picture channels ---------------------------------------------------------------------------------------------

def openai_draws(size):
    """The sizes the guide allows for gpt-image-2.6."""
    width, height = map(int, size.split("x"))
    return (width % 16 == height % 16 == 0 and max(width, height) <= 3840 and max(width, height) <= 3 * min(width, height)
            and 655_360 <= width * height <= 8_294_400)


def draw(request, body):
    if request.url.host == "generativelanguage.googleapis.com":
        shown = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(data).decode()}} for data in (SKETCH, DRAWN)]
        return {"candidates": [{"content": {"parts": [{**shown[0], "thought": True}, {"text": "here it is"}, shown[1]]}}]}
    return {"data": [{"b64_json": base64.b64encode(DRAWN).decode()}]}


@pytest.mark.parametrize("refs", [0, 1, 2])
@pytest.mark.parametrize("kind,name", every_channel("image"))
def test_an_image_channel_draws_at_its_automatic_size(store, provider, tmp_path, kind, name, refs):
    channel = add(store, kind, name)
    provider.answer = draw
    paths = []
    for index in range(refs):
        paths.append(tmp_path / f"ref{index}.png")
        paths[-1].write_bytes(picture(40 + index))

    result = media.configured_image(store, "a crate", paths)

    assert result["imageBytes"] == DRAWN and "warning" not in result and result["model"] == channel["model"]
    [request], [body] = provider.requests, provider.bodies
    if channel["protocol"] == "gemini_image":
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"
        assert request.headers["x-goog-api-key"] == "sk-test"
        assert body["generationConfig"] == {"responseModalities": ["IMAGE", "TEXT"], "imageConfig": {"imageSize": "2K"}}
        [content] = body["contents"]
        assert [next(iter(part)) for part in content["parts"]] == ["inlineData"] * refs + ["text"]
        return
    assert request.headers["authorization"] == "Bearer sk-test"
    if not refs:
        assert str(request.url) == "https://api.openai.com/v1/images/generations"
        assert set(body) <= {"model", "prompt", "n", "size", "quality", "background", "output_format"}, "response_format is refused"
        fields = body
    else:
        assert str(request.url) == "https://api.openai.com/v1/images/edits"
        files = [value for field, value in body if field == ("image" if refs == 1 else "image[]")]
        assert [Image.open(io.BytesIO(data)).size for data in files] == [(40 + i, 40 + i) for i in range(refs)]
        fields = {field: value.decode() for field, value in body if not field.startswith("image")}
        assert set(fields) == {"model", "prompt", "size", "n"}
    assert fields["model"] == "gpt-image-2.6-sunburst" and int(fields["n"]) == 1
    assert fields["size"] == "2048x2048" and openai_draws(fields["size"])


def test_a_service_that_answers_with_an_address_is_read_too(store, provider):
    add(store, "builtin", "openai_image")
    provider.answer = lambda request, body: {"data": [{"url": "https://pictures.example.invalid/1.png"}]}
    assert media.configured_image(store, "a crate")["imageBytes"] == DRAWN


def test_an_image_channel_without_a_model_says_so_and_sends_nothing(store, provider):
    channels.configure_ai_provider(store, "own", name="Own", capability="image", protocol="openai_image", api_key="sk-test", enabled=True,
                                  base_url="https://images.example.invalid/v1")
    with pytest.raises(Problem) as stopped:
        media.configured_image(store, "a crate")
    assert stopped.value.status == 422 and "没有填模型" in str(stopped.value) and not provider.requests


# --- channels of other versions, the reviewer with eyes, and the defaults themselves ----------------------------------

def test_a_channel_key_is_stored_for_its_owner_and_never_shown(store, monkeypatch):
    client = TestClient(create_app(store, "token"), headers={"Authorization": "Bearer token"})
    monkeypatch.delenv("VISION_API_KEY", raising=False)

    def channel(response):
        assert response.status_code == 200, response.text
        assert OWN_KEY not in response.text
        return next(p for p in response.json()["providers"] if p["id"] == "vision_reviewer")

    def configure(**fields):
        return client.post("/production/ai/keys", json={"providerId": "vision_reviewer", **fields})

    assert channel(client.get("/production/ai/keys"))["configured"] is False
    configured = channel(configure(apiKey=OWN_KEY))
    assert configured["configured"] and configured["maskedKey"] == "sk****1234"
    config_path = store.root / "ai_keys.json"
    if os.name == "nt":
        assert OWN_KEY not in config_path.read_text(encoding="utf-8")
    else:
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    bad_key = OWN_KEY + "\n" + OWN_KEY
    invalid = configure(apiKey=bad_key)
    assert invalid.status_code == 422 and OWN_KEY not in invalid.text
    assert channel(client.get("/production/ai/keys")) == configured

    mcp = create_compact_mcp(store)
    result = asyncio.run(mcp.call_tool("studio_info", {"action": "ai_providers"}))
    assert configured["maskedKey"] in str(result) and OWN_KEY not in str(result)

    # A key in the environment comes before the stored one, and clearing the stored one leaves it.
    monkeypatch.setenv("VISION_API_KEY", "sk-environment-override-5678")
    assert channel(configure(clearKey=True))["maskedKey"] == "sk****5678"
    monkeypatch.delenv("VISION_API_KEY")
    assert channel(client.get("/production/ai/keys"))["configured"] is False
    assert OWN_KEY not in config_path.read_text(encoding="utf-8")


def test_an_unknown_category_or_protocol_is_refused_and_nothing_is_saved(store):
    for field, names in (("capability", channels.VALID_CAPABILITIES), ("protocol", channels.VALID_PROTOCOLS)):
        with pytest.raises(Problem) as refused:
            channels.configure_ai_provider(store, "own", api_key="sk-test", **{field: "sculpture"})
        assert refused.value.status == 422 and "sculpture" in str(refused.value) and all(name in str(refused.value) for name in names)
    assert not channels._keys_file(store).exists()


def test_a_key_may_be_as_long_as_the_provider_makes_it(store):
    """The signed tokens that some gateways give out have more than a thousand characters."""
    channels.configure_ai_provider(store, "own", capability="dialogue", protocol="openai", base_url="https://example.invalid/v1", model="m",
                                   api_key="eyJ" + "a" * 1500 + "9f2c", enabled=True)
    [kept] = [p for p in channels.list_ai_providers(store)["providers"] if p["id"] == "own"]
    assert kept["configured"] and kept["maskedKey"].endswith("9f2c")
    with pytest.raises(Problem):
        channels.configure_ai_provider(store, "own", api_key="abc")


@pytest.mark.parametrize("capability, protocol", [("image", "openai"), ("image", "ollama"), ("dialogue", "openai_image"), ("multimodal", "mcp_image")])
def test_a_channel_cannot_be_saved_with_a_protocol_its_kind_does_not_speak(store, capability, protocol):
    """It would be found out in the middle of a run."""
    with pytest.raises(Problem) as refused:
        channels.configure_ai_provider(store, "own", capability=capability, protocol=protocol, api_key="sk-test")
    said = str(refused.value)
    assert refused.value.status == 422 and protocol in said and said.endswith(f"{', '.join(channels.PROTOCOLS[capability])}）")
    assert not channels._keys_file(store).exists()
    # Neither by changing one of the two later.
    fits = channels.PROTOCOLS[capability][0]
    channels.configure_ai_provider(store, "own", capability=capability, protocol=fits, api_key="sk-test")
    with pytest.raises(Problem):
        channels.configure_ai_provider(store, "own", protocol=protocol)
    with pytest.raises(Problem):
        channels.configure_ai_provider(store, "own", capability="dialogue" if capability == "image" else "image")
    [kept] = [p for p in channels.list_ai_providers(store)["providers"] if p["id"] == "own"]
    assert (kept["capability"], kept["protocol"]) == (capability, fits)


def test_a_channel_that_was_saved_with_a_protocol_that_does_not_fit_can_be_put_right(store):
    channels.configure_ai_provider(store, "own", capability="image", protocol="openai_image", api_key="sk-test")
    file = channels._keys_file(store)
    file.write_text(file.read_text(encoding="utf-8").replace('"openai_image"', '"openai"'), encoding="utf-8")
    channels.configure_ai_provider(store, "own", name="Pictures", enabled=False)
    channels.configure_ai_provider(store, "own", protocol="openai_image", enabled=True)
    assert channels.get_active_image_config(store)["protocol"] == "openai_image"


def test_channels_saved_for_something_that_is_gone_leave_the_rest_working(store):
    add(store, "builtin", "vision_reviewer")
    chosen = add(store, "template", "deepseek")
    file = channels._keys_file(store)
    saved = json.loads(file.read_text(encoding="utf-8"))
    leftover = {"apiKey": "key-of-a-removed-service", "enabled": True, "baseUrl": "https://gone.example.invalid", "model": "m1"}
    custom = {**leftover, "custom": True, "name": "Gone"}
    saved["providers"] = {
        "gone_api": leftover,
        "own_category": {**custom, "capability": "sculpture", "protocol": "openai"},
        "own_protocol": {**custom, "capability": "dialogue", "protocol": "chisel"},
        **saved["providers"],
    }
    file.write_text(json.dumps(saved), encoding="utf-8")
    listed = channels.list_ai_providers(store)
    assert not {"gone_api", "own_category", "own_protocol"} & {p["id"] for p in listed["providers"]}
    assert {p["capability"] for p in listed["providers"]} == set(channels.VALID_CAPABILITIES) == {g["id"] for g in listed["groups"]}
    assert listed["activeLlm"] == chosen["id"] and "key-of-a-removed-service" not in json.dumps(listed)
    assert channels.get_active_llm_config(store)["apiKey"] == "sk-test"
    assert channels.get_reviewer_config(store)["id"] == "vision_reviewer"
    assert channels.get_active_image_config(store) is None
    for gone in ("gone_api", "own_category", "own_protocol"):
        assert channels.get_decrypted_key(store, gone) is None
        with pytest.raises(Problem) as missing:
            channels.test_ai_provider(store, gone)
        assert missing.value.status == 404
    # Saving another channel keeps what the file held.
    channels.configure_ai_provider(store, "openai_image", api_key="sk-image")
    assert json.loads(file.read_text(encoding="utf-8"))["providers"]["gone_api"] == leftover


SCORE = '{"criticScore": 80, "verdict": "ok", "defects": []}'


@pytest.mark.parametrize("kind,name", every_channel("dialogue", "multimodal"))
def test_the_picture_review_uses_the_channel_that_is_set_up(store, provider, tmp_path, kind, name):
    channel = add(store, kind, name)
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(picture())
    provider.answer = lambda request, body: said(SCORE)
    hit, why = blueprint_vision._call_byok_vlm_critic([sheet], store=store)
    assert why == "ok" and hit["criticModel"] == f"{channel['id']}:{channel['model']}"
    [request], [body] = provider.requests, provider.bodies
    assert str(request.url).startswith(channel["baseUrl"]) and "sk-test" not in str(request.url)
    assert "sk-test" in " ".join(request.headers.values()) and base64.b64encode(picture()).decode() in json.dumps(body)
    assert set(body) <= {"model", "messages", "contents", "max_tokens"}
    assert body.get("max_tokens", 16000) >= 16000 and ("max_tokens" in body) == (channel["protocol"] == "anthropic")


@pytest.mark.parametrize("variable,model", [("GEMINI_API_KEY", "gemini-helium"), ("ANTHROPIC_API_KEY", "claude-opus-5-6"),
                                            ("DASHSCOPE_API_KEY", "qwen3.7-plus"), ("OPENROUTER_API_KEY", "anthropic/claude-opus-5.6"),
                                            ("OPENAI_API_KEY", "gpt-6-luna")])
def test_the_picture_review_with_a_key_from_the_environment(store, provider, tmp_path, monkeypatch, variable, model):
    monkeypatch.setenv(variable, "sk-test")
    provider.answer = lambda request, body: said(SCORE)
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(picture())
    hit, _ = blueprint_vision._call_byok_vlm_critic([sheet], store=store)
    assert hit["criticModel"].endswith(":" + model)


@pytest.mark.parametrize("fails,reason", [
    (httpx.ReadTimeout("timed out"), "420 秒内没有收到接口的答复"),
    (httpx.Response(400, text="this model takes no pictures"), "this model takes no pictures"),
], ids=["timeout", "refused"])
@pytest.mark.parametrize("vision", [True, False])
def test_one_reviewer_is_asked_and_the_error_says_why_it_gave_no_score(store, provider, tmp_path, monkeypatch, vision, fails, reason):
    """Only the reviewer that is set up gives the score: nobody else is asked after a failure, not even with a key in the environment."""
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")
    for name in ("openai", "gemini", "anthropic"):  # the last one is the active dialogue model
        add(store, "earlier", name)
    if vision:
        add(store, "builtin", "vision_reviewer")

    def answer(request, body):
        if isinstance(fails, Exception):
            raise fails
        return fails

    provider.answer = answer
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(picture())
    with pytest.raises(Problem) as stopped:
        blueprint_vision.run_adversarial_critic_audit(sheet, critic_provider="byok", store=store)
    [request], [body] = provider.requests, provider.bodies
    assert request.url.host == ("openrouter.ai" if vision else "api.anthropic.com")
    assert stopped.value.code == "CRITIC_NO_SCORE" and reason in str(stopped.value) and body["model"] in str(stopped.value)


def test_a_vision_channel_that_is_switched_off_is_not_asked(store):
    add(store, "earlier", "anthropic")
    add(store, "builtin", "vision_reviewer")
    assert channels.get_reviewer_config(store)["id"] == "vision_reviewer"
    channels.configure_ai_provider(store, "vision_reviewer", enabled=False)
    assert channels.get_reviewer_config(store)["id"] == "anthropic"


def test_the_dialogue_channel_that_was_chosen_answers_or_nobody(store, monkeypatch):
    """Another one that is set up does not take its place, and neither does an agent program."""
    add(store, "earlier", "anthropic")
    add(store, "earlier", "openai")  # chosen last
    assert channels.get_active_llm_config(store)["id"] == "openai"
    channels.configure_ai_provider(store, "openai", enabled=False)
    with pytest.raises(Problem, match="已停用") as off:
        channels.get_active_llm_config(store)
    assert off.value.code == "CHANNEL_UNUSABLE"
    detail = mcp_workflows.environment(store)["dialogueModel"]
    assert not detail["ok"] and detail["detail"] == str(off.value)
    channels.configure_ai_provider(store, "openai", enabled=True)
    known = channels.get_decrypted_key

    def unreadable(where, name):
        if name == "openai":
            raise Problem(500, "cannot read this key")
        return known(where, name)

    monkeypatch.setattr(channels, "get_decrypted_key", unreadable)
    with pytest.raises(Problem, match="cannot read this key"):
        channels.get_active_llm_config(store)
    monkeypatch.undo()
    file = channels._keys_file(store)
    saved = json.loads(file.read_text(encoding="utf-8"))
    del saved["providers"]["openai"]
    file.write_text(json.dumps({**saved, "activeLlm": "gone"}), encoding="utf-8")
    with pytest.raises(Problem, match="已经不在了"):
        channels.get_active_llm_config(store)


def test_without_a_choice_the_first_dialogue_channel_that_is_on_answers(store):
    assert channels.get_active_llm_config(store) is None
    first, second = add(store, "earlier", "openai"), add(store, "earlier", "anthropic")
    file = channels._keys_file(store)
    file.write_text(json.dumps({**json.loads(file.read_text(encoding="utf-8")), "activeLlm": None}), encoding="utf-8")
    found = [channels.get_active_llm_config(store)["id"]]
    channels.configure_ai_provider(store, found[0], enabled=False)
    file.write_text(json.dumps({**json.loads(file.read_text(encoding="utf-8")), "activeLlm": None}), encoding="utf-8")
    found.append(channels.get_active_llm_config(store)["id"])
    assert sorted(found) == sorted([first["id"], second["id"]])


def test_a_vision_channel_whose_key_cannot_be_read_is_an_error(store, monkeypatch):
    add(store, "earlier", "anthropic")
    add(store, "builtin", "vision_reviewer")
    known = channels.get_decrypted_key

    def unreadable(where, name):
        if name == "vision_reviewer":
            raise Problem(500, "cannot read this key")
        return known(where, name)

    monkeypatch.setattr(channels, "get_decrypted_key", unreadable)
    with pytest.raises(Problem, match="cannot read this key"):
        channels.get_reviewer_config(store)


def test_no_channel_starts_with_a_model_that_is_switched_off():
    offered = [t["model"] for t in channels.CHANNEL_TEMPLATES if t["protocol"] != "mcp_image"]
    offered += [c["defaultModel"] for c in (*channels.DEFAULT_CHANNELS, *channels._LEGACY_META.values()) if c["protocol"] != "mcp_image"]
    assert set(offered) == set(channels.DEFAULT_MODELS.values()) and not RETIRED & set(offered)


def test_a_saved_channel_keeps_its_model(store):
    """New defaults are for new channels. What a person saved is neither rewritten in the file nor read as something else."""
    path = channels._keys_file(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"activeLlm": "openai", "providers": {
        "openai": {"apiKey": "sk-old", "enabled": True, "baseUrl": "https://api.openai.com/v1", "model": "gpt-4o"},
        "openai_image": {"apiKey": "sk-old", "enabled": True, "baseUrl": "https://api.openai.com/v1", "model": "gpt-image-1"}}}
    path.write_text(json.dumps(saved), encoding="utf-8")
    models = {p["id"]: p["model"] for p in channels.list_ai_providers(store)["providers"]}
    assert models["openai"] == "gpt-4o" and models["openai_image"] == "gpt-image-1"
    assert json.loads(path.read_text(encoding="utf-8")) == saved
    channels.configure_ai_provider(store, "openai_image", api_key="sk-new")
    assert channels.get_active_image_config(store)["model"] == "gpt-image-1"
    assert channels.get_active_llm_config(store)["model"] == "gpt-4o"
