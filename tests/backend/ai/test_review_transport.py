"""The same actual media, supplied through different transports. No provider, login or installed CLI required."""
import base64
import io
import json
import sys
import wave
from dataclasses import replace

import httpx
import pytest

from ai_stand_ins import in_place_of_the_network, png
from core_daemon import ai
from core_daemon.ai import acp, channels, chat, programs
from core_daemon.store import Passing, Problem, Store


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    return ai.Outside(Store(tmp_path / "library"))


def wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        f.writeframes(b"\0\1" * 800)
    return buf.getvalue()


def movie(tmp_path):
    import cv2
    import numpy as np

    path = tmp_path / "out.mp4"
    f = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    assert f.isOpened()
    try:
        for level in (0, 255):
            f.write(np.full((32, 32, 3), level, np.uint8))
    finally:
        f.release()
    return path.read_bytes()


def route(monkeypatch, protocol, url):
    chosen = {"id": "test", "protocol": protocol, "baseUrl": url, "name": "test", "apiKey": "local", "model": "chosen"}
    monkeypatch.setattr(channels, "get_active_llm_config", lambda store: chosen)


@pytest.mark.parametrize("protocol, url", [("gemini", "https://example.invalid"), ("openai", "https://api.openai.com/v1")])
def test_attachment_is_not_an_image(ctx, monkeypatch, protocol, url, tmp_path):
    route(monkeypatch, protocol, url)
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok":true}'}]}],
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"ok":true}'}]}}]})

    in_place_of_the_network(monkeypatch, handle)
    data = wav()
    files = {"frame.png": data}
    assert "audio/wav" in ai.media_types(ctx)
    with pytest.raises(Problem, match="frame.png"):
        ai.ask(ctx, "?", dict, files=files)
    assert not sent
    video = movie(tmp_path)
    if protocol == "gemini":
        files["voice.wav"] = video
    else:
        with pytest.raises(Problem) as failed:
            ai.ask(ctx, "?", dict, files={"wrong.bin": video}, media=True)
        assert failed.value.code == "MEDIA_UNSUPPORTED"
        assert not sent
    assert ai.ask(ctx, "?", dict, files=files, media=True).value == {"ok": True}
    assert len(sent) == 1
    if protocol == "gemini":
        media = [p["inline_data"] for p in sent[0]["contents"][0]["parts"] if "inline_data" in p]
        assert [(v["mime_type"], base64.b64decode(v["data"])) for v in media] == [("audio/wav", data), ("video/mp4", video)]
    else:
        item = sent[0]["input"][0]["content"][-1]
        assert item == {"type": "input_audio", "audio_url": "data:audio/wav;base64," + base64.b64encode(data).decode()}


def test_refused_recording_is_not_retried_as_separate_pictures(ctx, monkeypatch):
    route(monkeypatch, "gemini", "https://example.invalid")
    sent = []

    def refuse(request):
        sent.append(json.loads(request.content))
        return httpx.Response(415, json={"error": {"message": "unsupported audio"}})

    in_place_of_the_network(monkeypatch, refuse)
    with pytest.raises(Problem) as failed:
        ai.ask(ctx, "?", dict, files={"recording": wav(), "view": png(18)}, media=True)
    assert failed.value.code == "LLM_REQUEST_REFUSED"
    assert len(sent) == 1
    parts = sent[0]["contents"][0]["parts"]
    assert [p["inline_data"]["mime_type"] for p in parts if "inline_data" in p] == ["audio/wav", "image/png"]


def test_no_silent_fallback(ctx, monkeypatch):
    route(monkeypatch, "gemini", "https://example.invalid")
    previous = ai.media_identity(ctx)
    route(monkeypatch, "gemini", "https://changed.invalid")
    with pytest.raises(Problem) as failed:
        ai.ask(ctx, "?", dict, files={"x": wav()}, media=True, identity=previous)
    assert failed.value.code == "MEDIA_CHANGED"
    route(monkeypatch, "openai", "https://example.invalid")
    assert "audio/wav" not in ai.media_types(ctx)
    with pytest.raises(Problem) as failed:
        ai.ask(ctx, "?", dict, files={"any": wav()}, media=True)
    assert failed.value.code == "MEDIA_UNSUPPORTED"
    with pytest.raises(Problem) as failed:
        chat.media_type("a.wav", wav()[:-100], media=True)
    assert failed.value.code == "ATTACHMENTS"
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    with pytest.raises(Problem) as failed:
        ai.media_types(ctx)
    assert failed.value.code == "AI_OFFLINE"


def test_program_only_review_cannot_switch_to_a_configured_channel(ctx, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("must not resolve a different service")

    monkeypatch.setattr(channels, "get_reviewer_config", forbidden)
    monkeypatch.setattr(channels, "get_active_llm_config", forbidden)
    ctx.program = "peer"
    monkeypatch.setitem(programs.PROGRAMS, "peer", programs.Program("Peer", ("peer",)))
    monkeypatch.setattr(programs, "resolve_cli", lambda store, requested: (requested, sys.executable))
    where = dict(review=True, program_only=True)
    assert "video/mp4" not in ai.media_types(ctx, **where)
    with pytest.raises(Problem) as failed:
        ai.ask(ctx, "?", dict, files={"x": wav()}, media=True, identity=ai.media_identity(ctx, **where), **where)
    assert failed.value.code == "MEDIA_UNSUPPORTED"


def test_acp_refuses_before_sending_media(tmp_path):
    task = acp._Question(tmp_path, "wanted", "?", [("a", wav())])
    with pytest.raises(Problem) as failed:
        task.exchange('{"id":1,"result":{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"image":true}}}}')
    assert failed.value.code == "MEDIA_UNSUPPORTED"
    task.exchange('{"id":1,"result":{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"audio":true}}}}')
    with pytest.raises(Problem):
        task.exchange('{"id":2,"result":{"sessionId":"s","models":{"currentModelId":"other"}}}')
    with pytest.raises(Problem):
        task.exchange('{"id":8,"method":"session/request_permission"}')
    assert not task.done


def test_only_an_explicitly_empty_catalogue_can_retry_the_handshake(tmp_path):
    for catalogue, transient in (({}, False), ({"availableModels": []}, True),
                                  ({"availableModels": [], "currentModelId": "another"}, False),
                                  ({"availableModels": [{"modelId": "another"}]}, False)):
        task = acp._Question(tmp_path, "wanted", "?", [("a", wav())])
        task.exchange('{"id":1,"result":{"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"audio":true}}}}')
        with pytest.raises(Problem) as failed:
            task.exchange(json.dumps({"id": 2, "result": {"sessionId": "s", "models": catalogue}}))
        assert isinstance(failed.value, Passing) is transient
        assert task.expected == 2 and not task.done


def test_acp_transport_with_a_different_program(ctx, tmp_path, monkeypatch):
    # A stdio peer, including model negotiation. A large prompt must not block the reader.
    script = tmp_path / "peer.py"
    script.write_text("""
import json, sys
def receive(method):
    msg = json.loads(sys.stdin.readline())
    assert msg['method'] == method
    return msg['params']
def respond(n, **fields):
    print(json.dumps(dict(jsonrpc='2.0', id=n, result=fields)), flush=True)
receive('initialize')
respond(1,protocolVersion=1,agentCapabilities=dict(promptCapabilities=dict(audio=True,embeddedContext=True)))
assert receive('session/new')['mcpServers'] == []
respond(2,sessionId='s',models=dict(currentModelId='other',availableModels=[dict(modelId='fixed')]))
assert receive('session/set_model')['modelId'] == 'fixed'
respond(3)
parts = receive('session/prompt')['prompt']
assert parts[2]['mimeType']=='audio/wav' and parts[2]['data'].startswith('UklGR')
assert parts[4]['resource']['mimeType']=='video/mp4' and parts[4]['resource']['blob']
for t in ['{"ok":', 'true}']:
    update=dict(sessionUpdate='agent_message_chunk',content=dict(type='text',text=t))
    print(json.dumps(dict(jsonrpc='2.0',method='session/update',params=dict(sessionId='s',update=update))), flush=True)
respond(4,stopReason='end_turn')
assert sys.stdin.readline() == ''
""", encoding="utf-8")
    monkeypatch.setattr(channels, "get_active_llm_config", lambda store: None)
    monkeypatch.setattr(programs, "resolve_cli", lambda *_: ("peer", sys.executable))
    monkeypatch.setitem(programs.PROGRAMS, "peer", programs.Program("Peer", ("peer",), acp=("-I", str(script))))
    ctx.models = {"peer": "fixed"}
    assert {"audio/wav", "video/mp4"} <= ai.media_types(ctx)
    result = ai.ask(ctx, "?" * 100000, dict, files={"x": wav(), "y": movie(tmp_path)}, media=True)
    assert result.value == {"ok": True} and result.by.model == "fixed"
    monkeypatch.setitem(programs.PROGRAMS, "peer", replace(programs.PROGRAMS["peer"], acp=()))
    assert "audio/wav" not in ai.media_types(ctx)
    with pytest.raises(Problem) as failed:
        ai.ask(ctx, "?", dict, files={"x": wav()}, media=True)
    assert failed.value.code == "MEDIA_UNSUPPORTED"


def test_a_program_that_ends_at_once_says_why_itself(ctx, tmp_path, monkeypatch):
    # An older version without this mode, or one that refuses to start. The broken pipe is not the reason.
    script = tmp_path / "old.py"
    script.write_text("import sys\nsys.exit('unknown command: listen')\n", encoding="utf-8")
    monkeypatch.setattr(programs, "resolve_cli", lambda *_: ("old", sys.executable))
    monkeypatch.setitem(programs.PROGRAMS, "old", programs.Program("Old", ("old",), acp=("-I", str(script))))
    with pytest.raises(Problem, match="unknown command: listen") as failed:
        ai.ask(ctx, "?" * 1_000_000, dict, files={"x": wav()}, media=True, program_only=True)
    assert failed.value.code == "MEDIA_REVIEW_FAILED"
