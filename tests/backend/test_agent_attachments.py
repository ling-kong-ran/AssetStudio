"""Files attached to a request: every one of them reaches the agent, or the request is refused before anything is sent."""
import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_cli, ai_keys, studio_agent
from core_daemon.api import create_app
from core_daemon.store import Problem, Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


def staged(store, name, data=None, size=(64, 48)):
    folder = store.exports / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if data is None:
        out = io.BytesIO()
        Image.new("RGB", size, "#c03020").save(out, "PNG")
        data = out.getvalue()
    path.write_bytes(data)
    return {"name": name, "path": str(path), "kind": "image" if name.endswith("png") else "text"}


@pytest.fixture
def model(store, monkeypatch):
    """A dialogue model behind an API key. Notes what it is sent and answers from `replies`."""
    sent = []

    def use(protocol, *replies):
        ai_keys.configure_ai_provider(store, "own", api_key="sk-test", enabled=True, set_active=True, capability="dialogue",
                                      protocol=protocol, base_url="https://llm.example.invalid", model="talker", name="Own")
        answers = list(replies)

        def post(url, headers, payload):
            sent.append(json.loads(json.dumps(payload)))
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(studio_agent, "_http_post_json", post)
        return sent

    return use


DONE = {
    "openai": {"choices": [{"finish_reason": "stop", "message": {"content": "a red box"}}]},
    "anthropic": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "a red box"}]},
    "gemini": {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "a red box"}]}}]},
}


def seen(protocol, payload):
    """(texts, pictures as (media type, bytes)) of the last user message."""
    if protocol == "gemini":
        parts = payload["contents"][-1]["parts"]
        return [p["text"] for p in parts if "text" in p], [
            (p["inline_data"]["mime_type"], base64.b64decode(p["inline_data"]["data"])) for p in parts if "inline_data" in p]
    parts = payload["messages"][-1]["content"]
    texts = [p["text"] for p in parts if p["type"] == "text"]
    if protocol == "anthropic":
        return texts, [(p["source"]["media_type"], base64.b64decode(p["source"]["data"])) for p in parts if p["type"] == "image"]
    urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    return texts, [(u[5:].split(";")[0], base64.b64decode(u.split(",", 1)[1])) for u in urls]


@pytest.mark.parametrize("protocol", DONE)
def test_a_model_behind_an_api_key_is_shown_the_pictures(store, model, protocol):
    sent = model(protocol, DONE[protocol])
    first, second = staged(store, "box.png"), staged(store, "side.png", size=(30, 90))
    answer = studio_agent.run_studio_agent(store, message="what is this", context={"attachments": [first, second]})
    assert answer["reply"] == "a red box" and len(sent) == 1
    texts, pictures = seen(protocol, sent[0])
    assert [Image.open(io.BytesIO(data)).size for _, data in pictures] == [(64, 48), (30, 90)]
    assert "what is this" in texts[0] and texts[0].index(first["path"]) < texts[0].index(second["path"])


def test_a_large_photo_is_sent_in_a_size_the_providers_take(store, model):
    noise = np.random.default_rng(1).integers(0, 255, (1500, 1500, 3), np.uint8)
    out = io.BytesIO()
    Image.fromarray(noise).save(out, "PNG")
    sent = model("anthropic", DONE["anthropic"])
    studio_agent.run_studio_agent(store, message="x", context={"attachments": [staged(store, "photo.png", out.getvalue())]})
    [(kind, data)] = seen("anthropic", sent[0])[1]
    assert kind == "image/jpeg" and Image.open(io.BytesIO(data)).size == (1500, 1500) and len(data) < 5_000_000


def test_an_attached_picture_still_goes_to_a_tool(store, model, monkeypatch):
    picture = staged(store, "box.png")
    call = {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [{"id": "c1", "function": {
        "name": "start_model_task", "arguments": json.dumps({"prompt": "a box", "refImagePath": picture["path"]})}}]}}]}
    model("openai", call, DONE["openai"])
    asked = []
    monkeypatch.setattr(studio_agent, "_exec_tool", lambda store, name, args, *rest: (asked.append((name, args)), {"ok": True})[1])
    studio_agent.run_studio_agent(store, message="build it", context={"attachments": [picture]})
    assert asked == [("start_model_task", {"prompt": "a box", "refImagePath": picture["path"]})]


def test_the_provider_says_that_its_model_takes_no_pictures(store, model):
    model("openai", Problem(502, "LLM HTTP 400: this model does not support image input"))
    with pytest.raises(Problem, match="does not support image input"):
        studio_agent.run_studio_agent(store, message="x", context={"attachments": [staged(store, "box.png")]})


@pytest.fixture
def client(store):
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as opened:
        opened.headers["Authorization"] = "Bearer tok"
        yield opened


def test_a_file_the_model_cannot_open_is_refused_before_the_first_request(store, model, client):
    sent = model("openai", DONE["openai"])
    files = [staged(store, "box.png"), staged(store, "notes.txt", b"height 3 m"), staged(store, "hull.glb", b"glTF")]
    for path in ("/production/ai/agent/chat", "/production/ai/agent/turn"):
        said = client.post(path, json={"message": "build this", "context": {"attachments": files}})
        assert said.status_code == 422, (path, said.text)
        assert "notes.txt" in said.text and "hull.glb" in said.text and "box.png" not in said.text
    assert not sent and not agent_cli.list_live_turns(store, scope="all")


@pytest.mark.parametrize("wrong", ["gone", "outside"])
def test_a_missing_attachment_is_named_and_nothing_is_sent(store, model, client, tmp_path, wrong):
    sent = model("openai", DONE["openai"])
    outside = tmp_path / "secret.png"
    Image.new("RGB", (9, 9)).save(outside)
    path = store.exports / "agent_attachments" / "lost.png" if wrong == "gone" else outside
    files = [staged(store, "box.png"), {"name": "my sketch", "path": str(path), "kind": "image"}]
    said = client.post("/production/ai/agent/turn", json={"message": "build this", "context": {"attachments": files}})
    assert said.status_code == 422 and "my sketch" in said.text and "box.png" not in said.text
    for given in (files, [{"name": "no path"}], "box.png", files[:1] * 13):
        with pytest.raises(Problem) as refused:
            agent_cli.format_attachments_lines(store, given)
        assert refused.value.status == 422
    assert not sent and agent_cli.format_attachments_lines(store, None) == []
