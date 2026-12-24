"""Files attached to a request: every one of them reaches the agent, or the request is refused before anything is sent."""
import base64
import io
import json
import time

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
    "openai": {"choices": [{"message": {"content": "a red box"}}]},
    "anthropic": {"content": [{"type": "text", "text": "a red box"}]},
    "gemini": {"candidates": [{"content": {"parts": [{"text": "a red box"}]}}]},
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
    call = {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "function": {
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


SHOWN = {"id": "own", "model": "talker"}


def before(store, *names, content="what is this", shown=SHOWN):
    """An earlier message as the drawer sends it, and the answer it got."""
    return [{"role": "user", "content": content, "attachments": [staged(store, name, size=(20 + i, 10)) for i, name in enumerate(names)],
             "shownTo": shown}, {"role": "assistant", "content": "a red box"}]


def everything(protocol, payload):
    """All text and all pictures of a request, whichever message they are in."""
    texts, pictures = [], []
    for message in payload["contents" if protocol == "gemini" else "messages"]:
        content = message.get("content", message.get("parts"))
        if isinstance(content, str):
            texts.append(content)
        else:
            more = seen(protocol, {"contents": [message], "messages": [message]})
            texts += more[0]
            pictures += more[1]
    return "\n".join(texts), [Image.open(io.BytesIO(data)).size for _, data in pictures]


@pytest.mark.parametrize("protocol", DONE)
def test_a_later_message_shows_the_pictures_of_the_earlier_ones_again(store, model, protocol):
    sent = model(protocol, DONE[protocol])
    history = before(store, "box.png", "side.png") + before(store, "lid.png", content="and this lid")
    answer = studio_agent.run_studio_agent(store, message="make it blue", history=history,
                                           context={"attachments": [staged(store, "new.png", size=(64, 48))]})
    text, pictures = everything(protocol, sent[0])
    assert pictures == [(64, 48), (20, 10), (20, 10), (21, 10)], "the new one, then the newest message first"
    named = [text.index(f"{name}.png: ") for name in ("new", "lid", "box", "side")]
    assert named == sorted(named) and "and this lid" in text and answer["toolLogs"] == []


def test_a_picture_that_is_attached_again_is_sent_once(store, model):
    sent = model("openai", DONE["openai"])
    history = before(store, "box.png")
    studio_agent.run_studio_agent(store, message="again", history=history + history, context={"attachments": history[0]["attachments"]})
    assert everything("openai", sent[0])[1] == [(20, 10)]


@pytest.mark.parametrize("why", ["many", "gone", "other model"])
def test_the_turn_names_the_earlier_files_that_are_not_shown_again(store, model, client, why):
    sent = model("openai", DONE["openai"])
    history = before(store, *(f"p{i}.png" for i in range(agent_cli.MAX_ATTACHMENTS)))
    new = []
    if why == "many":
        new = [staged(store, "new.png")]
        left, words = ["p11.png"], "一次最多给模型看 12 张图片"
    elif why == "gone":
        (store.exports / "agent_attachments" / "p3.png").unlink()
        left, words = ["p3.png"], "已经打不开"
    else:
        history += before(store, "seen_by_another.png", shown={"id": "own", "model": "older"})
        left, words = ["seen_by_another.png"], "是给别的模型看的"
    started = client.post("/production/ai/agent/turn", json={"message": "and now", "history": history, "context": {"attachments": new}})
    assert started.status_code == 200, started.text
    turn = started.json()["turn"]
    for _ in range(200):
        if turn["status"] != "running":
            break
        time.sleep(0.02)
        turn = client.get(f"/production/agent-cli/turns/{turn['id']}").json()["turn"]
    assert turn["status"] == "completed", turn
    [note] = [row for row in turn["result"]["toolLogs"] if row["tool"] == "attachments"]
    assert not note["ok"] and words in note["summary"] and all(name in note["summary"] for name in left)
    assert "p0.png" not in note["summary"] and note["summary"] in [event["text"] for event in turn["events"]]
    text, pictures = everything("openai", sent[0])
    assert len(pictures) == agent_cli.MAX_ATTACHMENTS - (why == "gone")
    assert "not shown now: " + ", ".join(left) in text, "the model knows as well that it does not see them"
