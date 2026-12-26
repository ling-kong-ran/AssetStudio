"""Files attached to a request: every one of them reaches the agent, or the request is refused before anything is sent."""
import base64
import io
import json
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ai_stand_ins import in_place_of_the_network
import short_film
from limits_fixture import changed
from other_programs import installed
from core_daemon import agent_files, ai, live_turns, studio_agent
from core_daemon.ai import channels
from core_daemon.ai.agent import Reply
from core_daemon.api import create_app
from core_daemon.const import const
from core_daemon.store import Problem, Store
from core_daemon.workflow import api as workflow_api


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
        channels.configure_ai_provider(store, "own", api_key="sk-test", enabled=True, set_active=True, capability="dialogue",
                                      protocol=protocol, base_url="https://llm.example.invalid", model="talker", name="Own")
        answers = list(replies)

        def answer(request):
            sent.append(json.loads(request.content))
            said = answers.pop(0)
            return said if isinstance(said, httpx.Response) else httpx.Response(200, json=said)

        in_place_of_the_network(monkeypatch, answer)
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
        "name": "start_model_task", "arguments": json.dumps({"prompt": "a box", "attachments": [picture["path"]]})}}]}}]}
    model("openai", call, DONE["openai"])
    asked = []
    monkeypatch.setattr(studio_agent, "_exec_tool", lambda store, name, args, *rest: (asked.append((name, args)), {"ok": True})[1])
    studio_agent.run_studio_agent(store, message="build it", context={"attachments": [picture]})
    assert asked == [("start_model_task", {"prompt": "a box", "attachments": [picture["path"]]})]


def test_the_provider_says_that_its_model_takes_no_pictures(store, model):
    model("openai", httpx.Response(400, text="this model does not support image input"))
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
    said = client.post("/production/ai/agent/turn", json={"message": "build this", "context": {"attachments": files}})
    assert said.status_code == 422, said.text
    assert "notes.txt" in said.text and "hull.glb" in said.text and "box.png" not in said.text
    assert not sent and not live_turns.list_turns(store, scope="all")


@pytest.mark.parametrize("wrong", ["gone", "outside"])
def test_a_missing_attachment_is_named_and_nothing_is_sent(store, model, client, tmp_path, wrong):
    sent = model("openai", DONE["openai"])
    outside = tmp_path / "secret.png"
    Image.new("RGB", (9, 9)).save(outside)
    path = store.exports / "agent_attachments" / "lost.png" if wrong == "gone" else outside
    files = [staged(store, "box.png"), {"name": "my sketch", "path": str(path), "kind": "image"}]
    said = client.post("/production/ai/agent/turn", json={"message": "build this", "context": {"attachments": files}})
    assert said.status_code == 422 and "my sketch" in said.text and "box.png" not in said.text
    for given in (files, [{"name": "no path"}], "box.png"):
        with pytest.raises(Problem) as refused:
            agent_files.attachment_lines(store, given, tmp_path)
        assert refused.value.status == 422
    assert not sent and agent_files.attachment_lines(store, None, tmp_path) == []


def test_an_agent_program_finds_the_pictures_and_the_moments_of_a_video_in_its_folder(store, tmp_path):
    film = short_film.write(store.exports / "agent_attachments" / "jump.mp4")
    files = [staged(store, "box.png"), {"name": "jump.mp4", "path": str(film), "kind": "video"}, staged(store, "notes.txt", b"height 3 m")]
    folder = tmp_path / "session"
    folder.mkdir()
    (folder / "own.png").write_bytes(b"what the session drew")
    [lines] = agent_files.attachment_lines(store, files, folder)
    there = {path.name: path for path in folder.iterdir()}
    moments = sorted(name for name in there if name.startswith("attachment_2_"))
    assert set(there) == {"own.png", "attachment_1.png", *moments} and len(moments) > 3
    assert "attachment_2_0.00s.png" in moments and all(str(there[name]) in lines for name in ("attachment_1.png", *moments))
    assert all(row["path"] in lines for row in files), "a tool still takes the file itself"
    assert Image.open(there["attachment_1.png"]).size == (64, 48) == Image.open(there[moments[0]]).size
    first, last = (np.asarray(Image.open(there[name]).convert("L"), float).mean(0).argmax() for name in (moments[0], moments[-1]))
    assert first < 10 < 40 < last, "the moments are those their names say"
    # The next message of the same conversation has other files.
    agent_files.attachment_lines(store, files[2:], folder)
    assert [path.name for path in folder.iterdir()] == ["own.png"]


@pytest.mark.parametrize("protocol", DONE)
def test_a_model_behind_an_api_key_is_shown_the_moments_of_a_video(store, model, protocol):
    sent = model(protocol, DONE[protocol], DONE[protocol])
    film = {"name": "jump.mp4", "path": str(short_film.write(store.exports / "agent_attachments" / "jump.mp4")), "kind": "video"}
    studio_agent.run_studio_agent(store, message="what happens here", context={"attachments": [film]})
    texts, pictures = seen(protocol, sent[0])
    assert len(pictures) > 3 and f"{film['path']} (a video, shown as {len(pictures)} pictures, at 0.00, " in texts[0]
    # A later message shows it again, whole or not at all.
    history = [{"role": "user", "content": "what happens here", "attachments": [film], "shownTo": SHOWN}, {"role": "assistant", "content": "a jump"}]
    asked = studio_agent.run_studio_agent(store, message="and then", history=history)
    again = len(everything(protocol, sent[1])[1])
    left = [note["summary"] for note in asked["toolLogs"]]
    assert again == len(pictures) and not left if len(pictures) <= const("told.chat_pictures") else not again and "jump.mp4" in left[0]


@pytest.mark.parametrize("tool, workflow", [("start_sound_task", "sfx.standard"), ("start_model_task", "model_3d.standard")])
def test_what_is_ordered_in_the_chat_gets_the_files_it_belongs_to(store, model, monkeypatch, tmp_path, tool, workflow):
    ordered = []
    monkeypatch.setattr(workflow_api, "services", lambda _s: SimpleNamespace(runtime=SimpleNamespace(
        start=lambda kind, given, title: ordered.append((kind, given)) or {"run_id": "r"})))
    film = {"name": "jump.mp4", "path": str(short_film.write(store.exports / "agent_attachments" / "jump.mp4")), "kind": "video"}
    call = lambda paths: {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [{"id": "c", "function": {  # noqa: E731
        "name": tool, "arguments": json.dumps({"prompt": "the landing", "attachments": paths})}}]}}]}
    secret = tmp_path / "secret.png"
    Image.new("RGB", (9, 9)).save(secret)
    orders = ([film["path"]], [], [str(secret)])
    model("openai", *(said for paths in orders for said in (call(paths), DONE["openai"])))
    for _ in orders:
        answer = studio_agent.run_studio_agent(store, message="this one, please", context={"attachments": [film]})
    (kind, given), (_, bare) = ordered
    [sent] = given["attachments"]
    assert kind == workflow and sent["kind"] == "video" and sent["name"].endswith("jump.mp4")
    assert open(sent["path"], "rb").read() == open(film["path"], "rb").read() and "attachments" not in bare
    assert not answer["toolLogs"][-1]["ok"], "a file from elsewhere is refused"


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


def test_how_many_earlier_pictures_go_along_follows_the_settings(store, model, tmp_path):
    sent = model("openai", DONE["openai"])
    history = before(store, *(f"p{i}.png" for i in range(4)))
    with changed(tmp_path, told__chat_pictures=2):
        studio_agent.run_studio_agent(store, message="and now", history=history, context={"attachments": []})
    assert len(everything("openai", sent[0])[1]) == 2


@pytest.mark.parametrize("why", ["many", "gone", "other model"])
def test_the_turn_names_the_earlier_files_that_are_not_shown_again(store, model, client, why):
    sent = model("openai", DONE["openai"])
    history = before(store, *(f"p{i}.png" for i in range(const("told.chat_pictures"))))
    new = []
    if why == "many":
        new = [staged(store, "new.png")]
        left, words = ["p11.png"], "之前的图片最多带上 12 张"
    elif why == "gone":
        (store.exports / "agent_attachments" / "p3.png").unlink()
        left, words = ["p3.png"], "打不开，这一轮没有发送"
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
    assert len(pictures) == const("told.chat_pictures") - (why == "gone")
    assert "not shown now: " + ", ".join(left) in text, "the model knows as well that it does not see them"


@pytest.mark.parametrize("protocol", DONE)
def test_a_picture_of_a_message_that_got_no_answer_is_shown_with_the_next_one(store, model, protocol):
    """The provider was too busy, or the person pressed Stop, and then asks again in other words."""
    sent = model(protocol, DONE[protocol])
    history = before(store, "box.png", content="build what this shows", shown=None)
    answer = studio_agent.run_studio_agent(store, message="try again, but in blue", history=history)
    text, pictures = everything(protocol, sent[0])
    assert pictures == [(20, 10)] and "box.png: " in text and answer["toolLogs"] == []


def test_a_file_the_model_cannot_open_from_a_stopped_message_of_a_local_agent_is_named(store, model):
    sent = model("openai", DONE["openai"])
    history = [{"role": "user", "content": "x", "attachments": [staged(store, "notes.txt", b"3 m"), staged(store, "box.png")]}]
    [note] = studio_agent.run_studio_agent(store, message="again", history=history)["toolLogs"]
    assert "notes.txt 打不开" in note["summary"] and "box.png" not in note["summary"]
    text, pictures = everything("openai", sent[0])
    assert pictures == [(64, 48)] and "not shown now: notes.txt" in text


@pytest.mark.parametrize("status, shown, told", [(400, None, True), (404, None, True), (429, None, False), (400, SHOWN, False)])
def test_a_model_that_refuses_an_earlier_picture_leaves_a_way_on(store, model, status, shown, told):
    """A model that reads no pictures refuses every later message as well, and nobody sees that the picture goes along."""
    model("openai", httpx.Response(status, text="no image input"))
    with pytest.raises(Problem) as refused:
        studio_agent.run_studio_agent(store, message="it is red", history=before(store, "box.png", shown=shown))
    said = str(refused.value)
    assert f"HTTP {status}：no image input" in said and ("box.png" in said and "清空对话" in said) == told


def test_a_local_agent_sees_the_video_of_an_earlier_message(store, monkeypatch, tmp_path):
    asked = []
    installed(monkeypatch, "codex")
    monkeypatch.setattr(ai, "run_agent", lambda _ctx, instruction, **_: asked.append(instruction(tmp_path)) or Reply(
        "ok", ai.Helper("program", "codex", "Codex"), []))
    film = short_film.write(store.exports / "agent_attachments" / "jump.mp4")
    said = before(store, "box.png", content="like these", shown=None)
    said[0]["attachments"].append({"name": "jump.mp4", "path": str(film), "kind": "video"})
    studio_agent.run_studio_agent(store, message="now higher", history=said, context={"attachments": [staged(store, "new.png")]})
    there = {path.name: path for path in tmp_path.glob("*.png")}
    moments = sorted(name for name in there if name.startswith("earlier_"))
    assert set(there) == {"attachment_1.png", *moments} and len(moments) > 3
    assert str(film) in asked[0] and all(asked[0].count(str(there[name])) == 1 for name in there)


def test_a_local_agent_is_given_the_files_of_earlier_messages_and_the_lost_ones_are_named(store, monkeypatch, tmp_path):
    asked = []
    installed(monkeypatch, "codex")
    monkeypatch.setattr(ai, "run_agent", lambda _ctx, instruction, **_: asked.append(instruction(tmp_path)) or Reply(
        "ok", ai.Helper("program", "codex", "Codex"), [{"tool": "x", "ok": True, "summary": ""}]))
    stopped = before(store, "hull.glb", "lost.png", content="import these", shown=None)
    (store.exports / "agent_attachments" / "lost.png").unlink()
    new = staged(store, "new.png")
    answer = studio_agent.run_studio_agent(store, message="try again", history=stopped, context={"attachments": [new]})
    hull = stopped[0]["attachments"][0]["path"]
    assert asked[0].count(hull) == 1 and asked[0].count(new["path"]) == 1 and "import these" in asked[0]
    assert "not shown now: lost.png" in asked[0]
    note, tool = answer["toolLogs"]
    assert "lost.png 打不开" in note["summary"] and "hull.glb" not in note["summary"] and not note["ok"] and tool["tool"] == "x"
