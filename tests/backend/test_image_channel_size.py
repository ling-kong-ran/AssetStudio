"""The size a picture is asked for: set at the channel, asked for once, and said when something smaller comes back.

Nothing leaves this computer: the functions that send a request are replaced.
"""
import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_cli, ai_keys, component_sheets, concept_drafts, concept_guide, media, turnaround_draw, vfx_textures
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store

from _workflow_model3d_helpers import fake_sheet_png
from test_workflow_model3d_graph import _parts, _settled, _wait, concept, flow  # noqa: F401  (concept, flow: fixtures)


def picture(*size):
    out = io.BytesIO()
    Image.new("RGB", size, "#5080a0").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def provider(monkeypatch):
    """An image service that notes the size of every request. `refuses`: sizes it answers with an error; `draws`: the width
    and height of what it sends back; `makes`: that picture."""
    seen = SimpleNamespace(sizes=[], refuses=(), draws=None, status=400, makes=picture)

    def answer(size, made):
        seen.sizes.append(size)
        if size in seen.refuses:
            return seen.status, {}, "Invalid value: size is not supported by this model"
        return 200, made(seen.makes(*(seen.draws or map(int, size.split("x"))))), ""

    def post(url, body, headers, timeout=0):
        if "generationConfig" in body:
            tier = body["generationConfig"].get("imageConfig", {}).get("imageSize", "1K")
            side = {"1K": 1024, "2K": 2048, "4K": 4096}[tier]
            return answer(f"{side}x{side}", lambda data: {"candidates": [{"content": {"parts": [{"inlineData": {"data": data}}]}}]})
        return answer(body["size"], lambda data: {"data": [{"b64_json": data}]})

    class Client:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, headers, data, files):
            status, parsed, text = answer(data["size"], lambda made: {"data": [{"b64_json": made}]})
            return SimpleNamespace(status_code=status, text=text, json=lambda: parsed)

    monkeypatch.setattr(ai_keys, "_http_post_json", post)
    monkeypatch.setattr(ai_keys.httpx, "Client", Client)
    return seen


def channel(store, protocol="openai_image", **settings):
    ai_keys.configure_ai_provider(store, "own", enabled=True, api_key="sk-test", capability="image", protocol=protocol,
                                  base_url="https://images.example.invalid/v1", model="painter", name="Own", **settings)


def turn(store, monkeypatch):
    said = []
    ctx = media._Turn(store, "turn", "digest")
    monkeypatch.setattr(ctx, "log", said.append)
    return ctx, said


def test_the_setting_is_kept_with_the_channel_and_only_known_sizes_are_taken(store):
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as client:
        client.headers["Authorization"] = "Bearer tok"

        def save(**body):
            return client.post("/production/ai/keys", json={"providerId": "own", "capability": "image", "protocol": "openai_image",
                                                            "baseUrl": "https://images.example.invalid/v1", "apiKey": "sk-test",
                                                            "model": "painter", "enabled": True, **body})

        def saved():
            listed = client.get("/production/ai/keys").json()
            assert listed["imageSizes"] == ["1024x1024", "2048x2048", "4096x4096"]
            return next(p for p in listed["providers"] if p["id"] == "own")["imageSize"]

        assert save().status_code == 200 and saved() == ""
        assert media.preferred_image_size(ai_keys.get_active_image_config(store)) == "2048x2048", "the default of such a channel"
        assert save(imageSize="1024x1024").status_code == 200 and saved() == "1024x1024"
        assert media.preferred_image_size(ai_keys.get_active_image_config(store)) == "1024x1024"
        refused = save(imageSize="1000x1000", model="another")
        assert refused.status_code == 422
        assert all(size in refused.text for size in ("1000x1000", "1024x1024", "2048x2048", "4096x4096"))
        kept = next(p for p in client.get("/production/ai/keys").json()["providers"] if p["id"] == "own")
        assert (kept["imageSize"], kept["model"]) == ("1024x1024", "painter"), "a refused save changes nothing"
        assert save().status_code == 200 and saved() == "1024x1024", "a save that does not mention it keeps it"
        assert save(imageSize="").status_code == 200 and saved() == ""


@pytest.mark.parametrize("size", ["1024x1024", "4096x4096"])
def test_every_picture_is_asked_for_at_the_size_of_the_channel(store, provider, tmp_path, monkeypatch, size):
    provider.draws = (1024, 1024)
    channel(store, image_size=size)
    source = tmp_path / "concept.png"
    Image.new("RGB", (300, 300), "white").save(source)
    monkeypatch.setattr(concept_guide, "check", lambda *a, **k: {"ok": True, "findings": [], "vision": {"used": True}})
    ctx, _ = turn(store, monkeypatch)

    media.image(ctx, "a crate", (), "plain")
    media.image(ctx, "a crate", (source,), "with a reference")
    vfx_textures.generate_vfx_texture(store, prompt="a crack")
    turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", None, lambda asked, drawn: None, project="p")
    draft = concept_drafts.propose(store, description="a crate")
    concept_drafts.another(store, draft["id"])
    before = len(provider.sizes)
    component_sheets._redraw_via_channel(store, {"source": "channel_redraw", "model": "painter"}, source, tmp_path / "part.png",
                                         "one part", 1, isolate="the lid")
    assert before == 6 and len(provider.sizes) - before == 2, "a part taken out of the whole is drawn alone first, then as a sheet"
    assert set(provider.sizes) == {size}


@pytest.mark.parametrize("protocol", ["openai_image", "gemini_image"])
def test_a_size_the_provider_refuses_is_asked_for_once_and_the_retry_uses_the_new_setting(store, provider, monkeypatch, protocol):
    provider.refuses = ("2048x2048",)
    channel(store, protocol)
    ctx, said = turn(store, monkeypatch)
    with pytest.raises(Problem) as stopped:
        media.image(ctx, "a crate", (), "one")
    assert provider.sizes == ["2048x2048"], "no second request at another size"
    assert stopped.value.status == 400
    for part in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"):
        assert part in str(stopped.value)
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    drawn = media.image(ctx, "a crate", (), "one")
    assert provider.sizes == ["2048x2048", "1024x1024"] and not drawn["warning"] and not said
    with Image.open(drawn["path"]) as made:
        assert made.size == (1024, 1024)


def test_an_unattended_run_stops_at_the_sheet_and_asks_once_more_at_the_new_size(flow, store, provider):
    provider.refuses = ("2048x2048",)
    provider.makes = lambda side, _: base64.b64encode(fake_sheet_png([1, 1, 1], n=side)).decode()  # four views, one in each quarter
    channel(store)
    runtime, rid = flow(draw=None)
    stopped = _wait(runtime, rid, _settled)
    assert stopped["status"] == "failed" and not _parts(runtime, rid, "build"), "nothing is built without its sheet"
    sheets_ = _parts(runtime, rid, "sheet")
    assert {part["status"] for part in sheets_.values()} == {"failed"}
    for part in sheets_.values():
        assert all(text in part["error"] for text in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"))
    assert provider.sizes == ["2048x2048"] * 2, "one request for each of the two sheets"
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    runtime.recover(rid)
    done = _wait(runtime, rid, _settled)
    assert done["status"] == "completed", done["error"]
    assert provider.sizes == ["2048x2048"] * 2 + ["1024x1024"] * 2


def test_the_size_is_not_blamed_for_a_missing_login(store, provider, monkeypatch):
    provider.refuses, provider.status = ("2048x2048",), 401
    channel(store)
    with pytest.raises(Problem) as stopped:
        media.configured_image(store, "a crate")
    assert stopped.value.status == 401 and "2048" not in str(stopped.value)


def test_a_smaller_picture_than_asked_for_is_kept_and_said_once(store, provider, monkeypatch, tmp_path):
    provider.draws = (700, 700)
    channel(store)
    source = tmp_path / "concept.png"
    Image.new("RGB", (300, 300), "white").save(source)
    ctx, _ = turn(store, monkeypatch)
    notes = []
    page = SimpleNamespace(root_run_id="run", records=SimpleNamespace(doubts=lambda run: notes), doubt=notes.append)
    for _ in range(2):
        drawn = media.image(ctx, "a crate", (), "one")
        media.tell(page, "one", drawn["warning"], componentId="crate")
    said = [note["what"] for note in notes]
    assert len(provider.sizes) == 1 and said == [drawn["warning"]] and notes[0]["componentId"] == "crate"
    assert "700 × 700" in said[0] and "2048 × 2048" in said[0] and "AI 模型与密钥" in said[0]

    assert turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", None, lambda asked, drawn: None, project="p") == said[0]
    assert vfx_textures.generate_vfx_texture(store, prompt="a crack")["warning"] == said[0]
    found = concept_drafts.propose(store, description="a crate")["candidates"][0]["check"]
    assert not found["ok"] and found["findings"][0]["message"] == said[0]


def test_a_pattern_that_loses_nothing_is_not_reported(store, provider):
    """An effect uses its patterns at 1024: a provider that drew 1024 for 2048 delivered all of it."""
    provider.draws = (1024, 1024)
    channel(store)
    assert "warning" not in vfx_textures.generate_vfx_texture(store, prompt="a crack")


@pytest.mark.parametrize("drawn, enough", [((2048, 2048), True), ((2048, 1365), True), ((1152, 2048), True), ((2047, 2047), False)])
def test_another_aspect_ratio_at_the_asked_resolution_is_no_smaller_picture(store, provider, drawn, enough):
    provider.draws = drawn
    channel(store)
    assert ("warning" not in media.configured_image(store, "a crate")) == enough


def test_for_google_flow_only_the_model_is_named_since_it_has_no_size_to_set(store, monkeypatch, tmp_path):
    from core_daemon.flow_media import provider as flow

    made = tmp_path / "made.png"
    made.write_bytes(base64.b64decode(picture(1024, 1024)))
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: {"id": "google_flow", "protocol": "google_flow"})
    monkeypatch.setattr(flow, "image", lambda *a, **k: SimpleNamespace(path=made, details={"model": "m", "provider": "google_flow"}))
    said = media.configured_image(store, "a crate")["warning"]
    assert "Google Flow" in said and "1024 × 1024" in said and "2048 × 2048" in said and "模型" in said
    assert "图片尺寸" not in said


def test_a_part_drawn_from_a_smaller_close_up_says_so(store, monkeypatch, tmp_path):
    """The sheet of a part can be large and still be drawn from a close-up of the part that was not."""
    drawn = {"imageBytes": base64.b64decode(picture(64, 64))}
    answers = [{**drawn, "warning": "the close-up is smaller"}, drawn]
    monkeypatch.setattr(media, "configured_image", lambda *a, **k: answers.pop(0))
    assert component_sheets._redraw_via_channel(
        store, {"source": "channel_redraw", "model": "m"}, tmp_path / "whole.png", tmp_path / "part.png", "one part", 1,
        isolate="the lid") == "the close-up is smaller" and not answers


# ------------------------------------------------------------------------------------- an agent in a workshop asks for a picture
@pytest.fixture
def workshop(store, monkeypatch, tmp_path):
    """`workshop(turn, *prompts)`: an agent that asks for these pictures in one turn. A prompt in a tuple is for the texture
    of an effect. Returns the answers to the agent and the error the person reads, if the turn failed."""
    server = create_compact_mcp(store)

    def run(turn, *prompts):
        answers = []

        def agent(*_, **__):
            token = MCP_CLIENT_INFO.set({"scope": "vfx", "turnId": turn["id"], "isRemote": False})
            try:
                for prompt in prompts:
                    answer = asyncio.run(
                        server.call_tool("vfx", {"action": "generate_texture", "prompt": prompt[0]}) if isinstance(prompt, tuple)
                        else server.call_tool("studio_media", {"kind": "image", "prompt": prompt}))
                    answers.append(json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text))
            finally:
                MCP_CLIENT_INFO.reset(token)
            return {"cli": "codex", "label": "Codex", "reply": "", "toolLogs": []}

        monkeypatch.setattr(agent_cli, "run_mcp_turn", agent)
        try:
            agent_cli.workshop_turn(store, prompt="draw", turn_id=turn["id"], scope="vfx", context={}, attachments=None,
                                    cancel_event=threading.Event(), work_dir=tmp_path)
        except Problem as failed:
            return answers, str(failed)
        return answers, None

    started = []

    def new_turn():
        started.append(agent_cli.create_live_turn("draw", store=store, scope="vfx", cli="codex")[0])
        return started[-1]

    yield SimpleNamespace(run=run, turn=new_turn, said=lambda turn: [
        event["text"] for event in agent_cli.get_live_turn(turn["id"])["events"] if event["kind"] == "status"])
    for turn in started:
        agent_cli.cancel_live_turn(turn["id"])


def test_a_smaller_picture_is_told_to_the_agent_and_in_the_workshop(store, provider, workshop):
    provider.draws = (700, 700)
    channel(store)
    turn = workshop.turn()
    (answer,), failed = workshop.run(turn, "a crate")
    assert failed is None and "700 × 700" in answer["data"]["warning"]
    assert workshop.said(turn) == [answer["data"]["warning"]]


def test_a_person_reads_the_whole_reason_of_a_refused_size_and_the_same_turn_can_go_on(store, provider, workshop):
    provider.refuses = ("2048x2048",)
    channel(store)
    turn = workshop.turn()
    (answer,), failed = workshop.run(turn, "a crate")
    assert failed == answer["error"]["message"] and failed.endswith("size is not supported by this model"), "nothing was made"
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    (answer,), failed = workshop.run(turn, "a crate")
    assert answer["ok"] and failed is None and provider.sizes == ["2048x2048", "1024x1024"]


def test_when_it_is_unknown_whether_a_picture_was_made_only_a_new_message_draws_it_again(store, monkeypatch, workshop):
    """The answer of a tool of another MCP server says that it failed, not what it did before that."""
    sizes = []

    async def tool(endpoint, key, action, *, size, **_):
        sizes.append(size)
        if size == "2048x2048":
            ai_keys._extract_mcp_image(SimpleNamespace(isError=True, content=[SimpleNamespace(
                type="text", text=f"size {size} not allowed, use 1024x1024")]))
        return "draw", {"imageBase64": picture(1024, 1024)}

    monkeypatch.setattr(ai_keys, "_mcp_image_session_call", tool)
    channel(store, "mcp_image")
    turn = workshop.turn()
    (answer,), failed = workshop.run(turn, "a crate")
    assert failed == answer["error"]["message"]
    assert "size 2048x2048 not allowed, use 1024x1024" in failed and "可能已经画出并计费" in failed and failed.count("发一条新消息") == 1
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    _, failed = workshop.run(turn, "a crate")
    assert "可能已经画出并计费" in failed and "发一条新消息" in failed and sizes == ["2048x2048"], "this turn does not pay twice"
    (answer,), failed = workshop.run(workshop.turn(), "a crate")
    assert answer["ok"] and failed is None and sizes == ["2048x2048", "1024x1024"]


@pytest.fixture
def painter(monkeypatch):
    """The picture tool of another MCP server. Notes what it is asked for; `fails`: it draws and then answers with an error;
    `address`: it answers with that instead of the picture."""
    seen = SimpleNamespace(prompts=[], fails=True, address=None)

    async def tool(endpoint, key, action, *, prompt, size, **_):
        seen.prompts.append(prompt)
        if seen.fails:
            ai_keys._extract_mcp_image(SimpleNamespace(isError=True, content=[SimpleNamespace(
                type="text", text="cut off after drawing")]))
        return "draw", {"address": seen.address} if seen.address else {"imageBase64": picture(2048, 2048)}

    monkeypatch.setattr(ai_keys, "_mcp_image_session_call", tool)
    return seen


def refused(answer):
    said = answer["error"]["message"]
    return "cut off after drawing" in said and "可能已经画出并计费" in said and said.count("发一条新消息") == 1


@pytest.mark.parametrize("asks", [
    ("a crate", "a wooden crate"), ("a crate", ("a crack",)), (("a crack",), "a crate"), (("a crack",), ("a long crack",))])
def test_after_a_picture_that_may_have_been_drawn_the_turn_draws_no_other_in_any_words_or_tool(store, painter, workshop, asks):
    channel(store, "mcp_image")
    turn = workshop.turn()
    answers, _ = workshop.run(turn, *asks)
    assert len(painter.prompts) == 1 and all(refused(answer) for answer in answers), answers
    painter.fails = False
    agent_cli._LIVE_TURNS[turn["id"]]["retryCount"] = 1
    answers, _ = workshop.run(turn, *asks, "something else")
    assert len(painter.prompts) == 1 and all(refused(answer) for answer in answers), "going on with the turn is no new message"
    answers, failed = workshop.run(workshop.turn(), *asks)
    assert failed is None and all(answer["ok"] for answer in answers) and len(painter.prompts) == 3, "a new message is"


@pytest.mark.parametrize("first, other", [("a crate", ("a crack",)), (("a crack",), "a crate"), ("a crate", "a wooden crate")])
@pytest.mark.parametrize("found", [True, False])
def test_a_picture_that_only_has_to_be_downloaded_is_fetched_by_the_same_turn(store, painter, workshop, monkeypatch, first, other, found):
    """The same request brings it. Any other one still draws nothing, and says why."""
    host = ["PICTURE_WAITING"] * 2 + ([None] if found else ["PICTURE_LOST"])

    def fetch(address):
        assert address == "https://pictures.example.invalid/1.png"
        if code := host.pop(0):
            raise Problem(502, "no route", code=code)
        return base64.b64decode(picture(2048, 2048))

    monkeypatch.setattr(ai_keys, "fetch_picture", fetch)
    painter.fails, painter.address = False, "https://pictures.example.invalid/1.png"
    channel(store, "mcp_image")
    turn = workshop.turn()
    (waits, blocked, again), _ = workshop.run(turn, first, other, first)
    for answer in (waits, blocked, again):
        assert "不会再次计费" in answer["error"]["message"] and "发一条新消息" not in answer["error"]["message"]
    (here,), _ = workshop.run(turn, first)
    painter.address = None
    (after,), _ = workshop.run(turn, other)
    assert here["ok"] == after["ok"] == found and len(painter.prompts) == (2 if found else 1), (here, after)
    if not found:
        assert all("取不回来了" in answer["error"]["message"] and "发一条新消息" in answer["error"]["message"] for answer in (here, after))


def test_a_picture_that_waits_is_fetched_after_a_change_of_channel_too(store, painter, workshop, monkeypatch):
    from core_daemon.flow_media import codex, config
    from core_daemon.workflow.records import Records

    host = [Problem(502, "no route", code="PICTURE_WAITING"), Problem(502, "no route", code="PICTURE_WAITING")]
    monkeypatch.setattr(ai_keys, "fetch_picture", lambda address: (_ for _ in ()).throw(host.pop(0)))
    monkeypatch.setattr(codex, "picture", lambda *_: pytest.fail("the turn may not draw again"))
    painter.fails, painter.address = False, "https://pictures.example.invalid/1.png"
    channel(store, "mcp_image")
    turn = workshop.turn()
    (waits,), _ = workshop.run(turn, "a crate")
    assert "不会再次计费" in waits["error"]["message"]
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="agent").model_dump())
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda *_, **__: ("codex", "codex"))
    (gone,), _ = workshop.run(turn, "a crate")
    assert not host and "取不回来了" in gone["error"]["message"] and "发一条新消息" in gone["error"]["message"]


def test_a_change_of_channel_does_not_open_the_turn_again(store, painter, workshop, monkeypatch):
    from core_daemon.flow_media import codex, config
    from core_daemon.workflow.records import Records

    drawn = []
    monkeypatch.setattr(codex, "picture", lambda ctx, prompt, refs, task: drawn.append(prompt))
    channel(store, "mcp_image")
    turn = workshop.turn()
    workshop.run(turn, "a crate")
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="agent").model_dump())
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda *_, **__: ("codex", "codex"))
    assert media.image_route(store, cli="codex") == "codex_image"
    answers, _ = workshop.run(turn, "a crate", "a wooden crate")
    assert not drawn and len(painter.prompts) == 1 and all(refused(answer) for answer in answers), answers


def test_a_picture_cut_off_with_the_app_is_not_ordered_again_in_other_words(store, painter, workshop, monkeypatch):
    channel(store, "mcp_image")
    turn = workshop.turn()

    class Killed(BaseException):
        pass

    async def tool(*_, **__):
        painter.prompts.append("cut off")
        raise Killed

    with monkeypatch.context() as dying, pytest.raises(Killed):
        dying.setattr(ai_keys, "_mcp_image_session_call", tool)
        media.workshop(store, {"scope": "vfx", "turnId": turn["id"]}, "image", "a crate")
    agent_cli._LIVE_TURNS[turn["id"]]["retryCount"] = 1
    painter.fails = False
    answers, _ = workshop.run(turn, "a wooden crate", ("a crack",))
    assert painter.prompts == ["cut off"] and all("可能已经画出并计费" in answer["error"]["message"] for answer in answers), answers


def test_a_connection_that_ends_without_a_reason_is_told_in_words(store, painter, workshop, monkeypatch):
    async def tool(*_, **__):
        raise TimeoutError

    monkeypatch.setattr(ai_keys, "_mcp_image_session_call", tool)
    channel(store, "mcp_image")
    answers, _ = workshop.run(workshop.turn(), "a crate", "a wooden crate")
    assert all(answer["error"]["message"].startswith("任务已中断\n图片可能") for answer in answers), answers


def test_a_picture_that_was_certainly_not_drawn_leaves_the_turn_open(store, provider, workshop):
    """And one that was drawn does as well: a turn may ask for many."""
    provider.refuses = ("2048x2048",)
    channel(store)
    turn = workshop.turn()
    answers, _ = workshop.run(turn, "a crate", "a wooden crate", ("a crack",))
    assert len(provider.sizes) == 3 and not any("计费" in answer["error"]["message"] for answer in answers)
    provider.refuses = ()
    answers, failed = workshop.run(turn, ("a crack",), "a wooden crate", ("a long crack",), "a barrel", "a crate")
    assert failed is None and all(answer["ok"] for answer in answers) and len(provider.sizes) == 8


@pytest.mark.parametrize("submitted", [True, False])
def test_with_google_flow_the_turn_stays_open_only_if_nothing_was_submitted(store, monkeypatch, workshop, submitted):
    from core_daemon.flow_media import config, provider as flow
    from core_daemon.workflow.records import Records

    Records(store).put_setting(config.KEY, config.Preferences().model_dump())
    Records(store).put_setting(config.KEY + ".connected", True)
    asked = []

    def execute(receipt):
        asked.append(receipt.req.prompt)
        if submitted:
            receipt.set(intent=1)
        raise flow.FlowError("outcome_unknown" if submitted else "layout_unknown")

    monkeypatch.setattr(flow.Receipt, "execute", execute)
    for first in ("a crate", ("a crack",)):
        turn = workshop.turn()
        asked.clear()
        answers, _ = workshop.run(turn, first, "a wooden crate", ("a long crack",))
        assert len(asked) == (1 if submitted else 3), answers
        assert all(("可能已经画出并计费" in answer["error"]["message"]) == submitted for answer in answers[1:]), answers


def test_a_picture_of_the_asked_size_is_no_reason_for_a_warning(store, provider):
    channel(store)
    assert "warning" not in media.configured_image(store, "a crate")
