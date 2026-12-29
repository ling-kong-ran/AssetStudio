"""The size a picture is asked for: set at the channel, asked for once, and said when something smaller comes back.

Nothing leaves this computer: the functions that send a request are replaced.
"""
import asyncio
import base64
import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import (
    ai, component_sheets, concept_drafts, concept_guide, live_turns, media, turnaround_draw, vfx_textures,
)
from core_daemon.ai import agent as sessions, channels, image_channels, net, pictures, programs
from core_daemon.ai.agent import Said
from core_daemon.ai.work import Helper, Outside
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.pictures import warn

from _workflow_model3d_helpers import answered, fake_sheet_png
from image_channel import drawn, one, step
from test_workflow_model3d_graph import _parts, _until, concept, flow, offline, runtime  # noqa: F401  (fixtures, from concept on)


NOTHING = {"calls": 0, "seconds": 0, "totalCalls": 0, "totalSeconds": 0}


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
            return net.Reply(seen.status, b"Invalid value: size is not supported by this model")
        return net.Reply(200, json.dumps(made(seen.makes(*(seen.draws or map(int, size.split("x")))))).encode())

    def send(ctx, method, address, *, body=None, form=None, **_):
        if "generationConfig" in (body or ()):
            tier = body["generationConfig"].get("imageConfig", {}).get("imageSize", "1K")
            side = {"1K": 1024, "2K": 2048, "4K": 4096}[tier]
            return answer(f"{side}x{side}", lambda data: {"candidates": [{"content": {"parts": [{"inlineData": {"data": data}}]}}]})
        return answer((form or body)["size"], lambda data: {"data": [{"b64_json": data}]})

    monkeypatch.setattr(net, "send", send)
    return seen


def channel(store, protocol="openai_image", **settings):
    channels.configure_ai_provider(store, "own", enabled=True, api_key="sk-test", capability="image", protocol=protocol,
                                  base_url="https://images.example.invalid/v1", model="painter", name="Own", **settings)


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
        assert (channels.get_active_image_config(store)["imageSize"], pictures.SIZE) == ("", "2048x2048"), "the default of such a channel"
        assert save(imageSize="1024x1024").status_code == 200 and saved() == "1024x1024"
        assert channels.get_active_image_config(store)["imageSize"] == "1024x1024"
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
    ctx = step(store)

    ai.draw(ctx, "a crate", task="plain")
    ai.draw(ctx, "a crate", task="with a reference", references=(source,))
    vfx_textures.generate_vfx_texture(store, prompt="a crack")
    turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", task="job")
    draft = concept_drafts.propose(store, description="a crate")
    concept_drafts.another(store, draft["id"])
    before = len(provider.sizes)
    component_sheets._redraw(store, source, tmp_path / "part.png", "one part", task="part", usage=dict(NOTHING), isolate="the lid")
    assert before == 6 and len(provider.sizes) - before == 2, "a part taken out of the whole is drawn alone first, then as a sheet"
    assert set(provider.sizes) == {size}


@pytest.mark.parametrize("protocol", ["openai_image", "gemini_image"])
def test_a_size_the_provider_refuses_is_asked_for_once_and_the_retry_uses_the_new_setting(store, provider, monkeypatch, protocol):
    provider.refuses = ("2048x2048",)
    channel(store, protocol)
    said = []
    ctx = step(store, said.append)
    with pytest.raises(Problem) as stopped:
        ai.draw(ctx, "a crate", task="one")
    assert provider.sizes == ["2048x2048"], "no second request at another size"
    assert stopped.value.status == 400
    for part in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"):
        assert part in str(stopped.value)
    channels.configure_ai_provider(store, "own", image_size="1024x1024")
    drawn = ai.draw(ctx, "a crate", task="one")
    assert provider.sizes == ["2048x2048", "1024x1024"] and not drawn.warning and not said
    with Image.open(drawn.path) as made:
        assert made.size == (1024, 1024)


def test_an_unattended_run_stops_at_the_sheet_and_asks_once_more_at_the_new_size(flow, store, provider, monkeypatch):
    provider.refuses = ("2048x2048",)
    provider.makes = lambda side, _: base64.b64encode(fake_sheet_png([1, 1, 1], n=side)).decode()  # four views, one in each quarter
    channel(store)
    runtime, rid = flow(draw=None)
    _until(runtime, rid, "failed")
    assert not _parts(runtime, rid, "build"), "nothing is built without its sheet"
    sheets_ = _parts(runtime, rid, "sheet")
    assert {part["status"] for part in sheets_.values()} == {"failed"}
    for part in sheets_.values():
        assert all(text in part["error"] for text in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"))
    assert provider.sizes == ["2048x2048"] * 2, "one request for each of the two sheets"
    channels.configure_ai_provider(store, "own", image_size="1024x1024")
    # Recovery asks the designer which drawing method to use. Keep the image channel for this test.
    def choose_again(ctx, question, check, **options):
        assert "drawingMethod" in question and "2048" in question
        return answered(check({"drawingMethod": "picture"}))

    monkeypatch.setattr(ai, "ask", choose_again)
    runtime.recover(rid)
    _until(runtime, rid, "completed")
    assert provider.sizes == ["2048x2048"] * 2 + ["1024x1024"] * 2


def test_the_size_is_not_blamed_for_a_missing_login(store, provider, monkeypatch):
    provider.refuses, provider.status = ("2048x2048",), 401
    channel(store)
    with pytest.raises(Problem) as stopped:
        one(store)
    assert stopped.value.status == 401 and "2048" not in str(stopped.value)


def test_a_smaller_picture_than_asked_for_is_kept_and_said_once(store, provider, monkeypatch, tmp_path):
    provider.draws = (700, 700)
    channel(store)
    source = tmp_path / "concept.png"
    Image.new("RGB", (300, 300), "white").save(source)
    ctx = step(store)
    notes = []
    page = SimpleNamespace(root_run_id="run", records=SimpleNamespace(doubts=lambda run: notes), doubt=notes.append)
    for _ in range(2):
        drawn = ai.draw(ctx, "a crate", task="one")
        warn(page, "one", drawn.warning, componentId="crate")
    said = [note["what"] for note in notes]
    assert len(provider.sizes) == 1 and said == [drawn.warning] and notes[0]["componentId"] == "crate"
    assert "700 × 700" in said[0] and "2048 × 2048" in said[0] and "AI 模型与密钥" in said[0]

    assert turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", task="job").warning == said[0]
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
    assert (one(store).warning is None) == enough


def test_for_google_flow_only_the_model_is_named_since_it_has_no_size_to_set(store, monkeypatch, tmp_path):
    from core_daemon.ai.flow import provider as flow

    made = tmp_path / "made.png"
    made.write_bytes(base64.b64decode(picture(1024, 1024)))
    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *_: {
        "id": "google_flow", "name": "Google Flow", "protocol": "google_flow", "model": "auto"})
    monkeypatch.setattr(flow, "image", lambda *a, **k: SimpleNamespace(path=made, details={"model": "m", "provider": "google_flow"}))
    said = one(store).warning
    assert "Google Flow" in said and "1024 × 1024" in said and "2048 × 2048" in said and "模型" in said
    assert "图片尺寸" not in said


def test_a_part_drawn_from_a_smaller_close_up_says_so(store, monkeypatch, tmp_path):
    """The sheet of a part can be large and still be drawn from a close-up of the part that was not."""
    channel(store)
    for name in ("whole", "drawn"):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{name}.png")
    answers = [drawn(tmp_path / "drawn.png", warning="the close-up is smaller"), drawn(tmp_path / "drawn.png")]
    monkeypatch.setattr(ai, "draw", lambda *a, **k: answers.pop(0))
    sheet = component_sheets._redraw(store, tmp_path / "whole.png", tmp_path / "part.png", "one part", task="part", usage=dict(NOTHING), isolate="the lid")
    assert sheet.warning == "the close-up is smaller" and not answers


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
            return Said("", Helper("program", "codex", "Codex"), [], None, "")

        monkeypatch.setattr(sessions, "run_session", agent)
        try:
            ai.run_agent(ai.Outside(store), "draw", scope="vfx", native_skills=False, folder=tmp_path, turn=turn["id"])
        except Problem as failed:
            return answers, str(failed)
        return answers, None

    started = []

    def new_turn():
        started.append(live_turns.create("draw", store=store, scope="vfx", cli="codex")[0])
        return started[-1]

    yield SimpleNamespace(run=run, turn=new_turn, said=lambda turn: [
        event["text"] for event in live_turns.get(turn["id"])["events"] if event["kind"] == "status"])
    for turn in started:
        live_turns.cancel(turn["id"])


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
    channels.configure_ai_provider(store, "own", image_size="1024x1024")
    (answer,), failed = workshop.run(turn, "a crate")
    assert answer["ok"] and failed is None and provider.sizes == ["2048x2048", "1024x1024"]


@pytest.fixture
def painter(monkeypatch):
    """The picture tool of another MCP server. Notes what it is asked for; `fails`: how it ends without a picture."""
    seen = SimpleNamespace(prompts=[], fails="cut off after drawing")

    async def list_tools():
        fields = {"prompt": {"type": "string"}, "size": {"type": "string", "default": "1024x1024"}}
        return SimpleNamespace(tools=[SimpleNamespace(name="painter", inputSchema={"properties": fields, "required": ["prompt"]})])

    async def call_tool(_name, arguments):
        seen.prompts.append(arguments["prompt"])
        if isinstance(seen.fails, BaseException):
            raise seen.fails
        block = SimpleNamespace(type="text", text=seen.fails) if seen.fails else SimpleNamespace(type="image", data=picture(2048, 2048))
        return SimpleNamespace(isError=bool(seen.fails), content=[block], structuredContent=None)

    session = SimpleNamespace(list_tools=list_tools, call_tool=call_tool)
    monkeypatch.setattr(image_channels, "_with_server", lambda ctx, address, key, work, seconds: asyncio.run(work(session)))
    return seen


@pytest.mark.parametrize("asks", [
    ("a crate", "a crate"), ("a crate", "a wooden crate"), ("a crate", ("a crack",)), (("a crack",), "a crate"), (("a crack",), ("a crack",))])
def test_after_a_picture_without_an_answer_the_same_turn_may_ask_again(store, painter, workshop, asks):
    channel(store, "mcp_image")
    turn = workshop.turn()
    answers, failed = workshop.run(turn, *asks)
    assert len(painter.prompts) == 2 and all("cut off after drawing" in answer["error"]["message"] for answer in answers), answers
    assert failed is None or failed == answers[-1]["error"]["message"], "the person reads the reason as it is"
    painter.fails = None
    answers, failed = workshop.run(turn, *asks)
    assert failed is None and all(answer["ok"] for answer in answers)


def test_after_a_change_of_channel_the_same_turn_draws_with_the_new_one(store, painter, workshop, monkeypatch, agent_draws):
    from core_daemon.ai import agent_pictures
    from core_daemon.ai.flow import config
    from core_daemon.workflow.records import Records

    asked = []
    monkeypatch.setattr(agent_pictures, "picture", lambda ctx, by, prompt, references: asked.append(by.id) or base64.b64decode(picture(64, 64)))
    channel(store, "mcp_image")
    turn = workshop.turn()
    workshop.run(turn, "a crate")
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="agent").model_dump())
    monkeypatch.setattr(programs, "resolve_cli", lambda *_, **__: ("codex", "codex"))
    assert ai.who(Outside(store, program="codex")).draws.kind == "program"
    (answer,), failed = workshop.run(turn, "a crate")
    assert failed is None and answer["data"]["provider"] == "Codex CLI" and len(painter.prompts) == 1 and asked == ["codex"]


def test_a_picture_cut_off_with_the_app_is_asked_for_again(store, painter, workshop):
    channel(store, "mcp_image")
    turn = workshop.turn()

    class Killed(BaseException):
        pass

    painter.fails = Killed()
    with pytest.raises(Killed):
        media.workshop(store, {"scope": "vfx", "turnId": turn["id"]}, "image", "a crate")
    painter.fails = None
    (answer,), failed = workshop.run(turn, "a crate")
    assert answer["ok"] and failed is None and len(painter.prompts) == 2


@pytest.mark.parametrize("ended, told", [(ConnectionResetError(), "ConnectionResetError"), (TimeoutError(), "300 秒")])
def test_a_connection_that_ends_without_a_reason_is_told_in_words(store, painter, workshop, ended, told):
    painter.fails = ended
    channel(store, "mcp_image")
    (answer,), failed = workshop.run(workshop.turn(), "a crate")
    assert told in answer["error"]["message"] and told in failed


def test_a_turn_may_ask_for_many_pictures(store, provider, workshop):
    provider.refuses = ("2048x2048",)
    channel(store)
    turn = workshop.turn()
    workshop.run(turn, "a crate", "a wooden crate", ("a crack",))
    assert len(provider.sizes) == 3
    provider.refuses = ()
    answers, failed = workshop.run(turn, ("a crack",), "a wooden crate", ("a long crack",), "a barrel", "a crate")
    assert failed is None and all(answer["ok"] for answer in answers) and len(provider.sizes) == 8


@pytest.mark.parametrize("submitted", [True, False])
def test_with_google_flow_the_turn_stays_open_as_well(store, monkeypatch, workshop, submitted):
    from core_daemon.ai.flow import config, provider as flow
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
    answers, _ = workshop.run(workshop.turn(), "a crate", "a wooden crate", ("a long crack",))
    assert len(asked) == 3
    assert len(answers) == 3
    for answer in answers:
        message = answer["error"]["message"]
        if submitted:
            assert "无法确认 Google Flow 的生成结果" in message and "outcome_unknown" in message
            assert "先查找原结果" in message and "消耗点数" in message
        else:
            assert "尚未提交生成" in message and "layout_unknown" in message


def test_a_picture_of_the_asked_size_is_no_reason_for_a_warning(store, provider):
    channel(store)
    assert one(store).warning is None


# ------------------------------------------------------------------------------------------------ a shape, and no ground


def _solid(*size):
    return picture(*size)


def _clear(*size):
    out = io.BytesIO()
    Image.new("RGBA", size, (80, 128, 160, 0)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def sent(monkeypatch, provider):
    """The requests as they went out, beside what `provider` notes."""
    requests, send = [], net.send
    monkeypatch.setattr(net, "send", lambda ctx, method, address, **how: (requests.append(how.get("form") or how["body"]), send(ctx, method, address, **how))[1])
    return requests


@pytest.mark.parametrize("size, shape, asked", [
    ("1024x1024", None, "1024x1024"), ("1024x1024", "square", "1024x1024"), ("1024x1024", "wide", "1536x1024"), ("1024x1024", "tall", "1024x1536")])
def test_a_picture_is_asked_for_in_its_shape_at_the_size_of_the_channel(store, provider, sent, tmp_path, size, shape, asked):
    channel(store, image_size=size)
    (tmp_path / "given.png").write_bytes(base64.b64decode(picture(64, 64)))
    for references in ((), (tmp_path / "given.png",)):
        made = pictures.draw(step(store), "a crate", task=f"{len(references)}", references=references, look=pictures.Look(shape))
        assert sent[-1]["size"] == asked and "background" not in sent[-1] and not made.warning
        with Image.open(made.path) as drawn:
            assert drawn.size == tuple(map(int, asked.split("x")))


def test_gemini_is_told_the_shape_as_a_ratio(store, provider, sent):
    channel(store, "gemini_image", image_size="1024x1024")
    provider.draws = (1536, 1024)
    pictures.draw(step(store), "a crate", task="wide", look=pictures.Look("wide"))
    provider.draws = (1024, 1024)
    pictures.draw(step(store), "a crate", task="as it is")
    wide, usual = (one["generationConfig"].get("imageConfig", {}) for one in sent)
    assert wide["aspectRatio"] == "3:2" and "aspectRatio" not in usual


def test_a_picture_that_came_out_otherwise_is_refused_and_the_next_one_counts(store, provider):
    channel(store, image_size="1024x1024")
    ctx = Outside(store)
    provider.draws = (1024, 1024)
    with pytest.raises(Problem, match="1024 × 1024") as refused:
        pictures.draw(ctx, "a crate", task="wide", look=pictures.Look("wide"))
    assert refused.value.code == "ANSWER_REFUSED" and len(provider.sizes) == 1
    provider.draws = None
    assert pictures.draw(ctx, "a crate", task="wide", look=pictures.Look("wide")).path.is_file() and len(provider.sizes) == 2


def test_a_picture_without_a_ground_is_asked_for_and_checked(store, provider, sent):
    channel(store, image_size="1024x1024")
    provider.makes = _solid
    with pytest.raises(Problem, match="背景透明"):
        pictures.draw(Outside(store), "a crate", task="clear", look=pictures.Look(clear=True))
    provider.makes = _clear
    assert pictures.draw(Outside(store), "a crate", task="clear", look=pictures.Look(clear=True)).path.is_file()
    assert [one["background"] for one in sent] == ["transparent"] * 2


def test_a_channel_that_always_draws_a_ground_is_not_asked_for_one_without(store, provider):
    channel(store, "gemini_image")
    for look, code in ((pictures.Look(clear=True), "IMAGE_NOT_CLEAR"),):
        with pytest.raises(Problem, match="Own") as refused:
            pictures.draw(step(store), "a crate", task="clear", look=look)
        assert refused.value.code == code and not provider.sizes
        assert "Own" in pictures.cannot_draw(store, look)
    assert pictures.cannot_draw(store, pictures.Look("tall")) is None
    channel(store, "openai_image")
    assert pictures.cannot_draw(store, pictures.Look(clear=True)) is None
