"""One picture, whoever draws it (core_daemon/ai/pictures.py), and the picture tool of an MCP server (core_daemon/ai/image_channels.py)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import ai_engines as engines
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import WAIT_S, Work, draws, good, in_turn, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import live_turns, media
from core_daemon.ai import image_channels, pictures
from core_daemon.ai.flow import provider as flow
from core_daemon.ai.work import Outside
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem
from core_daemon.workflow import gates
from image_channel import flow as flow_draws, step
from workflow_fixture import wait_for


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch):
    for pauses in engines.PAUSES:
        monkeypatch.setattr(*pauses, (0,) * len(getattr(*pauses)))


@pytest.fixture
def painter(store, place):
    engines.channel(store, "painter", place.at("painter", "/v1"), protocol="openai_image", capability="image", model="brush")
    return place


# ------------------------------------------------------------------------------------------------ in a run and outside of one


def test_nobody_draws(store, painter, programs):
    """Without a channel and without a program that may start."""
    programs("cursor")
    engines.no_channel(store, "painter")
    for program in (None, "claude", "cursor"):
        with pytest.raises(Problem, match="生图渠道") as nobody:
            pictures.draw(Outside(store, program=program), "a crate", task="crate")
        assert (nobody.value.status, nobody.value.code) == (422, "IMAGE_GEN_NOT_CONFIGURED")
    assert not painter.calls


@needs_programs
def test_without_a_channel_the_program_of_the_run_draws_and_the_picture_is_kept(store, runs, painter, programs):
    programs("claude", "codex", "gemini")
    engines.programs_allowed(store, "claude")
    engines.no_channel(store, "painter")
    painter.answer = lambda call: [["leave", ["picture.png", base64.b64encode(png(48)).decode()]], ["say", "It is there."]]

    def draw():
        return engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate", check=len), cli="gemini")

    made = draw()
    assert (made.by.kind, made.by.id, made.details) == ("program", "gemini", {"provider": "Gemini CLI", "model": "Gemini CLI"})
    assert made.checked == made.path.stat().st_size and draw() == made
    assert [call.name for call in painter.of("program")] == ["gemini"]
    assert pictures.draw(Outside(store), "a crate", task="crate").by.id == "claude"


def refusing(*wrong):
    """A check that refuses the first pictures it is shown, each with one of `wrong`."""
    left = list(wrong)

    def check(data):
        if left:
            raise left.pop(0)
        return len(data)

    return check


@pytest.mark.parametrize("wrong, code", [(ValueError("two of them"), "ANSWER_REFUSED"), (Problem(422, "two of them", code="MINE"), "MINE")])
def test_a_run_draws_an_unusable_picture_anew_and_after_the_third_one_says_why(runs, painter, wrong, code):
    check = refusing(wrong, wrong, wrong, wrong)

    def draw(task="crate"):
        return engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task=task, check=check))

    with pytest.raises(Problem, match="two of them") as refused:
        draw()
    assert refused.value.code == code and len(painter.of("picture")) == 3
    second = draw()  # the step once more: the fourth is refused too, and the fifth is what it needs
    assert len(painter.of("picture")) == 5 and second.checked == second.path.stat().st_size
    assert (second.by.kind, second.by.id, second.by.model, second.warning) == ("channel", "painter", "brush", second.warning) and second.warning
    assert draw() == second and len(painter.of("picture")) == 5
    draw("another")
    assert len(painter.of("picture")) == 6


def test_a_step_can_look_which_of_its_pictures_are_there(runs, painter):
    def step_of(work):
        return engines.in_a_step(runs, lambda: work(gates.context()))

    there = lambda: step_of(lambda ctx: pictures.drawn(ctx, "crate"))  # noqa: E731
    assert there() is None
    with pytest.raises(Problem):
        step_of(lambda ctx: pictures.draw(ctx, "a crate", task="crate", check=refusing(*[ValueError("no")] * 3)))
    assert there() is None, "a picture that was refused is not there"
    made = step_of(lambda ctx: pictures.draw(ctx, "a crate", task="crate"))
    assert there() == made and step_of(lambda ctx: pictures.drawn(ctx, "another")) is None
    assert len(painter.of("picture")) == 4, "looking draws nothing"


def test_run_can_move_only_missing_pictures_to_its_agent_and_back(store, runs, painter, monkeypatch, agent_draws):
    from core_daemon.ai import programs

    monkeypatch.setattr(programs, "resolve_cli", lambda store, name: (name or "codex", "test"))
    seen = []

    def draw(ctx, by, prompt, references):
        seen.append((by.id, by.model))
        return png(48)

    monkeypatch.setattr(pictures.agent_pictures, "picture", draw)

    def job(part):
        ctx = gates.context()
        # Changing the root after the child starts must take effect for new images.
        made = pictures.draw(ctx, "first", task="first")
        original = ctx.policy()
        runs.runtime.set_policy(ctx.root_run_id, {**original, "imageSource": "agent"})
        assert pictures.draw(ctx, "first", task="first") == made
        second = pictures.draw(ctx, "second", task="second")
        assert pictures.who(Outside(store)).draws.id == "painter"
        runs.runtime.set_policy(ctx.root_run_id, {**original, "imageSource": "global"})
        return made.by.id, second.by.id, pictures.draw(ctx, "third", task="third").by.id

    run = runs.start(job, parts=1, cli="codex", cliModel="chosen")
    wait_for(lambda: runs.status(run) in ("completed", "failed"))
    assert runs.status(run) == "completed", runs.error(run)
    assert runs.results[run] == [("painter", "codex", "painter")]
    assert seen == [("codex", "chosen")] and len(painter.of("picture")) == 2


def test_agent_override_reports_missing_program_without_using_the_channel(runs, painter):
    def attempt():
        ctx = gates.context()
        runs.runtime.set_policy(ctx.root_run_id, {**ctx.policy(), "imageSource": "agent"})
        with pytest.raises(Problem) as blocked:
            pictures.draw(ctx, "first", task="first")
        return blocked.value.code

    assert engines.in_a_step(runs, attempt) == "NO_AGENT_CLI"
    assert not painter.of("picture")


def test_a_kept_picture_whose_file_is_gone_is_drawn_again(runs, painter):
    draw = lambda: engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate"))  # noqa: E731
    draw().path.unlink()
    assert draw().path.is_file() and len(painter.of("picture")) == 2


def test_outside_of_a_run_every_call_draws(store, painter):
    check = refusing(ValueError("no"))
    with pytest.raises(Problem, match="no"):
        pictures.draw(Outside(store), "a crate", task="crate", check=check)
    for number in (2, 3):
        assert pictures.draw(Outside(store), "a crate", task="crate", check=check).checked and len(painter.of("picture")) == number


def test_a_refused_picture_of_google_flow_is_drawn_anew_as_well(runs, store, monkeypatch, tmp_path):
    (tmp_path / "drawn.png").write_bytes(png(1024))
    flow_, check = flow_draws(monkeypatch, store, tmp_path / "drawn.png"), refusing(ValueError("no"))
    draw = lambda: engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate", check=check))  # noqa: E731
    made = draw()
    assert flow_.submitted == 2 and made.by.id == "google_flow" and made.details["provider"] == "google_flow"
    assert draw() == made and flow_.submitted == 2


def test_a_reference_is_handed_to_google_flow_and_no_copy_of_it_stays(runs, store, monkeypatch, tmp_path):
    """It may be a picture of a workflow package, which lies on the disk only as long as its step runs."""
    (tmp_path / "drawn.png").write_bytes(png(1024))
    (tmp_path / "given.png").write_bytes(png(48, 200))
    flow_draws(monkeypatch, store, tmp_path / "drawn.png")
    seen, prepare = [], flow.editor.prepare
    monkeypatch.setattr(flow.editor, "prepare", lambda page, req, log: (seen.extend((path, path.read_bytes()) for path in req.references), prepare(page, req, log))[1])
    engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate", references=[tmp_path / "given.png"]))
    ((path, data),) = seen
    given = Image.open(tmp_path / "given.png").convert("RGBA").tobytes()
    assert Image.open(io.BytesIO(data)).convert("RGBA").tobytes() == given and not path.exists()
    assert not [one for one in store.root.rglob("*.png") if Image.open(one).size == (48, 48)]



@pytest.mark.parametrize("protocol, most", [("google_flow", 8), ("openai_image", 16), ("gemini_image", 14)])
def test_references_beyond_what_a_provider_takes_stand_on_a_sheet_of_all(store, monkeypatch, tmp_path, protocol, most):
    given = []
    for number in range(most + 1):
        given.append(tmp_path / f"{number}.png")
        Image.new("RGB", (40, 40), (200, 10 * number, 7)).save(given[-1])
    asked = []

    def answer(prompt, references):
        asked.append((prompt, [Image.open(io.BytesIO(data)).convert("RGB") for data in references]))

    monkeypatch.setattr(image_channels, "request", lambda ctx, protocol, address, key, model, prompt, *, references, **_: (
        answer(prompt, references), image_channels.Drawn(png(1024), "brush"))[1])
    (tmp_path / "drawn.png").write_bytes(png(1024))
    monkeypatch.setattr(flow, "image", lambda ctx, prompt, *, references, **_: (
        answer(prompt, [path.read_bytes() for path in references]), SimpleNamespace(path=tmp_path / "drawn.png", details={"model": "brush"}))[1])
    channel = {"id": "x", "name": "x", "protocol": protocol, "baseUrl": "x", "apiKey": "x", "model": "brush"}
    for references in (given[:most], given):
        pictures.from_channel(Outside(store), channel, "a crate", references, "crate")
    (plain, all_), (told, some) = asked
    assert plain == "a crate" and [one.getpixel((20, 20))[1] for one in all_] == [10 * number for number in range(most)]
    assert len(some) == most and [one.getpixel((20, 20))[1] for one in some[:-1]] == [10 * number for number in range(most - 1)]
    assert f"Reference {most} is therefore one sheet with all {most + 1} of them" in told
    assert {(200, 10 * number, 7) for number in range(most + 1)} <= {colour for _, colour in some[-1].getcolors(1 << 24)}


def test_a_video_after_more_references_than_fit_gets_the_sheet_too(store, monkeypatch, tmp_path):
    given = []
    for number in range(9):
        given.append(tmp_path / f"{number}.png")
        given[-1].write_bytes(png(40, 10 * number))
    asked = []

    def video(ctx, prompt, *, references, **_):
        asked.append((prompt, [path.read_bytes() for path in references]))
        return SimpleNamespace(path=tmp_path / "film.mp4", details={"model": "brush"})

    monkeypatch.setattr(flow, "video", video)
    pictures.film(Outside(store), "a crate falls", task="crate", seconds=4, references=given)
    ((prompt, handed),) = asked
    assert handed[:7] == [path.read_bytes() for path in given[:7]] and len(handed) == 8
    assert "Reference 8 is therefore one sheet with all 9 of them" in prompt


@pytest.mark.parametrize("where, tries", [("a run", 7), ("elsewhere", 3)])
def test_a_failure_that_passes_is_waited_for(store, painter, where, tries):
    said = []
    ctx = step(store, said.append) if where == "a run" else Outside(store, say=lambda event: said.append(event["text"]))
    draw = lambda: pictures.draw(ctx, "a crate", task="crate")  # noqa: E731
    painter.answer = lambda call: (503, {"error": {"message": "Overloaded"}})
    with pytest.raises(Problem, match="Overloaded") as failed:
        draw()
    assert failed.value.code == "IMAGE_REFUSED" and len(painter.of("picture")) == tries and len(said) == tries - 1
    assert "Overloaded" in said[0] and "painter" in said[0]
    painter.calls.clear()
    painter.answer = lambda call: (503, {"error": {"message": "Overloaded"}}) if len(painter.of("picture")) == 1 else None
    assert draw().path.is_file() and len(painter.of("picture")) == 2


def test_a_picture_that_cannot_be_opened_is_an_error_and_is_not_kept(runs, painter):
    draw = lambda: engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate"))  # noqa: E731
    painter.answer = lambda call: b"not a picture"
    with pytest.raises(Problem) as failed:
        draw()
    assert (failed.value.status, failed.value.code) == (502, "ANSWER_REFUSED")
    assert len(painter.of("picture")) == 3
    painter.answer = lambda call: b"not a picture" if len(painter.of("picture")) == 4 else None
    assert draw().path.is_file() and len(painter.of("picture")) == 5


def test_what_the_service_refuses_is_not_drawn_anew(runs, painter):
    """That is no picture that came out wrong: asking for the same again changes nothing."""
    painter.answer = lambda call: (400, {"error": {"message": "not this one"}})
    with pytest.raises(Problem, match="not this one"):
        engines.in_a_step(runs, lambda: pictures.draw(gates.context(), "a crate", task="crate", check=refusing()))
    assert len(painter.of("picture")) == 1


def test_an_mcp_server_is_left_when_nobody_wants_the_picture_any_more(store, place):
    engines.channel(store, "painter", place.at("painter", "/mcp"), protocol="mcp_image", capability="image", model="draw")
    held, stop = place.hold(), threading.Event()
    work = Work(lambda: pictures.draw(Outside(store, stopped=stop.is_set), "a crate", task="crate"))
    (call,) = held.wait(1)
    stop.set()
    assert call.gone.wait(WAIT_S)
    assert work.result().code == "TURN_CANCELLED"


# ------------------------------------------------------------------------------------------------ an agent program, without a channel


@pytest.fixture
def no_painter(store, place, programs):
    """No image channel. Claude is the program the person has chosen, and the others are there too."""
    programs("claude", "codex", "gemini")
    engines.programs_allowed(store, "claude")
    return place


UNABLE = '{"problem": "I have no tool that makes pictures."}'


def says_why(text, label):
    return all(words in text for words in (label, "I have no tool that makes pictures.", "「AI 渠道」"))


@needs_programs
def test_a_run_tells_why_its_program_drew_nothing_and_another_one_can_go_on(runs, no_painter):
    no_painter.answer = in_turn(UNABLE, draws)
    run = runs.start(lambda _part: engines.picture_of_a_run("a crate", "crate"), cli="gemini")
    wait_for(lambda: runs.status(run) == "failed", WAIT_S)
    assert says_why(runs.error(run), "Gemini CLI") and runs.results[run] == []
    runs.runtime.recover(run, cli="codex")
    wait_for(lambda: runs.status(run) == "completed", WAIT_S)
    assert len(runs.results[run]) == 1 and [call.name for call in no_painter.of("program")] == ["gemini", "codex"]


@needs_programs
def test_the_program_of_a_turn_draws_for_its_tool_and_the_person_reads_why_it_did_not(store, no_painter, tmp_path):
    """One session orders the picture with our tool, and a second one of the same program draws it meanwhile."""
    server, drawing, ordered = create_compact_mcp(store), in_turn(UNABLE, draws), []
    turn = live_turns.create("a crate", store=store, scope="vfx", cli="gemini")[0]["id"]

    def order():
        token = MCP_CLIENT_INFO.set({"scope": "vfx", "turnId": turn, "isRemote": False})
        try:
            answer = asyncio.run(server.call_tool("studio_media", {"kind": "image", "prompt": "a crate"}))
        finally:
            MCP_CLIENT_INFO.reset(token)
        ordered.append(json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text))
        return "I have done what I could."

    no_painter.answer = lambda call: drawing(call) if draws(call) else order()

    def work():
        return engines.workshop_session(store, "a crate", cli="gemini", folder=tmp_path / "job", turn=turn)

    with pytest.raises(Problem) as failed:
        work()
    assert says_why(ordered[0]["error"]["message"], "Gemini CLI") and says_why(str(failed.value), "Gemini CLI")
    assert work() == "I have done what I could."
    made = ordered[1]["data"]
    assert made["provider"] == "Gemini CLI" and Path(made["path"]).is_file()
    assert [call.name for call in no_painter.of("program")] == ["gemini"] * 4
    live_turns.cancel(turn)


# ------------------------------------------------------------------------------------------------ the same call twice


def test_the_same_order_of_a_session_waits_for_itself_only(store, painter):
    turn = live_turns.create("a turn", store=store, scope="vfx", cli="codex")[0]["id"]
    held = painter.hold("a crate")
    twice = Work(*[lambda: engines.ordered_picture(store, turn, "a crate")] * 2)
    held.wait(1)
    good([Work(lambda: engines.ordered_picture(store, turn, "a barrel")).result()])
    held.release()
    first, second = good(twice.results())
    assert first == second and len(painter.of("picture")) == 2 and not media._ORDERS
    live_turns.cancel(turn)


# ------------------------------------------------------------------------------------------------ Google Flow's one browser


def test_waiting_for_the_browser_of_google_flow_is_told_and_can_be_stopped(store, monkeypatch, tmp_path):
    (tmp_path / "drawn.png").write_bytes(png(1024))
    drawing, said, stop = flow_draws(monkeypatch, store, tmp_path / "drawn.png"), [], threading.Event()
    ctx = Outside(store, stopped=stop.is_set, say=lambda event: said.append(event["text"]))
    with flow._browser_lock:
        work = Work(lambda: pictures.draw(ctx, "a crate", task="crate"))
        wait_for(lambda: said, WAIT_S)
        assert "正在排队" in said[0]
        stop.set()
        assert work.result().code == "TURN_CANCELLED"
    assert len(said) == 1 and not drawing.submitted


def test_a_video_is_not_asked_for_again_by_itself(store, monkeypatch, tmp_path):
    from core_daemon.ai.flow import config
    from core_daemon.workflow.records import Records

    drawing = flow_draws(monkeypatch, store, tmp_path / "none.png")
    Records(store).put_setting(config.KEY, config.Preferences(images=True, videos=True).model_dump())
    drawing.signs_in, visits = "site_unreachable", []
    session = flow.browser.session
    monkeypatch.setattr(flow.browser, "session", lambda: visits.append(1) or session())
    with pytest.raises(Problem) as failed:
        pictures.film(Outside(store), "a jump", task="jump", seconds=4)
    assert failed.value.code == "FLOW_SITE_UNREACHABLE" and len(visits) == 1
    with pytest.raises(Problem):
        pictures.draw(Outside(store), "a crate", task="crate")
    assert len(visits) == 4, "a picture is"


# ------------------------------------------------------------------------------------------------ the tool of an MCP server

TEXT, TEXTS, WHOLE = {"type": "string"}, {"type": "array", "items": {"type": "string"}}, {"type": "integer"}
OPTIONAL = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
SIZES = {"type": "string", "enum": ["1024x1024", "2048x2048"]}


PATTERN = {"type": "string", "pattern": r"^\d+x\d+$"}
FILES = {"type": "array", "items": {"type": "string", "format": "path"}}


def called(properties, required=(), files=(), **said):
    """What a tool with these inputs is called with, when the person said that much about them."""
    tool = SimpleNamespace(name="draw", inputSchema={"type": "object", "properties": properties, "required": list(required)})
    return image_channels._arguments(image_channels.read(tool), image_channels.ToolInputs(**said), "a crate", "2048x1024", files)


def test_the_types_of_a_tool_say_what_goes_where(subtests):
    for properties, required, given in [
        # The only text there is, whatever it is called.
        ({"beschreibung": TEXT}, ["beschreibung"], {"beschreibung": "a crate"}),
        ({"q": OPTIONAL, "seed": WHOLE}, [], {"q": "a crate"}),
        ({"scene": TEXT, "style": {"type": "string", "enum": ["ink", "oil"]}, "link": {"type": "string", "format": "uri"}}, [], {"scene": "a crate"}),
        ({"prompt": WHOLE, "scene": TEXT}, ["scene"], {"scene": "a crate"}),
        ({"image": TEXT, "description": {"type": "boolean"}}, ["image"], {"image": "a crate"}),
        # A text with the form of a size is the size, whatever it is called.
        ({"scene": TEXT, "canvas": SIZES}, ["scene"], {"scene": "a crate", "canvas": "2048x1024"}),
        ({"scene": TEXT, "canvas": PATTERN}, ["scene"], {"scene": "a crate", "canvas": "2048x1024"}),
        ({"scene": TEXT, "canvas": {"type": "string", "default": "1024x1024"}}, ["scene", "canvas"], {"scene": "a crate", "canvas": "2048x1024"}),
        ({"scene": TEXT, "size": {"type": "string", "enum": ["small", "large"]}}, ["scene"], {"scene": "a crate"}),
    ]:
        with subtests.test(properties=properties):
            assert called(properties, required) == given


# What the person has to say in the settings, with the words of the error for each part of it.
DESCRIPTION, SIZE, REFERENCES, FORM = "画面描述填到", "尺寸填到", "参考图填到", "参考图的传法"


def test_what_the_types_leave_open_the_person_says(subtests):
    for properties, open_, said, given in [
        # Two texts, and the second is what to draw. That the first one is required, or called so, says nothing.
        ({"title": TEXT, "scene": TEXT}, DESCRIPTION, {"description": "scene", "size": ()}, {"scene": "a crate"}),
        ({"prompt": TEXT, "scene": TEXT}, DESCRIPTION, {"description": "scene", "size": ("prompt",)}, {"scene": "a crate", "prompt": "2048x1024"}),
        ({"prompt": TEXT, "negative_prompt": TEXT}, DESCRIPTION, {"description": "prompt", "size": ()}, {"prompt": "a crate"}),
        # A text that is called size and could be any other, and numbers.
        ({"prompt": TEXT, "size": TEXT}, DESCRIPTION, {"description": "prompt", "size": ("size",)}, {"prompt": "a crate", "size": "2048x1024"}),
        ({"prompt": TEXT, "width": WHOLE, "height": WHOLE}, SIZE, {"size": ("width", "height")}, {"prompt": "a crate", "width": 2048, "height": 1024}),
        ({"prompt": TEXT, "height": WHOLE, "width": WHOLE}, SIZE, {"size": ("height", "width")}, {"prompt": "a crate", "height": 2048, "width": 1024}),
        ({"prompt": TEXT, "seed": WHOLE, "steps": WHOLE}, SIZE, {"size": ()}, {"prompt": "a crate"}),
        # A pattern that takes more than sizes, and two that both take them.
        ({"prompt": TEXT, "code": {"type": "string", "pattern": r"^\w+$"}, "a": WHOLE, "b": WHOLE}, SIZE, {"size": ()}, {"prompt": "a crate"}),
        ({"prompt": TEXT, "canvas": SIZES, "tile": SIZES}, SIZE, {"size": ("canvas",)}, {"prompt": "a crate", "canvas": "2048x1024"}),
    ]:
        with subtests.test(properties=properties):
            with pytest.raises(Problem) as failed:
                called(properties)
            told = str(failed.value)
            assert failed.value.code == "IMAGE_TOOL" and all(word in told for word in ("「draw」", f"「{open_}」", ", ".join(properties), "AI 模型与密钥")), told
            assert called(properties, **said) == given


def test_a_tool_that_cannot_be_called_is_named_with_the_reason(subtests):
    for properties, required, said, words in [
        ({"seed": WHOLE}, [], {}, [DESCRIPTION, "seed"]),
        ({}, [], {}, [DESCRIPTION]),
        ({"prompt": TEXT, "session": WHOLE}, ["prompt", "session"], {}, ["还要求填写 session"]),  # there is nothing to put in
        # What the tool does not have, or has for something else.
        ({"prompt": TEXT}, [], {"description": "scene"}, [DESCRIPTION, "「scene」", "prompt"]),
        ({"prompt": WHOLE, "scene": TEXT}, [], {"description": "prompt"}, [DESCRIPTION, "「prompt」"]),
        ({"prompt": TEXT, "seed": WHOLE}, [], {"size": ("seed",)}, [SIZE, "「seed」"]),
        ({"prompt": TEXT, "size": SIZES, "w": WHOLE}, [], {"size": ("w", "size")}, [SIZE, "「size」"]),
        ({"prompt": TEXT, "image": {"type": "string", "enum": ["png", "jpeg"]}}, [], {"references": "image"}, [REFERENCES, "「image」"]),
        # One input for two things.
        ({"prompt": TEXT, "w": WHOLE, "h": WHOLE}, [], {"size": ("w", "w")}, ["「w」", "不止一次"]),
        ({"a": TEXT, "b": TEXT}, [], {"description": "a", "size": ("a",)}, ["「a」", "不止一次"]),
    ]:
        with subtests.test(properties=properties):
            with pytest.raises(Problem) as failed:
                called(properties, required, **said)
            assert failed.value.code == "IMAGE_TOOL" and all(word in str(failed.value) for word in ["「draw」", *words, "AI 模型与密钥"]), failed.value


@pytest.fixture
def files(tmp_path):
    made = [tmp_path / "one.png", tmp_path / "two.png"]
    for file in made:
        file.write_bytes(png())
    return made


def test_the_references_go_where_the_tool_takes_them(files):
    paths = [str(file) for file in files]
    assert called({"prompt": TEXT, "after": FILES}, ["prompt", "after"], files) == {"prompt": "a crate", "after": paths}, "the only list, required"
    assert called({"prompt": TEXT, "after": TEXTS}, ["prompt", "after"], files, form="path")["after"] == paths
    assert called({"prompt": TEXT, "after": TEXTS, "tags": TEXTS}, ["prompt"], files, references="after", form="path")["after"] == paths
    # One picture, in an input for one.
    one = {"prompt": {"type": "string"}, "after": {"type": "string", "format": "file-path"}}
    assert called(one, ["prompt", "after"], files[:1], references="after") == {"prompt": "a crate", "after": paths[0]}
    # As the file itself, because the person or the schema says so.
    coded = {"type": "array", "items": {"type": "string", "contentEncoding": "base64"}}
    for sent in (called({"prompt": TEXT, "after": TEXTS}, ["after"], files, form="base64"), called({"prompt": TEXT, "after": coded}, ["after"], files)):
        assert [base64.b64decode(text) for text in sent["after"]] == [png(), png()]


def test_a_reference_is_never_left_out_or_put_somewhere_by_its_name(files, subtests):
    for properties, required, said, words in [
        ({"prompt": TEXT}, [], {}, "不收参考图"),
        ({"prompt": TEXT, "image": {"type": "string", "enum": ["png", "jpeg"]}}, [], {}, "不收参考图"),  # the form of what it draws
        ({"prompt": TEXT, "size": {"type": "string", "default": "1024x1024"}, "reference_count": WHOLE}, [], {}, "不收参考图"),
        ({"prompt": TEXT, "reference_images": TEXTS}, [], {}, f"还没有选好「{REFERENCES}」.*prompt, reference_images"),  # it could be words
        ({"prompt": TEXT, "images": TEXTS, "tags": TEXTS}, ["images"], {}, f"还没有选好「{REFERENCES}」"),
        ({"prompt": TEXT, "images": TEXTS}, ["images"], {}, f"还没有选好「{FORM}」"),
        ({"prompt": TEXT, "images": TEXTS}, [], {"references": "images"}, f"还没有选好「{FORM}」"),
        ({"prompt": TEXT, "after": {"type": "string", "format": "path"}}, [], {"references": "after"}, "「after」一次只收一张参考图，这张图要照着好几张画"),
        ({"prompt": TEXT, "images": TEXTS, "tags": TEXTS}, ["tags"], {"references": "images", "form": "path"}, "还要求填写 tags"),
    ]:
        with subtests.test(properties=properties):
            with pytest.raises(Problem, match=words) as failed:
                called(properties, required, files, **said)
            assert failed.value.code == "IMAGE_TOOL"


def test_an_input_described_elsewhere_in_the_schema_is_read_as_well():
    tool = SimpleNamespace(name="draw", inputSchema={
        "properties": {"scene": TEXT, "canvas": {"$ref": "#/$defs/Canvas"}, "style": {"allOf": [{"$ref": "#/$defs/Style"}], "default": "ink"}},
        "$defs": {"Canvas": SIZES, "Style": {"type": "string", "enum": ["ink", "oil"]}}})
    settled = image_channels.read(tool).settled
    assert (settled.description, settled.size, settled.references) == ("scene", ("canvas",), None)


SMALL, LARGE = png(64), png(256)
BASE = base64.b64encode(LARGE).decode()


def answer(*content, structured=None, wrong=False):
    return SimpleNamespace(content=list(content), structuredContent=structured, isError=wrong)


def says(text):
    return SimpleNamespace(type="text", text=text)


def test_the_picture_is_found_in_what_a_tool_answers(subtests):
    for given, found in [
        (answer(SimpleNamespace(type="image", data=BASE)), LARGE),
        (answer(SimpleNamespace(type="resource", resource=SimpleNamespace(blob=BASE))), LARGE),
        (answer(SimpleNamespace(type="resource_link", uri="https://pictures.example.invalid/1")), "https://pictures.example.invalid/1"),
        # What a value is counts, not what its field is called.
        (answer(says('{"ergebnis": [{"daten": "%s"}]}' % BASE)), LARGE),
        (answer(says(f"data:image/png;base64,{BASE}")), LARGE),
        (answer(structured={"out": {"href": "https://pictures.example.invalid/1.png?sign=a"}}), "https://pictures.example.invalid/1.png?sign=a"),
        # The picture itself comes before an address, and the picture before its small preview.
        (answer(says('{"page": "https://pictures.example.invalid/1.png"}'), SimpleNamespace(type="image", data=BASE)), LARGE),
        (answer(says('{"thumb": "%s", "full": "%s"}' % (base64.b64encode(SMALL).decode(), BASE))), LARGE),
        # Of several addresses the one of a picture.
        (answer(says('{"page": "https://pictures.example.invalid/view/1", "file": "https://pictures.example.invalid/1.webp"}')),
         "https://pictures.example.invalid/1.webp"),
    ]:
        with subtests.test(given=given):
            assert image_channels._picture_in(given, "") == found


def test_a_picture_file_of_the_server_is_read(tmp_path):
    (tmp_path / "made.png").write_bytes(LARGE)
    for given in (says(str(tmp_path / "made.png")), says('{"file": "%s"}' % (tmp_path / "made.png").as_posix())):
        assert image_channels._picture_in(answer(given), "") == LARGE


@pytest.mark.parametrize("given, words", [
    (answer(says("done")), "未找到有效图片数据"),
    (answer(structured={"seed": 7, "ok": True}), "未找到有效图片数据"),
    (answer(says('["https://a.example.invalid/1.png", "https://a.example.invalid/2.png"]')), "https://a.example.invalid/2.png"),
    (answer(says("wrong key sk-secret"), wrong=True), r"wrong key \*\*\*"),
])
def test_an_answer_without_one_picture_is_an_error(given, words):
    with pytest.raises(Problem, match=words) as failed:
        image_channels._picture_in(given, "sk-secret")
    assert failed.value.status == 502


def test_a_server_that_never_ends_its_answer_has_a_limit(store, place):
    """However lively it is: a silence alone would never end the wait."""
    began = time.monotonic()

    async def talks(session):
        await asyncio.sleep(WAIT_S)

    with pytest.raises(TimeoutError):
        image_channels._with_server(None, place.at("painter", "/mcp"), "", talks, 1.0)
    assert time.monotonic() - began < WAIT_S / 2


@pytest.mark.parametrize("selected", ["codex", "claude", "gemini"])
def test_shared_flow_session_precedes_any_selected_agent_and_falls_back_only_before_submission(
        store, runs, monkeypatch, tmp_path, agent_draws, selected):
    from core_daemon.ai.flow import browser, config
    from core_daemon.ai import programs as installed
    from core_daemon.workflow.records import Records

    source = tmp_path / "image.png"
    source.write_bytes(png(1024))
    headless = flow_draws(monkeypatch, store, source)
    Records(store).put_setting(config.KEY, config.Preferences().model_dump())
    # Another library on this computer has used the dedicated browser.
    browser.profile_root().mkdir()
    assert config.preferences(store).images and not config.preferences(store).videos
    seen = []
    monkeypatch.setattr(installed, "resolve_cli", lambda store, name: (name, "test"))
    refs = [tmp_path / f"input{n}.png" for n in range(flow.REFERENCES + 1)]
    for n, ref in enumerate(refs):
        ref.write_bytes(png(48, n))

    def own(ctx, by, prompt, references):
        seen.append((by.id, by.model, prompt, list(references)))
        return png(48)

    monkeypatch.setattr(pictures.agent_pictures, "picture", own)

    def job():
        ctx = gates.context()
        first = pictures.draw(ctx, "one", task="one")
        headless.signs_in = "login_required"
        second = pictures.draw(ctx, "two", task="two", references=refs)
        headless.signs_in = None
        assert pictures.draw(ctx, "two", task="two", references=refs) == second
        return first, second, pictures.draw(ctx, "three", task="three")

    first, second, third = engines.in_a_step(runs, job, cli=selected, cliModel="chosen")
    assert first.by.id == third.by.id == "google_flow" and headless.submitted == 2
    assert second.by.id == selected and second.details["fallbackCode"] == "FLOW_LOGIN_REQUIRED"
    assert second.details["fallbackFrom"] == "google_flow" and "Google Flow" in second.warning
    assert seen == [(selected, "chosen", "two", refs)]


@pytest.mark.parametrize("state", ["profile_busy", "site_unreachable", "browser_unavailable", "model_unavailable"])
def test_flow_unavailable_uses_selected_agent_without_waiting_for_retries(store, monkeypatch, tmp_path, agent_draws, state):
    from core_daemon.ai import programs as installed
    monkeypatch.setattr(installed, "resolve_cli", lambda store, name: (name, "test"))
    flow_ = flow_draws(monkeypatch, store, tmp_path / "unused.png")
    flow_.refuses = state
    monkeypatch.setattr(pictures.agent_pictures, "picture", lambda *a: png(72))
    logs = []
    ctx = Outside(store, program="codex", say=logs.append)
    made = pictures.draw(ctx, "image", task="image")
    assert made.by.id == "codex" and not flow_.submitted
    assert made.warning and state in made.warning and any(made.warning == x["text"] for x in logs)


@pytest.mark.parametrize("stage,reason", [
    ("refuses", "over_budget"), ("refuses", "quote_unknown"), ("refuses", "platform_restricted"),
    ("loses", "site_unreachable"), ("loses", "login_required"), ("loses", "outcome_unknown"),
])
def test_flow_policy_and_pending_receipts_never_trigger_an_agent_image(store, monkeypatch, tmp_path, stage, reason):
    flow_ = flow_draws(monkeypatch, store, tmp_path / "unused.png")
    setattr(flow_, stage, reason)
    monkeypatch.setattr(pictures.agent_pictures, "picture", lambda *a: pytest.fail("second submission"))
    monkeypatch.setattr(pictures.net, "SHORT_PAUSES", ())
    with pytest.raises(Problem) as failed:
        pictures.draw(Outside(store, program="codex"), "image", task="image")
    assert failed.value.code == "FLOW_" + reason.upper() and flow_.submitted == int(stage == "loses")


def test_saved_auto_without_a_profile_asks_the_agent_not_another_paid_channel(store, painter, monkeypatch, agent_draws):
    from core_daemon.ai import programs as installed
    from core_daemon.ai.flow import config
    from core_daemon.workflow.records import Records

    monkeypatch.setattr(installed, "resolve_cli", lambda store, name: (name, "test"))
    monkeypatch.setattr(pictures.agent_pictures, "picture", lambda *a: png(72))
    ctx = Outside(store, program="claude")
    Records(store).put_setting(config.KEY, config.Preferences().model_dump())
    assert pictures.draw(ctx, "brief", task="one").by.id == "claude"
    assert not painter.calls
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="painter").model_dump())
    assert pictures.draw(ctx, "brief", task="two").by.id == "painter"


def test_resuming_a_submitted_image_during_logout_does_not_open_an_agent(store, tmp_path, monkeypatch, agent_draws):
    from core_daemon.ai import programs as installed

    monkeypatch.setattr(installed, "resolve_cli", lambda store, name: (name, "test"))
    headless = flow_draws(monkeypatch, store, tmp_path / "unused.png")
    monkeypatch.setattr(pictures.agent_pictures, "picture", lambda *a: pytest.fail("already submitted"))
    ctx = Outside(store, program="codex")
    headless.loses = "outcome_unknown"
    with pytest.raises(Problem) as interrupted:
        pictures.draw(ctx, "brief", task="same")
    assert interrupted.value.code == "FLOW_OUTCOME_UNKNOWN"
    headless.signs_in = "login_required"
    with pytest.raises(Problem) as disconnected:
        pictures.draw(ctx, "brief", task="same")
    assert disconnected.value.code == "FLOW_LOGIN_REQUIRED"
    assert headless.submitted == 1
