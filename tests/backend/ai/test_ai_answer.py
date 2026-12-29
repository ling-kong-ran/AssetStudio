"""One question with JSON as its answer: who is asked, what they see, what goes back to them, and how it ends (ai/answer.py, ai/reading.py)."""
from __future__ import annotations

import base64
import json
import sys
import threading

import httpx
import pytest

from ai_engines import in_a_step, runs  # noqa: F401  (fixture)
from ai_stand_ins import in_place_of_the_network, png
from limits_fixture import changed
from core_daemon import agent_files, const
from core_daemon.ai import Outside, agent, answer, channels, chat, net, programs, reading
from core_daemon.ai.commands import UNTRUSTED_CONTENT_NOTICE
from core_daemon.ai.work import Helper, here
from core_daemon.i18n import use_locale
from core_daemon.store import Problem, Store
from other_programs import installed

WAVE = b"RIFF\x24\0\0\0WAVEfmt "
PROTOCOLS = ("openai", "ollama", "anthropic", "gemini")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    return Store(tmp_path / "library")


def channel(store, name="own", *, protocol="openai", capability="dialogue"):
    channels.configure_ai_provider(store, name, name=name, protocol=protocol, capability=capability, base_url=f"https://{name}.example.invalid",
                                   model=f"model-{name}", api_key="sk-test", enabled=True, set_active=True)


DONE = object()


def whole(text, end=DONE):
    """An answer for whichever protocol asked, with what each writes for a finished one."""
    why = lambda done: done if end is DONE else end  # noqa: E731
    return {"choices": [{"finish_reason": why("stop"), "message": {"content": text}}],
            "stop_reason": why("end_turn"), "content": [{"type": "text", "text": text}],
            "candidates": [{"finishReason": why("STOP"), "content": {"parts": [{"text": text}]}}]}


@pytest.fixture
def provider(monkeypatch):
    """`provider(*answers)`: what the service says, one after the other. Gives the requests, with their body as `sent`."""
    requests, answers = [], []

    def handle(request):
        request.sent = json.loads(request.content)
        requests.append(request)
        said = answers.pop(0)
        return said if isinstance(said, httpx.Response) else httpx.Response(200, json=whole(said) if isinstance(said, str) else said)

    in_place_of_the_network(monkeypatch, handle)
    monkeypatch.setattr(net, "SHORT_PAUSES", (0.0, 0.0))

    def says(*given):
        answers.extend(given)
        return requests

    return says


@pytest.fixture
def program(monkeypatch):
    """`program(*answers)`: what the agent program says. Gives its sessions, with the files that lay in the folder."""
    sessions, answers = [], []

    def session(ctx, text, folder, **options):
        sessions.append({"text": text, "folder": folder, "files": {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}, **options})
        return agent.Said(answers.pop(0), Helper("program", options["program"] or "claude", "Claude Code"))

    monkeypatch.setattr(agent, "run_session", session)

    def says(*given):
        answers.extend(given)
        return sessions

    return says


def words(request):
    """Everything the model reads, in its order; a picture as its type."""
    said = []

    def walk(value):
        if isinstance(value, dict):
            data = value.get("inline_data") or value.get("source")
            if data:
                said.append(data.get("mime_type") or data["media_type"])
            elif "image_url" in value:
                said.append(value["image_url"]["url"].split(";")[0].removeprefix("data:"))
            elif "text" in value:
                said.append(value["text"])
            else:
                walk(value.get("content") or value.get("parts"))
        elif isinstance(value, list):
            for one in value:
                walk(one)
        elif isinstance(value, str):
            said.append(value)

    walk(request.sent.get("messages") or request.sent["contents"])
    return said


def number(data):
    if not isinstance(data.get("n"), int):
        raise ValueError("n must be a whole number")
    return data["n"]


# ------------------------------------------------------------------------------------------------ who answers


def test_the_channel_that_was_chosen_answers_and_without_one_the_program(store, provider, program):
    asked, sessions = provider('{"n": 1}', '{"n": 3}'), program('{"n": 2}', '{"n": 4}')
    ctx = Outside(store)
    assert answer.ask(ctx, "how many?", number).by.id == "claude"
    channel(store)
    found = answer.ask(ctx, "how many?", number)
    assert (found.value, found.refused, found.by) == (1, 0, Helper("channel", "own", "own", "model-own"))
    channel(store, "eyes", protocol="gemini", capability="multimodal")
    assert answer.ask(ctx, "is it good?", number, review=True).by.id == "eyes"
    assert answer.ask(ctx, "how many?", number, agent=True).value == 4, "with the tools of the workshop, whatever channel there is"
    assert [str(r.url.host) for r in asked] == ["own.example.invalid", "eyes.example.invalid"]
    assert [s["scope"] for s in sessions] == [None, "model_3d"]
    channels.configure_ai_provider(store, "own", enabled=False)
    with pytest.raises(Problem) as off:
        answer.ask(ctx, "how many?", number)
    assert off.value.code == "CHANNEL_UNUSABLE" and len(asked) == len(sessions) == 2, "nobody else takes its place"


def test_nobody_is_asked_when_models_are_switched_off(store, provider, program, monkeypatch):
    channel(store)
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    for options in ({}, {"agent": True}, {"review": True}):
        with pytest.raises(Problem) as off:
            answer.ask(Outside(store), "how many?", number, **options)
        assert off.value.code == "AI_OFFLINE"
    for mode in ("offline", "sometimes"):  # a word nobody knows does not mean that models may be asked
        monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", mode)
        with pytest.raises(Problem) as off:
            answer.ask_once(Outside(store), "how many?")
        assert off.value.code == "AI_OFFLINE"


@pytest.mark.parametrize("chosen, named, asked", [
    ("claude", None, "codex"),  # nobody reviews their own work
    ("codex", None, "claude"),
    ("claude", "claude", "claude"),  # but the person has the last word
])
def test_a_review_is_made_by_another_program_than_the_builder(store, program, monkeypatch, chosen, named, asked):
    installed(monkeypatch, "claude", "codex")
    programs.save_cli_settings(store, preferred_cli=chosen)
    sessions = program('{"n": 1}', '{"n": 1}')
    step = Outside(store, program=named)
    step.run_id = "run1"
    answer.ask(step, "is it good?", number, review=True)
    answer.ask(Outside(store, program=named), "is it good?", number, review=True)  # nobody has built anything here
    assert [s["program"] or programs.resolve_cli(store)[0] for s in sessions] == [asked, chosen]


@pytest.mark.parametrize("chosen, asked", [("claude", "codex"), ("codex", "claude")])
def test_a_review_with_tools_is_made_by_a_program_also_when_a_channel_reviews(store, provider, program, monkeypatch, chosen, asked):
    """The channel is for questions without tools; its name is not the one of a program."""
    installed(monkeypatch, "claude", "codex")
    programs.save_cli_settings(store, preferred_cli=chosen)
    channel(store, "eyes", capability="multimodal")
    sessions, requests = program('{"n": 1}'), provider('{"n": 2}')
    step = Outside(store)
    step.run_id = "run1"
    assert answer.ask(step, "is it good?", number, review=True, agent=True).value == 1
    assert [s["program"] for s in sessions] == [asked] and not requests
    assert answer.ask(step, "is it good?", number, review=True).by.id == "eyes"


# ------------------------------------------------------------------------------------------------ what they see


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_channel_reads_the_name_of_every_picture_before_it(store, provider, tmp_path, protocol):
    channel(store, protocol=protocol)
    asked = provider('{"n": 1}')
    (tmp_path / "x").write_bytes(b"\xff\xd8\xff\xe0")
    answer.ask(Outside(store), "compare", number, files={"concept.png": png(), "render.jpg": tmp_path / "x"}, background="Know this.")
    said = words(asked[0])
    text = next(part for part in said if "compare" in part)
    assert text.startswith(UNTRUSTED_CONTENT_NOTICE) and text.index("Know this.") < text.index("compare")
    said.remove(text)
    assert said == ["concept.png", "image/png", "render.jpg", "image/jpeg"]


def test_program_with_tools_only_sees_its_own_declared_paths_including_subfolders(store, program):
    sessions = program('{"n": 4}', '{"n": 2}')
    files = {"a, b.png": png(), "views/学 1.png": png(), "report.json": b"{}"}
    answer.ask(Outside(store), "Compare these inputs.", number, agent=True, files=files, background="Task context.")
    answer.ask(Outside(store), "Different task.", number, agent=True)
    first, other = (item["text"] for item in sessions)
    paths = json.dumps(list(files), ensure_ascii=False)
    assert first.index("Task context.") < first.index(paths) < first.index("Compare these inputs.")
    assert all(name not in other for name in files)
    assert "[]" in other
    assert sessions[0]["folder"] != sessions[1]["folder"]


def test_question_tool_owner_is_operation_specific_and_released_on_error(store, monkeypatch):
    marker = object()
    info = {}

    def session(ctx, text, folder, **options):
        info.update(scope=options["scope"], appRun=True, workDir=str(folder))
        assert agent_files.tool_session(store, info, "model_3d", operation="preview_component") is marker
        assert agent_files.tool_session(store, info, "model_3d") is None
        raise RuntimeError("session interrupted")

    monkeypatch.setattr(agent, "run_session", session)
    with pytest.raises(ValueError, match="agent question"):
        answer.ask(Outside(store), "Inspect.", number, tool_session=("preview_component", marker))
    with pytest.raises(RuntimeError, match="session interrupted"):
        answer.ask(Outside(store), "Inspect.", number, agent=True, tool_session=("preview_component", marker))
    assert info and agent_files.tool_session(store, info, "model_3d", operation="preview_component") is None


def test_a_program_finds_the_files_in_a_folder_of_its_own(store, program):
    sessions = program('{"n": 1}', '{"n": 1}')
    answer.ask(Outside(store), "compare", number, files={"concept.png": png(), "views/top.png": png()}, background="Know this.")
    [asked] = sessions
    assert asked["files"] == {"concept.png": png()} and "concept.png, views/top.png" in asked["text"]
    assert asked["text"].index("Know this.") < asked["text"].index("concept.png") < asked["text"].index("compare")
    assert asked["text"].startswith(UNTRUSTED_CONTENT_NOTICE) and asked["native_skills"] is False
    assert not asked["folder"].exists(), "nobody keeps it"
    answer.ask(Outside(store), "compare", number, agent=True)
    assert UNTRUSTED_CONTENT_NOTICE not in sessions[1]["text"], "a session with tools gets it anyway"
    assert sessions[1]["native_skills"] is True


@pytest.mark.parametrize("who", ["a channel", "a program"])
def test_what_is_no_picture_is_refused_whatever_its_name_says(store, provider, program, who):
    if who == "a channel":
        channel(store)
    for name, data in {"notes.png": b"some words", "knock.png": WAVE}.items():
        with pytest.raises(Problem, match=name) as refused:
            answer.ask(Outside(store), "read", number, files={name: data})
        assert refused.value.status == 422
    assert chat.media_type("wrong.png", b"\xff\xd8\xff\xe0") == "image/jpeg"


def test_a_channel_is_told_the_form_of_the_answer_and_a_program_is_held_to_it(store, provider, program):
    form = {"type": "object", "properties": {"n": {"type": "integer"}}}
    sessions = program('{"n": 1}')
    answer.ask(Outside(store), "how many?", number, schema=form)
    assert sessions[0]["schema"] == form
    channel(store)
    asked = provider('{"n": 1}')
    answer.ask(Outside(store), "how many?", number, schema=form)
    assert json.dumps(form, separators=(",", ":")) in words(asked[0])[0]


@pytest.mark.parametrize("who", ["a channel", "a program"])
def test_asked_once_an_answer_comes_as_it_is_and_nothing_goes_back(store, provider, program, who):
    """For a caller with a loop of its own (designing.py), which has to see what could not be read."""
    says = '{"n": "few"}', "about seven"
    asked = provider(*says) if who == "a channel" else program(*says)
    if who == "a channel":
        channel(store, protocol="anthropic")
    options = {"files": {"study.png": png()}, "room": 900}
    assert answer.ask_once(Outside(store), "how many?", **options) == {"n": "few"}
    with pytest.raises(reading.Unreadable) as unread:
        answer.ask_once(Outside(store), "how many?", **options)
    assert unread.value.answer == "about seven" and len(asked) == 2
    if who == "a channel":
        assert asked[0].sent["max_tokens"] == 900 and "study.png" in words(asked[0])
    else:
        assert asked[0]["models"] is None and asked[0]["files"] == {"study.png": png()} and not asked[0]["folder"].exists()


@pytest.mark.parametrize("protocol, used", [
    ("openai", {"usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}),
    ("ollama", {"usage": {"total_tokens": 12}}),
    ("anthropic", {"usage": {"input_tokens": 1, "cache_creation_input_tokens": 2, "cache_read_input_tokens": None, "output_tokens": 9}}),
    ("gemini", {"usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 12}}),
])
def test_what_a_channel_used_up_is_counted_and_a_silent_one_is_not_guessed(store, provider, protocol, used):
    channel(store, protocol=protocol)
    provider({**whole('{"n": "few"}'), **used}, whole('{"n": 1}'))
    ctx, spent = Outside(store), []
    ctx.spend = lambda *what: spent.append(what)
    answer.ask(ctx, "how many?", number)
    assert spent == [("tokens", 12)], "a refused answer was paid for as well"


# ------------------------------------------------------------------------------------------------ what goes back


def test_the_reason_goes_back_twice_and_then_it_is_the_end(store, provider):
    channel(store)
    asked = provider('{"n": "few"}', "about seven", '{"n": 7}')
    log = []
    found = answer.ask(Outside(store, say=log.append), "how many?", number, files={"a.png": png()})
    assert (found.value, found.refused) == (7, 2) and len(log) == 2
    second, third = words(asked[1])[0], words(asked[2])[0]
    assert "refused: n must be a whole number" in second and '{"n":"few"}' in second and "about seven" in third
    assert "image/png" in words(asked[2]), "it sees the pictures again"
    asked = provider(*['{"n": "few"}'] * 3)
    with pytest.raises(Problem, match="n must be a whole number") as end:
        answer.ask(Outside(store), "how many?", number)
    assert (end.value.status, end.value.code) == (502, "ANSWER_REFUSED") and len(asked) == 6


def test_half_an_emoji_in_a_refused_answer_can_go_back(store, provider):
    channel(store)
    asked = provider('{"n": "cut \\ud83d"}', '{"n": 7}')
    assert answer.ask(Outside(store), "how many?", number).value == 7
    assert r"cut \ud83d" in words(asked[1])[0]


def test_a_repair_asks_only_for_the_part_and_keeps_the_background(store, provider):
    channel(store)
    asked = provider('{"walls": 4, "roof": "?"}', '{"roof": 3}', '{"roof": 1}')

    def check(data):
        def put_in(change):
            if change.get("roof") != 1:
                raise ValueError("there is one roof")
            return {**data, **change}

        raise answer.Repair("the roof is missing", "Give the roof alone.", put_in)

    found = answer.ask(Outside(store), "count the parts", check, background="Know this.", schema={"type": "object", "title": "Parts"})
    assert found.value == {"walls": 4, "roof": 1} and found.refused == 2
    first, second, third = (words(r)[0] for r in asked)
    assert "Parts" in first and "count the parts" not in second and "Parts" not in second
    assert "Know this." in second and "Give the roof alone." in second and "refused" not in second
    assert "Give the roof alone." in third and "there is one roof" in third


def test_values_asked_for_alone_go_into_the_answer_and_the_whole_is_checked_as_the_first_was(store, provider):
    channel(store)
    asked = provider('{\n    "walls": 4,\n    "roof": "?"\n}', '{"door": 1}', '{"roof": 9}', '{"walls": 4, "roof": 1}')

    def put(change):
        if change.keys() != {"roof"}:
            raise ValueError("give the roof")
        return {"walls": 4, **change}

    def check(data):
        if not isinstance(data["roof"], int):
            raise answer.Patch("the roof is no number", "Give the roof alone.", put)
        if data["roof"] > data["walls"]:
            raise ValueError("more roofs than walls")
        return data
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(const.ENTRIES["again.answer"], "value", 3)
        found = answer.ask(Outside(store), "count the parts", check, schema={"type": "object", "title": "Parts"})
    assert found.value == {"walls": 4, "roof": 1} and found.refused == 3
    _, second, third, fourth = (words(r)[0] for r in asked)
    assert "Give the roof alone." in second and "count the parts" not in second and "Parts" not in second
    assert "Give the roof alone." in third and "give the roof" in third
    assert "count the parts" in fourth and "Parts" in fourth and "more roofs than walls" in fourth and '{"walls":4,"roof":9}' in fourth


def test_a_slip_in_a_long_answer_is_a_small_question_without_the_pictures(store, provider):
    channel(store)
    broken = '{"notes":"' + "z" * 1200 + '","n":[11,15 19]}'
    asked = provider(broken, '{"gaps": {"5": ","}}')
    found = answer.ask(Outside(store), "how many?", lambda data: data["n"], files={"a.png": png()})
    assert found.value == [11, 15, 19]
    assert "image/png" not in words(asked[1]) and len(words(asked[1])[0]) < len(broken) and "how many?" not in words(asked[1])[0]


# ------------------------------------------------------------------------------------------------ how it ends


@pytest.mark.parametrize("protocol, end", [
    ("openai", "length"), ("openai", "content_filter"), ("openai", "eos_token"), ("openai", None), ("ollama", "length"), ("anthropic", "max_tokens"),
    ("anthropic", "refusal"), ("anthropic", None), ("gemini", "MAX_TOKENS"), ("gemini", "SAFETY"), ("gemini", None)])
def test_an_answer_that_did_not_end_as_usual(store, provider, protocol, end):
    """A whole object counts, whatever the provider calls the end: some never say that a model was done. Half of one goes back with
    its text and with why it is only half, and so does one with a slip: nobody knows what was still to come."""
    channel(store, protocol=protocol)
    asked = provider(whole('{"n": 1}', end))
    assert answer.ask(Outside(store), "how many?", number).refused == 0 and len(asked) == 1
    for half in ('{"n": 1, "why": "bec', '{"n": 1, "why": ["because"]]}'):
        asked = provider(whole(half, end), '{"n": 2}')
        found = answer.ask(Outside(store), "how many?", number)
        again = words(asked[-1])[0]
        assert (found.value, found.refused) == (2, 1) and half in again and f"not finished ({end or ''}" in again
    before, log = len(asked), []
    provider(*[whole(half, end)] * 3)
    with pytest.raises(Problem, match=f"没有答完（.*{end or 'null'}") as cut:
        answer.ask(Outside(store, say=log.append), "how many?", number)
    assert cut.value.code == "ANSWER_REFUSED" and len(asked) == before + 3 and len(log) == 3
    provider(whole("", end))
    with pytest.raises(Problem, match=end or "null") as silent:
        answer.ask(Outside(store), "how many?", number)
    assert silent.value.code == "ANSWER_CUT_OFF" and len(asked) == before + 4, "there is nothing to send back"


def test_a_program_that_says_nothing_is_an_error_at_once_like_a_channel(store, provider, monkeypatch):
    """The questions of the 3D run are asked again: they are work with tools, and a part of a model has few attempts."""
    asked = []

    def silent(ctx, text, folder, **options):
        asked.append(options["scope"])
        return agent.Said("", Helper("program", "claude", "Claude Code"), complaint="no output was produced")

    monkeypatch.setattr(agent, "run_session", silent)
    for ask in (lambda: answer.ask(Outside(store), "how many?", number), lambda: answer.ask_once(Outside(store), "how many?")):
        with pytest.raises(Problem, match="Claude Code") as nothing:
            ask()
        assert (nothing.value.status, nothing.value.code) == (502, "AGENT_SILENT") and "no output was produced" in str(nothing.value)
    assert asked == [None, None]
    with pytest.raises(Problem) as nothing:
        answer.ask(Outside(store), "how many?", number, agent=True)
    assert nothing.value.code == "ANSWER_REFUSED" and asked[2:] == ["model_3d"] * 3


@pytest.mark.parametrize("bad, person, model", [
    ("I cannot help with that.", "The plan is not a valid JSON object: I cannot help with that.", "the answer is not a JSON object: I cannot help"),
    ('{"n": 1 2}', "The plan is not a valid JSON object (Expecting", "the answer is not a JSON object (Expecting"),
    ('{"n": 1, "n": 2}', "The plan has the field n twice", 'the answer is not a JSON object: the field "n" is there twice'),
    ('{"n": 1} {"n": 2}', "The plan contains extra JSON content", "the answer goes on after its JSON object has ended"),
    ("[1, 2]", "The top level of the plan must be a JSON object", "the answer is JSON, but not one object")])
def test_the_person_reads_in_their_language_why_an_answer_cannot_be_used(store, provider, bad, person, model):
    channel(store)
    log = []
    asked = provider(*[bad] * 3)
    with use_locale("en"), pytest.raises(Problem) as refused:
        answer.ask(Outside(store, say=log.append), "how many?", number)
    assert person in str(refused.value) and len(log) == 3 and all(person in line["text"] for line in log)
    assert f"was refused: {model}" in words(asked[1])[0]


@pytest.mark.parametrize("bad, code", [(httpx.Response(429, text="slow down"), "CHANNEL_UNUSABLE"), (httpx.Response(503, text="busy"), "CHANNEL_UNUSABLE")])
def test_a_service_that_is_busy_is_asked_again(store, provider, bad, code):
    channel(store)
    asked = provider(bad, '{"n": 1}')
    assert answer.ask(Outside(store), "how many?", number).value == 1 and len(asked) == 2
    asked = provider(bad, bad, bad)
    with pytest.raises(Problem) as end:
        answer.ask(Outside(store), "how many?", number)
    assert end.value.code == code and len(asked) == 5


@pytest.mark.parametrize("bad", [httpx.Response(401, text="bad key sk-test"), httpx.Response(400, text="no pictures here, sk-test")])
def test_a_refusal_is_told_at_once_and_without_the_key(store, provider, bad):
    channel(store)
    asked = provider(bad)
    with pytest.raises(Problem) as refused:
        answer.ask(Outside(store), "how many?", number)
    assert bad.text.split(" sk-")[0].rstrip(",") in str(refused.value) and "sk-test" not in str(refused.value) and len(asked) == 1


def test_outside_a_run_the_seconds_are_for_all_answers_together(store, provider, monkeypatch):
    channel(store)
    now = [100.0]
    monkeypatch.setattr(answer.time, "monotonic", lambda: now[0])

    def number_after_a_while(data):
        now[0] += 25
        return number(data)

    asked = provider('{"n": "?"}', '{"n": "?"}', '{"n": 1}')
    answer.ask(Outside(store), "how many?", number_after_a_while, seconds=60)
    assert [r.extensions["timeout"]["read"] for r in asked] == [60, 35, 10]


@pytest.mark.parametrize("takes", [25, 45])
def test_an_answer_that_was_refused_is_what_a_question_ends_with_when_its_time_is_up(store, program, monkeypatch, takes):
    """The next one could not be waited for, or not even asked for: what was wrong with the last one is the reason."""
    now, session = [100.0], agent.run_session
    monkeypatch.setattr(answer.time, "monotonic", lambda: now[0])

    def slow(*given, **options):
        if options["seconds"] < takes:
            raise net.TimeUp(504, "too slow", code="AGENT_TIMEOUT")
        now[0] += takes
        return session(*given, **options)

    monkeypatch.setattr(agent, "run_session", slow)
    program(*['{"n": "few"}'] * 3)
    with pytest.raises(Problem, match="n must be a whole number") as end:
        answer.ask(Outside(store), "how many?", number, seconds=45)
    assert end.value.code == "ANSWER_REFUSED" and "连续 1 次" in str(end.value)
    with pytest.raises(net.TimeUp):
        answer.ask(Outside(store), "how many?", number, seconds=20)


def test_nothing_is_asked_once_it_is_stopped(store, provider):
    channel(store)
    stop = threading.Event()

    def check(data):
        stop.set()
        raise ValueError("no")

    asked = provider('{"n": 1}', '{"n": 1}')
    with pytest.raises(Problem) as stopped:
        answer.ask(Outside(store, stopped=stop.is_set), "how many?", check)
    assert stopped.value.code == "TURN_CANCELLED" and len(asked) == 1


# ------------------------------------------------------------------------------------------------ the reader


def test_the_object_is_found_in_what_a_model_says(subtests):
    for text in [
        '{"a": [1, 2]}', '\ufeff{"a": [1, 2]}', '```json\n{"a": [1, 2]}\n```', '```\n{"a": [1, 2]}```', 'Here it is:\n{"a": [1, 2]}\nAnything else?',
        'Done.\n```json\n{"a": [1, 2]}\n```\nI hope {this} helps.', '{"a": [1, 2],}', '{"a": [1, 2]]}']:
        with subtests.test(text=text):
            assert reading.read(text) == {"a": [1, 2]}


def test_what_has_no_single_reading_is_not_made_up(subtests):
    for text in ["", "I cannot help with that.", "[1, 2]", '{"a": [1, 2', '{"a": 1}{"b": 2}', '{"a": 1, "a": 2}', '{"a": NaN}',
                                      '{"a": [1, 2}', '{"a": "x',
                                      # A wrong or missing bracket, and then the answer broke off: what came next would be lost without a word.
                                      '{"a": [{"x": 1}}, {"y": 2', '{"a": {"b": [{"x": 1}}, "c": 3, "d": [', '{"a": [[{"x": 1}}], [2']:
        with subtests.test(text=text):
            with pytest.raises(reading.Unreadable):
                reading.read(text)


def test_a_bracket_lost_before_the_next_field_is_put_back_where_only_one_place_is_left():
    row = [["box", "steel", 0, 0], ["box", "steel", 1, 0]]
    document = json.dumps({"rows": {"wall": {"poses": row, "joint": None}, "roof": {"poses": row, "joint": None}}}, separators=(",", ":"))
    lost = document.replace(']],"joint":null},"roof"', '],"joint":null},"roof"')
    assert lost != document and reading.read(lost) == json.loads(document)
    # Between two plain values nobody can tell where a row ended.
    with pytest.raises(reading.Unreadable):
        reading.read('{"rows":[[1,2,3,4,"a":1}')


@pytest.mark.parametrize("lost", [
    '{"patches": [{"id": "crate", "position": {"x": 1, "y": 0, "z": 2, "scale": 3}, {"id": "lamp", "position": {"x": 0, "y": 1, "z": 0}, "scale": 1}]}',
    '{"layers": [{"id": "spark", "size": {"from": 1, "to": 2, "delay": 5}, {"id": "smoke", "size": {"from": 1, "to": 3}, "delay": 9}]}',
])
def test_an_object_that_was_not_closed_is_not_ended_by_guess(lost):
    """Whether `scale` belongs to the position or to the patch, only the model knows."""
    with pytest.raises(reading.Unreadable):
        reading.read(lost)


def test_the_folder_of_a_question_is_gone_when_it_fails(store, program, monkeypatch):
    def fails(ctx, text, folder, **options):
        raise Problem(502, "the wheel came off", code="AGENT_FAILED")

    monkeypatch.setattr(agent, "run_session", fails)
    with pytest.raises(Problem, match="the wheel came off"):
        answer.ask(Outside(store), "how many?", number, files={"a.png": png()})
    assert not any(agent_files.scratch_root(store).iterdir())


@pytest.mark.parametrize("gives", ['{"n": 4}', "no answer at all"])
def test_a_program_that_takes_the_question_from_a_file_leaves_none_of_it_in_the_run(store, runs, tmp_path, gives):
    """What is asked may hold paid content, opened for this one question."""
    script, heard = tmp_path / "mine.py", tmp_path / "heard.txt"
    script.write_text(f"import shutil, sys\nshutil.copyfile(sys.argv[1], {str(heard)!r})\nprint({gives!r})\n", encoding="utf-8")
    programs.save_cli_settings(store, preferred_cli="custom", custom_cli_name="Mine", custom_cli_command=sys.executable,
                               custom_cli_args=f"{script} {{prompt_file}}", allow_unrestricted={"custom": True})
    asked = lambda: answer.ask_once(here(store), "how many of the sealed-away kind?", files={"a.png": png()})  # noqa: E731
    if gives.startswith("{"):
        assert in_a_step(runs, asked) == {"n": 4}
    else:
        with pytest.raises(reading.Unreadable):
            in_a_step(runs, asked)
    assert "sealed-away" in heard.read_text("utf-8")
    assert not [p for p in store.root.rglob("*") if p.is_file() and b"sealed-away" in p.read_bytes()]


def test_no_other_function_of_an_answer_runs_once_it_is_stopped(store, provider):
    channel(store)
    calls = [{"id": f"c{n}", "type": "function", "function": {"name": "carve", "arguments": json.dumps({"n": n})}} for n in range(3)]
    asked, carved = provider({"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": calls}}]}), []

    def carve(given):
        carved.append(given["n"])
        return {"ok": True}

    with pytest.raises(Problem) as stopped:
        chat.converse(Outside(store, stopped=lambda: bool(carved)), "You help.", [chat.Message("user", "carve three")],
                      [chat.Tool("carve", "Carves.", {"type": "object"}, carve)])
    assert stopped.value.code == "TURN_CANCELLED" and carved == [0] and len(asked) == 1


def test_how_often_a_turn_may_call_tools_follows_the_settings(store, provider, tmp_path):
    """A model that asks for the same thing for ever is stopped, and the person hears where the number stands."""
    channel(store)
    again = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}}]}
    tool = chat.Tool("look", "Looks.", {"type": "object"}, lambda given: {"ok": True})
    asked = provider(*[again] * 25)
    with changed(tmp_path, again__tools=3):
        found = chat.converse(Outside(store), "You help.", [chat.Message("user", "look")], [tool])
    assert len(asked) == len(found.tools) == 3 and "最多 3 次" in found.text and "运行限制" in found.text
    chat.converse(Outside(store), "You help.", [chat.Message("user", "look")], [tool])
    assert len(asked) == 3 + 20


def test_a_conversation_with_pictures_shows_them_with_the_last_message(store, provider):
    channel(store)
    asked = provider("a crate")
    found = chat.converse(Outside(store), "You help.", [chat.Message("user", "hello"), chat.Message("assistant", "welcome"),
                                                         chat.Message("user", "what is this?", (png(),))], [])
    assert (found.text, found.tools, found.by.id) == ("a crate", [], "own")
    text, shown = asked[0].sent["messages"][-1]["content"]
    assert "User: hello" in text["text"] and "Assistant: welcome" in text["text"] and text["text"].endswith("what is this?")
    assert shown["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(png()).decode()
