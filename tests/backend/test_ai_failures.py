"""What counts as a failure of an agent program, a model or a picture service, what the caller is told, and what is tried again.

The tables say it per way of asking: "good" for a result, else the status and the code of the error; "x3" when the program was started
or the provider was asked three times. A row that changes on purpose is changed here together with the code. Known to be wanted
otherwise: a judgement of a sound that was cut off is only noticed where it is no JSON any more.
"""
from __future__ import annotations

import json

import pytest

import ai_engines as engines
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import BRIEF_S, PROGRAMS, Cut, Work, WAIT_S, clock, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from workflow_fixture import wait_for

KEY = "sk-test-key"


def told(result, asked):
    """A result the way the tables put it."""
    times = f" x{asked}" if asked != 1 else ""
    if isinstance(result, engines.Problem):
        return f"{result.status} {result.code or ''}".strip() + times
    if isinstance(result, BaseException):
        return type(result).__name__ + times
    if isinstance(result, tuple):  # a part of an older 3D task: (what it broke off with, output, whether its time ran out)
        return ("time is up" if result[2] else "failed" if result[0] else "good") + times
    if isinstance(result, dict) and (result.get("stage") == "failed" or result.get("ok") is False):
        return "failed" + times
    return "good" + times


# ------------------------------------------------------------------------------------------------ programs


def gives_up(call):
    """It ends in good order and says itself that its work has failed."""
    lines = {"claude": [{"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "the wheel came off"}],
             "codex": [{"type": "turn.failed", "error": {"message": "the wheel came off"}}],
             "antigravity": [{"event": "result", "result": {"status": "ERROR", "error": "the wheel came off"}}]}[call.name]
    return [["say", json.dumps(line)] for line in lines]


PROGRAM = {
    "breaks off": lambda call: [["complain", "the wheel came off"], ["exit", 3]],
    "gives up": gives_up,
    "is silent": lambda call: [],
    "is cut off": lambda call: '{"parts": [{"id"',
    "refuses": lambda call: "I cannot help with that.",
    "refuses the key": lambda call: [["complain", "Invalid API key: please sign in"], ["exit", 1]],
    "asks to wait": lambda call: [["complain", "429 Too Many Requests"], ["exit", 1]],
}
REASONS = {"breaks off": "the wheel came off", "gives up": "the wheel came off", "refuses the key": "Invalid API key",
           "asks to wait": "429 Too Many Requests"}
FAILED, SILENT = "502 AGENT_FAILED", "502 AGENT_SILENT"
OUTCOMES = {
    "a session in a workshop":       (FAILED, FAILED, SILENT, "good", "good", FAILED, FAILED),
    "the assistant with a program":  (FAILED, FAILED, SILENT, "good", "good", FAILED, FAILED),
    "a session on a website":        (FAILED, FAILED, "good", "good", "good", FAILED, f"{FAILED} x7"),
    "a session that builds a model": (FAILED, FAILED, *("502 AGENT_NO_MODEL",) * 3, FAILED, f"{FAILED} x7"),
    "a 3D question":                 (FAILED, FAILED, *("502 ANSWER_REFUSED x3",) * 3, FAILED, f"{FAILED} x7"),
    "a question to a program":       (FAILED, FAILED, SILENT, "PlannerValidationError", "PlannerValidationError", FAILED, FAILED),
    "a picture of Codex":            ("503 CODEX_VFX_IMAGE",) * 7,
    "an older 3D task":              ("failed",) * 7,  # it has succeeded only once the agent has reported a model
    "a part of an older 3D task":    ("failed", "failed", "good", "good", "good", "failed", "failed"),
    "a critic":                      (*("502 CRITIC_NO_SCORE",) * 2, *("502 CRITIC_NO_SCORE x3",) * 3, "502 CRITIC_NO_SCORE", "502 CRITIC_NO_SCORE x3"),
}
LIMIT = 600.0  # where the caller says how long a program may take; the others keep their own


class Asking:
    """The ways a program is asked, with the seconds it may take."""

    def __init__(self, store, runs, tmp_path, found, cli):
        self.store, self.runs, self.tmp_path, self.found, self.cli = store, runs, tmp_path, found, cli
        (tmp_path / "given.png").write_bytes(png())

    def _part(self):
        folder = self.tmp_path / f"part-{len(list(self.tmp_path.iterdir()))}"
        folder.mkdir()
        return engines.part_of_old_job(self.store, "do it", folder, self.found[self.cli], cli=self.cli, cancel=engines.stop_event(), limit=LIMIT)

    def __call__(self, what):
        cli, store, picture = self.cli, self.store, self.tmp_path / "given.png"
        step = lambda job: lambda: engines.in_a_step(self.runs, job)  # noqa: E731
        return {
            "a session in a workshop": (LIMIT, lambda: engines.workshop_session(store, "do it", cli=cli, limit=LIMIT)),
            "the assistant with a program": (LIMIT, lambda: engines.assistant_session(store, "do it", cli=cli, talk="talk", limit=LIMIT)),
            "a session on a website": (LIMIT, step(lambda: engines.website_session("do it", self.tmp_path, cli=cli, limit=LIMIT))),
            "a session that builds a model": (LIMIT, step(lambda: engines.model_session("do it", cli=cli, limit=LIMIT))),
            "a 3D question": (LIMIT, step(lambda: engines.model_question("do it", cli=cli, limit=LIMIT))),
            "a question to a program": (LIMIT, lambda: engines.program_question(store, "do it", cli=cli, limit=LIMIT)),
            "a picture of Codex": (480.0, step(lambda: engines.picture_of_codex("do it"))),
            "an older 3D task": (LIMIT, lambda: engines.old_job(store, "do it", picture, cli=cli, limit=LIMIT)),
            "a part of an older 3D task": (LIMIT, self._part),
            "a critic": (120.0, lambda: engines.critic(store, picture, who=cli)),
        }[what]


@pytest.fixture
def asking(store, runs, tmp_path, programs, monkeypatch):
    def made(cli):
        engines.programs_allowed(store, cli)
        return Asking(store, runs, tmp_path, found, cli)

    for pauses in (engines.SESSION_PAUSES, engines.OUTSIDE_PAUSES):
        monkeypatch.setattr(*pauses, (0,) * len(getattr(*pauses)))
    found = programs(*PROGRAMS)
    return made


CLIS = {"a picture of Codex": ("codex",), "a critic": ("claude", "codex")}


@needs_programs
@pytest.mark.parametrize("what, cli", [(what, cli) for what in OUTCOMES for cli in CLIS.get(what, ("claude", "codex", "antigravity"))])
def test_a_program_that_fails(asking, place, what, cli):
    asked, found = asking(cli), {}
    for how, says in PROGRAM.items():
        place.calls.clear()
        place.answer = says
        result = Work(asked(what)[1]).result()
        found[how] = told(result, len(place.of("program")))
        if how in REASONS and what != "a picture of Codex":  # that one only says to look at the sign-in and the quota
            said = result.get("error") if isinstance(result, dict) else result[0] if isinstance(result, tuple) else str(result)
            assert REASONS[how] in said
    assert found == dict(zip(PROGRAM, OUTCOMES[what]))


OVER_TIME = {
    "a session in a workshop": "504 AGENT_TIMEOUT", "the assistant with a program": "504 AGENT_TIMEOUT", "a session on a website": "504 AGENT_TIMEOUT",
    "a session that builds a model": "504 AGENT_TIMEOUT", "a 3D question": "504 AGENT_TIMEOUT", "a question to a program": "504 AGENT_TIMEOUT",
    "a picture of Codex": "503 CODEX_VFX_IMAGE", "an older 3D task": "failed", "a part of an older 3D task": "time is up"}


@needs_programs
@pytest.mark.parametrize("what, cli", [(what, CLIS.get(what, ("claude", "codex", "antigravity"))[i % len(CLIS.get(what, "..."))])
                                       for i, what in enumerate(OVER_TIME)])
def test_a_program_that_takes_too_long(asking, place, clock, what, cli):
    """It is ended when its time is up and not before, and is not started again. (The limit of a critic is in the records of the calls.)"""
    place.answer = lambda call: [["child", 0], ["stay", 0]]
    limit, ask = asking(cli)(what)
    work = Work(ask)
    wait_for(lambda: len(place.of("child", "stay")) == 2, WAIT_S)
    clock.watched(work)
    clock.forward(limit - 2 * WAIT_S)
    assert not place.of("stay")[0].gone.wait(1 + BRIEF_S) and not work.over()  # each of them looks at the time once a second
    clock.forward(3 * WAIT_S)
    result = work.result()
    assert place.of("stay")[0].gone.wait(WAIT_S)
    assert told(result, len(place.of("program"))) == OVER_TIME[what]


@needs_programs
def test_a_model_that_was_finished_when_the_time_was_up_counts(asking, place, clock):
    place.answer = lambda call: [["leave", ["output.glb", "Z2xURg=="]], ["leave", ["build.py", "cGFzcw=="]], ["stay", 0]]
    limit, ask = asking("claude")("a session that builds a model")
    work = Work(ask)
    wait_for(lambda: place.of("stay"), WAIT_S)
    clock.watched(work)
    clock.forward(limit + 1)
    assert told(work.result(), len(place.of("program"))) == "good"


USED_A_TOOL = {"claude": {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {}}]}},
               "codex": {"type": "item.completed", "item": {"type": "mcp_tool_call", "tool": "model_3d", "status": "completed"}},
               "antigravity": {"event": "tool_call", "tool": "read_file"}}


@needs_programs
@pytest.mark.parametrize("cli", USED_A_TOOL)
def test_a_step_starts_a_program_again_only_when_it_has_done_nothing(asking, place, cli):
    """And after these pauses, for as long as a service usually needs to come back."""
    ask = asking(cli)("a 3D question")[1]
    answers = iter([[["complain", "503 Service Unavailable"], ["exit", 1]], [["complain", "overloaded_error"], ["exit", 1]]])
    place.answer = lambda call: next(answers, '{"parts": []}')
    assert Work(ask).result() == {"parts": []} and len(place.of("program")) == 3
    place.calls.clear()
    place.answer = lambda call: [["say", json.dumps(USED_A_TOOL[cli])], ["complain", "503 Service Unavailable"], ["exit", 1]]
    assert told(Work(ask).result(), len(place.of("program"))) == FAILED


def test_the_pauses_before_a_program_is_started_again():
    assert getattr(*engines.SESSION_PAUSES) == (5.0, 15.0, 40.0, 120.0, 300.0, 600.0)
    assert getattr(*engines.OUTSIDE_PAUSES) == (5.0, 15.0), "somebody is waiting there"


# ------------------------------------------------------------------------------------------------ providers

ANSWER = '{"parts": [], "clip_a.wav": {"realism": 4, "fit": 4, "production": 4, "usable": 4}, "criticScore": 40, "verdict": "a crate", "defects": []}'


def cut_off(call, text):
    """What it has said when it reached the most it may say."""
    if call.path.endswith("/chat/completions"):
        return {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": text}}]}
    if call.path.endswith("/v1/messages"):
        return {"content": [{"type": "text", "text": text}], "stop_reason": "max_tokens"}
    if call.path.endswith("/responses"):
        return {"id": "resp-1", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
    return {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"role": "model", "parts": [{"text": text}]}}]}


def refuses(call):
    if call.path.endswith("/chat/completions"):
        return {"choices": [{"finish_reason": "content_filter", "message": {"role": "assistant", "content": ""}}]}
    if call.path.endswith("/v1/messages"):
        return {"content": [], "stop_reason": "refusal"}
    if call.path.endswith("/responses"):
        return {"id": "resp-1", "status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "No."}]}]}
    return {"candidates": [{"finishReason": "SAFETY"}]}


def error(status, words):
    return lambda call: (status, {"error": {"message": words}})


PROVIDER = {
    "breaks off": lambda call: Cut(),
    "breaks off in the middle": lambda call: Cut(200),
    "is silent": lambda call: "" if call.kind == "chat" else {"content": []} if call.path.endswith("/mcp") else {},
    "takes too long": lambda call: None,
    "is cut off": lambda call: cut_off(call, ANSWER[:12]) if call.kind == "chat" else {},
    "is cut off after the JSON": lambda call: cut_off(call, ANSWER) if call.kind == "chat" else {},
    "refuses": lambda call: refuses(call) if call.kind == "chat" else (400, {"error": {"message": "against the rules"}}),
    "refuses the key": error(401, f"Incorrect API key provided: {KEY}"),
    "asks to wait": error(429, "Rate limit reached"),
    "is overloaded": error(503, "Overloaded"),
}
UNUSABLE, CUT_OFF, NO_SCORE, NOT_HEARD = "503 CHANNEL_UNUSABLE", "502 ANSWER_CUT_OFF", "502 CRITIC_NO_SCORE", "503 SFX_JUDGE_FAILED"
# (name of the way of asking, protocols that behave alike): what comes of each of the above
PROVIDED = {
    ("a question", ("openai", "anthropic", "gemini", "ollama")):
        (*(f"{UNUSABLE} x3",) * 2, UNUSABLE, UNUSABLE, *(CUT_OFF,) * 3, UNUSABLE, *(f"{UNUSABLE} x3",) * 2),
    ("the assistant", ("openai", "anthropic", "gemini", "ollama")):
        (*(UNUSABLE,) * 4, *(CUT_OFF,) * 3, *(UNUSABLE,) * 3),
    ("the assistant", ("responses",)):  # its refusal comes with words, and these are the reply
        (*(UNUSABLE,) * 4, CUT_OFF, CUT_OFF, "good", *(UNUSABLE,) * 3),
    ("listening", ("gemini",)): (*(NOT_HEARD,) * 5, "good", *(NOT_HEARD,) * 4),
    ("a critic", ("openai", "anthropic", "gemini")): (*(f"{NO_SCORE} x3",) * 2, *(NO_SCORE,) * 6, *(f"{NO_SCORE} x3",) * 2),
    ("a picture", ("openai_image", "gemini_image")): (*("502",) * 6, "400 IMAGE_REFUSED", "401", "429", "502 IMAGE_REFUSED"),
    ("a picture", ("mcp_image",)): ("502", "waits for ever", *("502",) * 8),
    ("the list of models", ("openai", "anthropic", "gemini")): ("failed", "failed", "good", "failed", "good", "good", *("failed",) * 4),
}
WAYS = [(way, protocol) for way, protocols in PROVIDED for protocol in protocols]
ADDRESS = {"openai": "/v1", "openai_image": "/v1", "mcp_image": "/mcp"}


@pytest.fixture
def ask_provider(store, place, programs, tmp_path, only_this_computer, monkeypatch):
    """`ask(way, protocol)` sets up the channel and gives the function that asks it."""
    monkeypatch.setenv("ASSET_STUDIO_SFX_JUDGE", "model")
    monkeypatch.setattr(*engines.OUTSIDE_PAUSES, (0,) * len(getattr(*engines.OUTSIDE_PAUSES)))
    programs()
    (tmp_path / "given.png").write_bytes(png())

    def made(way, protocol):
        address = "https://api.openai.com/v1" if protocol == "responses" else place.at("own", ADDRESS.get(protocol, ""))
        engines.channel(store, "own", address, protocol="openai" if protocol == "responses" else protocol, key=KEY,
                        capability="image" if way == "a picture" else "dialogue", model="draw" if protocol == "mcp_image" else "model-a")
        return {
            "a question": lambda: engines.question(store, "do it"),
            "the assistant": lambda: engines.conversation(store, "do it"),
            "listening": lambda: engines.listening(store, [b"RIFF one"], "a knock"),
            "a critic": lambda: engines.critic(store, tmp_path / "given.png", who="byok"),
            "a picture": lambda: engines.picture(store, "do it"),
            "the list of models": lambda: engines.models_of(store, "own"),
        }[way]

    return made


@pytest.mark.parametrize("way, protocol", WAYS)
def test_a_provider_that_fails(ask_provider, place, only_this_computer, way, protocol):
    """A question is asked again when the service broke off, is overloaded or asks to wait. Everything else is told at once."""
    ask, found = ask_provider(way, protocol), {}
    wanted = dict(zip(PROVIDER, next(row for (name, protocols), row in PROVIDED.items() if name == way and protocol in protocols)))
    for how, says in PROVIDER.items():
        if wanted[how] == "waits for ever":  # the test after this one
            found[how] = wanted[how]
            continue
        place.calls.clear()
        slow = how == "takes too long"
        only_this_computer.shorten = 1.5 if slow else None  # the real limits are in the records of the calls
        held = place.hold() if slow else None
        place.answer = says
        result = Work(ask).result()
        if held:
            held.release()
        found[how] = told(result, len(place.of("chat", "picture", "list")))
    assert found == wanted


class WaitsForEver(Exception):
    pass


@pytest.mark.xfail(strict=True, raises=WaitsForEver, reason="ai_keys: the MCP session does not notice that the answer to its call was cut short, "
                                                            "and nothing limits how long it waits")
def test_a_picture_server_whose_answer_breaks_off_in_the_middle(ask_provider, place, only_this_computer):
    ask = ask_provider("a picture", "mcp_image")
    only_this_computer.shorten = 1.5
    place.answer = PROVIDER["breaks off in the middle"]
    work = Work(ask)
    wait_for(lambda: place.of("picture") and place.of("picture")[0].answered, WAIT_S)
    work._threads[0].join(5)
    if not work.over():
        raise WaitsForEver()
    assert told(work.result(), len(place.of("picture"))) == "502"


class KeyShown(Exception):
    pass


SHOWN = pytest.mark.xfail(strict=True, raises=KeyShown, reason="the refusal of a provider is passed on as it is, with the key when that is in it")


@pytest.mark.parametrize("way, protocol", [
    ("a question", "openai"), ("the assistant", "openai"), ("a critic", "openai"),
    pytest.param("a picture", "openai_image", marks=SHOWN), pytest.param("a picture", "gemini_image", marks=SHOWN),
    ("the list of models", "openai")])
def test_no_error_carries_the_key(ask_provider, place, way, protocol):
    place.answer = PROVIDER["refuses the key"]
    result = Work(ask_provider(way, protocol)).result()
    assert told(result, 1) != "good"
    said = result["message"] if isinstance(result, dict) else str(result)
    assert "Incorrect API key provided" in said, "the words of the provider"
    if KEY in said:
        raise KeyShown()
