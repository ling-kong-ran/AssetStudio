"""What every way of asking an AI carries, compared with a file per case in fixtures/ai_calls (see ai_records.py).

A difference here is a change of what the person gets: another model or effort, fewer tools or skills, a shorter time limit, a
request in another form. It is recorded anew only when it is meant.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
from PIL import Image

import ai_engines as engines
import ai_records as records
import joint_fixtures
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import PICTURE, PROGRAMS, codex_draws, in_turn, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import (
    agent_model_jobs, concept_guide, live_turns, model_critic, planner, provider_login, run_program, website_task,
)
from core_daemon.store import read_token
from core_daemon.vfx import design

BRIEF = "Make a crate.\nIt is \"old\" & made of 100% oak."
SCHEMA = {"type": "object", "properties": {"parts": {"type": "array", "items": {"type": "string"}}}, "required": ["parts"], "additionalProperties": False}


@pytest.fixture
def here(store, tmp_path, monkeypatch, place, programs):
    """Every stand-in program in place, and what differs from one computer to the next."""
    records.surroundings(monkeypatch)
    found = programs(*PROGRAMS)
    engines.programs_allowed(store, custom=found["custom"])
    limits = []
    run = run_program.run

    def watched(*args, **options):
        limits.append(options["timeout"])
        return run(*args, **options)

    monkeypatch.setattr(run_program, "run", watched)

    def written(call, limit=None):
        plain = records.Plain({call.cwd: "<folder>", str(store.root): "<library>", str(tmp_path): "<home of the test>",
                               str(records.REPO): "<app>", read_token(store.root): "<token>", f":{place.port}": ":<port>"})
        started = len(place.of("program"))  # `call` is the first of these, which may have been followed by others
        return records.of_program(call, plain, limit=limits[-started] if limits else limit)

    def record(case, *, limit=None):
        """The one program that was started. `limit` for an engine that does not start it with `run_program`: test_ai_failures.py
        measures these."""
        (call,) = place.of("program")
        records.compare(case, written(call, limit))

    record.record, record.programs = written, found
    return record


every = pytest.mark.parametrize("cli", PROGRAMS)


@needs_programs
@every
def test_a_session_of_the_assistant(store, here, cli):
    engines.assistant_session(store, BRIEF, cli=cli, talk="talk", limit=3600)
    here(f"assistant/{cli}")


@needs_programs
def test_the_next_message_to_the_assistant(store, here, place):
    """Claude Code goes on with its own conversation."""
    engines.assistant_session(store, BRIEF, cli="claude", talk="talk", limit=3600)
    place.calls.clear()
    engines.assistant_session(store, "Paint it.", cli="claude", talk="talk", limit=3600)
    here("assistant/claude, the next message")


def turn_of(store, cli, **more):
    return live_turns.create(BRIEF, store=store, scope="vfx", cli=cli, **more)[0]["id"]


@needs_programs
@every
def test_a_session_in_a_workshop(store, here, cli, tmp_path):
    engines.workshop_session(store, BRIEF, cli=cli, folder=tmp_path / "work", turn=turn_of(store, cli), limit=3600)
    here(f"workshop/{cli}")


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex"])
def test_a_session_in_a_workshop_that_is_tried_again(store, here, place, cli, tmp_path):
    """It is a new session that is told what the first one said and made."""
    turn = turn_of(store, cli, retry_spec={"kind": "workflow"})
    place.answer = in_turn([["say", '{"type": "assistant", "message": {"content": [{"type": "text", "text": "Half of it stands."}]}}'],
                            ["leave", ["half.py", "cHJpbnQoMSk="]], ["exit", 3]], None)
    with pytest.raises(engines.Problem) as broken:
        engines.workshop_session(store, BRIEF, cli=cli, folder=tmp_path / "work", turn=turn, limit=3600)
    live_turns.finish(turn, status="failed", error=str(broken.value))
    live_turns.reopen(store, turn)
    place.calls.clear()
    engines.workshop_session(store, BRIEF, cli=cli, folder=tmp_path / "work", turn=turn, limit=3600)
    here(f"workshop/{cli}, tried again")


@pytest.fixture
def inputs(tmp_path):
    """The files a step hands to its model."""
    (tmp_path / "given.json").write_text('{"height": 1.5, "name": "crate"}', encoding="utf-8")
    (tmp_path / "given.png").write_bytes(PICTURE)
    return {"measures.json": tmp_path / "given.json", "concept.png": tmp_path / "given.png"}


@needs_programs
@every
def test_a_question_of_a_3d_run(runs, here, place, cli, inputs):
    place.text = '{"parts": ["lid"]}'
    assert engines.in_a_step(runs, lambda: engines.model_question(BRIEF, cli=cli, files=inputs, schema=SCHEMA)) == {"parts": ["lid"]}
    here(f"question of a 3D run/{cli}")


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex"])
def test_a_question_of_a_3d_run_asked_again(runs, here, place, cli, inputs):
    """The answer was refused, so the reason and the answer go along."""
    def check(answer):
        if not answer["parts"]:
            raise ValueError("Name at least one part")
        return answer

    place.answer = in_turn('{"parts": []}', '{"parts": ["lid"]}')

    def ask():
        engines.model_question(BRIEF, cli=cli, files=inputs, schema=SCHEMA, check=check)
        del place.calls[0]

    engines.in_a_step(runs, ask)
    here(f"question of a 3D run/{cli}, answer refused")


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex"])
def test_a_slip_in_the_json_is_sent_back_alone(runs, here, place, cli, inputs):
    """Without the task and its pictures: only the place where the document broke."""
    lids = ", ".join(f'{{"id": "part-{i}", "shape": "a board"}}' for i in range(40))
    place.answer = in_turn(f'{{"parts": [{lids} "id": "last"}}], "n": 1}}', "I cannot.")

    def ask():
        with pytest.raises(engines.Problem):
            engines.model_question(BRIEF, cli=cli, files=inputs, schema=SCHEMA)
        del place.calls[0], place.calls[1:]

    engines.in_a_step(runs, ask)
    here(f"question of a 3D run/{cli}, slip in the JSON")


def leaves_a_model(call):
    return [["leave", ["output.glb", ""]], ["leave", ["build.py", "cHJpbnQoMSk="]], ["say", "done"]]


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex", "antigravity"])
def test_edits_proposed_for_a_model_of_the_library(store, here, place, cli):
    """No step tells the program what to know, so it gets the skills, and Codex the tool to read them with."""
    engines.programs_allowed(store, cli)
    place.text = '{"ops": []}'
    assert engines.edits_of_a_library_model(store, BRIEF, parts={"lid", "box"}, materials={"wood"}) == {"ops": []}
    here(f"edits of a library model/{cli}")


@needs_programs
@every
def test_a_session_that_builds_a_model(runs, here, place, cli, inputs):
    place.answer = leaves_a_model
    engines.in_a_step(runs, lambda: engines.model_session(BRIEF, cli=cli, files=inputs))
    here(f"session that builds a model/{cli}")


@needs_programs
@every
def test_a_plain_question(store, here, place, cli):
    place.text = '{"parts": []}'
    engines.program_question(store, BRIEF, cli=cli)
    here(f"plain question/{cli}")


@needs_programs
@every
def test_a_plain_question_with_a_picture_a_form_and_a_model(store, here, place, cli):
    place.text = '{"parts": []}'
    engines.program_question(store, "Use view_file to inspect the picture ./study.png.\n" + BRIEF, cli=cli, model="gemini-4-neon-low", picture=PICTURE, schema=SCHEMA)
    here(f"plain question with a picture/{cli}")


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex", "antigravity"])
def test_a_session_on_a_website(runs, here, cli):
    """It has the page and nothing else."""
    engines.in_a_step(runs, lambda: engines.website_session(BRIEF, engines.gates.context().new_dir(), cli=cli))
    here(f"website/{cli}")


@needs_programs
@every
def test_a_task_of_the_older_3d_family(store, here, cli, inputs):
    engines.old_job(store, BRIEF, inputs["concept.png"], cli=cli, limit=900)
    here(f"older 3D task/{cli}", limit=900)


@needs_programs
@every
def test_a_part_of_a_task_of_the_older_3d_family(store, here, cli, tmp_path):
    (tmp_path / "work").mkdir()
    engines.part_of_old_job(store, BRIEF, tmp_path / "work", here.programs[cli], cli=cli, cancel=engines.stop_event(), limit=900)
    here(f"part of an older 3D task/{cli}", limit=900)


@needs_programs
@pytest.mark.parametrize("references", [0, 2])
def test_a_picture_of_codex(runs, here, place, references, tmp_path):
    place.answer = codex_draws
    given = []
    for i in range(references):
        given.append(tmp_path / f"given-{i}.png")
        given[-1].write_bytes(png(32 + i))
    engines.in_a_step(runs, lambda: engines.picture_of_codex(BRIEF, references=given))
    here(f"picture/codex, {references} references", limit=480)


@needs_programs
@pytest.mark.parametrize("cli", ["claude", "codex"])
def test_a_program_as_critic_of_the_older_3d_family(store, here, place, cli, inputs):
    place.answer = lambda call: [["say", '{"criticScore": 88, "defects": [], "verdict": "good"}']]
    assert engines.critic(store, inputs["concept.png"], who=cli)["vlmRawScore"] == 88
    here(f"critic/{cli}", limit=120)


# ------------------------------------------------------------------------------------------------ requests to providers


@pytest.fixture
def asked(store, place, only_this_computer):
    """Records what the provider was sent: one request, or several of a kind that belong together."""
    def record(case, *kinds, last=False):
        calls = place.of(*(kinds or ("chat", "picture", "list")))
        plain = records.Plain({"sk-test-key": "<key>", str(store.root): "<library>", f":{place.port}": ":<port>"})
        rows = [records.of_request(call, plain, limit=limit) for call, limit in zip(calls, only_this_computer)]
        records.compare(case, rows[-1] if last or len(rows) == 1 else {"requests": rows})

    return record


CHATS = {"openai": "/v1", "ollama": "/v1", "anthropic": "", "gemini": ""}
chats = pytest.mark.parametrize("protocol", CHATS)


@chats
@pytest.mark.parametrize("shown", ["", " with a picture"])
def test_a_question_to_a_channel(store, place, asked, protocol, shown):
    engines.channel(store, "own", place.at("own", CHATS[protocol]), protocol=protocol)
    place.text = '{"parts": []}'
    engines.question(store, "Use view_file to inspect the supplied ./study.png in the current directory.\n" + BRIEF, picture=PICTURE if shown else None)
    asked(f"question to a channel/{protocol}{shown}")


@pytest.fixture
def shown(store):
    """A picture the person has attached to a message."""
    folder = store.root / "agent_attachments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sketch.png").write_bytes(PICTURE)
    return [{"name": "sketch.png", "path": str(folder / "sketch.png"), "kind": "image"}]


TOOL_ASKED_FOR = {
    "openai": {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "reasoning_content": "kept", "tool_calls": [
        {"id": "call-1", "type": "function", "function": {"name": "remove_vfx_item", "arguments": '{"id": "fx-1"}'}}]}}]},
    "responses": {"status": "completed", "output": [{"type": "reasoning", "id": "thought-1", "encrypted_content": "kept"}, {
        "type": "function_call", "call_id": "call-1", "name": "remove_vfx_item", "arguments": '{"id": "fx-1"}'}]},
    "anthropic": {"stop_reason": "tool_use", "content": [{"type": "thinking", "thinking": "", "signature": "kept"}, {
        "type": "tool_use", "id": "call-1", "name": "remove_vfx_item", "input": {"id": "fx-1"}}]},
    "gemini": {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"thoughtSignature": "kept", "functionCall": {
        "id": "call-1", "name": "remove_vfx_item", "args": {"id": "fx-1"}}}]}}]},
}
TOOL_ASKED_FOR["ollama"] = TOOL_ASKED_FOR["openai"]


@pytest.mark.parametrize("protocol", [*CHATS, "responses"])
def test_a_conversation_with_a_channel(store, place, asked, shown, protocol):
    """The second request of a turn: what was said before, the picture, the tools and what one of them did."""
    if protocol == "responses":  # spoken with this one address
        engines.channel(store, "own", "https://api.openai.com/v1")
    else:
        engines.channel(store, "own", place.at("own", CHATS[protocol]), protocol=protocol)
    place.answer = in_turn(TOOL_ASKED_FOR[protocol], "Removed.")
    before = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hello!"}]
    assert engines.conversation(store, BRIEF, history=before, attachments=shown) == "Removed."
    asked(f"conversation with a channel/{protocol}", last=True)


def test_the_judge_of_sounds(store, place, asked, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_JUDGE", "model")
    engines.channel(store, "own", place.at("own"), protocol="gemini")
    score = {"heard": "a knock", "events": 1, "realism": 7, "fit": 7, "production": 7, "usable": 7, "defects": []}
    place.text = json.dumps({"clip_a.wav": score, "clip_b.wav": score})
    assert len(engines.listening(store, [b"RIFF one" * 20, b"RIFF other" * 20], "a knock on wood")) == 2
    asked("question to a channel/gemini that listens")


@pytest.mark.parametrize("protocol", ["openai", "anthropic", "gemini"])
def test_a_channel_as_critic_of_the_older_3d_family(store, place, asked, protocol, tmp_path):
    engines.channel(store, "own", place.at("own", CHATS[protocol]), protocol=protocol)
    place.text = '{"criticScore": 88, "defects": [], "verdict": "good"}'
    (tmp_path / "sheet.png").write_bytes(PICTURE)
    assert engines.critic(store, tmp_path / "sheet.png", who="byok")["vlmRawScore"] == 88
    asked(f"critic/{protocol}")


def test_ollama_as_critic_of_the_older_3d_family(store, place, asked, tmp_path):
    """It is asked what it has, what that can do, and then for its opinion."""
    place.answer = lambda call: '{"criticScore": 88, "defects": [], "verdict": "good"}' if call.path.endswith("/chat/completions") else None
    (tmp_path / "sheet.png").write_bytes(PICTURE)
    assert engines.critic(store, tmp_path / "sheet.png", who="ollama")["vlmRawScore"] == 88
    asked("critic/ollama")


PAINTERS = {"openai_image": "/v1", "gemini_image": "", "mcp_image": "/mcp"}


@pytest.mark.parametrize("protocol", PAINTERS)
@pytest.mark.parametrize("references", [0, 1, 2])
def test_a_picture_from_a_channel(store, place, asked, protocol, references, tmp_path):
    engines.channel(store, "painter", place.at("painter", PAINTERS[protocol]), protocol=protocol, capability="image", model="draw")
    given = []
    for i in range(references):
        given.append(tmp_path / f"given-{i}.png")
        given[-1].write_bytes(png(32 + i))
    assert engines.picture(store, BRIEF, references=given)
    asked(f"picture/{protocol}, {references} references")


@pytest.mark.parametrize("size", ["1024x1024", "4096x4096"])
@pytest.mark.parametrize("protocol", PAINTERS)
def test_the_size_the_person_chose_for_a_channel(store, place, protocol, size):
    engines.channel(store, "painter", place.at("painter", PAINTERS[protocol]), protocol=protocol, capability="image", model="draw", size=size)
    engines.picture(store, BRIEF)
    (call,) = place.of("picture")
    if protocol == "gemini_image":  # it draws at about a thousand pixels unless it is told otherwise
        assert call.body["generationConfig"].get("imageConfig") == {"1024x1024": None, "4096x4096": {"imageSize": "4K"}}[size]
    else:
        assert (call.body["params"]["arguments"] if protocol == "mcp_image" else call.body)["size"] == size


@pytest.mark.parametrize("protocol", [*CHATS, *PAINTERS])
def test_the_list_of_models_of_a_channel(store, place, asked, protocol):
    """The closed repository calls this one too."""
    address = place.at("own", {**CHATS, **PAINTERS}[protocol])
    engines.channel(store, "own", address, protocol=protocol, capability="image" if protocol in PAINTERS else "dialogue")
    found = engines.models_of(store, "own")
    assert found["ok"] and found["models"] == (["draw"] if protocol == "mcp_image" else ["model-a"])
    if protocol != "mcp_image":
        asked(f"list of models/{protocol}")


# ------------------------------------------------------------------------------------------------ who asks


def signed_in(store, monkeypatch):
    monkeypatch.setattr(store, "provider_worker", lambda: {"online": True})
    monkeypatch.setattr(website_task, "ask", lambda *_: {
        "ok": True, "hasCookies": True, "url": "https://example.invalid", "title": "A page", "text": "Welcome", "elements": []})
    return provider_login.check(store, "tripo")


def looked_at(store, tmp_path):
    joint_fixtures.chest(tmp_path / "chest.glb")
    (tmp_path / "concept.png").write_bytes(png(256))
    return model_critic.review(store, tmp_path / "chest.glb", tmp_path / "concept.png")


ASKS = {
    "a motion from words": lambda store, **_: planner.plan_motion("a jump", store=store),
    "a sound from words": lambda store, **_: planner.plan_sound("a knock", store=store),
    "a change of the scene": lambda store, **_: planner.plan_scene_edit("move the crate", {"actors": []}, 0, store=store),
    "the design of an effect": lambda store, **_: design.plan(store, "a spark"),
    "the check of a concept picture": lambda store, tmp_path, **_: concept_guide.check(Image.new("RGB", (900, 900), "white"), store=store),
    "the review of a model": lambda store, tmp_path, **_: looked_at(store, tmp_path),
    "the budget of a model": lambda store, **_: agent_model_jobs.estimate_modeling_budget(store, prompt="a crate"),
    "whether the person is signed in": lambda store, monkeypatch, **_: signed_in(store, monkeypatch),
}


@needs_programs
@pytest.mark.parametrize("who", ASKS)
def test_the_model_and_the_time_each_question_of_the_app_gets(store, place, here, asked, who, tmp_path, monkeypatch, only_this_computer):
    """With each program the owner uses, and with a dialogue channel. The words are the caller's own and stand for themselves."""
    place.text = "I cannot."  # what comes back decides nothing here

    def first_call():
        with contextlib.suppress(engines.Problem, planner.PlannerValidationError):
            ASKS[who](store=store, tmp_path=tmp_path, monkeypatch=monkeypatch)
        calls = place.of("program", "chat")
        if not calls:
            return "nobody is asked"
        call = calls[0]
        place.calls.clear()
        if call.kind == "program":
            return records.in_short(here.record(call))
        return records.in_short(records.of_request(call, records.Plain({}), limit=only_this_computer[0]))

    found = {}
    for cli in ("antigravity", "claude", "codex"):
        engines.programs_allowed(store, cli)
        found[cli] = first_call()
    engines.channel(store, "own", place.at("own"), protocol="anthropic")
    found["codex, and a dialogue channel"] = first_call()
    records.compare(f"who asks/{who}", found)


def test_every_folder_of_records_belongs_to_a_test():
    source = Path(__file__).read_text(encoding="utf-8")
    assert [folder.name for folder in records.RECORDS.iterdir() if f'"{folder.name}/' not in source] == []
