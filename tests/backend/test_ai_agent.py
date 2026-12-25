"""One session of an agent program, and the work a workshop has done by one."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

import ai_engines as engines
from ai_engines import in_a_step, runs, store  # noqa: F401
from ai_stand_ins import WAIT_S, in_turn, needs_programs, only_this_computer, place, programs  # noqa: F401
from core_daemon import agent_cli, ai, live_turns, studio_agent
from core_daemon.ai import agent, net
from core_daemon.ai.commands import UNTRUSTED_CONTENT_NOTICE
from core_daemon.ai.reading import Unusable
from core_daemon.ai.work import Outside
from core_daemon.store import Problem
from limits_fixture import changed
from workflow_fixture import wait_for

pytestmark = needs_programs
LAST = {"type": "result", "subtype": "success", "is_error": False, "result": "The bell stands."}
READ = {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.png"}}]}}


def says(*events, then=()):
    return [*(["say", json.dumps(event)] for event in events), *then]


def always(steps):
    return lambda _call: steps


@pytest.fixture
def ready(store, programs):  # noqa: F811
    found = programs("claude", "codex", "gemini")
    engines.programs_allowed(store, "claude")
    return found


def session(store, folder, text="Make a bell.", *, ctx=None, **options):  # noqa: F811
    folder.mkdir(exist_ok=True)
    return agent.run_session(ctx or Outside(store), text, folder, **{"scope": "vfx", "seconds": 60, **options})


def turn(store, scope="vfx", **more):  # noqa: F811
    return live_turns.create("Make a bell.", store=store, scope=scope, cli="claude", **more)[0]["id"]


# ------------------------------------------------------------------------------------------------ one session


def test_what_a_session_came_to(store, ready, place, tmp_path):  # noqa: F811
    place.answer = always(says({"type": "system", "subtype": "init", "session_id": "talk-1"}, READ, LAST, then=[["complain", "a warning"]]))
    said = session(store, tmp_path / "work", models={"claude": "large", "codex": "other"})
    assert (said.text, said.session, said.complaint) == ("The bell stands.", "talk-1", "a warning")
    assert (said.by.kind, said.by.id, said.by.label, said.by.model) == ("program", "claude", "Claude Code", "large")
    assert [tool["tool"] for tool in said.tools] == ["Read"]


def test_the_program_that_is_asked(store, ready, place, tmp_path):  # noqa: F811
    asked = [session(store, tmp_path / "work", ctx=Outside(store, program=of_ctx), program=named).by.id
             for of_ctx, named in ((None, None), ("codex", None), ("codex", "gemini"))]
    assert asked == ["claude", "codex", "gemini"] == [call.name for call in place.of("program")]
    with pytest.raises(Problem) as missing:
        session(store, tmp_path / "work", program="qwen")
    assert missing.value.code == "NO_AGENT_CLI" and len(place.of("program")) == 3, "nobody else takes its place"


def test_an_unknown_scope_starts_nothing(store, ready, place, tmp_path):  # noqa: F811
    with pytest.raises(ValueError, match="no such scope: effects"):
        session(store, tmp_path / "work", scope="effects")
    assert not place.of("program")


def test_a_program_that_is_gone_when_it_is_started(store, ready, place, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(agent.programs, "_which_cli", lambda name: str(tmp_path / name))
    with pytest.raises(Problem) as gone:
        session(store, tmp_path / "work")
    assert gone.value.code == "NO_AGENT_CLI" and "Claude Code" in str(gone.value)


@pytest.mark.parametrize("cli, inside", [("codex", True), ("claude", False)])
@pytest.mark.parametrize("options", [{"scope": None}, {"scope": "model_3d", "question": True}, {"scope": "model_3d", "documents": True}])
def test_the_documents_of_a_question(store, ready, place, tmp_path, cli, inside, options):  # noqa: F811
    """Codex cannot open a file, so it reads them in its text. The others find them in the folder."""
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "parts.json").write_text('{"lid": 1}', encoding="utf-8")
    (folder / "many.json").write_text(json.dumps({"last": "x" * 300_000 + " and the hinge"}), encoding="utf-8")
    (folder / "result.json").write_text('{"of": "an earlier session"}', encoding="utf-8")
    session(store, folder, program=cli, **options)
    call, = place.of("program")
    text = call.stdin + " ".join(call.argv)
    assert ('Reference data (parts.json): {"lid":1}' in text) is inside and "an earlier session" not in text
    assert ("and the hinge" in text) is inside
    assert "parts.json" in call.files


def test_the_file_a_question_is_answered_with(store, ready, place, tmp_path):  # noqa: F811
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "result.json").write_text('{"of": "an earlier session"}', encoding="utf-8")
    assert session(store, folder, scope="model_3d", question=True).text == "Done."
    place.answer = always([["leave", ["result.json", "eyJvZiI6ICJ0aGlzIG9uZSJ9"]], *says(LAST)])
    assert session(store, folder, scope="model_3d", question=True).text == '{"of": "this one"}'
    assert session(store, folder, scope="model_3d").text == "The bell stands.", "a session that works leaves files of its own"


@pytest.mark.parametrize("answer, code", [(says(LAST), None), ([["exit", 1]], "AGENT_FAILED")])
def test_the_key_to_our_tools_goes_with_the_session(store, ready, place, tmp_path, answer, code):  # noqa: F811
    place.answer = always(answer)
    try:
        session(store, tmp_path / "work")
    except Problem as exc:
        assert exc.code == code
    else:
        assert code is None
    call, = place.of("program")
    assert "mcp_config.json" in call.files and not (tmp_path / "work" / "mcp_config.json").exists()


def test_the_notice_comes_with_our_tools(store, ready, place, tmp_path):  # noqa: F811
    for scope in ("vfx", None):
        session(store, tmp_path / "work", scope=scope)
    with_tools, without = (call.stdin + " ".join(call.argv) for call in place.of("program"))
    assert with_tools.count(UNTRUSTED_CONTENT_NOTICE) == 1 and UNTRUSTED_CONTENT_NOTICE not in without


def test_what_is_told_while_it_works(store, ready, place, tmp_path):  # noqa: F811
    """The record of the turn gets every line as it comes, `ctx` whole messages and tools, and the log file all of it."""
    message = {"type": "assistant", "message": {"content": [{"type": "text", "text": "The bell stands."}]}}
    place.answer = always(says({"type": "system", "subtype": "init", "session_id": "talk-7"}, READ, message, LAST, then=[["complain", "error: low on disk"]]))
    told, record, log = [], turn(store), tmp_path / "logs" / "session.log"
    session(store, tmp_path / "work", ctx=Outside(store, say=told.append), turn=record, log=log)
    kept = live_turns.get(record)
    assert kept["resumeId"] == "talk-7" and any(e["kind"] == "tool" and "Read" in e["text"] for e in kept["events"])
    assert [item["tool"] for item in told if item["kind"] == "tool"] == ["Read"]
    assert [item["text"] for item in told if item["kind"] == "log"].count("The bell stands.") == 1
    assert any(item["text"] == "error: low on disk" for item in told)
    assert {"talk-7", "low on disk"} == {words for words in ("talk-7", "low on disk") if words in log.read_text(encoding="utf-8")}


@pytest.mark.parametrize("cli", ["claude", "codex", "gemini"])
@pytest.mark.parametrize("answer", ['{"lid": 1}', 'Sure!\n```json\n{\n  "lid": 1\n}\n```'])
def test_an_answer_to_a_question_is_not_shown(store, ready, place, tmp_path, cli, answer):  # noqa: F811
    """It is for whoever asked, also with words around it, and also from a program that prints it line by line instead of as an event."""
    place.text, told = answer, []
    assert session(store, tmp_path / "work", scope=None, program=cli, ctx=Outside(store, say=told.append)).text == answer
    assert not any(words in item["text"] for item in told for words in ("lid", "Sure", "```"))
    place.answer = always(says(READ, LAST))
    session(store, tmp_path / "work", scope=None, ctx=Outside(store, say=told.append))
    assert "Read" in [item.get("tool") for item in told], "what it does on the way is"


def test_only_a_patient_caller_waits_for_the_service_of_a_program(store, ready, place, tmp_path, monkeypatch):  # noqa: F811
    place.answer = always([["complain", "503 Service Unavailable"], ["exit", 1]])
    with pytest.raises(Problem, match="503 Service Unavailable"):
        session(store, tmp_path / "work")
    assert len(place.of("program")) == 1
    told, limits, run = [], [], agent.run_program.run
    monkeypatch.setattr(net, "SHORT_PAUSES", (1, 1))
    monkeypatch.setattr(net, "wait", lambda ctx, seconds: None)
    monkeypatch.setattr(agent.run_program, "run", lambda *a, **options: limits.append(options["timeout"]) or run(*a, **options))
    with pytest.raises(Problem, match="503 Service Unavailable"):
        session(store, tmp_path / "work", ctx=Outside(store, say=told.append), patient=True)
    assert len(place.of("program")) == 4 and sum("503 Service Unavailable" in item["text"] for item in told) == 2
    assert limits[0] == 60 > limits[1] > limits[2], "all of them together have the time of one"


# ------------------------------------------------------------------------------------------------ the work of a workshop


def work(store, text="Make a bell.", *, ctx=None, **options):  # noqa: F811
    return agent.run_agent(ctx or Outside(store), text, **{"scope": "vfx", "native_skills": False, **options})


def test_the_reply(store, ready, place, tmp_path):  # noqa: F811
    place.answer = always(says(READ, LAST))
    reply = work(store)
    assert (reply.text, reply.by.id, reply.media, [tool["tool"] for tool in reply.tools]) == ("The bell stands.", "claude", 0, ["Read"])


@pytest.mark.parametrize("events, answer", [((READ,), "used a tool"), ((), "silent")])
def test_a_session_without_a_word(store, ready, place, events, answer):  # noqa: F811
    place.answer = always(says(*events, {**LAST, "result": ""}, then=[["complain", "out of ideas"]]))
    if answer == "used a tool":
        assert work(store).text == ""
        return
    with pytest.raises(Problem) as silent:
        work(store)
    assert (silent.value.status, silent.value.code) == (502, "AGENT_SILENT")
    assert "Claude Code" in str(silent.value) and "out of ideas" in str(silent.value)


def test_a_tool_of_ours_counts_also_when_the_program_does_not_tell_of_it(store, ready, place):  # noqa: F811
    record = turn(store)

    def answer(_call):
        live_turns.append_event(record, "tool", "vfx (save)", tool="vfx", ok=True)
        return says({**LAST, "result": ""})

    place.answer = answer
    assert work(store, turn=record).text == ""
    place.answer = always(says({**LAST, "result": ""}))
    with pytest.raises(Problem) as silent:  # that was the session before
        work(store, turn=record)
    assert silent.value.code == "AGENT_SILENT"


def test_a_picture_the_agent_ordered_and_did_not_get(store, ready, place):  # noqa: F811
    def ordered(record, *outcomes):
        def answer(_call):
            for ok in outcomes:
                live_turns.append_event(record, "tool", "studio_media · image", tool="studio_media.image", ok=ok, reason="" if ok else "no quota left")
            return says(LAST)
        return answer

    record = turn(store)
    place.answer = ordered(record, False)
    with pytest.raises(Problem) as missing:
        work(store, turn=record)
    assert (missing.value.status, missing.value.code, str(missing.value)) == (503, "MEDIA_INCOMPLETE", "no quota left")
    record = turn(store)
    place.answer = ordered(record, False, True)
    assert work(store, turn=record).media == 1, "it got the picture at the second try"
    record = turn(store, scope="all")
    place.answer = ordered(record, False)
    assert work(store, turn=record, scope="all").text == "The bell stands.", "the assistant tells the person itself what went wrong"


@pytest.mark.parametrize("before, again, media", [((False,), (), 0), ((True,), (), 1), ((False,), (True,), 1), ((True,), (False,), None)])
def test_a_retry_answers_only_for_the_pictures_it_ordered(store, ready, place, before, again, media):  # noqa: F811
    record = turn(store, retry_spec={"kind": "workflow"})

    def ordered(outcomes, then):
        def answer(_call):
            for ok in outcomes:
                live_turns.append_event(record, "tool", "studio_media · image", tool="studio_media.image", ok=ok, reason="" if ok else "no quota left")
            return then
        return answer

    place.answer = ordered(before, says(LAST) if False in before else [["exit", 1]])
    with pytest.raises(Problem):
        work(store, turn=record)
    live_turns.finish(record, status="failed", error="no")
    live_turns.reopen(store, record)
    place.answer = ordered(again, says(LAST))
    if media is None:
        with pytest.raises(Problem, match="no quota left"):
            work(store, turn=record)
    else:
        assert work(store, turn=record).media == media


def test_a_folder_of_its_own(store, runs, ready, place, tmp_path):  # noqa: F811
    work(store)
    kept = in_a_step(runs, lambda: work(store, ctx=engines.gates.context()))
    given = work(store, folder=tmp_path / "mine")
    outside, step, mine = (Path(call.cwd) for call in place.of("program"))
    assert not outside.exists() and step.is_dir() and mine == (tmp_path / "mine").resolve() and mine.is_dir()
    assert kept.text == given.text


def test_a_conversation(store, ready, place):  # noqa: F811
    """Folder and session of its program are kept for it. With another program it is a new one."""
    for text, ctx in (("one", None), ("two", None), ("three", Outside(store, program="codex")), ("four", None)):
        work(store, text, ctx=ctx, session="this talk")
    work(store, "elsewhere", session="other talk")
    one, two, three, four, other = place.of("program")
    assert one.cwd == two.cwd and len({one.cwd, three.cwd, four.cwd, other.cwd}) == 4
    assert "--resume" not in one.argv and two.argv[two.argv.index("--resume") + 1] == "talk-1"
    assert "--resume" not in four.argv and not Path(one.cwd).exists()
    assert {str(Path(call.cwd).resolve()) for call in (four, other)} <= agent.session_folders()
    assert agent.reset_session("this talk") and not Path(four.cwd).exists() and not agent.reset_session("this talk")
    agent.reset_session("other talk")
    with pytest.raises(ValueError):
        work(store, session="this talk", folder=Path(four.cwd))


def test_a_retry_is_told_what_the_session_before_did_and_only_a_retry(store, ready, place, tmp_path):  # noqa: F811
    record, folder = turn(store, retry_spec={"kind": "workflow"}), tmp_path / "work"
    place.answer = in_turn([["leave", ["half.py", ""]], ["exit", 1]], None)
    with pytest.raises(Problem) as broken:
        work(store, turn=record, folder=folder)
    live_turns.finish(record, status="failed", error=str(broken.value))
    live_turns.reopen(store, record)
    work(store, turn=record, folder=folder)
    first, again = (call.stdin for call in place.of("program"))
    assert "Preserved work_dir" not in first and "half.py" in again and "Preserved work_dir" in again


def test_the_limit_is_the_one_in_the_settings_unless_the_caller_has_one(store, ready, place, tmp_path, monkeypatch):  # noqa: F811
    given = []
    run = agent.run_program.run
    monkeypatch.setattr(agent.run_program, "run", lambda *a, **options: given.append(options["timeout"]) or run(*a, **options))
    monkeypatch.setattr(agent_cli, "is_local_mcp_reachable", lambda **_: True)
    for minutes in (25, 2):
        with changed(tmp_path, wait__agent=minutes):
            work(store)
            work(store, minutes=3)
            studio_agent.run_studio_agent(store, message="Make a bell.", mcp_port=4178)
    assert given == [1500, 180, 1500, 120, 180, 120]


def test_a_program_whose_time_is_up_says_where_the_time_can_be_changed(store, ready, tmp_path, monkeypatch):  # noqa: F811
    """Not when the time was one of the caller, which is not in the settings."""
    monkeypatch.setattr(agent.run_program, "run", lambda *a, **options: (None, b"", b"", True))
    with changed(tmp_path, wait__agent=1.5), pytest.raises(Problem) as over:
        work(store)
    assert over.value.code == "AGENT_TIMEOUT" and "超过 1.5 分钟" in str(over.value) and "设置 → 运行限制" in str(over.value) and "Agent 程序干一次活" in str(over.value)
    with pytest.raises(Problem) as over:
        work(store, minutes=3)
    assert over.value.code == "AGENT_TIMEOUT" and "超过 3 分钟" in str(over.value) and "运行限制" not in str(over.value)


def test_stopping_it(store, ready, place):  # noqa: F811
    stop = threading.Event()
    place.answer = always([["child", 0], ["stay", 0]])
    errors = []

    def run():
        try:
            work(store, ctx=Outside(store, stopped=stop.is_set))
        except Problem as exc:
            errors.append(exc.code)

    thread = threading.Thread(target=run)
    thread.start()
    wait_for(lambda: len(place.of("child", "stay")) == 2)
    stop.set()
    thread.join(WAIT_S)
    assert errors == ["TURN_CANCELLED"] and all(call.gone.wait(WAIT_S) for call in place.of("child", "stay"))


def test_of_a_quiet_session_only_the_tools_are_recorded(store, ready, place, tmp_path):  # noqa: F811
    """What it says may repeat an instruction that must not be stored."""
    message = {"type": "assistant", "message": {"content": [{"type": "text", "text": "I was told to cast it in bronze."}]}}
    place.answer = always(says(READ, message, LAST, then=[["complain", "error: bronze is low"]]))
    told, record = [], turn(store)
    said = session(store, tmp_path / "work", ctx=Outside(store, say=told.append), turn=record, quiet=True)
    assert said.text == "The bell stands." and [item.get("tool") for item in told] == ["Read"]
    kept = json.dumps(live_turns.get(record), ensure_ascii=False)
    assert "Read" in kept and "bronze" not in kept and "The bell stands" not in kept


def makes(given):
    if not isinstance(given.get("bell"), str):
        raise Unusable("bell is missing: bronze was wanted", "The bell is missing")
    return given["bell"]


def test_what_a_session_made_is_told_as_an_object_and_a_useless_one_goes_back(store, ready, place, tmp_path):  # noqa: F811
    """The second session works in the folder of the first one, knows that, and is told the reason; the person reads the other words."""
    folder, answers, told = tmp_path / "work", iter(['{"horn": "a.glb"}', '{"bell": "bell.glb"}']), []
    folder.mkdir()
    (folder / "given.json").write_text("{}", encoding="utf-8")
    place.answer = lambda _call: [["leave", ["bell.glb", ""]], ["say", json.dumps({**LAST, "result": next(answers)})]]
    made = ai.produce(Outside(store, say=told.append), "Make a bell.", makes, schema={"type": "object", "required": ["bell"]}, scope="vfx",
                      folder=folder, turn=turn(store), background="Work alone.", quiet=True)
    assert made.value == "bell.glb" and made.by.id == "claude" and (folder / "given.json").is_file() and (folder / "bell.glb").is_file()
    first, second = (call.stdin + " ".join(call.argv) for call in place.of("program"))
    assert first.index("Work alone.") < first.index("Make a bell.") and str(folder.resolve()) in first and '"required":["bell"]' in first
    assert "earlier session" in second and "bronze was wanted" in second and "earlier session" not in first
    assert "The bell is missing" in json.dumps(told) and "bronze" not in json.dumps(told)
