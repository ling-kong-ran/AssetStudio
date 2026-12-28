"""An agent CLI whose service hiccups before it changed anything is started again (ai/agent.py run_session)."""

from __future__ import annotations

import sys

import pytest

from workflow_fixture import counter, finish, rt  # noqa: F401  (fixtures)
from core_daemon import ai, run_program
from core_daemon.ai import commands, events, net, programs
from core_daemon.store import Problem
from core_daemon.workflow import gates
from other_programs import installed

BAD_GATEWAY = b'error: Eligibility check failed: Post "https://example.invalid/v1:load": Bad Gateway'


@pytest.fixture
def cli(rt, monkeypatch, tmp_path):  # noqa: F811
    """Runs one CLI step of a finished run. Each start of the fake CLI takes the next (rc, stdout, stderr)."""
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)  # before the fakes go in: the demo run starts a real process of its own
    outcomes: list[tuple[int, bytes, bytes]] = []
    starts: list[int] = []

    def run(cmd, **kwargs):
        starts.append(1)
        rc, out, err = outcomes.pop(0)
        return rc, out, err, False

    monkeypatch.setattr(net, "PAUSES", (0.0, 0.0, 0.0))
    installed(monkeypatch, "antigravity")
    monkeypatch.setattr(commands, "build", lambda *a, **k: commands.Command(["agy"]))
    monkeypatch.setattr(run_program, "run", run)

    def call():
        return rt.run_step(run_id, "draw", lambda: ai.run_session(gates.context(), "hi", tmp_path, scope="model_3d", seconds=5, patient=True).text)

    return call, outcomes, starts


def test_a_review_is_asked_of_the_program_and_model_of_the_run_with_the_picture(rt, monkeypatch, tmp_path):
    run_id = rt.start("demo.standard", {"cli": "codex", "cliModel": "gpt-6.3-astra"})["run_id"]
    finish(rt, run_id)
    (tmp_path / "given.png").write_bytes(b"fixture")
    task = '拆件复核\nCheck the gate & tower\nReturn {"parts": []}'

    def run(cmd, *, cwd, **kwargs):
        assert cmd[cmd.index("--model") + 1] == "gpt-6.3-astra"
        assert cmd[cmd.index("-i") + 1] == str((cwd / "concept.png").resolve())
        assert cmd[-2:] == ["--", "-"]
        assert task not in " ".join(cmd)
        assert task in kwargs["stdin_bytes"].decode("utf-8")
        return 0, b'{"parts": []}', b"", False

    installed(monkeypatch, "claude", "codex")
    monkeypatch.setattr(run_program, "run", run)
    said = rt.run_step(run_id, "review", lambda: ai.ask(
        gates.context(), task, dict, files={"concept.png": tmp_path / "given.png"}, review=True, agent=True))
    assert said.value == {"parts": []} and (said.by.id, said.by.model) == ("codex", "gpt-6.3-astra")


@pytest.mark.parametrize("ends", [0, 1])
def test_a_program_of_the_person_reads_the_task_from_a_file_that_is_gone_afterwards(rt, tmp_path, ends):  # noqa: F811
    """The task may be the instruction of a paid workflow."""
    program = tmp_path / "program.py"
    program.write_text(f"import sys\nprint(open(sys.argv[1], encoding='utf-8').read())\nsys.exit({ends})\n", encoding="utf-8")
    programs.save_cli_settings(rt.store, preferred_cli="custom", allow_unrestricted={"custom": True}, custom_cli_name="CLI",
                                custom_cli_command=sys.executable, custom_cli_args=f'"{program}" {{prompt_file}}')
    run_id = rt.start("demo.standard", {})["run_id"]
    finish(rt, run_id)
    work = tmp_path / "work"
    work.mkdir()
    try:
        said = rt.run_step(run_id, "draw", lambda: ai.run_agent(
            gates.context(), "the secret way", scope="model_3d", native_skills=False, folder=work)).text
    except Problem as exc:
        assert ends
        said = str(exc)
    assert "the secret way" in said and not list(work.iterdir())


@pytest.mark.parametrize("answers, starts_expected, error", [
    pytest.param([(1, b"", BAD_GATEWAY)] * 2 + [(0, b"OK", b"")], 3, None, id="bad-gateway-is-retried"),
    pytest.param([(1, b"", BAD_GATEWAY)] * 4, 4, "Bad Gateway", id="gives-up-after-the-last-pause"),
    pytest.param([(2, b"", b"error: unknown flag --foo")], 1, "unknown flag", id="other-failures-are-not-retried"),
    pytest.param([(1, b'{"event": "tool_call", "tool": "blender_build"}', BAD_GATEWAY)], 1, "Bad Gateway", id="not-after-our-tools-were-used"),
])
def test_only_a_hiccup_before_any_work_is_retried(cli, answers, starts_expected, error):
    call, outcomes, starts = cli
    outcomes += answers
    if error is None:
        assert call() == "OK"
    else:
        with pytest.raises(Problem, match=error):
            call()
    assert len(starts) == starts_expected


def test_a_session_that_breaks_off_after_an_answer_has_failed(cli):
    """Also when what it said or did mentions a hiccup: it is not started a second time by itself."""
    call, outcomes, starts = cli
    outcomes += [(1, b'{"event": "tool_call", "tool": "blender_build"}\n{"event": "message", "text": "half of the tower stands"}', BAD_GATEWAY)]
    with pytest.raises(Problem) as err:
        call()
    assert "Bad Gateway" in str(err.value) and "half of the tower stands" in str(err.value) and len(starts) == 1


def test_only_the_reason_of_the_failure_decides_about_another_start(cli):
    """What the session wrote earlier on can name a hiccup without having had one."""
    call, outcomes, starts = cli
    outcomes += [(1, b'{"event": "message", "text": "The sign on the tower reads 502 Bad Gateway."}\n'
                     b'{"event": "message", "text": "Now the roof."}', b"error: usage limit reached")]
    with pytest.raises(Problem) as err:
        call()
    assert "usage limit reached" in str(err.value) and len(starts) == 1


def test_a_session_that_breaks_off_counts_towards_the_limit_of_the_run(rt, cli):  # noqa: F811
    call, outcomes, _ = cli
    used = b'{"event": "message", "text": "half", "usage": {"input_tokens": 700, "output_tokens": 50}}'
    outcomes += [(1, used, b"error: usage limit reached"), (0, used, b"")]
    run_id = rt.records.runs()[0]["run_id"]
    before = rt.records.spent(run_id).get("tokens", 0)
    with pytest.raises(Problem):
        call()
    assert rt.records.spent(run_id)["tokens"] - before == 750
    call()
    assert rt.records.spent(run_id)["tokens"] - before == 1500, "each session once"


def test_streamed_text_is_one_line_in_the_feed_and_json_answers_stay_out(rt, cli, monkeypatch):  # noqa: F811
    call, _, _ = cli
    items = [
        {"kind": "message", "text": "I will ", "append": True}, {"kind": "message", "text": "build it.", "append": True},
        {"kind": "tool", "tool": "cli:read_file", "text": "read", "ok": True},
        {"kind": "message", "text": "```json\n{", "append": True}, {"kind": "message", "text": '"a": 1}', "append": True},
        {"kind": "message", "text": '{"a": 1}'}, {"kind": "thought", "text": "done", "append": True},
    ]
    monkeypatch.setattr(events, "parse_stream_line", lambda line: [items[int(line)]])

    def run(cmd, **kwargs):
        for index in range(len(items)):
            kwargs["on_stdout_line"](str(index))
        return 0, b"OK", b"", False

    monkeypatch.setattr(run_program, "run", run)
    run_id = rt.records.runs()[0]["run_id"]
    before = len(rt.events(run_id))
    call()
    delivered = rt.events(run_id)[before:]
    assert [e["payload"]["activity"] for e in delivered if e["kind"] == "activity"] == ["agent"]
    assert [(e["kind"], e["payload"]["text"]) for e in delivered if e["kind"] != "activity"] == [
        ("log", "I will build it."), ("tool", "read"), ("log", "done")]
