"""An agent CLI whose service hiccups before it did anything is started again (agent_step.run_cli)."""

from __future__ import annotations

import pytest

from workflow_fixture import counter, finish, rt  # noqa: F401  (fixtures)
from core_daemon import agent_cli, run_program
from core_daemon.store import Problem
from core_daemon.workflow.model3d import agent_step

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

    monkeypatch.setattr(agent_step, "TRANSIENT_PAUSES", (0.0, 0.0, 0.0))
    monkeypatch.setattr(agent_cli, "resolve_cli", lambda store, cli: ("antigravity", "agy"))
    monkeypatch.setattr(agent_cli, "resolve_mcp_connection", lambda store, scope: ("http://x", "t"))
    monkeypatch.setattr(agent_cli, "build_mcp_command", lambda *a, **k: (["agy"], {}, None))
    monkeypatch.setattr(agent_cli, "build_isolated_env", lambda **k: {})
    monkeypatch.setattr(run_program, "run", run)

    def call(on_event=None):
        return rt.run_step(run_id, "draw", lambda: agent_step.run_cli(
            "hi", tmp_path, cli=None, scope="model_3d", timeout=5, cancel=None, on_event=on_event))

    return call, outcomes, starts


def test_codex_review_uses_saved_model_stdin_and_image(rt, monkeypatch, tmp_path):
    run_id = rt.start("demo.standard", {"cli": "codex", "cliModel": "gpt-6.3-astra"})["run_id"]
    finish(rt, run_id)
    work = tmp_path / "review"
    work.mkdir()
    image = work / "concept.png"
    image.write_bytes(b"fixture")
    task = '拆件复核\nCheck the gate & tower\nReturn {"parts": []}'

    def resolve(store, cli):
        assert cli == "codex"
        return cli, "codex.CMD"

    def run(cmd, **kwargs):
        assert cmd[cmd.index("--model") + 1] == "gpt-6.3-astra"
        assert cmd[cmd.index("-i") + 1] == str(image.resolve())
        assert cmd[-2:] == ["--", "-"]
        assert task not in " ".join(cmd)
        assert kwargs["stdin_bytes"].decode("utf-8").endswith(task)
        return 0, b"OK", b"", False

    monkeypatch.setattr(agent_cli, "resolve_cli", resolve)
    monkeypatch.setattr(agent_cli, "resolve_mcp_connection", lambda store, scope: ("http://x", "t"))
    monkeypatch.setattr(run_program, "run", run)
    assert rt.run_step(run_id, "review", lambda: agent_step.run_cli(
        task, work, cli="claude", scope="model_3d", timeout=5, cancel=None, on_event=None)) == "OK"


@pytest.mark.parametrize("answers, used_tools, starts_expected, error", [
    pytest.param([(1, b"", BAD_GATEWAY)] * 2 + [(0, b"OK", b"")], False, 3, None, id="bad-gateway-is-retried"),
    pytest.param([(1, b"", BAD_GATEWAY)] * 4, False, 4, "Bad Gateway", id="gives-up-after-the-last-pause"),
    pytest.param([(2, b"", b"error: unknown flag --foo")], False, 1, "unknown flag", id="other-failures-are-not-retried"),
    pytest.param([(1, b"tool output", BAD_GATEWAY)], True, 1, "Bad Gateway", id="not-after-tools-were-used"),
])
def test_only_a_hiccup_before_any_work_is_retried(cli, monkeypatch, answers, used_tools, starts_expected, error):
    call, outcomes, starts = cli
    outcomes += answers
    if used_tools:
        monkeypatch.setattr(agent_cli, "extract_output_text", lambda out: ("", ["called build_mesh"], "Bad Gateway"))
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


def test_streamed_text_is_one_line_in_the_feed_and_json_answers_stay_out(cli, monkeypatch):
    call, _, _ = cli
    items = [
        {"kind": "message", "text": "I will ", "append": True}, {"kind": "message", "text": "build it.", "append": True},
        {"kind": "tool", "tool": "cli:read_file", "text": "read", "ok": True},
        {"kind": "message", "text": "```json\n{", "append": True}, {"kind": "message", "text": '"a": 1}', "append": True},
        {"kind": "message", "text": '{"a": 1}'}, {"kind": "thought", "text": "done", "append": True},
    ]
    monkeypatch.setattr(agent_cli, "parse_stream_line", lambda line: [items[int(line)]])

    def run(cmd, **kwargs):
        for index in range(len(items)):
            kwargs["on_stdout_line"](str(index))
        return 0, b"OK", b"", False

    monkeypatch.setattr(run_program, "run", run)
    seen = []
    call(seen.append)
    assert [(i["kind"], i["text"]) for i in seen] == [
        ("message", "I will build it."), ("tool", "read"), ("thought", "done")]
