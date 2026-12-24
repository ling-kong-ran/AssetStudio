"""A CLI turn that breaks off has failed, whatever it had said by then; an error the CLI recovers from is none.

The streams are the shapes the supported CLIs print; nothing is started but small local scripts.
"""
import json
import os
import sys
import textwrap
import threading
import time

import pytest

from core_daemon import agent_cli, component_parallel, component_parallel_assembly, component_steps, planner
from core_daemon.store import Problem, Store

HALF = "The hull is built, the turret comes next."


def lines(*events):
    return "\n".join(json.dumps(e) for e in events)


def claude(**closing):
    return lines({"type": "system", "subtype": "init"},
                 {"type": "assistant", "message": {"content": [{"type": "text", "text": HALF}]}}, {"type": "result", **closing})


def codex(*events):
    return lines({"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"}, *events)


CODEX_TEXT = {"type": "item.completed", "item": {"type": "agent_message", "text": HALF}}
BROKEN = {
    "claude: the closing event is an error": (0, claude(is_error=True, subtype="success", result="API Error: overloaded"), "", "overloaded"),
    "claude: out of steps, the closing event only has a kind": (0, claude(is_error=False, subtype="error_max_turns"), "", "error_max_turns"),
    "claude: the errors are a list": (1, claude(is_error=True, subtype="error_during_execution", errors=["socket closed"]), "", "socket closed"),
    "codex: the turn failed": (1, codex(CODEX_TEXT, {"type": "error", "message": "stream disconnected"},
                                        {"type": "turn.failed", "error": {"message": "usage limit reached"}}), "", "usage limit reached"),
    "codex: the exit code hides it": (0, codex(CODEX_TEXT, {"type": "turn.failed", "error": {"message": "usage limit reached"}}), "", "usage limit"),
    "antigravity: the closing event is an error": (0, lines(
        {"event": "step_update", "step_update": {"state": "ACTIVE", "text_delta": HALF[:20]}},
        {"event": "step_update", "step_update": {"state": "ACTIVE", "text_delta": HALF[20:]}},
        {"event": "result", "result": {"status": "ERROR", "error": "model unavailable"}}), "", "model unavailable"),
    "antigravity: ended on an error without a closing event": (0, lines(
        {"event": "step_update", "step_update": {"state": "DONE"}}, {"event": "error", "error": {"message": "gone"}}), "", "gone"),
    "plain text: only the exit code tells": (3, HALF, "Error: quota exhausted", "quota exhausted"),
    "plain text: nothing but the exit code": (3, HALF, "", "exit 3"),
}
WHOLE = {
    "claude": claude(is_error=False, subtype="success", result="done"),
    "codex: a lost connection it got back": codex({"type": "error", "message": "Reconnecting... 1/5"}, CODEX_TEXT, {"type": "turn.completed", "usage": {}}),
    "codex: the lost connection was the last thing before the end": codex(
        CODEX_TEXT, {"type": "error", "message": "Reconnecting... 1/5"}, {"type": "turn.completed", "usage": {}}),
    "antigravity: a step that failed on the way": lines({"event": "error", "error": "tool timeout"}, {"event": "result", "response": "done"}),
    "antigravity: an error it went on after": lines({"event": "error", "error": "tool timeout"}, {"event": "message", "text": "done"}),
    "plain text": HALF,
}


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_off_turn_is_told_with_its_reason_and_the_last_words(case):
    code, out, err, reason = BROKEN[case]
    told = agent_cli.turn_failure(code, out, err)
    assert reason in told
    if HALF[:20] in out:
        assert HALF in told


@pytest.mark.parametrize("case", WHOLE)
def test_an_error_on_the_way_does_not_fail_a_turn_that_ended_well(case):
    assert agent_cli.turn_failure(0, WHOLE[case], "a warning on stderr") is None


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


def script(store, tmp_path, text):
    """Selects a local script as the agent CLI."""
    path = tmp_path / "cli.py"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    agent_cli.save_cli_settings(store, preferred_cli="custom", allow_unrestricted={"custom": True}, custom_cli_name="CLI",
                                custom_cli_command=sys.executable, custom_cli_args=f'"{path}" --prompt {{prompt}}')


HALF_TURN = """
    import json, sys
    from pathlib import Path
    if Path("half.txt").exists():
        print(json.dumps({"event": "result", "response": "finished from " + Path("half.txt").read_text()}))
        sys.exit(0)
    Path("half.txt").write_text("the first half")
    print(json.dumps({"event": "message", "text": "The hull is built, the turret comes next."}))
    sys.exit(1)
"""


def test_a_workshop_turn_that_breaks_off_fails_and_the_retry_goes_on_in_the_same_folder(store, tmp_path):
    script(store, tmp_path, HALF_TURN)
    work = tmp_path / "work"
    with pytest.raises(Problem) as broke:
        agent_cli.run_mcp_turn(store, "build a tank", scope="model_3d", work_dir_override=work)
    assert broke.value.status == 502 and HALF in str(broke.value)
    assert agent_cli.run_mcp_turn(store, "build a tank", scope="model_3d", work_dir_override=work)["reply"] == "finished from the first half"


def test_a_single_answer_that_breaks_off_is_not_taken(store, tmp_path):
    script(store, tmp_path, """
        import json, sys
        print(json.dumps({"event": "message", "text": json.dumps({"name": "half a plan"})}))
        sys.exit(1)
    """)
    with pytest.raises(planner.PlannerError) as broke:
        agent_cli.invoke_json("plan", store=store)
    assert "half a plan" in broke.value.user_message and "half a plan" in str(broke.value)


def test_a_cli_that_answers_and_does_not_exit_is_ended_without_failing(tmp_path):
    path = tmp_path / "cli.py"
    path.write_text('import json, time\nprint(json.dumps({"event": "result", "response": "ok"}), flush=True)\ntime.sleep(60)\n', encoding="utf-8")
    code, out, _, timed_out = planner.run_subprocess_bounded([sys.executable, str(path)], cwd=tmp_path, timeout=50, stop_on_result_event=True)
    assert (code, timed_out) == (0, False) and b"ok" in out


def test_a_program_whose_work_is_accepted_may_finish_speaking_and_is_ended_then(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "DONE_GRACE_S", 1.0)
    path = tmp_path / "cli.py"
    path.write_text("import sys, time\nprint('working', flush=True)\ntime.sleep(float(sys.argv[1]))\nprint('the last word', flush=True)\n"
                    "time.sleep(float(sys.argv[2]))\n", encoding="utf-8")

    def run(*pauses, done):
        began = time.monotonic()
        code, out, _, timed_out = planner.run_subprocess_bounded(
            [sys.executable, str(path), *map(str, pauses)], cwd=tmp_path, timeout=50, done_event=done)
        return code, timed_out, b"the last word" in out, time.monotonic() - began

    done = threading.Event()
    done.set()
    code, timed_out, spoke, took = run(0.1, 60, done=done)
    assert (code, timed_out, spoke) == (0, False, True) and took < 20
    assert run(0.1, 0, done=done)[:3] == (0, False, True)
    assert run(1.5, 0, done=threading.Event())[:3] == (0, False, True), "nothing is ended before its work is accepted"


@pytest.mark.parametrize("lines_wanted", [False, True])
def test_the_end_of_a_long_output_is_kept(tmp_path, lines_wanted):
    """How a session ended and what it used up are said last."""
    path = tmp_path / "cli.py"
    path.write_text(
        "import sys\nfor n in range(3000):\n    print('out', n, '图' * 20)\n    print('err', n, file=sys.stderr)\n"
        "print('the closing line')\nprint('the last error', file=sys.stderr)\n", encoding="utf-8")
    seen: list[str] = []
    code, out, err, timed_out = planner.run_subprocess_bounded(
        [sys.executable, str(path)], cwd=tmp_path, timeout=50, max_output_bytes=5000, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        **({"on_stdout_line": seen.append, "on_stderr_line": seen.append} if lines_wanted else {}))
    assert (code, timed_out) == (0, False) and len(out) == len(err) == 5000
    assert out.decode("utf-8", errors="replace").rstrip().endswith("the closing line") and err.rstrip().endswith(b"the last error")
    assert b"out 0 " not in out and len(seen) == (6002 if lines_wanted else 0)


def test_the_parallel_part_builder_reads_the_closing_event_too(store, tmp_path):
    script(store, tmp_path, """
        import json
        print(json.dumps({"event": "result", "result": {"status": "ERROR", "error": "model unavailable", "response": "half"}}))
    """)
    name, exe = agent_cli.resolve_cli(store, None)
    failure, _, timed_out = component_parallel._run_isolated_cli_process(
        store, job_id="job", proc_key="part", work_dir=tmp_path, instruction="build", cli_name=name, cli_exe=exe, mcp_port=None,
        timeout_s=60, cancel_event=threading.Event(), log_path=tmp_path / "log" / "part.log")
    assert "model unavailable" in failure and not timed_out


def broken_off(*_, **__):
    """A session that says yes and then breaks off."""
    return "model unavailable", '{"accept": true}', False


def test_a_check_of_a_part_that_breaks_off_is_no_pass(store, tmp_path, monkeypatch):
    monkeypatch.setattr(component_steps, "_run_isolated_cli_process", broken_off)
    result = component_steps._run_fresh_step(
        store, step={"id": "component_review"}, job_id="job", contract={"id": "lid"}, out_dir=tmp_path, master_path=tmp_path / "none.glb",
        prior_results={}, cli_name="claude", cli_exe="claude", mcp_port=None, timeout_s=60, cancel_event=threading.Event())
    assert result == {"ok": False, "issues": ["model unavailable"]}


def test_a_review_of_the_assembly_that_breaks_off_is_no_pass(store, tmp_path, monkeypatch):
    assembly = component_parallel_assembly
    monkeypatch.setattr(assembly, "_run_isolated_cli_process", broken_off)
    monkeypatch.setattr(assembly, "_expand_assembly_items", lambda *a: ([], {}))
    monkeypatch.setattr(assembly, "assemble_components", lambda items, out: out.write_bytes(b"glb"))
    monkeypatch.setattr(assembly, "check_assembly_interfaces", lambda *a: {"ok": True, "interfaceChecks": []})
    monkeypatch.setattr(assembly, "_render_assembly_views", lambda *a: [])
    monkeypatch.setattr(assembly, "_finalize_delivery", lambda *a, **k: pytest.fail("delivered without a review"))
    with pytest.raises(Problem, match="model unavailable"):
        assembly.run_assembly_with_sendback(
            store, job_id="job", job_dir=tmp_path, manifest={"components": []}, state={"assembly": {}, "components": {}},
            cli_name="claude", cli_exe="claude")
