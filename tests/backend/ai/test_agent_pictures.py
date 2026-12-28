"""Pictures drawn by the agent program the person selected (core_daemon/ai/agent_pictures.py). The programs are stand-ins; no
test asks a real one."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from core_daemon import const
from core_daemon.ai import agent_pictures, channels, commands, net, programs
from core_daemon.ai.work import Helper, Outside, drawing_program
from core_daemon.store import Problem, Store
from image_channel import one, shows

SESSION = "0199a213-81c0-7800-8aa1-bbab2a035a53"
STREAMS = {  # how each kind of program says which session it is and what it answered
    "antigravity": lambda said: [{"event": "init", "conversation_id": SESSION}, {"event": "result", "result": {"status": "OK", "response": said}}],
    "claude": lambda said: [{"type": "result", "subtype": "success", "session_id": SESSION, "result": said}],
    "codex": lambda said: [{"type": "thread.started", "thread_id": SESSION},
                           {"type": "item.completed", "item": {"type": "agent_message", "text": said}}, {"type": "turn.completed"}],
}
EVERY = list(programs.PROGRAMS)


def png(shade=90, size=(64, 48)):
    data = io.BytesIO()
    Image.new("RGB", size, (shade, 0, 0)).save(data, "PNG")
    return data.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(channels, "get_active_image_config", lambda _s, _p=None: None)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "codex" / "generated_images").mkdir(parents=True)
    (tmp_path / "home" / ".gemini" / "antigravity-cli" / "brain").mkdir(parents=True)
    return Store(tmp_path / "library")


@pytest.fixture
def program(store, tmp_path, monkeypatch, agent_draws):
    """`program(cli, code, said)`: from now on `cli` is selected and runs the Python `code` before it answers `said`.
    Returns the list of its starts: the arguments and what it read from its input."""
    script, log = tmp_path / "program.py", tmp_path / "starts.jsonl"
    log.write_text("", encoding="utf-8")
    monkeypatch.setattr(commands, "wrap_executable", lambda exe, args: [sys.executable, str(script), *args])

    def select(cli, code="", said=""):
        monkeypatch.setattr(programs, "resolve_cli", lambda _s, asked=None: (asked or cli, "program"))
        spoken = [json.dumps(event) for event in STREAMS[cli](said)] if cli in STREAMS else [said]
        script.write_text(f"""import json, os, pathlib, sys, time
read = sys.stdin.read()
with open({str(log)!r}, "a", encoding="utf-8") as log:
    log.write(json.dumps({{"args": sys.argv[1:], "read": read, "folder": os.getcwd()}}) + "\\n")
{code}
for line in {spoken!r}:
    print(line, flush=True)
""", encoding="utf-8")
        return lambda: [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    return select


def leaves(name="picture.png", data=None):
    return f"path = pathlib.Path({str(name)!r}); path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes({data or png()!r})"


@pytest.mark.parametrize("selected", ["candidate-2.png", None])
def test_workflow_asks_its_program_about_multiple_pictures_without_accepting_copied_references(
        store, program, tmp_path, monkeypatch, selected):
    from core_daemon.ai import answer

    run = Outside(store, program="antigravity")
    run.run_id = "job"
    reference = tmp_path / "input.png"
    reference.write_bytes(png(37))
    program("antigravity", "\n".join([leaves("a.png", png(1)), leaves("b.png", png(37)), leaves("c.png", png(2))]), "...")
    checked = []

    def decision(ctx, instruction, check, **options):
        assert ctx is run and options["program_only"] and options["media"] and options["identity"]
        assert json.loads(instruction.splitlines()[-1])["brief"] == "my brief"
        assert {k: v.read_bytes() for k, v in options["files"].items()} == {
            "candidate-1.png": png(1), "candidate-2.png": png(2), "reference-1.png": png(37)}
        for unusable in ({"picture": "reference-1.png"}, {"picture": "c.png"}, {}, {"picture": ["candidate-1.png"]}):
            with pytest.raises(ValueError):
                check(unusable)
        checked.append(True)
        return SimpleNamespace(value=check({"picture": selected}))

    monkeypatch.setattr(answer, "ask", decision)
    by = drawing_program(run)
    if selected:
        assert agent_pictures.picture(run, by, "my brief", [reference]) == png(2)
    else:
        with pytest.raises(Problem) as err:
            agent_pictures.picture(run, by, "my brief", [reference])
        assert err.value.code == "ANSWER_REFUSED"
    assert checked == [True]


def test_named_output_cannot_be_replaced_by_an_unrelated_picture(store, program):
    program("antigravity", leaves("still-here.png"), '{"picture":"missing.png"}')
    with pytest.raises(Problem, match="missing.png"):
        one(store)


@pytest.mark.parametrize("cli", ["antigravity", "claude", "codex"])
def test_the_picture_session_uses_the_run_selection_not_the_current_default(store, program, monkeypatch, cli):
    starts = program(cli, leaves(), '{"picture": "picture.png"}')
    monkeypatch.setenv("ASSET_STUDIO_AGY_MODEL", "changed")
    run = Outside(store, program=cli)
    run.models = {cli: "from-run"}
    by = drawing_program(run)
    assert by.model == "from-run"
    assert agent_pictures.picture(run, by, "a request") == png()
    args = starts()[0]["args"]
    assert args.count("--model") == 1 and args[args.index("--model") + 1] == "from-run"


@pytest.mark.parametrize("cli", EVERY)
def test_whichever_program_is_selected_is_asked_and_its_picture_counts(store, program, cli):
    starts = program(cli, leaves(), '{"picture": "picture.png"}')
    drawn = one(store, prompt="a crate \"with\" 100% oak & <iron>")
    assert shows(drawn, png()) and drawn.by == Helper("program", cli, programs.active_cli_label(store, cli))
    (start,) = starts()
    asked = start["read"] + " ".join(start["args"])
    assert json.dumps("a crate \"with\" 100% oak & <iron>") in asked and not os.path.exists(start["folder"])


@pytest.mark.parametrize("cli, place", [("codex", "codex/generated_images"), ("antigravity", "home/.gemini/antigravity-cli/brain")])
def test_a_picture_that_the_program_keeps_in_its_own_folder_is_found_by_its_session(store, program, tmp_path, cli, place):
    other = tmp_path / place / "another-session" / "drawn.png"
    other.parent.mkdir()
    program(cli, leaves(other, png(10)) + "\n" + leaves(tmp_path / place / SESSION / "drawn.png"), "The picture is saved.")
    assert shows(one(store), png())


@pytest.mark.parametrize("cli", ["claude", "antigravity", "gemini", "cursor"])
def test_one_that_cannot_draw_is_quoted_and_asked_again_by_the_next_try(store, program, cli):
    starts = program(cli, "", '{"problem": "I have no tool that makes pictures."}')
    for number in (1, 2):
        with pytest.raises(Problem, match="I have no tool that makes pictures.") as err:
            one(store)
        assert err.value.code == agent_pictures.NOT_DRAWN and "AI 渠道" in str(err.value) and len(starts()) == number


@pytest.mark.parametrize("code, said, reason", [
    ("", "", "没有说明原因"),
    ("", "Here is a crate, drawn with words.", "drawn with words"),
    ("", '{"picture": "picture.png"}', "没有留下新的图片文件"),
    (leaves(data=b"not a picture"), '{"picture": "picture.png"}', "没有留下新的图片文件"),
    (leaves() + "\nos.utime('picture.png', (1, 1))", '{"picture": "picture.png"}', "没有留下新的图片文件"),
    (leaves() + "\n" + leaves("second.png"), "Two for you.", "2 张图"),
    ("pathlib.Path('picture.png').write_bytes(next(pathlib.Path('references').iterdir()).read_bytes())", '{"picture": "picture.png"}', "参考图原样"),
    (leaves(), '{"problem": "the quota is used up"}', "the quota is used up"),
    ("sys.exit(3)", "", "exit 3"),
])
def test_nothing_else_is_taken_for_the_picture(store, program, tmp_path, code, said, reason):
    reference = tmp_path / "reference.png"
    reference.write_bytes(png(200))
    program("claude", code, said)
    with pytest.raises(Problem, match=reason) as err:
        one(store, [reference])
    assert err.value.code == agent_pictures.NOT_DRAWN


@pytest.mark.parametrize("problem", ["The picture service answered 503 Service Unavailable.", "My plan allows 429 credits, a picture costs 500."])
def test_a_program_that_says_itself_why_there_is_no_picture_has_answered(store, program, monkeypatch, problem):
    """Whatever numbers and words its sentence has: it is for the person, and nobody searches it."""
    monkeypatch.setattr(net, "SHORT_PAUSES", (0.0, 0.0))
    starts = program("claude", "", json.dumps({"problem": problem}))
    with pytest.raises(Problem) as err:
        one(store)
    assert problem in str(err.value) and err.value.code == agent_pictures.NOT_DRAWN and len(starts()) == 1


def test_a_service_that_hiccups_is_asked_again(store, program, tmp_path, monkeypatch):
    monkeypatch.setattr(net, "SHORT_PAUSES", (0.0, 0.0))
    once = tmp_path / "once"
    first = "print(json.dumps({'type': 'result', 'is_error': True, 'result': 'API Error: 529 overloaded'})); sys.exit(1)"
    starts = program("claude", f"once = pathlib.Path({str(once)!r})\nif not once.exists():\n    once.touch(); {first}\n" + leaves(), '{"picture": "picture.png"}')
    assert shows(one(store), png()) and len(starts()) == 2


@pytest.mark.parametrize("passes, times", [(True, 2), (False, 1), ("true", 1)])
def test_a_program_says_whether_the_service_behind_its_tool_will_be_back(store, program, tmp_path, monkeypatch, passes, times):
    monkeypatch.setattr(net, "SHORT_PAUSES", (0.0, 0.0))
    once = tmp_path / "once"
    refusal = json.dumps({"problem": "No capacity for the picture model.", "passes": passes})
    starts = program("claude", f"once = pathlib.Path({str(once)!r})\nif not once.exists():\n    once.touch(); print(json.dumps({{'type': 'result', 'result': {refusal!r}}})); sys.exit(0)\n"
                     + leaves(), '{"picture": "picture.png"}')
    if times == 2:
        assert shows(one(store), png())
    else:
        with pytest.raises(Problem, match="No capacity") as err:
            one(store)
        assert err.value.code == agent_pictures.NOT_DRAWN
    assert len(starts()) == times


def test_references_reach_the_program_in_their_order(store, program, tmp_path):
    references = []
    for number, shade in enumerate((10, 20)):
        references.append(tmp_path / f"{'ba'[number]}.png")
        references[-1].write_bytes(png(shade))
    seen = tmp_path / "seen.json"
    look = (f"pathlib.Path({str(seen)!r}).write_text(json.dumps([p.read_bytes().hex() for p in sorted(pathlib.Path('references').iterdir())]))\n"
            + leaves())
    starts = program("codex", look, "done")
    assert shows(one(store, references, "the same crate, open"), png())
    *single, together = [bytes.fromhex(one) for one in json.loads(seen.read_text())]
    assert single == [png(10), png(20)]
    with Image.open(io.BytesIO(together)) as sheet:  # for a tool that takes fewer than there are: both of them, larger than they are
        shades = {shade for _, (shade, *rest) in sheet.convert("RGB").getcolors(1 << 22) if rest == [0, 0]}
    assert {10, 20} <= shades and sheet.width > 64
    args = starts()[0]["args"]
    assert [os.path.basename(args[i + 1]) for i, arg in enumerate(args) if arg == "-i"] == ["1.png", "2.png"]
    assert "all of them stand on one sheet" in starts()[0]["read"]


def test_one_reference_needs_no_sheet(store, program, tmp_path):
    path = tmp_path / "one.png"
    path.write_bytes(png(10))
    starts = program("codex", "assert [p.name for p in pathlib.Path('references').iterdir()] == ['1.png']\n" + leaves(), "done")
    assert shows(one(store, [path], "the same crate, open"), png())
    assert "on one sheet" not in starts()[0]["read"] and "1.png" in starts()[0]["read"]


class Run(SimpleNamespace):
    def check_cancelled(self):
        if self.cancel.is_set():
            raise Problem(409, "stopped", code="STOPPED")


def test_a_stopped_run_ends_the_program_and_a_slow_one_ends_by_itself(store, program, monkeypatch):
    program("antigravity", "time.sleep(60)")
    run = Run(store=store, run_id="one", cancel=threading.Event(), log=lambda text: None, spend=lambda kind, amount: None)
    threading.Timer(1.0, run.cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Problem) as err:
        agent_pictures.picture(run, Helper("program", "antigravity", "Antigravity"), "a crate")
    assert err.value.code == "STOPPED" and time.monotonic() - began < 30
    monkeypatch.setitem(const.ENTRIES["wait.agent_picture"], "value", 1 / 60)
    with pytest.raises(Problem, match="没有画完") as err:
        one(store)
    assert err.value.status == 504


def test_the_run_hears_who_draws_and_what_it_used(store, program):
    program("claude", leaves() + "\nprint(json.dumps({'type': 'assistant', 'message': {'content': [], 'usage': {'input_tokens': 5, 'output_tokens': 2}}}))")
    said, spent = [], []
    run = Run(store=store, run_id="one", cancel=threading.Event(), log=said.append, spend=lambda *used: spent.append(used))
    agent_pictures.picture(run, Helper("program", "claude", "Claude Code"), "a crate")
    assert "Claude Code" in said[0] and spent == [("tokens", 7)]


@pytest.mark.parametrize("cli", [name for name in programs.PROGRAMS if programs.cli_sandbox(name) == "restricted"])
def test_it_runs_with_what_the_person_installed_and_allowed_in_it(store, tmp_path, cli):
    """The other sessions switch plugins off or permissions around; a picture tool may be one of those plugins."""
    folder = tmp_path / "picture"
    folder.mkdir()
    cmd = " ".join(commands.build_picture(store, cli, "program", "draw", folder, []).argv)
    for switch in ("--settings", "--setting-sources", "--strict-mcp-config", "--ignore-user-config", "--disable", "--allowed-mcp-server-names",
                   "--deny-tool", "--disallowedTools", "skip-permissions", "bypass", "danger", "yolo"):
        assert switch not in cmd
    assert not list(folder.iterdir())


def test_without_a_program_that_may_start_nobody_draws(store, monkeypatch, agent_draws):
    for code in ("NO_AGENT_CLI", "AGENT_CLI_UNRESTRICTED"):
        def refuse(*_, code=code):
            raise Problem(422, "no", code=code)

        monkeypatch.setattr(programs, "resolve_cli", refuse)
        with pytest.raises(Problem) as err:
            one(store)
        assert err.value.code == "IMAGE_GEN_NOT_CONFIGURED"
