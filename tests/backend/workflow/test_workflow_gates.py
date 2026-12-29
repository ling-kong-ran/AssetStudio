"""One step of a workflow: what happens around its work, how it pauses for an answer, and when a run counts as finished."""

from __future__ import annotations

import ast
import threading
import time
from operator import add
from pathlib import Path
from typing import Annotated, Any, Iterator, TypedDict, get_type_hints

import pytest
from PIL import Image

import core_daemon
from core_daemon import const
from core_daemon.ai import channels
from core_daemon.store import Passing, Problem
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import plan
from core_daemon.workflow.runtime import RunCtx
from core_daemon.workflow.scene_steps import steps as scene
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition
from workflow_fixture import counter, rt, wait_for  # noqa: F401  (fixtures)


class State(TypedDict, total=False):
    log: Annotated[list[str], add]
    start: str
    note: str
    size: int
    tries: int


def request(title: str = "q", **extra: Any) -> dict:
    return {"kind": "form_confirm", "title": title, "summary": title, "items": [], "assetId": None,
            "options": [{"action": "approve", "label": "ok"}], **extra}


class Mini:
    """A workflow of a few steps; `ran` lists the steps in the order they did their work."""

    def __init__(self, rt: Any) -> None:
        self.rt, self.ran = rt, []

    def step(self, name: str, **more: Any) -> NodeSpec:
        def work(state):
            self.ran.append(name)
            return {"log": [name]}

        return NodeSpec(name, name, "s", **{"fn": work, **more})

    def define(self, *nodes: NodeSpec, stops: tuple[str, ...] = (), **graph: Any) -> None:
        registry.register(WorkflowDefinition(
            id="mini.standard", domain="mini", label="Mini",
            graphs={"main": GraphSpec("main", State, nodes[0].id, list(nodes), **graph)},
            stages=(StageSpec("s", "S"),), every_stops=frozenset(stops), key_stops=frozenset(stops)))
        self.rt._graphs.clear()

    def start(self, state: dict | None = None, **policy: Any) -> str:
        return self.rt.start("mini.standard", state or {}, policy=policy or None)["run_id"]

    def settled(self, run_id: str) -> str:
        def look():
            with self.rt._lock:
                busy = run_id in self.rt._active
            status = self.rt.records.run(run_id)["status"]
            return status if not busy and status not in ("queued", "running") else None

        return wait_for(look)

    def question(self, run_id: str) -> dict:
        assert self.settled(run_id) == "waiting_human"
        return self.rt.records.pending_interrupts(run_id)[0]

    def answer(self, run_id: str, **decision: Any) -> dict:
        """Answer the open question, and return what it asked."""
        asked = self.question(run_id)
        self.rt.resume(run_id, {"action": "approve", "interruptId": asked["interrupt_id"], **decision}, "in_app")
        return asked["payload"]

    def state(self, run_id: str) -> dict:
        return self.rt._graph(self.rt.records.run(run_id)).get_state(self.rt._config(run_id)).values

    def finished_context(self) -> RunCtx:
        self.define(NodeSpec("only", "Only", "s"))
        run_id = self.start(mode="auto", spendCap={"tokens": 5})
        assert self.settled(run_id) == "completed"
        return RunCtx(self.rt, self.rt.records.run(run_id), threading.Event())


@pytest.fixture
def mini(rt) -> Iterator[Mini]:
    yield Mini(rt)
    registry.unregister("mini.standard")


# ---------------------------------------------------------------- around the work of a step


def test_a_step_repeats_until_its_judge_is_content_and_the_entry_can_be_chosen(rt, mini):
    mini.define(
        mini.step("work", fn=lambda s: {"log": ["work"], "tries": s.get("tries", 0) + 1}, review=lambda s: request(),
                  judge=lambda s: {"action": "approve" if s["tries"] >= 3 else "revise"},
                  apply=lambda s, decision: {"note": decision["action"]},
                  route=lambda s: "done" if s["note"] == "approve" else "work", routes=("work", "done")),
        mini.step("done"), mini.step("alt"),
        enter=lambda s: "alt" if s.get("start") == "alt" else "work", enters=("alt",))
    run_id, alt = mini.start(), mini.start({"start": "alt"})
    assert mini.settled(run_id) == mini.settled(alt) == "completed"
    assert mini.state(run_id)["log"] == ["work", "work", "work", "done"] and mini.state(alt)["log"] == ["alt"]
    assert sum(e["kind"] == "node_done" for e in rt.events(run_id, 0, 1000)) == 4


@pytest.mark.parametrize("where", ["review", "judge", "apply"])
def test_gate_exception_is_a_node_error_of_the_gate_node(rt, mini, where):
    def broken(*args):
        raise ValueError(f"{where} broke")

    gate = {"review": lambda s: request(), "judge": lambda s: {"action": "approve"}, where: broken}
    mini.define(mini.step("n", **gate))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed" and f"{where} broke" in rt.records.run(run_id)["error"]
    errors = [e for e in rt.events(run_id, 0, 1000) if e["kind"] == "node_error"]
    assert [(e["nodeId"], e["payload"]["gate"]) for e in errors] == [("n", True)]


@pytest.mark.parametrize("where", ["fn", "apply"])
def test_a_result_the_state_does_not_declare_is_an_error_not_lost(rt, mini, where):
    mini.define(mini.step("n", **{where: lambda *args: {"undeclared": 1}}))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed" and "undeclared" in rt.records.run(run_id)["error"]


# ---------------------------------------------------------------- a second and a third try


def said(rt: Any, run_id: str, kind: str = "log") -> list[str]:
    return [e["payload"].get("text") or e["payload"].get("message") or "" for e in rt.events(run_id, 0, 1000) if e["kind"] == kind]


@pytest.fixture
def pauses(monkeypatch) -> list[float]:
    """What a step waits for before it is done again, without the waiting."""
    waited: list[float] = []
    monkeypatch.setattr(gates, "_wait", lambda ctx, seconds: waited.append(seconds))
    return waited


def fails(times: int, make: Any, before: Any = lambda: None):
    """A step that fails so many times. `tried`: how often it was done."""
    tried: list[int] = []

    def work(state):
        before()
        tried.append(1)
        if len(tried) <= times:
            raise make(len(tried))
        return {"log": ["work"]}

    return work, tried


def test_a_failure_that_passes_is_no_failure_of_the_run(rt, mini, pauses):
    work, tried = fails(2, lambda n: Passing(503, f"no answer {n}"))
    mini.define(mini.step("work", fn=work), mini.step("other", fn=lambda s: {"log": ["other"]}))
    run_id = mini.start()
    assert mini.settled(run_id) == "completed" and len(tried) == 3 and pauses == [5, 20]
    lines = [line for line in said(rt, run_id) if "no answer" in line]
    assert len(lines) == 2 and all(f"no answer {n}" in line and f"第 {n + 1} 次，共 3 次" in line for n, line in enumerate(lines, 1))
    assert not said(rt, run_id, "node_error")


def test_after_the_third_try_the_run_stops_with_the_last_error_and_goes_on_from_there(rt, mini, pauses):
    work, tried = fails(4, lambda n: Passing(503, f"no answer {n}"))
    mini.define(mini.step("work", fn=work))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed" and len(tried) == 3 and pauses == [5, 20]
    assert "no answer 3" in rt.records.run(run_id)["error"] and said(rt, run_id, "node_error") == ["no answer 3"]
    rt.recover(run_id)  # with three tries again
    assert mini.settled(run_id) == "completed" and len(tried) == 5


def test_how_often_a_step_is_done_again_is_what_the_person_set_also_for_a_graph_that_is_there(rt, mini, pauses, monkeypatch):
    same = Passing(503, "no answer")
    work, tried = fails(9, lambda n: same)
    mini.define(mini.step("work", fn=work))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed" and len(tried) == 3
    monkeypatch.setitem(const.ENTRIES["again.step"], "value", 4)
    rt.recover(run_id)
    assert mini.settled(run_id) == "failed" and len(tried) == 3 + 5 and pauses == [5, 20, 5, 20, 20, 20]


def waited(text: str) -> Passing:
    problem = Passing(503, text)
    problem.waited = True
    return problem


@pytest.mark.parametrize("make", [
    lambda n: Problem(503, "it says no"), lambda n: RuntimeError("it says no"), lambda n: TimeoutError("it says no"), lambda n: waited("it says no")])
def test_what_is_not_known_to_pass_or_was_waited_for_already_is_not_done_again(rt, mini, pauses, make):
    work, tried = fails(1, make)
    mini.define(mini.step("work", fn=work))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed" and len(tried) == 1 and pauses == []
    assert "it says no" in rt.records.run(run_id)["error"]


def test_a_stop_ends_the_pause_before_the_next_try(rt, mini):
    work, tried = fails(1, lambda n: Passing(503, "no answer"))
    mini.define(mini.step("work", fn=work))
    run_id = mini.start()
    wait_for(lambda: any("no answer" in line for line in said(rt, run_id)))
    began = time.monotonic()
    rt.cancel(run_id)
    assert mini.settled(run_id) == "cancelled" and time.monotonic() - began < 2 and len(tried) == 1
    rt.recover(run_id)
    assert mini.settled(run_id) == "completed" and len(tried) == 2


def test_what_the_person_answered_before_the_failure_is_not_asked_again(rt, mini, pauses):
    answers = []
    work, tried = fails(2, lambda n: Passing(503, "no answer"), lambda: answers.append(
        [gates.ask_person(request(title))["note"] for title in ("one", "two")]))
    mini.define(mini.step("work", fn=work))
    run_id = mini.start()
    assert mini.answer(run_id, note="first")["title"] == "one" and mini.answer(run_id, note="second")["title"] == "two"
    assert mini.settled(run_id) == "completed" and len(tried) == 3 and answers == [["first", "second"]] * 3


def test_retry_error_is_local_to_one_attempt_and_updates_on_each_explicit_retry(rt, mini):
    seen = []

    def work(state):
        seen.append((gates.retrying(), gates.retry_error()))
        if len(seen) < 3:
            raise Problem(502, f"channel {len(seen)}")
        return {"log": ["ok"]}

    mini.define(mini.step("work", fn=work, next="next"), mini.step("next", fn=work))
    run = mini.start()
    for _ in range(2):
        assert mini.settled(run) == "failed"
        rt.recover(run)
    assert mini.settled(run) == "completed"
    assert seen == [(False, ""), (True, "channel 1"), (True, "channel 2"), (False, "")]
    assert gates.retry_error() == ""


def test_once_runs_the_action_once_and_flags_an_unfinished_one(rt, mini):
    ctx = mini.finished_context()
    calls: list[int] = []
    assert ctx.once("k", lambda: calls.append(1) or "v") == "v"
    assert ctx.once("k", lambda: calls.append(2) or "w") == "v" and calls == [1]
    rt.records.once_begin(ctx.run_id, "half")
    with pytest.raises(gates.Unsure):
        ctx.once("half", lambda: calls.append(3))
    assert calls == [1]


@pytest.mark.parametrize("by", ["program", "ai"])
def test_repeated_media_charges_pause_between_calls_and_replay_without_rebilling(rt, mini, by):
    charged = []

    def work(state):
        ctx = gates.context()

        def ask(number):
            charged.append(number)
            ctx.spend("tokens", 5)
            return number

        return {"log": [gates.kept_charge(ctx, f"take-{n}", lambda: ask(n), position=index)
                        for index, n in enumerate([0, 1, 1, 2])]}

    mini.define(mini.step("listen", fn=work, by=by))
    run_id = mini.start(mode="auto", spendCap={"tokens": 5})
    assert mini.question(run_id)["payload"]["data"]["spent"]["tokens"] == 5 and charged == [0]
    assert mini.answer(run_id)["data"]["reason"] == "spend_cap"
    assert mini.question(run_id)["payload"]["data"]["spent"]["tokens"] == 10 and charged == [0, 1]
    mini.answer(run_id, formValues={"spendCap": {"tokens": 16}})
    assert mini.settled(run_id) == "completed" and charged == [0, 1, 2]
    assert mini.state(run_id)["log"] == [0, 1, 1, 2]
    assert RunCtx(rt, rt.records.run(run_id), threading.Event()).policy()["spendCap"]["tokens"] == 16


def test_raise_cap_is_idempotent_for_the_same_decision(rt, mini):
    ctx = mini.finished_context()
    rt.records.add_spend(ctx.run_id, ctx.run_id, "only", "tokens", 5)
    ctx.raise_cap({"action": "approve"})
    first = ctx.policy()["spendCap"]["tokens"]
    ctx.raise_cap({"action": "approve"})
    assert ctx.policy()["spendCap"]["tokens"] == first > 5
    ctx.raise_cap({"action": "approve", "formValues": {"spendCap": {"tokens": 7}}})
    assert ctx.policy()["spendCap"]["tokens"] == first


def test_new_dir_is_versioned_and_windows_safe(rt, mini):
    run = rt.records.run(mini.finished_context().run_id)
    ctx = RunCtx(rt, {**run, "run_id": "a:b:c", "component_id": "x/y"}, threading.Event())
    ctx.node_id = "shape"
    first, second = ctx.new_dir(), ctx.new_dir()
    assert (first.name, second.name) == ("1", "2") and first.parent == second.parent
    assert ":" not in str(first.relative_to(rt.store.root)) and first.is_dir()


# ---------------------------------------------------------------- pausing for an answer
# LangGraph stops a step with an exception nobody may swallow, and runs the step again from its start once it is answered.

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
LETS_PASS = {"GraphBubbleUp", "GraphInterrupt"}


def _imports(package: str, tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")
                base = ".".join([*up[:len(up) - node.level + 1], *([node.module] if node.module else [])])
            out.update({a.asname or a.name: f"{base}.{a.name}" for a in node.names})
        elif isinstance(node, ast.Import):
            out.update({a.asname: a.name for a in node.names if a.asname})
    return out


def swallowed_pauses(root: Path) -> tuple[set[str], list[str]]:
    """The functions that can pause a step, and every `try` around a call of one that would stop the pause."""
    functions: list[tuple[str, set[str]]] = []
    tries: list[tuple[str, ast.Try, set[str]]] = []
    for path in root.rglob("*.py"):
        parts = (root.name, *path.relative_to(root).with_suffix("").parts)
        package = ".".join(parts[:-1])
        module = package if path.name == "__init__.py" else ".".join(parts)
        nodes = list(ast.walk(tree := ast.parse(path.read_text(encoding="utf-8"))))
        names = {**{n.name: f"{module}.{n.name}" for n in nodes if isinstance(n, FUNCTIONS)}, **_imports(package, tree)}

        def called(*bodies: ast.AST) -> set[str]:
            out = set()
            for f in (c.func for body in bodies for c in ast.walk(body) if isinstance(c, ast.Call)):
                if isinstance(f, ast.Name) and f.id in names:
                    out.add(names[f.id])
                elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in names:
                    out.add(f"{names[f.value.id]}.{f.attr}")
            return out

        functions += [(f"{module}.{n.name}", called(n)) for n in nodes if isinstance(n, FUNCTIONS)]
        tries += [(str(path.relative_to(root)), n, called(*n.body)) for n in nodes if isinstance(n, ast.Try)]

    pausing, before = {"langgraph.types.interrupt"}, 0
    while len(pausing) != before:
        before = len(pausing)
        pausing |= {name for name, calls in functions if calls & pausing}

    bad = []
    for file, node, calls in tries:
        for handler in node.handlers if calls & pausing else ():
            caught = {n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(handler.type)
                      if isinstance(n, (ast.Name, ast.Attribute))} if handler.type else {"BaseException"}
            passes_on = len(handler.body) == 1 and isinstance(handler.body[0], ast.Raise) and handler.body[0].exc is None
            if caught & LETS_PASS and passes_on:
                break
            if caught & {"Exception", "BaseException", *LETS_PASS}:
                bad.append(f"{file}:{handler.lineno}")
    return pausing, bad


def test_no_step_catches_the_exception_a_pause_is_made_of():
    pausing, bad = swallowed_pauses(Path(core_daemon.__file__).parent)
    # The search follows the calls: it knows the helpers and the steps that ask through them.
    assert {"core_daemon.workflow.gates.ask_person", "core_daemon.workflow.model3d.build.ready"} <= pausing
    assert bad == []


def test_the_search_finds_a_swallowed_pause(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "ask.py").write_text("from langgraph.types import interrupt\ndef ask():\n    return interrupt(1)\n")
    for name, handler in (("swallowed", "except Exception:\n        return {}"),
                          ("passed_on", "except GraphBubbleUp:\n        raise\n    except Exception:\n        return {}")):
        (package / f"{name}.py").write_text(f"from . import ask\ndef step(state):\n    try:\n        return ask.ask()\n    {handler}\n")
    assert [place.partition(":")[0] for place in swallowed_pauses(package)[1]] == ["swallowed.py"]


def test_inner_interrupt_keeps_its_answer_when_the_cap_is_passed_meanwhile(rt, mini):
    mini.define(
        mini.step("first", by="ai", fn=lambda s: {"note": gates.ask_person(request("login", kind="manual_action"))["note"]},
                  next="second"),
        mini.step("second", by="ai"))
    run_id = mini.start(mode="auto", spendCap={"tokens": 5})
    assert mini.question(run_id)["payload"]["kind"] == "manual_action"
    rt.records.add_spend(run_id, run_id, "first", "tokens", 50)
    mini.answer(run_id, note="logged in")
    assert mini.question(run_id)["node_id"] == "second" and mini.state(run_id)["note"] == "logged in"
    assert mini.answer(run_id)["data"]["reason"] == "spend_cap"
    assert mini.settled(run_id) == "completed"


def test_an_answered_question_is_not_replaced_by_what_became_possible_meanwhile(mini, monkeypatch, tmp_path):
    """The person was asked for a picture because no image channel was set up. One that is set up before they answer must
    neither draw a picture nor win over the one they gave."""
    channel = [None]

    def ask(state):
        path, _ = plan._concept_for_text(gates.context(), {"prompt": "a chair"}, tmp_path)
        with Image.open(path) as picture:
            return {"size": picture.size[0]}

    monkeypatch.setattr(channels, "get_active_image_config", lambda _store: channel[0])
    monkeypatch.setattr(plan.ai, "draw", lambda *a, **k: pytest.fail("nobody asked for a drawn one"))
    given = tmp_path / "mine.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(given)
    mini.define(mini.step("ask", fn=ask))
    run_id = mini.start(mode="every")
    mini.question(run_id)
    channel[0] = {"id": "x", "name": "fake", "protocol": "openai_image", "baseUrl": "u", "model": "m", "apiKey": "k"}
    mini.answer(run_id, formValues={"conceptPath": str(given)})
    assert mini.settled(run_id) == "completed"
    assert mini.state(run_id)["size"] == 8


def test_answering_is_only_true_for_the_execution_that_asked(rt, mini):
    seen = []

    def ask(state):
        seen.append(gates.answering())
        gates.ask_person(request())
        return {"tries": len(seen)}

    mini.define(mini.step("ask", fn=ask))
    run_id = mini.start()
    mini.answer(run_id)
    assert mini.settled(run_id) == "completed" and seen == [False, True]
    rt.rollback(run_id, node_id="ask")
    mini.question(run_id)
    assert seen == [False, True, False]


def test_an_answer_is_not_given_twice_when_the_step_fails_after_it(rt, mini):
    broken = [True]

    def work(state):
        first = gates.ask_person(request("first", kind="manual_action"))
        if broken[0]:
            raise RuntimeError("provider down")
        second = gates.ask_person(request("second", kind="manual_action"))
        return {"log": [first["note"], second["note"]]}

    mini.define(mini.step("ask", fn=work))
    run_id = mini.start()
    assert mini.answer(run_id, note="yes to the first")["title"] == "first"
    assert mini.settled(run_id) == "failed"
    broken[0] = False
    rt.recover(run_id)
    assert mini.answer(run_id, note="yes to the second")["title"] == "second"
    assert mini.settled(run_id) == "completed"
    assert mini.state(run_id)["log"] == ["yes to the first", "yes to the second"]


@pytest.mark.parametrize("where", ["inner", "gate", "cap"])
def test_a_question_answered_with_stop_is_asked_again_when_the_run_is_taken_up(rt, mini, where):
    def before(state):
        mini.ran.append("before")
        gates.context().spend("tokens", 50)
        return {}

    def work(state):
        mini.ran.append("work")
        return {"note": gates.ask_person(request("second", personOnly=True)).get("note", "")} if where == "inner" else {}

    mini.define(
        mini.step("before", fn=before, next="work"),
        mini.step("work", by="ai", fn=work, review=lambda s: request() if where == "gate" else None,
                  apply=lambda s, d: {"note": d.get("note", "")} if where == "gate" else {}),
        stops=("work",))
    run_id = mini.start(mode="every", **({"spendCap": {"tokens": 5}} if where == "cap" else {}))
    seen = []
    for action in ("abort", "abort", "approve"):
        seen.append(mini.question(run_id)["interrupt_id"])
        mini.answer(run_id, action=action, note="yes")
        if action == "abort":
            assert mini.settled(run_id) == "cancelled" and not rt.records.pending_interrupts(run_id)
            rt.recover(run_id)
    assert mini.settled(run_id) == "completed"
    assert len(set(seen)) == 3 and mini.ran.count("before") == 1
    assert mini.state(run_id).get("note") == (None if where == "cap" else "yes")


@pytest.mark.parametrize("said, wanted", [
    ({"note": "darker"}, {"a": "darker", "b": "darker"}),
    ({"note": "darker", "itemDecisions": {"a": {"accept": True}}}, {"a": "darker", "b": "darker"}),
    ({"note": "darker", "itemDecisions": {"a": {"accept": False}, "b": {"accept": True}}}, {"a": "darker"}),
    ({"note": "darker", "itemDecisions": {"a": {"note": "larger"}, "b": {"accept": False, "note": "darker"}}}, {"a": "larger; darker", "b": "darker"}),
    ({"itemDecisions": {"b": {"note": "larger"}}}, {"b": "larger"}),
    ({}, None), ({"note": " "}, None), ({"itemDecisions": {"a": {"accept": False}}}, None),
    ({"itemDecisions": {"a": {"accept": False}, "b": {"note": "larger"}}}, None),
])
def test_words_in_the_box_are_about_what_was_sent_back_and_otherwise_about_everything(said, wanted):
    if wanted is None:
        with pytest.raises(Problem) as err:
            gates.wishes(said, ["a", "b"])
        assert err.value.code == "WORKFLOW_NOTE_REQUIRED"
        # A step that can go on without words hears that there are none, and never that only some are missing.
        if any(row.get("note") for row in (said.get("itemDecisions") or {}).values()):
            with pytest.raises(Problem):
                gates.in_words(said)
        else:
            assert gates.in_words(said) == ""
        return
    assert gates.wishes(said, ["a", "b"]) == wanted
    told = gates.in_words(said, {"a": "Cup"}).splitlines()
    assert told == (["darker"] if len(gates.sent_back(said)) == 0 else [f"- {({'a': 'Cup'}).get(key, key)}: {words}" for key, words in wanted.items()])


@pytest.mark.parametrize("workflow, step, action, state", [
    ("vfx.standard", "design", "revise", {}),
    ("vfx.standard", "confirm", "revise", {"preview": {"motionPath": "a.mp4", "version": 1}, "best": {"preview": {"version": 1}}}),
    ("ui.standard", "layout", "replan", {}), ("ui.standard", "confirm", "replan", {}),
    ("motion.standard", "confirm", "revise", {"preview": {"filmPath": "a.mp4"}}),
])
def test_words_on_one_item_are_an_answer_and_reach_whoever_works_again(workflow, step, action, state, mini):
    registry.load_builtin()
    node = next(one for one in registry.get(workflow).graphs["main"].nodes if one.id == step)
    marked = {"action": action, "itemDecisions": {"glow": {"accept": False}}}
    with pytest.raises(Problem) as err:
        node.validate_decision(marked, state)
    assert err.value.code == "WORKFLOW_NOTE_REQUIRED"
    said = {"action": action, "itemDecisions": {"glow": {"accept": False, "note": "darker"}, "rim": {"accept": True}}}
    with gates.use_context(mini.finished_context()):
        node.validate_decision(said, state)
        update = node.apply(state, said)
    assert update["change"] == "- glow: darker"
    assert [one["words"] for one in update.get("wishes", [])] == (["- glow: darker"] if workflow == "vfx.standard" else [])


def test_no_state_that_gathers_notices_keeps_one_twice():
    registry.load_builtin()
    gathering = {}
    for defn in registry.all():
        for graph in defn.graphs.values():
            kept = get_type_hints(graph.state, include_extras=True).get("notices")
            if reducers := getattr(kept, "__metadata__", ()):
                gathering[f"{defn.id} {graph.name}"] = reducers[0](["a", "b"], ["b", "c"])
    assert {"ui.standard main", "ui.standard screen", "sfx.standard main"} <= set(gathering)
    assert all(notices == ["a", "b", "c"] for notices in gathering.values()), gathering


def test_a_frame_of_a_scene_that_is_only_marked_is_not_sent_back_without_words():
    state = {"frames": [{"id": "f1", "frame": 0}, {"id": "f2", "frame": 30}]}
    with pytest.raises(Problem) as err:
        scene.validate_review({"action": "revise", "itemDecisions": {"f2": {"accept": False}}}, state)
    assert err.value.code == "WORKFLOW_NOTE_REQUIRED"
    scene.validate_review({"action": "revise", "itemDecisions": {"f2": {"accept": False, "note": "closer"}}}, state)


def test_a_word_about_something_the_question_did_not_show_is_refused(rt, mini):
    shown = [{"id": "cup", "label": "Cup", "status": "ok"}]
    mini.define(mini.step("one", review=lambda s: {**request(), "items": shown}, next="two"), mini.step("two"), stops=("one",))
    run_id = mini.start(mode="every")
    with pytest.raises(Problem, match="pan") as err:
        mini.answer(run_id, itemDecisions={"cup": {"accept": True}, "pan": {"accept": False}})
    assert err.value.code == "WORKFLOW_BAD_DECISION" and rt.records.run(run_id)["status"] == "waiting_human"
    mini.answer(run_id, itemDecisions={"cup": {"accept": True}})
    assert mini.settled(run_id) == "completed"


def test_an_answer_the_state_does_not_allow_is_refused_and_the_question_stays_open(rt, mini):
    def check(decision, state):
        if decision.get("note") not in state["log"]:
            raise Problem(422, "unknown item", code="BAD_ITEM")

    mini.define(mini.step("one", review=lambda s: request(), validate_decision=check, next="two"), mini.step("two"), stops=("one",))
    run_id = mini.start(mode="every")
    with pytest.raises(Problem):
        mini.answer(run_id, note="nine")
    assert rt.records.pending_interrupts(run_id) and rt.records.run(run_id)["status"] == "waiting_human"
    mini.answer(run_id, note="one")
    assert mini.settled(run_id) == "completed" and mini.ran == ["one", "two"]


# ---------------------------------------------------------------- a run is only finished when its last step ran


def test_an_answer_the_step_cannot_use_keeps_the_question_open_and_says_why(rt, mini):
    """Also when the run is stopped at the question in between, and when the same gate runs again with the next answer."""
    applied = []

    def apply(state, decision):
        applied.append(decision["note"])
        if decision["note"] != "right":
            raise Problem(422, f"there is no {decision['note']}")
        return {"note": decision["note"]}

    mini.define(mini.step("one", review=lambda s: request(), apply=apply, next="two"), mini.step("two"), stops=("one",))
    run_id = mini.start(mode="every")
    assert "problem" not in mini.answer(run_id, note="frame 9")
    assert mini.question(run_id)["payload"]["problem"] == "there is no frame 9"
    rt.cancel(run_id)
    rt.recover(run_id)
    assert mini.answer(run_id, note="frame 8")["problem"] == "there is no frame 9"
    asked = mini.question(run_id)["payload"]
    assert (asked["problem"], asked["summary"], asked["options"]) == ("there is no frame 8", "q", request()["options"])
    mini.answer(run_id, note="right")
    assert mini.settled(run_id) == "completed" and mini.ran == ["one", "two"] and mini.state(run_id)["note"] == "right"
    assert applied == ["frame 9", "frame 8", "right"], "a refused answer is not tried again"


@pytest.mark.parametrize("status, by_person", [(500, True), (422, False)])
def test_what_is_no_wrong_answer_of_a_person_fails_the_run(rt, mini, status, by_person):
    def apply(state, decision):
        raise Problem(status, "it broke")

    mini.define(mini.step("one", review=lambda s: request(), judge=lambda s: {"action": "approve"}, apply=apply), stops=("one",))
    run_id = mini.start(mode="every" if by_person else "auto")
    if by_person:
        mini.answer(run_id)
    assert mini.settled(run_id) == "failed" and "it broke" in rt.records.run(run_id)["error"]


def test_a_question_that_could_not_be_decided_automatically_says_so(rt, mini, monkeypatch):
    fails = [True]

    def judge(state):
        assert gates.context().policy()["mode"] == "auto", "it can ask for the run"
        if fails:
            raise Problem(503, "the rules cannot be read")
        return {"action": "approve", "note": "judged"}

    mini.define(mini.step("one", review=lambda s: request(), judge=judge, apply=lambda s, d: {"note": d["note"]}), stops=("one",))
    run_id = mini.start(mode="every")
    mini.question(run_id)
    before = rt.detail(run_id)["lastSeq"]
    rt.set_policy(run_id, {"mode": "auto"})
    wait_for(lambda: "problem" in mini.question(run_id)["payload"])
    assert "the rules cannot be read" in rt.detail(run_id)["interrupts"][0]["problem"]
    wait_for(lambda: any(event["kind"] == "doubt" for event in rt.events(run_id, before)))  # the page reads the question again
    fails.clear()
    with monkeypatch.context() as mp:
        mp.setattr(rt, "_submit", lambda *a: pytest.fail("an image route must not answer the open question"))
        rt.set_policy(run_id, {"mode": "auto", "imageSource": "agent"})
    assert rt.records.run(run_id)["status"] == "waiting_human"
    rt.set_policy(run_id, {"mode": "auto", "imageSource": "agent"})
    wait_for(lambda: rt.records.run(run_id)["status"] == "completed")
    assert mini.state(run_id)["note"] == "judged"


@pytest.mark.parametrize("stopped_at", ["one", "two"])
def test_a_run_stopped_while_a_step_finishes_goes_on_with_the_next_step(rt, mini, stopped_at):
    inside, go = threading.Event(), threading.Event()

    def slow(state):
        mini.ran.append(stopped_at)
        inside.set()
        assert go.wait(10)
        return {"log": [stopped_at]}

    order = ["one", "two", "three"]
    mini.define(*(mini.step(name, next=after, **({"fn": slow} if name == stopped_at else {}))
                  for name, after in zip(order, ["two", "three", None])))
    run_id = mini.start()
    assert inside.wait(10)
    rt.cancel(run_id)
    go.set()
    assert mini.settled(run_id) == "cancelled"
    rt.recover(run_id)
    assert mini.settled(run_id) == "completed" and mini.ran == order


def test_a_failing_route_is_never_taken_for_the_end(rt, mini):
    broken = [True]

    def route(state):
        if broken[0]:
            raise OSError("unreadable")
        return "two"

    mini.define(mini.step("one", apply=lambda s, d: {"note": "saved"}, route=route, routes=("two",)), mini.step("two"))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed"
    for _ in range(2):  # the choice is made again, each time with the result the step saved
        rt.recover(run_id)
        assert mini.settled(run_id) == "failed" and mini.ran == ["one"]
        assert "one" in rt.records.run(run_id)["error"] and "unreadable" in rt.records.run(run_id)["error"]
    assert [node["status"] for node in rt.detail(run_id)["nodes"]] == ["failed", "pending"]
    broken[0] = False
    rt.recover(run_id)
    assert mini.settled(run_id) == "completed" and mini.ran == ["one", "two"]
    assert [node["status"] for node in rt.detail(run_id)["nodes"]] == ["done", "done"]
    assert mini.state(run_id)["note"] == "saved"


def test_a_choice_that_ends_the_run_the_second_time_ends_it(rt, mini):
    """Of a hidden step, whose own code is followed by the choice. It appends to the state: once, not once more for each try."""
    broken = [True]

    def route(state):
        if broken[0]:
            raise OSError("unreadable")
        return "__end__" if state["log"] == ["one"] else "two"

    mini.define(mini.step("one", fn=lambda s: {"log": ["one"]}, hidden=True, route=route, routes=("two",)), mini.step("two"))
    run_id = mini.start()
    assert mini.settled(run_id) == "failed"
    broken[0] = False
    rt.recover(run_id)
    assert mini.settled(run_id) == "completed" and mini.ran == []


def test_screenings_keep_original_media_on_the_active_branch_and_mark_the_restored_version(mini, rt):
    from core_daemon.workflow import media_review

    def render(state):
        version = state.get("size", 0) + 1
        folder = gates.context().run_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{version}.webm").write_bytes(b"content")
        path = folder / f"{version}.png"
        Image.new("RGB", (4, 4)).save(path)
        return {"size": version, "note": str(folder)}

    def screen(state):
        if not state.get("size"):
            return None
        v = state["size"]
        shown = {"mediaReview": {"decision": "revise" if v == 2 else "accept", "start": 0, "end": 1, "note": "seen",
                                 "videoPath": state["note"] + "/private.mp4", "identity": "hidden channel info"}}
        data = {"clip": {"version": v, "src": f"{v}.webm", "fps": 30, "count": 30},
                "frameNotes": [{"frame": 5, "note": "change"}], "graph": {"do": "not publish"}}
        return media_review.screening(shown, data, "view", items=[{"id": "sample", "label": "preview",
            "imagePath": str(Path(state["note"]) / f"{v}.png"), "referencePath": str(Path(state["note"]) / "1.png")}])

    mini.define(mini.step("render", fn=render, screening=screen, route=lambda state: "render" if state["size"] == 1 else "restore",
                          routes=("render", "restore")), mini.step("restore", fn=lambda state: {"size": 1}))
    ident = mini.start()
    assert mini.settled(ident) == "completed"
    original = rt.screenings(ident)
    assert not original["warnings"] and original == rt.screenings(ident)
    group, = original["groups"]
    assert group["id"] == ident and group["node"] == "render" and group["current"] == 1
    first, second = group["versions"]
    for n, film in enumerate((first, second), 1):
        assert film["assessment"] == {"decision": "revise" if n == 2 else "accept", "start": 0, "end": 1, "note": "seen"}
        assert film["data"] == {"clip": {"version": n, "src": f"{n}.webm", "fps": 30, "count": 30},
                                  "frameNotes": [{"frame": 5, "note": "change"}]}
        assert film["items"] == [{"id": "sample", "label": "preview", "imageUrl": f"{n}.png", "referenceUrl": "1.png"}]


def test_a_run_waiting_at_a_step_that_no_longer_exists_says_so(rt, mini):
    mini.define(mini.step("one", next="look"), mini.step("look", review=lambda s: request(), next="bake"), mini.step("bake"),
                stops=("look",))
    run_id = mini.start(mode="every")
    mini.question(run_id)
    mini.define(mini.step("one", next="scene"), mini.step("scene", next="bake"), mini.step("bake"))
    mini.answer(run_id)
    assert mini.settled(run_id) == "failed"
    assert "look" in rt.records.run(run_id)["error"] and "bake" not in mini.ran
