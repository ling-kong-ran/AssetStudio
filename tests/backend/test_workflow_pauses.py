"""What LangGraph asks of a step that pauses: `interrupt()` stops it with an exception nobody may swallow, and answering
runs the step again from its start."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pytest
from PIL import Image

import core_daemon
from core_daemon import concept_drafts
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import plan
from core_daemon.workflow.types import NodeSpec

from test_workflow_gates import MiniState, define, pending, request
from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)

ROOT = Path(core_daemon.__file__).parent
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
LETS_PASS = {"GraphBubbleUp", "GraphInterrupt"}


@pytest.fixture(autouse=True)
def _forget_mini():
    yield
    registry.unregister("mini.standard")


def _modules(root: Path) -> dict[str, ast.Module]:
    out = {}
    for path in root.rglob("*.py"):
        parts = (root.name, *path.relative_to(root).with_suffix("").parts)
        out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = (path, ast.parse(path.read_text(encoding="utf-8")))
    return out


def _imports(module: str, path: Path, tree: ast.Module) -> dict[str, str]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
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
    modules = _modules(root)
    names = {m: _imports(m, *found) for m, found in modules.items()}
    own = {m: {n.name for n in ast.walk(tree) if isinstance(n, FUNCTIONS)} for m, (_, tree) in modules.items()}

    def target(module: str, call: ast.Call) -> str | None:
        f = call.func
        if isinstance(f, ast.Name):
            return names[module].get(f.id) or (f"{module}.{f.id}" if f.id in own[module] else None)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in names[module]:
            return f"{names[module][f.value.id]}.{f.attr}"
        return None

    pausing, before = {"langgraph.types.interrupt"}, 0
    while len(pausing) != before:
        before = len(pausing)
        for module, (_, tree) in modules.items():
            for node in ast.walk(tree):
                if isinstance(node, FUNCTIONS) and any(
                        isinstance(c, ast.Call) and target(module, c) in pausing for c in ast.walk(node)):
                    pausing.add(f"{module}.{node.name}")

    bad = []
    for module, (path, tree) in modules.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try) or not any(
                    isinstance(c, ast.Call) and target(module, c) in pausing for s in node.body for c in ast.walk(s)):
                continue
            for handler in node.handlers:
                caught = {n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(handler.type)
                          if isinstance(n, (ast.Name, ast.Attribute))} if handler.type else {"BaseException"}
                passes_on = len(handler.body) == 1 and isinstance(handler.body[0], ast.Raise) and handler.body[0].exc is None
                if caught & LETS_PASS and passes_on:
                    break
                if caught & {"Exception", "BaseException", *LETS_PASS}:
                    bad.append(f"{path.relative_to(root)}:{handler.lineno}")
    return pausing, bad


def test_no_step_catches_the_exception_a_pause_is_made_of():
    pausing, bad = swallowed_pauses(ROOT)
    # The search follows the calls: it knows the helpers and the steps that ask through them.
    assert {"core_daemon.workflow.gates.ask_person", "core_daemon.workflow.model3d.build.submit"} <= pausing
    assert bad == []


@pytest.mark.parametrize("handler, caught", [
    ("except Exception:\n        return {}", True),
    ("except:\n        return {}", True),
    ("except GraphBubbleUp:\n        raise\n    except Exception:\n        return {}", False),
    ("except ValueError:\n        return {}", False),
])
def test_the_search_finds_a_swallowed_pause(tmp_path, handler, caught):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "ask.py").write_text("from langgraph.types import interrupt\ndef ask():\n    return interrupt(1)\n")
    (package / "step.py").write_text(f"from . import ask\ndef step(state):\n    try:\n        return ask.ask()\n    {handler}\n")
    assert bool(swallowed_pauses(package)[1]) is caught


def test_an_answered_question_is_not_replaced_by_what_became_possible_meanwhile(rt, monkeypatch, tmp_path):
    """The person was asked for a picture because no image channel was set up. One that is set up before they answer must
    neither be billed for a picture nor win over the one they gave."""
    drawn, ready = [], []

    def channel(_store, prompt, **_):
        if not ready:
            return None
        drawn.append(prompt)
        return {"imageBytes": b"from the channel"}

    monkeypatch.setattr(concept_drafts, "_generate_via_channel", channel)
    given = tmp_path / "mine.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(given)
    define(rt, [NodeSpec("ask", "Ask", "s", fn=lambda s: {
        "got": Image.open(io.BytesIO(plan._concept_for_text(gates.context(), {"prompt": "a chair"}))).size[0]})], entry="ask")
    run_id = rt.start("mini.standard", {}, policy={"mode": "every"})["run_id"]
    wait_for(lambda: pending(rt, run_id))
    ready.append(True)
    rt.resume(run_id, {"action": "approve", "formValues": {"conceptPath": str(given)}}, "in_app")
    finish(rt, run_id)
    state = rt._graph({"workflow_id": "mini.standard", "graph": "main"}).get_state(rt._config(run_id)).values
    assert state["got"] == 8 and drawn == []


def test_answering_is_only_true_for_the_execution_that_asked(rt):
    seen = []

    def ask(state):
        seen.append(gates.answering())
        gates.ask_person(request("q"))
        return {"tries": len(seen)}

    define(rt, [NodeSpec("ask", "Ask", "s", fn=ask)], entry="ask")
    run_id = rt.start("mini.standard", {})["run_id"]
    wait_for(lambda: pending(rt, run_id))
    rt.resume(run_id, {"action": "approve"}, "in_app")
    finish(rt, run_id)
    assert seen == [False, True]
    rt.rollback(run_id, node_id="ask")
    wait_for(lambda: pending(rt, run_id))
    assert seen == [False, True, False]


@pytest.mark.parametrize("where", ["fn", "apply"])
def test_a_result_the_state_does_not_declare_is_an_error_not_lost(rt, where):
    lost = {"fn": lambda s: {"undeclared": 1}} if where == "fn" else {"fn": lambda s: {}, "apply": lambda s, d: {"undeclared": 1}}
    assert "undeclared" not in MiniState.__annotations__
    define(rt, [NodeSpec("n", "Node", "s", **lost)], entry="n")
    assert "undeclared" in finish(rt, rt.start("mini.standard", {})["run_id"], "failed")["error"]
