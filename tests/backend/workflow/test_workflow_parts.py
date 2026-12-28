"""One part of a run stopped, continued, retried and done again alone, also when it is a part of a part. No model or program."""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any, TypedDict

import pytest

from workflow_fixture import counter, finish, rt, wait_for  # noqa: F401  (fixtures)
from core_daemon.store import Problem
from core_daemon.workflow import gates, registry
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import ChildSpec, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

ID = "tree.standard"


class State(TypedDict, total=False):
    name: str
    required: bool
    again: list[str]
    made: Any
    parts: dict[str, Any]
    rounds: int


class Tree:
    """Two groups, each of two leaves: main waits for the groups, a group for its leaves. `ran` counts the steps, `hooks` are
    called in front of the work of a step with its run id. A leaf hands on which making of it this is."""

    def __init__(self, rt: Any) -> None:
        self.rt, self.ran, self.hooks = rt, Counter(), {}
        self.required = True

    def step(self, name: str, work: Any = None, **more: Any) -> NodeSpec:
        def fn(state: State) -> dict:
            ctx = gates.context()
            where = f"{ctx.run_id.partition(':')[2] or 'main'}/{name}"
            if hook := self.hooks.get(name):
                hook(ctx.run_id)
            self.ran[where] += 1
            ctx.doubt({"what": f"{where} {self.ran[where]}"})
            return work(state, self.ran[where]) if work else {}

        return NodeSpec(name, name.title(), "s", fn=fn, **more)

    def gather(self, graph: str, keys: Any) -> Any:
        def fn(state: State) -> dict:
            results = gates.wait_children([ChildSpec(
                graph=graph, key=key, title=key, required=self.required, input={"name": key}) for key in keys(state)])
            if hook := self.hooks.get("joined"):
                hook(gates.context().run_id)
            return {"parts": {**(state.get("parts") or {}), **{
                result["key"]: result["output"].get("made", result["status"]) for result in results}}, "again": []}

        return fn

    def define(self, rounds: int = 0, closed: Any = None) -> None:
        """`rounds`: how many times the check after the groups sends the group "g1" back to be made anew. `closed` as in a definition."""
        main = GraphSpec("main", State, "first", [
            self.step("first", next="groups"),
            NodeSpec("groups", "Groups", "s", fn=self.gather("group", lambda s: s.get("again") or ["g1", "g2"]), hidden=True, next="sum"),
            self.step("sum", lambda s, n: {"rounds": s.get("rounds", 0) + 1, "again": ["g1"] if s.get("rounds", 0) < rounds else []},
                      route=lambda s: "groups" if s["again"] else None, routes=("groups",), next="last"),
            self.step("last", review=lambda s: {"kind": "form_confirm", "title": "Last", "summary": str(s["parts"])}),
        ])
        group = GraphSpec("group", State, "open", [
            self.step("open", next="leaves"),
            NodeSpec("leaves", "Leaves", "s", fn=self.gather("leaf", lambda s: ["x", "y"]), hidden=True, next="join"),
            self.step("join", lambda s, n: {"made": s["parts"]}),
        ], output=lambda s: {"made": s["made"]}, parent_node="groups")
        leaf = GraphSpec("leaf", State, "make", [
            self.step("make", lambda s, n: {"made": n}, next="trim"),
            self.step("trim"),
        ], output=lambda s: {"made": s["made"]}, parent_node="leaves")
        registry.register(WorkflowDefinition(
            id=ID, domain="tree", label="Tree", graphs={"main": main, "group": group, "leaf": leaf}, stages=(StageSpec("s", "S"),),
            digest=lambda s: {"passed": True, "parts": s["parts"]}, every_stops=frozenset({"last"}), closed=closed))

    def start(self, **policy: Any) -> str:
        return self.rt.start(ID, {}, policy=policy or None)["run_id"]

    def made(self, run_id: str) -> dict:
        return finish(self.rt, run_id)["output"]["digest"]["parts"]

    def quiet(self) -> None:
        wait_for(lambda: not self.rt._active)

    def since(self, before: Counter) -> dict[str, int]:
        return dict(self.ran - before)


@pytest.fixture
def tree(rt):  # noqa: F811
    made = Tree(rt)
    made.define()
    yield made
    registry.unregister(ID)


def notes(rt, run_id):  # noqa: F811
    return sorted(doubt["what"] for doubt in rt.records.doubts(run_id))


@pytest.mark.parametrize("step, steps", [("make", ["make", "trim"]), ("trim", ["trim"])])
def test_one_part_of_a_part_is_done_again_and_everything_else_stays(tree, rt, step, steps):  # noqa: F811
    run_id = tree.start()
    assert tree.made(run_id) == {"g1": {"x": 1, "y": 1}, "g2": {"x": 1, "y": 1}}
    tree.quiet()
    before, ids = Counter(tree.ran), {run["run_id"] for run in rt._tree(run_id)}
    for time_ in (2, 3):  # the second time the runs above stand on the way back they made for the first
        rt.rollback(f"{run_id}:group:g1:leaf:y", node_id=step)
        want = time_ if step == "make" else 1
        wait_for(lambda: tree.ran["main/last"] == time_)
        assert tree.made(run_id) == {"g1": {"x": 1, "y": want}, "g2": {"x": 1, "y": 1}}
        tree.quiet()
        assert tree.since(before) == {**{f"group:g1:leaf:y/{name}": 1 for name in steps}, "group:g1/join": 1, "main/sum": 1, "main/last": 1}
        before = Counter(tree.ran)
    assert {run["run_id"] for run in rt._tree(run_id)} == ids
    assert {child["status"] for child in rt.detail(run_id)["children"]} == {"completed"}
    # Every step that counts has said its line once, the ones that were replaced are gone.
    assert notes(rt, run_id) == sorted(f"{where} {count}" for where, count in tree.ran.items())


@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("how", ["recover", "rollback"])
def test_a_part_that_failed_is_tried_again_alone(tree, rt, required, how):  # noqa: F811
    tree.required, broken = required, [True]

    def breaks(run_id):
        if broken and run_id.endswith(":g1:leaf:y"):
            raise RuntimeError("it broke")

    tree.hooks["trim"] = breaks
    run_id = tree.start()
    if required:
        assert "g1" in finish(rt, run_id, "failed")["error"]
        assert rt.records.run(f"{run_id}:group:g1")["status"] == "failed"
    else:
        assert tree.made(run_id)["g1"] == {"x": 1, "y": "failed"}
    tree.quiet()
    before = Counter(tree.ran)
    broken.clear()
    leaf = f"{run_id}:group:g1:leaf:y"
    rt.recover(leaf) if how == "recover" else rt.rollback(leaf, node_id="trim")
    wait_for(lambda: tree.ran["main/last"] == before["main/last"] + 1)
    assert tree.made(run_id) == {"g1": {"x": 1, "y": 1}, "g2": {"x": 1, "y": 1}}
    tree.quiet()
    assert tree.since(before) == {"group:g1:leaf:y/trim": 1, "group:g1/join": 1, "main/sum": 1, "main/last": 1}
    assert len(rt._tree(run_id)) == 7 and rt.records.run(run_id)["error"] is None


class Over:
    """The making of a run is over from the moment `begin` is called on."""

    def __init__(self) -> None:
        self.over, self.asked = False, []

    def begin(self, run_id: str = "") -> None:
        self.over = True

    def __call__(self, store: Any, run: dict, sure: bool) -> Exception | None:
        self.asked.append((run["run_id"], sure))
        return Problem(409, "the making is over", code="OVER") if self.over else None


def refused(ask, *args, **more):
    with pytest.raises(Problem) as told:
        ask(*args, **more)
    return told.value.code


def test_when_the_making_is_over_no_step_is_done_again_and_what_is_left_is_carried_out(tree, rt):  # noqa: F811
    over, broken = Over(), {"trim", "last"}
    tree.required = False
    tree.define(closed=over)

    def breaks(name, where):
        def hook(run_id):
            if name in broken and run_id.endswith(where):
                raise RuntimeError("it broke")
        return hook

    tree.hooks.update(trim=breaks("trim", ":g1:leaf:y"), sum=over.begin, last=breaks("last", ""))
    run_id = tree.start()
    finish(rt, run_id, "failed")  # behind the step that ended the making
    tree.quiet()
    broken.clear()
    before, failed, done = Counter(tree.ran), f"{run_id}:group:g1:leaf:y", f"{run_id}:group:g2:leaf:x"
    detail = rt.detail(run_id)
    parts = {part["id"]: part for part in detail["children"]}
    assert detail["recoverable"] is True and not any(part["recoverable"] for part in parts.values()) and parts[failed]["status"] == "failed"
    assert not [step for step in (*detail["nodes"], *(one for part in parts.values() for one in part["steps"])) if step["canRedo"]]
    assert [stage["rerunNodeId"] for stage in detail["stages"]] == [None] and {sure for _, sure in over.asked} == {False}
    assert refused(rt.rollback, run_id, node_id="first") == refused(rt.rollback, run_id, node_id="last") == "OVER"
    assert refused(rt.rollback, run_id, checkpoint_id=detail["history"][0]["checkpointId"]) == "OVER"
    assert refused(rt.rollback, done, node_id="make") == refused(rt.recover, failed) == "OVER"  # the run is past what that part would give
    assert {run for run, _ in over.asked} == {run_id} and over.asked[-1] == (run_id, True)
    assert rt.records.run(run_id)["status"] == "failed" and tree.ran == before
    rt.recover(run_id)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": "failed"} and tree.since(before) == {"main/last": 1}


def test_a_part_that_is_still_waited_for_goes_on_when_the_making_is_over(tree, rt):  # noqa: F811
    over, broken = Over(), [True]
    tree.define(closed=over)

    def trim(run_id):
        if run_id.endswith(":g1:leaf:y"):
            wait_for(lambda: over.over)
            if broken:
                raise RuntimeError("it broke")
        elif run_id.endswith(":g1:leaf:x"):
            over.begin()

    tree.hooks["trim"] = trim
    run_id = tree.start()
    finish(rt, run_id, "failed")
    tree.quiet()
    broken.clear()
    leaf, before = f"{run_id}:group:g1:leaf:y", Counter(tree.ran)
    assert {part["id"] for part in rt.detail(run_id)["children"] if part["recoverable"]} == {f"{run_id}:group:g1", leaf}
    assert refused(rt.rollback, leaf, node_id="make") == "OVER"
    rt.recover(leaf)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 1}
    assert tree.since(before) == {"group:g1:leaf:y/trim": 1, "group:g1/join": 1, "main/sum": 1, "main/last": 1}


def test_a_part_is_tried_again_after_a_stop_while_its_first_result_was_taken_over(tree, rt):  # noqa: F811
    """The run had read that the part failed, and was stopped before the step that waited for it was saved."""
    tree.required, broken, joining = False, [True], threading.Event()

    def breaks(run_id):
        if broken and run_id.endswith(":g1:leaf:y"):
            raise RuntimeError("it broke")

    def slow(run_id):
        if run_id.endswith(":g1") and not joining.is_set():
            joining.set()
            while True:
                gates.context().check_cancelled()
                time.sleep(0.01)

    tree.hooks.update(trim=breaks, joined=slow)
    run_id = tree.start()
    assert joining.wait(20)
    rt.cancel(run_id)
    tree.quiet()
    broken.clear()
    leaf = f"{run_id}:group:g1:leaf:y"
    rt.recover(leaf)
    finish(rt, leaf)
    rt.recover(run_id)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 1} and tree.ran["group:g1:leaf:x/trim"] == 1


def test_the_run_fails_again_with_the_parts_that_are_still_missing(tree, rt):  # noqa: F811
    broken = {"x", "y"}

    def breaks(run_id):
        if run_id[-1] in broken and ":g1:" in run_id:
            raise RuntimeError("it broke")

    tree.hooks["trim"] = breaks
    run_id = tree.start()
    finish(rt, run_id, "failed")
    tree.quiet()
    broken.remove("x")
    rt.recover(f"{run_id}:group:g1:leaf:x")
    group = wait_for(lambda: (run := rt.records.run(f"{run_id}:group:g1"))["status"] == "failed" and run)
    finish(rt, run_id, "failed")
    assert "y" in group["error"] and "x" not in group["error"]
    tree.quiet()
    broken.clear()
    rt.recover(run_id)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 1} and tree.ran["group:g1:leaf:x/trim"] == 1


def held(tree, run_part: str, step: str = "trim") -> tuple[threading.Event, threading.Event]:
    """The step of this part waits until it is let go or stopped."""
    entered, release = threading.Event(), threading.Event()

    def hold(run_id):
        if run_id.endswith(run_part):
            entered.set()
            while not release.wait(0.02):
                gates.context().check_cancelled()

    tree.hooks[step] = hold
    return entered, release


@pytest.mark.parametrize("required", [True, False])
def test_a_stopped_run_goes_on_with_all_its_parts(tree, rt, required):  # noqa: F811
    """An optional part, too: only one that was stopped on its own is left out."""
    tree.required = required
    entered, release = held(tree, ":g1:leaf:y")
    run_id = tree.start()
    assert entered.wait(20)
    if not required:
        other = f"{run_id}:group:g2:leaf:x"
        wait_for(lambda: rt.records.run(other))
        rt.cancel(other)  # may be through already
        alone = rt.records.run(other)["status"]
    rt.cancel(run_id)
    tree.quiet()
    release.set()
    rt.recover(run_id)
    made = tree.made(run_id)
    assert made["g1"] == {"x": 1, "y": 1}
    assert made["g2"] == {"x": 1 if required or alone == "completed" else "cancelled", "y": 1}


def test_a_part_of_a_stopped_run_goes_on_alone_and_is_there_when_the_rest_does(tree, rt):  # noqa: F811
    _, release = held(tree, ":y")
    run_id = tree.start()
    leaves = wait_for(lambda: len(runs := [run for run in rt._tree(run_id) if run["graph"] == "leaf"]) == 4 and runs)
    wait_for(lambda: all(run["status"] == "completed" if run["child_key"] == "x" else run["current_node"] == "trim"
                         for run in (rt.records.run(leaf["run_id"]) for leaf in leaves)))
    rt.cancel(run_id)
    tree.quiet()
    release.set()
    leaf = f"{run_id}:group:g1:leaf:y"
    rt.recover(leaf)
    finish(rt, leaf)
    # It was the only one its group was still waiting for, and the group is a part that others were stopped with.
    finish(rt, f"{run_id}:group:g1")
    tree.quiet()
    assert rt.records.run(run_id)["status"] == "cancelled" and "main/sum" not in tree.ran
    assert rt.records.run(f"{run_id}:group:g2")["status"] == "cancelled"
    before = Counter(tree.ran)
    rt.recover(run_id)
    assert tree.made(run_id) == {"g1": {"x": 1, "y": 1}, "g2": {"x": 1, "y": 1}}
    tree.quiet()
    assert tree.since(before) == {"group:g2:leaf:y/trim": 1, "group:g2/join": 1, "main/sum": 1, "main/last": 1}


def test_one_part_is_stopped_while_the_others_go_on(tree, rt):  # noqa: F811
    entered, release = held(tree, ":g1:leaf:y")
    run_id = tree.start()
    assert entered.wait(20)
    leaf = f"{run_id}:group:g1:leaf:y"
    rt.cancel(leaf)
    finish(rt, run_id, "failed")  # it is needed, and the rest has come as far as it can without it
    assert rt.records.run(f"{run_id}:group:g2")["status"] == "completed"
    tree.quiet()
    release.set()
    rt.recover(leaf)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 1} and tree.ran["group:g1:leaf:x/make"] == 1


def test_a_part_is_not_done_again_while_the_run_is_at_a_later_step_or_after_it_was_replaced(tree, rt):  # noqa: F811
    entered, release = held(tree, "", "last")
    run_id = tree.start()
    assert entered.wait(20)
    leaf = f"{run_id}:group:g1:leaf:y"
    with pytest.raises(Problem) as busy:
        rt.rollback(leaf, node_id="make")
    assert busy.value.code == "WORKFLOW_RUN_BUSY"
    rt.records.update_run(leaf, status="failed")  # an optional one could have
    with pytest.raises(Problem) as busy:
        rt.recover(leaf)
    assert busy.value.code == "WORKFLOW_RUN_BUSY" and rt.records.run(leaf)["status"] == "failed"
    rt.records.update_run(leaf, status="completed")
    release.set()
    before = rt.records.run(finish(rt, run_id)["run_id"])
    assert before["status"] == "completed"
    tree.quiet()
    rt.rollback(run_id, node_id="groups")
    wait_for(lambda: tree.ran["main/last"] == 2)
    finish(rt, run_id)
    tree.quiet()
    state = [(run["run_id"], run["status"]) for run in rt._tree(run_id)]
    with pytest.raises(Problem) as replaced:
        rt.rollback(leaf, node_id="make")
    assert replaced.value.code == "WORKFLOW_PART_REPLACED"
    assert [(run["run_id"], run["status"]) for run in rt._tree(run_id)] == state


def test_a_question_of_a_later_step_is_closed_and_asked_again_about_the_new_result(tree, rt):  # noqa: F811
    run_id = tree.start(mode="every")
    first = wait_for(lambda: rt.records.pending_interrupts(run_id))
    tree.quiet()
    rt.rollback(f"{run_id}:group:g2:leaf:x", node_id="make")
    with pytest.raises(Problem):
        rt.resume(run_id, {"action": "approve", "interruptId": first[0]["interrupt_id"]}, "desktop")
    second = wait_for(lambda: tree.ran["main/last"] == 2 and rt.records.pending_interrupts(run_id))
    assert len(second) == 1 and second[0]["payload"]["summary"] == str({"g1": {"x": 1, "y": 1}, "g2": {"x": 2, "y": 1}})
    wait_for(lambda: rt.records.run(run_id)["status"] == "waiting_human")
    rt.resume(run_id, {"action": "approve", "interruptId": second[0]["interrupt_id"]}, "desktop")
    finish(rt, run_id)


def test_a_part_of_an_earlier_round_brings_that_round_back(tree, rt):  # noqa: F811
    """The check has asked for "g1" a second time. Doing "g2" again takes the run back to the first round, where the first
    "g1" counts; the second one is no longer shown and its notes are gone."""
    tree.define(rounds=1)
    run_id = tree.start()
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 1}
    tree.quiet()
    second = f"{run_id}:group:g1.2"
    assert second in {child["id"] for child in rt.detail(run_id)["children"]}
    entered, release = held(tree, ":g2:leaf:x", "make")
    rt.rollback(f"{run_id}:group:g2:leaf:x", node_id="make")
    assert entered.wait(20)
    wait_for(lambda: rt.records.run(run_id)["status"] == "waiting_children")
    shown = {child["id"] for child in rt.detail(run_id)["children"]}
    assert f"{run_id}:group:g1" in shown and second not in shown
    assert not [line for line in notes(rt, run_id) if line.startswith("group:g1.2")]
    release.set()
    made = tree.made(run_id)
    assert made["g2"] == {"x": 2, "y": 1}
    assert f"{run_id}:group:g1.3" in {child["id"] for child in rt.detail(run_id)["children"]}, "and the second round is made anew"


def test_a_part_that_is_sent_back_while_its_results_are_read_is_waited_for(tree, rt, monkeypatch):  # noqa: F811
    """"y" ends and the group reads what its parts have made. In that moment "x" is sent back."""
    entered, release = held(tree, ":g1:leaf:y")
    run_id = tree.start()
    x, reading, asked = f"{run_id}:group:g1:leaf:x", threading.Event(), []
    assert entered.wait(20)
    finish(rt, x)
    child = rt.records.child

    def slowly(interrupt_id, key):
        found = child(interrupt_id, key)
        if key == "y" and found and found["status"] == "completed" and found["parent_run_id"] == f"{run_id}:group:g1" and not reading.is_set():
            reading.set()  # both parts have been read as completed
            time.sleep(0.5)
        return found

    monkeypatch.setattr(rt.records, "child", slowly)

    def send_back():
        assert reading.wait(20)
        try:
            rt.rollback(x, node_id="make")
        except Problem as exc:
            asked.append(exc.code)

    asker = threading.Thread(target=send_back)
    asker.start()
    release.set()
    asker.join(30)
    made = tree.made(run_id)
    # Either the request came first and its result is used, or it came too late and was refused.
    assert (made["g1"]["x"], asked) in ((2, []), (1, ["WORKFLOW_RUN_BUSY"]))


def test_two_parts_are_sent_back_at_the_same_time(tmp_path, monkeypatch):
    """With one worker the runs above have not even begun to go back when the second request comes."""
    monkeypatch.setenv("WF_COUNTER", str(tmp_path / "counter.log"))
    from core_daemon.store import Store

    runtime = WorkflowRuntime(Store(tmp_path / "store"), workers=1)
    tree = Tree(runtime)
    tree.define()
    try:
        run_id = tree.start()
        tree.made(run_id)
        tree.quiet()
        before = Counter(tree.ran)
        parts = [f"{run_id}:group:{group}:leaf:{leaf}" for group, leaf in (("g1", "x"), ("g1", "y"), ("g2", "x"))]
        start = threading.Barrier(len(parts))
        askers = [threading.Thread(target=lambda part=part: (start.wait(), runtime.rollback(part, node_id="make"))) for part in parts]
        for asker in askers:
            asker.start()
        for asker in askers:
            asker.join(30)
        wait_for(lambda: tree.ran["main/last"] == 2)
        assert tree.made(run_id) == {"g1": {"x": 2, "y": 2}, "g2": {"x": 2, "y": 1}}
        tree.quiet()
        assert tree.since(before) == {**{f"{part.partition(':')[2]}/{step}": 1 for part in parts for step in ("make", "trim")},
                                      "group:g1/join": 1, "group:g2/join": 1, "main/sum": 1, "main/last": 1}
    finally:
        runtime.close()
        registry.unregister(ID)


def test_a_stop_during_a_retry_wins_and_the_retry_can_be_asked_for_again(tree, rt):  # noqa: F811
    broken = [True]

    def breaks(run_id):
        if broken and run_id.endswith(":g1:leaf:y"):
            raise RuntimeError("it broke")

    tree.hooks["trim"] = breaks
    run_id = tree.start()
    finish(rt, run_id, "failed")
    tree.quiet()
    broken.clear()
    leaf = f"{run_id}:group:g1:leaf:y"
    for _ in range(5):
        _, release = held(tree, ":g1:leaf:y")
        rt.recover(leaf)
        asker = threading.Thread(target=rt.cancel, args=(run_id,))
        asker.start()
        rt.recover(leaf)  # whichever comes first
        asker.join(30)
        rt.cancel(run_id)
        assert rt.records.run(leaf)["status"] == rt.records.run(run_id)["status"] == "cancelled"
        tree.quiet()
    release.set()
    rt.recover(run_id)
    assert tree.made(run_id) == {"g1": {"x": 1, "y": 1}, "g2": {"x": 1, "y": 1}}
    assert tree.ran["group:g1:leaf:y/make"] == 1 and len(rt._tree(run_id)) == 7


def test_when_going_back_cannot_be_saved_nothing_has_changed(tree, rt, monkeypatch):  # noqa: F811
    run_id = tree.start()
    tree.made(run_id)
    tree.quiet()
    leaf, fork, forks = f"{run_id}:group:g1:leaf:y", rt._fork, []

    def once_only(*args):
        if len(forks) == 2:
            raise OSError("the disk is full")
        forks.append(fork(*args))
        return forks[-1]

    def shape():
        return rt._tree(run_id), [node["status"] for node in rt.detail(run_id)["nodes"]]

    before = shape()
    monkeypatch.setattr(rt, "_fork", once_only)
    with pytest.raises(OSError):
        rt.rollback(leaf, node_id="make")
    assert len(forks) == 2
    now = shape()
    changed = {key for one, other in zip(before[0], now[0]) for key in one if one[key] != other[key]}
    assert changed <= {"updated_at"} and now[1] == before[1]
    monkeypatch.undo()
    rt.rollback(leaf, node_id="make")
    wait_for(lambda: tree.ran["main/last"] == 2)
    assert tree.made(run_id)["g1"] == {"x": 1, "y": 2}


def test_one_part_goes_on_with_the_agent_selected_now(tree, rt, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    broken = [True]

    def breaks(run_id):
        if broken and run_id.endswith(":g1:leaf:y"):
            raise RuntimeError("it broke")

    tree.hooks["trim"] = breaks
    run_id = rt.start(ID, {"cli": "antigravity"})["run_id"]
    finish(rt, run_id, "failed")
    tree.quiet()
    broken.clear()
    rt.recover(f"{run_id}:group:g1:leaf:y", "claude")
    tree.made(run_id)
    assert rt.records.run(run_id)["input"]["cli"] == "claude", "steps read it from the whole run"


def test_a_step_of_a_part_named_on_a_run_above_does_all_its_parts_again(tree, rt):  # noqa: F811
    run_id = tree.start()
    tree.made(run_id)
    tree.quiet()
    before = Counter(tree.ran)
    rt.rollback(f"{run_id}:group:g1", node_id="trim")  # its own wait
    wait_for(lambda: tree.ran["main/last"] == 2)
    tree.made(run_id)
    tree.quiet()
    assert tree.since(before) == {**{f"group:g1:leaf:{leaf}.2/{step}": 1 for leaf in "xy" for step in ("make", "trim")},
                                  "group:g1/join": 1, "main/sum": 1, "main/last": 1}
    rt.rollback(run_id, node_id="trim")  # two waits up
    wait_for(lambda: tree.ran["main/last"] == 3)
    assert set(tree.made(run_id)) == {"g1", "g2"} and tree.ran["group:g2.2:leaf:x/trim"] == 1


def test_the_flow_chart_leads_through_parts_of_parts(tree):
    from core_daemon.workflow.api import _definition_shape

    leads = {node["id"]: {*node["nextNodes"], *node["returnsTo"]} for node in _definition_shape(registry.get(ID))["nodes"]}
    assert leads == {"first": {"open"}, "open": {"make"}, "make": {"trim"}, "trim": {"join"}, "join": {"sum"},
                     "sum": {"open", "last"}, "last": set()}


# ------------------------------------------------------------------ a part that is a run of another workflow

@pytest.fixture
def mixed(tree):
    """`mixed(asks)` starts a run with one part that belongs to another workflow. That one has a question of its own after its work."""
    other, own = "tree.other", "tree.mixed"

    def start(asks: str, **policy) -> str:
        registry.register(WorkflowDefinition(
            id=other, domain="other", label="Other", stages=(StageSpec("s", "S"),), every_stops=frozenset({"ready"}), version=3, graphs={
                "whole": GraphSpec("whole", State, "ready", [tree.step("ready", lambda s, n: {"made": n}, review=lambda s: {
                    "kind": "form_confirm", "title": "Ready", "summary": ""})], output=lambda s: {"made": s["made"]})}, main="whole"))

        def ask(state: State) -> dict:
            (result,) = gates.wait_children([ChildSpec(key="p", title="p", workflow=other, graph="whole", required=True, input={}, asks=asks)])
            return {"parts": result["output"]}

        registry.register(WorkflowDefinition(
            id=own, domain="mixed", label="Mixed", stages=(StageSpec("s", "S"),), rework="again.effect_look",
            every_stops=frozenset({"last"}), graphs={"main": GraphSpec("main", State, "part", [
                NodeSpec("part", "Part", "s", fn=ask, next="last"),
                tree.step("last", review=lambda s: {"kind": "form_confirm", "title": "Last", "summary": ""})])}, digest=lambda s: {"passed": True}))
        return tree.rt.start(own, {}, policy={"mode": "every", **policy})["run_id"]

    yield start
    registry.unregister(own)
    registry.unregister(other)


def _open_questions(rt, run_id):  # noqa: F811
    return [(record["run_id"] == run_id, record["payload"]["title"]) for record in rt.records.pending_interrupts(run_id)]


def test_a_part_of_another_workflow_runs_as_that_one_and_its_questions_follow_the_setting(mixed, rt):  # noqa: F811
    run_id = mixed("same")
    wait_for(lambda: _open_questions(rt, run_id) == [(False, "Ready")])
    (part,) = rt.records.children(run_id)
    assert (part["workflow_id"], part["workflow_version"], part["domain"], part["graph"]) == ("tree.other", 3, "other", "whole")
    rt.set_policy(run_id, {"mode": "auto"})  # the questions that are open are answered as well, whichever workflow asks them
    assert finish(rt, run_id)["status"] == "completed"


@pytest.mark.parametrize("override", [None, 0, 7])
def test_another_workflow_uses_its_own_rework_setting_unless_the_user_set_a_budget_for_the_run(mixed, rt, tree, override):
    from core_daemon.const import const
    counts = []
    tree.hooks["ready"] = lambda _: counts.append(gates.context().policy()["maxRework"])
    tree.hooks["last"] = tree.hooks["ready"]
    finish(rt, mixed("never", mode="auto", maxRework=override))
    assert counts == ([const("again.rework"), const("again.effect_look")] if override is None else [override, override])


def test_a_part_that_never_asks_goes_on_while_the_rest_still_asks(mixed, rt):  # noqa: F811
    run_id = mixed("never")
    wait_for(lambda: _open_questions(rt, run_id) == [(True, "Last")])
    assert [part["status"] for part in rt.records.children(run_id)] == ["completed"]
