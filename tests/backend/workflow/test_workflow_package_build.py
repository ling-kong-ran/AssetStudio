"""From a package to a workflow of the base: the public part, the graph, and runs on the real runtime with made-up results."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import workflow_package_fixture as fx
from workflow_fixture import rt, counter, wait_for  # noqa: F401  (fixtures)
from workflow_package_fixture import step
from core_daemon import agent_files
from core_daemon.store import Problem
from core_daemon.workflow import registry
from core_daemon.workflow.package import build, front as fronts, read as reader, types as t
from core_daemon.workflow.types import NodeSpec

ID = "demo.guide"
SETTLED = ("completed", "failed", "waiting_human", "cancelled")
AGREED = {"action": "approve", "formValues": {"title": "Kitchen", "lead": "cup"}}


def public(package: reader.Package) -> dict[str, Any]:
    return json.loads(json.dumps(fronts.front(package)))


class Guide:
    """The sample as a workflow of a runtime. `closed`: a reason why the package cannot be opened now."""

    def __init__(self, runtime, change=lambda doc, files: None, before=build.Before(()), **answers):
        self.rt, self.kinds, self.closed = runtime, fx.Acting(**answers), None
        self.package = fx.read_sample(change, self.kinds.product)
        registry.register(fx.voice())
        # In a workshop of its own: the registry takes one workflow for each, and only that of the app.
        registry.register(dataclasses.replace(build.definition(
            public(self.package), id=ID, label="Guide", version=1, opened=self.open, before=before, product=self.kinds.product), domain=ID))

    def open(self) -> reader.Package:
        if self.closed:
            raise Problem(403, self.closed)
        return self.package

    def start(self, policy=None, **form) -> None:
        self.run = self.rt.start(ID, {**fx.FORM, **form}, policy=policy)["run_id"]
        self.settled()

    def answer(self, **decision) -> None:
        self.rt.resume(self.run, decision, "in_app")
        self.settled()

    def settled(self) -> dict[str, Any]:
        wait_for(lambda: self.rt.records.run(self.run)["status"] in SETTLED)
        return self.rt.records.run(self.run)

    def status(self) -> str:
        return self.settled()["status"]

    def waits_at(self) -> str:
        (question,) = self.rt.records.pending_interrupts(self.run)
        return question["node_id"]

    def state(self) -> dict[str, Any]:
        run = self.rt.records.run(self.run)
        return self.rt._graph(run).get_state(self.rt._config(self.run)).values

    def made(self, name: str) -> list[list[str]]:
        """The entries that a step of the kind `run` has made, for each time it started some."""
        turns: dict[str, list[str]] = {}
        for row in sorted(self.rt.records.runs(limit=1000, parents_only=False), key=lambda row: row["created_at"]):
            step, _, entry = (row["child_key"] or "").partition(".")
            if row["parent_run_id"] == self.run and step == name:
                turns.setdefault(row["parent_interrupt_id"], []).append(entry)
        return list(turns.values())

    def digest(self) -> dict[str, Any]:
        return self.rt.records.run(self.run)["output"]["digest"]


@pytest.fixture
def guide(rt):  # noqa: F811
    yield lambda *args, **answers: Guide(rt, *args, **answers)
    registry.unregister(ID)
    registry.unregister("demo.voice")


# ---------------------------------------------------------------- the public part

def test_the_front_holds_nothing_of_the_package_that_is_not_public():
    doc, files = fx.sample()
    secret = 0

    def mark(value, key="", keep=False):
        """Every text the author wrote, made recognisable: in settings, conditions and what is said."""
        nonlocal secret
        if isinstance(value, dict):
            return {name: mark(one, name, keep or name in ("label", "why", "sends", "title")) for name, one in value.items()}
        if isinstance(value, list):
            return [mark(one, key, keep) for one in value]
        if key in ("zh-CN", "en") and isinstance(value, str):
            secret += 1
            return f"{value} secret{secret}"
        return value

    for graph in doc["graphs"].values():
        for one in graph["steps"]:
            sends = one["settings"].get("sends")
            one["settings"] = mark(one["settings"])
            if sends:
                one["settings"]["sends"] = sends
            for way in one["next"] if isinstance(one["next"], list) else ():
                way.update({name: mark(way[name], name) for name in ("why",) if name in way})
    files = {path: content + b"\n# hidden\n" if path.endswith((".md", ".py")) else content for path, content in files.items()}
    front = public(reader.read(fx.packed(doc, files), product=fx.PRODUCT))
    text = json.dumps({key: value for key, value in front.items() if key != "outcome"}, ensure_ascii=False)
    assert secret > 10 and "secret" not in text and "hidden" not in text
    for word in ("prompts/", "scripts/", "skills/", "files/", "programs/", '"when": {"value"', "again", "settings", "answer", "0.3"):
        assert word not in text, word
    assert not re.search(r"atLeast|atMost|\"times\"|\"say\"|\"from\"", text)
    assert len(text.encode()) < 8_000


def test_the_page_tests_have_the_front_of_this_sample():
    kept = Path(__file__).parents[2] / "fixtures/workflowPackageFront.json"
    assert json.loads(kept.read_text(encoding="utf-8")) == public(fx.read_sample())


def test_a_step_exports_what_the_runs_it_starts_let_out():
    def step(exports, *runs):
        return SimpleNamespace(written=None, kind=SimpleNamespace(exports=lambda written: exports, runs=lambda written: runs))

    graphs = {"page": SimpleNamespace(steps={"paint": step(False), "store": step(True)}), "cover": SimpleNamespace(steps={"front": step(False)}),
              "book": SimpleNamespace(steps={"pages": step(False, "page")})}
    assert [reader.lets_out(step(False, *runs), graphs) for runs in ((), ("cover",), ("page",), ("cover", "book"))] == [False, False, True, True]
    assert reader.lets_out(step(True, "cover"), graphs)


def test_the_front_says_where_steps_lead_stop_and_what_is_sent():
    front = public(fx.read_sample())
    main = {one["id"]: one for one in front["graphs"]["main"]["steps"]}
    assert main["order"]["leads"] == ["plan", None, "agree"] and main["hand"]["leads"] == [None]
    assert {name: one["stop"] for name, one in main.items() if one["stop"]} == {"agree": "always", "look": "every", "sample": "key", "accept": "key"}
    assert main["plan"]["reads"] == ["note"] and main["pages"]["reads"] == ["items"] and main["order"]["reads"] == []
    assert main["parts"]["runs"] == ["cover"] and main["pages"]["runs"] == ["page"]
    assert [name for name, one in main.items() if one["exports"]] == ["keep", "also", "hand"]
    assert front["cloud"]["first"] == ["measure"] and set(front["cloud"]["steps"]) == {"measure"}
    sent = front["cloud"]["steps"]["measure"]
    assert set(sent) == {"calculation", "sends", "values"} and sent["calculation"] == "layout-1" and sent["values"] == {
        "weights": ["order"], "ids": ["order"], "paper": ["order"], "binding": ["input.binding"]}
    assert front["input"]["binding"]["names"]["ring"]["en"] == "Ring binder" and front["platforms"] == ["windows-x64", "linux-x64"]


def test_needs_follow_the_choice_that_makes_a_difference():
    front = public(fx.read_sample())
    form = {**fx.FORM, "references": [], "entries": 2, "paper": None, "stand": None}
    without, with_ = fronts.needs_for(front, form), fronts.needs_for(front, {**form, "stand": "glb-1"})
    assert ["agentCli"] in with_ and ["agentCli"] not in without and ["blender"] in without
    assert ("agentCli",) not in fronts.always_needed(front) and ("blender",) in fronts.always_needed(front)


def test_a_package_that_is_not_the_signed_one_is_refused():
    doc, files = fx.sample()
    front = public(fx.read_sample())
    reader.read(fx.packed(doc, files), product=fx.PRODUCT, front=front)
    step(doc, "agree")["settings"]["stop"] = "always"
    step(doc, "keep")["label"]["en"] = "Keep them"
    with pytest.raises(t.Refused, match="public part"):
        reader.read(fx.packed(doc, files), product=fx.PRODUCT, front=front)


def test_a_package_that_changes_nothing_keeps_the_public_part_it_was_signed_with():
    """Those were signed, and kept by runs, before a step could say which kind of run it belongs to."""
    doc, files = fx.sample()
    del doc["input"]["stand"]["box"]
    front = public(reader.read(fx.packed(doc, files), product=fx.PRODUCT))
    assert all(set(one) == {"id", "kind", "stage", "label", "leads", "stop", "reads", "runs", "exports"} for graph in front["graphs"].values() for one in graph["steps"])
    defn = build.definition(front, id=ID, label="Guide", version=1, opened=lambda: pytest.fail("opened"), product=fx.PRODUCT)
    assert defn.target is None and {node.when for graph in defn.graphs.values() for node in graph.nodes if not node.hidden} == {("new",)}


# ---------------------------------------------------------------- the graph

def test_the_graph_has_the_steps_ways_and_stops_of_the_package():
    kinds = fx.Acting()
    package = fx.read_sample(product=kinds.product)
    defn = build.definition(public(package), id=ID, label="Guide", version=3, opened=lambda: pytest.fail("opened"), product=kinds.product)
    doc, _ = fx.sample()
    assert (defn.id, defn.domain, defn.version, defn.target) == (ID, "model_3d", 3, "assetId")
    assert defn.needs and defn.target_needs == (("agentCli",),)
    # The steps behind the question for what is marked are those of a change alone.
    assert {node.id for graph in defn.graphs.values() for node in graph.nodes if node.when == ("change",)} == {"build", "keep", "also"}
    assert all(node.when == ("new", "change") for graph in defn.graphs.values() for node in graph.nodes if not node.hidden and "new" in node.when)
    assert [stage.id for stage in defn.stages] == [stage["id"] for stage in doc["stages"]]
    assert set(defn.graphs) == set(doc["graphs"])
    for name, graph in doc["graphs"].items():
        spec = defn.graphs[name]
        assert [node.id for node in spec.nodes] == [f"{name}.begin", *(one["id"] for one in graph["steps"])]
        assert [node.id for node in spec.nodes if node.hidden] == [spec.entry]
        for one in graph["steps"]:
            ways = one["next"] if isinstance(one["next"], list) else [{"to": one["next"]}]
            leads = {there or "__end__" for way in ways for there in ([way["to"], way["then"]] if "times" in way else [way["to"]])}
            node = defn.node(one["id"])
            assert set(node.routes) == leads and node.stage == one["stage"] and node.by == kinds.product.kinds[one["kind"]].by
            assert (node.review is not None) == (one["kind"] == "person")
        assert set(spec.nodes[0].routes) == {way["to"] for way in graph["entry"]} if isinstance(graph["entry"], list) else {graph["entry"]}
    assert defn.key_stops == {"sample", "accept"} and defn.every_stops == {"sample", "accept", "look"}
    # One step runs `page`, two run `cover`.
    assert defn.graphs["page"].parent_node == "pages" and defn.graphs["cover"].parent_node is None
    assert ("blender",) in defn.needs
    # The base catches what goes wrong here, so it only hands on what the last gate worked out.
    assert defn.graphs["page"].output({"_result": {"score": 3}}) == {"score": 3} and defn.graphs["main"].output is None


def test_a_kind_that_cannot_run_yet_is_refused_by_name(subtests):
    kinds, front = fx.Acting().product, public(fx.read_sample())
    for kind in reader.APP.kinds:
        lame = dataclasses.replace(kinds, kinds={**kinds.kinds, kind: dataclasses.replace(kinds.kinds[kind], run=None, question=None)})
        with subtests.test(kind=kind):
            with pytest.raises(Problem) as refused:
                build.definition(front, id=ID, label="Guide", version=1, opened=lambda: None, product=lame)
            assert refused.value.code == "WORKFLOW_KIND_WITHOUT_RUN" and f"kind {kind}" in str(refused.value)


@pytest.mark.parametrize("version, code", [(2, "WORKFLOW_NEEDS_UPDATE"), (0, "WORKFLOW_BEING_UPDATED")])
def test_another_version_of_a_kind_says_who_has_to_update(version, code):
    front = public(fx.read_sample())
    front["kinds"]["ask"] = version
    with pytest.raises(Problem) as refused:
        build.definition(front, id=ID, label="Guide", version=1, opened=lambda: None, product=fx.Acting().product)
    assert refused.value.code == code


# ---------------------------------------------------------------- runs

def test_the_sample_is_walked_to_its_delivery(guide):
    one = guide()
    one.start()
    assert one.waits_at() == "agree"  # in the automatic mode too: its `stop` is "always"
    one.answer(**AGREED)
    assert one.status() == "completed", one.settled()["error"]
    order = [name for name in one.kinds.order() if name not in ("paint", "frame", "look_at", "front")]
    assert list(dict.fromkeys(order)) == ["plan", "order", "measure", "looks", "arrange", "judge", "hand"]
    assert [one.made(name) for name in ("title_read", "parts", "back_page")] == [[[""]], [["cover", "voice"]], [[""]]]
    # The first page alone, then the two others.
    assert one.made("pages") == [["cup"], ["pan", "jug"]]
    assert one.digest() == {"assetId": None, "passed": True, "summary": "Kitchen：1 页", "reasons": []}


def test_a_step_gets_its_settings_worked_out(guide):
    one = guide()
    one.start(paper="#ffffff")
    one.answer(**AGREED)
    (plan,), (order,), (measure,) = (one.kinds.ran(name) for name in ("plan", "order", "measure"))
    assert plan["instruction"] == ("Plan a small illustrated guide with 2 entries.\n\nWhat it is about: Things in a kitchen\n\n"
                                   "What has to be different this time (empty at first): \n")
    assert order["values"]["paper"] == "#ffffff"
    assert measure["values"] == {"weights": [1, 2, 3], "ids": ["cup", "pan", "jug"], "paper": "#ffffff", "binding": "folded"}
    paints = one.kinds.ran("paint")
    assert {paint["prompt"].partition("\n")[0] for paint in paints} == {f'One picture for the entry "A {name}".' for name in ("cup", "pan", "jug")}
    assert paints[0]["references"][0] == {"type": "picture", "path": "/made/look1"} and paints[0]["references"][1].path == "files/border.png"
    (hand,) = one.kinds.ran("hand")
    names = [entry["name"].value(item=item) for entry in hand["files"] for item in ([None] if entry["each"] is None else entry["each"])]
    assert names == ["sheet.png", "table.json", "title.wav", "reading.wav", "cup", "pan", "jug"]


def test_a_choice_of_the_form_changes_the_ways(guide, monkeypatch):
    one = guide()
    monkeypatch.setattr(one.rt.store, "asset", lambda ident: {"id": ident})
    one.start(binding="ring", context={"assetId": "glb-1"})
    one.answer(**AGREED)
    assert not one.made("back_page") and len(one.kinds.ran("build")) == 1 and len(one.kinds.ran("keep")) == 1
    assert one.digest()["assetId"] == one.state()["of_keep"]["asset"]


def test_a_counted_way_ends_and_says_why(guide):
    one = guide(order=lambda step: {**fx.GOOD["order"](step), "faults": f"fault {len(step.memory)}"})
    one.start()
    assert one.status() == "completed" and one.kinds.order() == ["plan", "order"] * 3
    assert [plan["instruction"].splitlines()[-1] for plan in one.kinds.ran("plan")][1:] == [
        "What has to be different this time (empty at first): fault 0"] * 2
    assert one.digest() == {"assetId": None, "passed": False, "summary": "", "reasons": ["三次方案都不成立"]}


@pytest.mark.parametrize("rework, plans", [(0, 1), (1, 2), (5, 3)])
def test_the_smaller_of_times_and_the_persons_limit_counts(guide, rework, plans):
    one = guide(order=lambda step: {**fx.GOOD["order"](step), "faults": "never good"})
    one.start(policy={"mode": "auto", "stops": {}, "maxRework": rework, "spendCap": {}})
    assert len(one.kinds.ran("plan")) == plans


def test_without_any_rework_the_other_entries_are_still_made(guide):
    """The way from the first entry to the others says nothing, so it is no rework."""
    one = guide()
    one.start(policy={"mode": "auto", "stops": {}, "maxRework": 0, "spendCap": {}})
    one.answer(**AGREED)
    assert one.made("pages") == [["cup"], ["pan", "jug"]]


def test_rounds_a_person_asks_for_are_not_counted(guide):
    one = guide()
    one.start(policy={"mode": "auto", "stops": {}, "maxRework": 0, "spendCap": {}})
    for n in range(4):
        one.answer(action="replan", note=f"wish {n}")
        assert one.waits_at() == "agree"
        assert one.kinds.ran("plan")[-1]["instruction"].splitlines()[-1].endswith(f"wish {n}")
    one.answer(**AGREED)
    assert one.status() == "completed" and one.kinds.ran("looks")[0]["prompt"].splitlines()[-1] == ""  # `agree` was reached again, nothing is said any more


def test_after_the_word_of_a_person_a_plan_may_be_corrected_as_often_as_at_the_start(guide):
    faults = iter(["first", "", "second", "third", ""])  # two corrections are allowed; these are three, with a person in between
    one = guide(order=lambda step: {**fx.GOOD["order"](step), "faults": next(faults)})
    one.start()
    assert one.waits_at() == "agree"
    one.answer(action="replan", note="wish")
    assert one.waits_at() == "agree" and len(one.kinds.ran("plan")) == 5


def test_only_the_rejected_entries_are_made_again(guide):
    scores = iter([{"score": 5, "changes": [{"key": "pan", "note": "larger"}]}, {"score": 9, "changes": []}])
    one = guide(judge=lambda step: {"answer": next(scores), "by": "made up"})
    one.start()
    one.answer(**AGREED)
    assert one.made("pages") == [["cup"], ["pan", "jug"], ["pan"]]
    again = one.kinds.ran("paint")[-1]
    assert again["prompt"].splitlines()[1] == "larger" and len(again["references"]) == 2 and again["references"][1]["path"].startswith("/made/frame")
    assert one.digest()["passed"] is True


def test_words_on_an_entry_send_it_back_like_a_mark_does(guide):
    one = guide(judge=lambda step: {"answer": {"score": 9, "changes": []}, "by": "made up"})
    one.start(policy={"mode": "key", "stops": {}, "maxRework": 0, "spendCap": {}})
    one.answer(**AGREED)
    while one.waits_at() != "accept":
        one.answer(action="approve")
    said = {"pan": {"note": "larger"}}
    with pytest.raises(Problem) as err:
        one.answer(action="approve", itemDecisions=said)
    assert err.value.code == "WORKFLOW_BAD_DECISION"
    one.answer(action="revise", itemDecisions=said)
    assert one.made("pages")[-1] == ["pan"] and one.kinds.ran("paint")[-1]["prompt"].splitlines()[1] == "larger"


def test_an_answer_that_cannot_be_used_leaves_the_question_open(guide):
    one = guide()
    one.start()
    with pytest.raises(Problem, match="lead: "):
        one.rt.resume(one.run, {"action": "approve"}, "in_app")
    assert one.waits_at() == "agree"


def test_a_result_that_is_not_as_declared_stops_the_run(guide):
    one = guide(measure=lambda step: {"margin": 2, "ink": "#000000", "first": "cup", "grid": "one"})
    one.start()
    one.answer(**AGREED)
    assert one.status() == "failed" and "margin: 2 is above maximum 0.3" in one.settled()["error"]
    assert "of_measure" not in one.state()


def test_a_choice_has_to_be_one_that_is_there_now(guide):
    one = guide(measure=lambda step: {"margin": 0.1, "ink": "#000000", "first": "fork", "grid": "one"})
    one.start()
    one.answer(**AGREED)
    assert one.status() == "failed" and "one of cup, jug, pan" in one.settled()["error"]


def test_a_package_that_may_not_be_opened_stops_the_run_where_it_is(guide):
    one = guide()
    one.start()
    one.closed = "it cannot be opened now"
    with pytest.raises(Problem, match="cannot be opened"):
        one.rt.resume(one.run, AGREED, "in_app")
    one.closed = None
    one.answer(**AGREED)
    assert one.status() == "completed"


def test_a_child_that_cannot_open_the_package_at_its_end_fails_and_goes_on_later(guide):
    """Its output is worked out in its last step. Later, nobody would notice that it is missing."""
    one = guide(lambda doc, files: step(doc, "pages")["settings"].update(failed="stop"), look_at=lambda step: (setattr(one, "closed", one.wish), fx.GOOD["look_at"](step))[1])
    one.wish = "it cannot be opened now"
    one.start()
    one.rt.resume(one.run, AGREED, "in_app")
    wait_for(lambda: one.rt.records.run(one.run)["status"] == "failed")
    one.wish = one.closed = None
    one.rt.recover(one.run)
    wait_for(lambda: one.rt.records.run(one.run)["status"] == "completed")
    assert len(one.kinds.ran("paint")) == 3 and all(page["output"]["picture"] for page in one.state()["of_pages"]["items"])


# ---------------------------------------------------------------- going back with something said

def back_to(one, name, **said):
    one.rt.rollback(one.run, node_id=name, said=said)
    one.settled()


def test_going_back_to_a_step_with_a_note(guide):
    one = guide()
    one.start()
    one.answer(**AGREED)
    back_to(one, "looks", note="darker")
    assert one.status() == "completed", one.settled()["error"]
    assert [looks["prompt"].splitlines()[-1] for looks in one.kinds.ran("looks")] == ["", "darker"]
    # What was said counts for this step alone.
    assert one.state()["back"] == {"note": "", "items": []}


def test_going_back_to_a_list_with_one_entry_named_makes_only_this_one(guide):
    one = guide()
    one.start()
    one.answer(**AGREED)
    back_to(one, "pages", items=[{"key": "jug", "note": "rounder"}])
    assert one.status() == "completed", one.settled()["error"]
    assert one.made("pages")[2:] == [["jug"]]
    assert one.kinds.ran("paint")[-1]["prompt"].splitlines()[1] == "rounder"


def test_going_back_to_a_list_without_naming_an_entry_makes_all_again():
    front, latest = public(fx.read_sample()), {"of_pages": {"items": []}, "_memory": {"pages": {"cup": "1"}, "plan": {}}}
    assert build.reopen(front, "main", "pages", {}, latest, {}) == {"back": {"note": "", "items": [], "to": "pages"}}
    named = build.reopen(front, "main", "pages", {"_memory": {"plan": {}}}, latest, {"items": [{"key": "cup", "note": ""}]})
    assert named["of_pages"] == {"items": []} and named["_memory"] == {"plan": {}, "pages": {"cup": "1"}}
    with pytest.raises(Problem) as refused:
        build.reopen(front, "main", "order", {}, latest, {"note": "darker"})
    assert refused.value.code == "WORKFLOW_SAID_UNREAD"


# ---------------------------------------------------------------- what the page is told of a run

def told(one: Guide) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    detail = one.rt.detail(one.run)
    return detail, {node["id"]: node for node in detail["nodes"]}


def test_the_page_knows_what_a_step_hears_and_which_entries_can_be_named(guide):
    one = guide()
    one.start()
    nodes = told(one)[1]
    assert (nodes["plan"]["hears"], nodes["order"]["hears"], nodes["pages"]["hears"]) == (["note"], [], ["items"])
    assert [name for name, node in nodes.items() if node["exports"]] == ["hand"], "the others belong to a change of what is marked"
    assert nodes["pages"]["entries"] == nodes["parts"]["entries"] == [], "nothing is made yet"
    (title, lead) = told(one)[0]["interrupts"][0]["data"]["fields"]
    assert (title["least"], title["most"], title["box"], title["value"]) == (1, 60, "text", "Guide")
    assert (lead["type"], [option["id"] for option in lead["options"]], lead["value"]) == ("select", ["cup", "pan", "jug"], None)
    one.answer(**AGREED)
    nodes = told(one)[1]
    assert nodes["pages"]["entries"] == [{"key": key, "title": f"A {key}"} for key in ("cup", "pan", "jug")]
    assert [entry["key"] for entry in nodes["parts"]["entries"]] == ["cover", "voice"] and nodes["parts"]["entries"][0]["title"] in ("封面", "Cover")
    assert nodes["looks"]["entries"] == [], "it hears a note alone"


def test_the_page_is_shown_what_a_step_made_and_what_was_handed_over(guide, tmp_path):
    def handed(step):
        folder = step.ctx.new_dir() / "Kitchen"
        folder.mkdir()
        for name in ("sheet.png", "table.json", "title.wav"):
            (folder / name).write_bytes(b"made up")
        (folder.parent / "Kitchen.zip").write_bytes(b"made up")
        return {"folder": str(folder), "archive": {"type": "file", "path": str(folder.parent / "Kitchen.zip")}}

    remarks = [{"key": str(n), "note": "too close to the edge " * 20} for n in range(6)]

    def longer(doc, files):
        doc["types"]["remark"]["properties"]["note"]["maxLength"] = 600

    one = guide(longer, hand=handed, order=lambda step: {**fx.GOOD["order"](step), "remarks": remarks})
    one.start()
    assert told(one)[0]["deliveries"] == []
    one.answer(**AGREED)
    assert one.status() == "completed", one.settled()["error"]
    (delivery,) = told(one)[0]["deliveries"]
    assert (delivery["name"], [(file["name"], file["kind"]) for file in delivery["files"]]) == (
        "Kitchen", [("sheet.png", "picture"), ("table.json", "file"), ("title.wav", "sound")])
    base = one.rt.tree_dir(one.run)
    assert all((base / path).is_file() for path in (delivery["archive"], *(file["src"] for file in delivery["files"])))
    # The result alone, not how the base keeps it, and all of it.
    (made,) = one.rt.node_outputs(one.run, ["order"])["order"]["items"]
    assert set(made["values"]) == {"entries", "paper", "faults", "remarks"} and made["values"]["remarks"] == remarks
    # Gone from the folder, it is said to be gone.
    (base / delivery["archive"]).unlink()
    assert told(one)[0]["deliveries"][0]["archive"] is None


# ---------------------------------------------------------------- what the loader puts in front, and the form

def test_steps_of_the_loader_run_before_those_of_the_package(guide):
    seen = []

    def agree_on(state):
        seen.append(state["_terms"])
        return {"_agreed": "yes"}

    before = build.Before([NodeSpec("terms", "terms", "plan", fn=agree_on, hidden=True)], {"_terms": dict, "_agreed": str}, lambda store, given: {"_terms": {"most": given.pop("most")}})
    one = guide(before=before)
    one.start(most=40)
    assert seen == [{"most": 40}] and one.state()["_agreed"] == "yes" and one.kinds.order() == ["plan", "order"]
    assert "most" not in one.state()["input"]


def test_a_form_that_is_filled_in_wrong_is_refused_before_the_run(guide, subtests):
    one = guide()
    for form, field, reason in (
        ({"binding": "glued"}, "binding", "one of folded, ring"), ({"entries": 9}, "entries", "above maximum 4"), ({"request": ""}, "request", "below minLength 1"),
        ({"colour": "red"}, "colour", "no such field"), ({"spoken": None}, "spoken", "it is null"),
        ({"references": ["/etc/passwd"]}, "references", "a picture"), ({"stand": "glb-1"}, "stand", "context.assetId"),
    ):
        with subtests.test(form=form):
            with pytest.raises(Problem) as refused:
                one.start(**form)
            assert refused.value.code == "WORKFLOW_FORM" and reason in refused.value.extra["fields"][field]
    with pytest.raises(Problem) as refused:
        one.rt.start(ID, {"request": "x"})
    assert set(refused.value.extra["fields"]) == {"binding", "spoken"}, "these have no default"
    assert not one.rt.records.runs(limit=9)


def test_a_picture_of_the_person_is_kept_and_one_from_elsewhere_refused(guide, tmp_path):
    from PIL import Image

    one = guide()
    uploads = one.rt.store.exports / "agent_attachments"
    uploads.mkdir(parents=True, exist_ok=True)
    for path in (uploads / "a.png", tmp_path / "b.png"):
        Image.new("RGB", (8, 8), "#336699").save(path)
    with pytest.raises(Problem):
        one.start(references=[{"type": "picture", "path": str(tmp_path / "b.png")}])
    one.start(references=[{"type": "picture", "path": str(uploads / "a.png")}])
    (uploads / "a.png").unlink()
    (kept,) = one.kinds.ran("plan")[0]["files"]["reference"]
    assert Image.open(kept["path"]).size == (8, 8)
    with pytest.raises(Problem):
        one.start(context={"assetId": "glb-that-is-not-there"})


def test_starting_again_keeps_what_was_filled_in_and_takes_what_is_new(guide):
    from PIL import Image

    one = guide()
    uploads = one.rt.store.exports / "agent_attachments"
    uploads.mkdir(parents=True, exist_ok=True)
    for name, size in (("a.png", 8), ("b.png", 16)):
        Image.new("RGB", (size, size), "#336699").save(uploads / name)

    def again(**anew):
        one.run = one.rt.start_again(one.run, input=anew)["run_id"]
        one.settled()
        (kept,) = one.kinds.ran("plan")[-1]["files"]["reference"]
        return one.rt.records.run(one.run)["input"]["input"], Image.open(kept["path"]).size

    one.start(references=[{"type": "picture", "path": str(uploads / "a.png")}])
    first = one.rt.records.run(one.run)["input"]["input"]
    (uploads / "a.png").unlink()
    assert again() == (first, (8, 8))
    given, size = again(request="Another one", references=[{"type": "picture", "path": str(uploads / "b.png")}])
    assert given["request"] == "Another one" and size == (16, 16) and given["binding"] == first["binding"]
    with pytest.raises(Problem) as refused:
        again(colour="red")
    assert refused.value.code == "WORKFLOW_FORM" and set(refused.value.extra["fields"]) == {"colour"}


# ---------------------------------------------------------------- files of the package on the disk

def test_files_of_the_package_lie_open_only_while_the_step_runs(guide):
    seen = {}

    def border(step):
        script, given = step.file(step.settings["script"]), step.file(step.settings["files"]["picture"])
        seen.update(script=script, beside=sorted(path.name for path in script.parent.iterdir()), folder=step.folder, given=given.as_posix())
        return fx.made_up(step.result, "frame")

    def arrange(step):
        press = step.file(step.settings["files"]["press"])
        seen.update(press=sorted(path.name for path in press.iterdir()), platform=press.name)
        return fx.GOOD["arrange"](step)

    one = guide(frame=border, arrange=arrange)
    left = one.rt.store.root / agent_files.WORKFLOW_OPEN_DIR / "999999999-1.0" / "x"
    left.mkdir(parents=True)
    one.start()
    one.answer(**AGREED)
    assert one.status() == "completed", one.settled()["error"]
    assert seen["beside"] == ["arrange.py", "border.py", "check_plan.py", "order.py", "shared.py"] and seen["given"].startswith("/made/")
    assert seen["platform"] == build.machine() and len(seen["press"]) == 1
    assert not seen["folder"].exists() and not left.exists() and seen["folder"].is_relative_to(one.rt.store.root / agent_files.WORKFLOW_OPEN_DIR)


def test_another_computer_is_told_before_the_start(guide, monkeypatch):
    one = guide()
    monkeypatch.setattr(build, "machine", lambda: "macos-arm64")
    with pytest.raises(Problem) as refused:
        one.start()
    assert refused.value.code == "WORKFLOW_PLATFORM"


def test_a_run_is_still_to_be_seen_when_its_steps_cannot_be_carried_out_any_more(guide):
    one = guide()
    front, older = public(one.package), dataclasses.replace(one.kinds.product, kinds={
        name: dataclasses.replace(kind, run=None, question=None) for name, kind in one.kinds.product.kinds.items()})
    build.usable(front, one.kinds.product)
    with pytest.raises(Problem) as refused:
        build.definition(front, id=ID, label="Guide", version=1, opened=one.open, product=older)
    assert refused.value.code == "WORKFLOW_KIND_WITHOUT_RUN"
    seen = build.definition(front, id=ID, label="Guide", version=1, opened=one.open, product=older, shown=True)
    assert [node.id for node in seen.graphs["main"].nodes] == [node.id for node in registry.get(ID).graphs["main"].nodes]
