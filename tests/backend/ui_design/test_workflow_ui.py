"""The interface workshop's input box on the real runtime, checkpoints and document store; the model that designs is a fake. A run of each
kind is drawn by the real page, the others by a stand-in."""

from __future__ import annotations

import copy
import io
import json
import threading
import time
from pathlib import Path

import pytest
import ui_answers
import ui_documents
from asked_pictures import marks
from limits_fixture import changed as changed_limits
from PIL import Image

from core_daemon import designing, ui_vector
from core_daemon.ai import Unreadable
from core_daemon.references import workshop_pictures
from core_daemon.store import Problem, Store
from core_daemon.ui_design import design, files, layout, make, schema
from core_daemon.ui_design.tree import walk
from core_daemon.workflow import gates, registry
from core_daemon.workflow.graphs import ui as graph
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import Cancelled

KEEP = design.KEEP
SAMPLES = (ui_answers.clock, ui_answers.dive, ui_answers.bakery, ui_answers.caravan)
APPROVE = {"action": "approve"}
MISSING = "a harbour in the evening with one lit window"


# ------------------------------------------------------------------------------------------------- what a model could answer
def _button(name, words):
    return {"id": name, "type": "use", "component": "plate", "set": {"plate-text": {"text": words}}}


def _screen(ident, title, buttons, extra=()):
    elements = [{"id": "heading", "role": "text", "says": title}, *({"id": name, "role": "button", "says": words, "part": "plate", "does": "leads on"} for name, words in buttons), *extra]
    return {"id": ident, "name": title, "purpose": f"To see {title}.", "width": 640, "height": 360, "target": 40, "focus": buttons[0][0], "behind": "nothing", "regions": [{"name": "All", "place": "fills the screen", "elements": elements}]}


def _root(title, buttons, extra=()):
    return {"root": {"id": "root", "type": "box", "layout": "column", "width": "fill", "height": "fill", "gap": 16, "padding": 32, "fill": "$paper", "ink": "$ink", "children": [
        {"id": "heading", "type": "text", "width": "hug", "height": "hug", "text": title, "style": "title"}, *extra, *(_button(*one) for one in buttons)]}, "focus": buttons[0][0]}


PLATE = {"id": "plate", "name": "Plate", "root": {
    "id": "plate", "type": "control", "role": "button", "width": "hug", "height": 48, "layout": "row", "align": "center", "padding": [20, 0, 20, 0], "radius": 6, "fill": "$ink", "ink": "$paper",
    "states": {"focused": {"stroke": {"color": "$stamp", "width": 3}}}, "children": [{"id": "plate-text", "type": "text", "width": "hug", "height": "hug", "text": "", "style": "line"}]}}
CARDS = [("cards", "Postcards", [("read", "Read"), ("leave", "Leave")]), ("write", "Write one", [("send", "Send")]), ("shelf", "The shelf", [("take", "Take it down")])]
PICTURE = {"id": "view", "type": "image", "width": 200, "height": 100, "fit": "cover", "shows": MISSING}


def postcards():
    """Three small screens that share a part; the last one has a picture that nobody made yet."""
    look = {"idea": "Paper and one stamp.", "colors": {"paper": "#F4F1EA", "ink": "#24211C", "stamp": "#B3261E"}, "textStyles": {"title": {"size": 32, "weight": 600}, "line": {"size": 20, "weight": 500}}}
    wanted = [_screen(*row, extra=[{"id": "view", "role": "picture", "shows": MISSING}] if row[0] == "shelf" else ()) for row in CARDS]
    drawn = {row[0]: _root(row[1], row[2], [PICTURE] if row[0] == "shelf" else ()) for row in CARDS}
    drawn["cards"]["new"] = {"components": [PLATE]}
    return "A game about postcards", {"title": "Postcards", "layout": {"look": look, "parts": [{"id": "plate", "name": "Plate", "shows": "a dark plate with one word"}], "screens": wanted}}, drawn


def patched(name, **changes):
    return {"on": "node", "op": "set", "artboardId": "cards", "id": name, "fields": changes}


class Model:
    """Answers by what it is asked for: ("layout", None), ("draw", screen), ("look", screen) and ("change", screen). A list of answers is
    used up one by one, its last one stays; without any a look keeps everything."""

    def __init__(self):
        self.answers, self.asked, self.files, self.hooks, self._lock = {}, [], [], {}, threading.Lock()

    def give(self, sample, **more):
        _, plan, drawn = sample
        self.answers = {("layout", None): [plan], **{("draw", name): [answer] for name, answer in drawn.items()}, **more}
        return self

    def __call__(self, ctx, instruction, **options):
        job = json.loads(instruction[instruction.index("# Task"):].split("\n# Correction")[0].splitlines()[-1])
        if instruction.startswith("Decide"):
            kind = ("layout", None)
        elif instruction.startswith("Draw"):
            kind = ("draw", job["screen"]["id"])
        else:
            kind = ("look" if job["change"] in (design.LOOK, design.LOOK_AT_CHANGE) else "change", job["currentDocument"]["artboards"][0]["id"])
        with self._lock:
            self.asked.append((kind, job, instruction))
            self.files.append(options["files"])
            answers = self.answers.get(kind) or [KEEP]
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if hook := self.hooks.get(kind):
            hook()
        if isinstance(answer, Exception):
            raise answer
        return copy.deepcopy(answer)

    def kinds(self):
        return [kind for kind, _, _ in self.asked]

    def of(self, *kind):
        return [(job, text) for one, job, text in self.asked if one == kind]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def model(monkeypatch):
    fake = Model()
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    monkeypatch.setattr(designing, "ask_once", fake)
    return fake


@pytest.fixture
def runtime(request, store, model, monkeypatch):
    if "page_browser" not in request.fixturenames:
        monkeypatch.setattr("core_daemon.ui_design.look.view", ui_documents.without_a_browser)
    registry.load_builtin()
    runtime = WorkflowRuntime.for_store(store)
    yield runtime
    runtime.close()


def follow(runtime, run_id, decide=None, timeout=240):
    asked, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        run = runtime.records.run(run_id)
        if run["status"] in ("completed", "failed", "cancelled"):
            return run, asked
        for item in runtime.records.pending_interrupts(run_id):
            asked.append(item["payload"])
            answer = decide(item["payload"]) if decide else {"action": "approve"}
            runtime.resume(item["run_id"], {"interruptId": item["interrupt_id"], **answer}, "in_app")
        time.sleep(0.03)
    raise AssertionError(f"still {runtime.records.run(run_id)['status']}")


def drive(runtime, workflow, given, decide=None, mode="auto", **policy):
    """Runs to the end; `decide` answers every question (approve without it)."""
    return follow(runtime, runtime.start(workflow, given, policy={"mode": mode, **policy})["run_id"], decide)


def answering(*answers):
    """Answers one question after the other; a function gets to see the question."""
    waiting = iter(answers)

    def decide(request):
        answer = next(waiting)
        return answer(request) if callable(answer) else answer

    return decide


def delivered(store, run):
    assert run["status"] == "completed", run["error"]
    digest = run["output"]["digest"]
    return digest, ui_vector.load_document(store, digest["projectId"])


def run_of(runtime):
    return next(run["run_id"] for run in runtime.records.runs(limit=20) if not run["parent_run_id"])


def text_of(document, board_id, node_id, inner=None):
    board = next(board for board in document["artboards"] if board["id"] == board_id)
    node = next(node for node in walk(board["root"]) if node["id"] == node_id)
    return node["set"][inner]["text"] if inner else node["text"]


def staged(store, name, colour=(200, 30, 30)):
    folder, data = store.exports / "agent_attachments", io.BytesIO()
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), colour).save(data, "PNG")
    (folder / name).write_bytes(data.getvalue())
    return {"path": str(folder / name), "name": name}


def project(store, *documents):
    """A saved project with the artboards of the documents."""
    first, *others = documents
    saved = ui_vector.save_document(store, first)
    for other in others:
        ui_vector.change_document(store, saved["projectId"], lambda now: graph.make.operations.brought(now, {**make.empty(), **other})[0])
    return ui_vector.load_document(store, saved["projectId"])


def card_project(store):
    """The finished postcards, beside a screen that has nothing to do with them."""
    _, plan, drawn = postcards()
    base = {**make.empty("Mail"), **{name: plan["layout"]["look"][name] for name in ("colors", "textStyles")}}
    for screen in plan["layout"]["screens"]:
        one, wrong = design._drawn(store, drawn[screen["id"]], {**base, "artboards": []}, screen, [])
        assert not wrong
        base = {**one, "artboards": [*base["artboards"], {**one["artboards"][0], "x": 700 * len(base["artboards"])}]}
    return project(store, base, ui_documents.settings())


# ------------------------------------------------------------------------------------------------------------- the two answers
@pytest.mark.parametrize("sample", SAMPLES, ids=lambda sample: sample.__name__)
def test_requests_that_have_nothing_in_common_go_the_same_way(store, model, sample):
    """What the layout holds is in the drawing, and all screens of one work end in one document that fits the format."""
    request, plan, drawn = sample()
    model.give(sample())
    made = layout.plan(store, request)["layout"]
    assert made == plan["layout"]
    whole = {**make.empty("x"), **{name: made["look"].get(name, {}) for name in layout.LOOKS}}
    for screen in made["screens"]:
        parts = [one for one in made.get("parts", []) if one["id"] in layout.parts_of(screen)]
        one = design.draw(store, request, screen, made["look"]["idea"], document={**whole, "artboards": []}, parts=parts, languages=made.get("languages", []))
        assert one["calls"] == 1 and not design.missing(one["document"], screen)
        whole = make.joined(whole, one["document"], [row["id"] for row in made["screens"]], in_a_row=True)
    assert not schema.problems(whole) and [board["id"] for board in whole["artboards"]] == list(drawn)
    # Take any element away, and it is missed by its name.
    for screen in made["screens"]:
        board = next(board for board in whole["artboards"] if board["id"] == screen["id"])
        for element in layout.elements(screen):
            without = copy.deepcopy(whole)
            root = next(one for one in without["artboards"] if one is not board and one["id"] == board["id"])["root"]
            for node in walk(root):
                if "children" in node:
                    node["children"] = [child for child in node["children"] if child["id"] != element["id"]]
            assert any(problem.path == f"screen.{element['id']}" for problem in design.missing(without, screen)), element["id"]


def test_a_screen_is_only_done_in_every_language_that_was_asked_for(store, model):
    request, plan, drawn = ui_answers.bakery()
    screen, look = plan["layout"]["screens"][0], plan["layout"]["look"]
    base = {**make.empty(), **{name: look.get(name, {}) for name in layout.LOOKS}}

    def wrong(answer, languages):
        return {problem.path for problem in design._drawn(store, answer, base, screen, plan["layout"]["parts"], languages)[1]}

    def unkeyed(value):
        if isinstance(value, dict):
            return {name: unkeyed(one) for name, one in value.items() if name != "key"}
        return [unkeyed(one) for one in value] if isinstance(value, list) else value

    whole = drawn["counter"]
    bare = unkeyed({**whole, "new": {name: part for name, part in whole["new"].items() if name != "texts"}})
    assert not wrong(whole, ["de"]) and not wrong(bare, [])
    assert "screen.closing.key" in wrong(bare, ["de"]) and "screen.coins.key" not in wrong(bare, ["de"])  # a number is the same everywhere
    assert "new.texts.fr.closing" in wrong(whole, ["de", "fr"])
    # A project that is translated gets no screen that is not.
    assert layout.problems(plan["layout"], {"languages": ["de"]}) == [] and [one.path for one in layout.problems(plan["layout"], {"languages": ["de", "ja"]})] == ["layout.languages"]


def test_a_layout_holds_as_much_as_the_work_needs(store, model):
    """Long lists, many elements, regions, parts, languages and screens, and every one of them is drawn and looked for."""
    said = [f"Entry {i} " + "of the ledger " * 40 for i in range(130)]
    regions = [{"name": f"Region {r}", "place": "from the top down " * 30, "elements": [{"id": f"e-{r}-{i}", "role": "text", "says": f"Word{r}x{i}"} for i in range(45)]} for r in range(16)]
    regions[0]["elements"].append({"id": "ledger", "role": "list", "each": "text", "entries": said})
    plan = {"title": "Ledgers", "layout": {
        "look": {"idea": "plain " * 400, "textStyles": {"body": {"size": 20, "weight": 400}}}, "languages": ["de", "fr", "es", "it", "pl", "pt", "tr", "ru", "ja", "ko", "nl", "sv", "da", "fi"],
        "parts": [{"id": f"part-{i}", "name": "Part", "shows": "a line"} for i in range(30)],
        "screens": [{"id": f"screen-{n}", "name": f"Ledger {n}", "purpose": "to read " * 90, "width": 1200, "height": 900, "target": 30, "behind": "nothing", "regions": copy.deepcopy(regions)} for n in range(15)]}}
    assert layout.problems(plan["layout"], {}) == []
    screen = plan["layout"]["screens"][-1]
    lines = [ui_documents.text(one["id"], one["says"], "body") for region in screen["regions"] for one in region["elements"] if one["role"] == "text"]
    ledger = ui_documents.box("ledger", "column", [ui_documents.text(f"line-{i}", one, "body") for i, one in enumerate(said)])
    base = {**make.empty("x"), "textStyles": plan["layout"]["look"]["textStyles"]}
    whole, wrong = design._drawn(store, {"root": ui_documents.box("root", "column", [*lines, ledger], height="fill", ink="#FFFFFF")}, base, screen, ())
    assert wrong == [] and len(list(walk(whole["artboards"][0]["root"]))) == 2 + 16 * 45 + 130
    ledger["children"].pop()  # the last of them is missed as well
    _, wrong = design._drawn(store, {"root": ui_documents.box("root", "column", [*lines, ledger], height="fill", ink="#FFFFFF")}, base, screen, ())
    assert [one.path for one in wrong] == ["screen.ledger"]


def test_a_layout_with_values_of_the_wrong_kind_is_told_and_does_not_stop_the_run(store, model):
    _, plan, _ = postcards()
    odd = copy.deepcopy(plan["layout"])
    odd["screens"][0]["focus"] = ["read"]
    button = odd["screens"][0]["regions"][0]["elements"][1]
    button.update(part={"id": "plate"}, opens=3)
    assert {one.path.rsplit(".", 1)[1] for one in layout.problems(odd, {})} == {"focus", "part", "opens"}
    free = {"name": "Free", "place": "the middle", "elements": []}  # a place can be kept free, a whole screen cannot
    plan["layout"]["screens"][0]["regions"].append(free)
    assert layout.problems(plan["layout"], {}) == []
    plan["layout"]["screens"][0].update(regions=[free])
    assert "layout.screens[0].regions" in [one.path for one in layout.problems(plan["layout"], {})]


def test_bad_input_is_refused_before_anything_starts(store, model):
    good, doc = {"prompt": "x"}, ui_vector.create_project(store, name="HUD", width=1280, height=720)["document"]
    there = {"projectId": doc["projectId"], "artboardId": doc["artboards"][0]["id"]}
    for bad in ({}, {"prompt": " "}, {**good, "style": "dark"}, {**good, "name": 3}, {**good, "context": {"artboardName": "a"}},
                {**good, "document": {"version": 2}}, {**good, "document": make.empty()}, {**good, "context": {"artboardId": there["artboardId"]}},
                {**good, "context": {**there, "nodeIds": ["nobody"]}}, {"prompt": "", "context": there}, {**good, "context": there, "document": ui_documents.settings()}):
        with pytest.raises(Problem) as err:
            graph.prepare(store, bad)
        assert err.value.status == 422 and err.value.code == "WORKFLOW_BAD_INPUT", bad
    for bad in ({"projectId": "nobody", "artboardId": "a"}, {**there, "artboardId": "nobody"}):
        with pytest.raises(Problem) as err:
            graph.prepare(store, {**good, "context": bad})
        assert err.value.status == 404
    assert not model.asked


# --------------------------------------------------------------------------------------------------------------- new screens
def test_new_screens_are_drawn_looked_at_once_and_become_a_project(page_browser, runtime, store, model):
    model.give(postcards())
    run, asked = drive(runtime, "ui.standard", {"prompt": postcards()[0]})
    digest, document = delivered(store, run)
    # The first screen makes the part the others are made from, so they are drawn when it is there.
    kinds = model.kinds()
    assert not asked and kinds[:3] == [("layout", None), ("draw", "cards"), ("look", "cards")]
    assert sorted(kinds[3:]) == [("draw", "shelf"), ("draw", "write"), ("look", "shelf"), ("look", "write")]
    assert [part["id"] for part in model.of("draw", "write")[0][0]["document"]["components"]] == ["plate"]
    assert marks(model.of("draw", "write")[0][0]) == ["SCREEN Postcards"] and any(one.startswith("CURRENT") for one in marks(model.of("look", "write")[0][0]))
    assert [board["id"] for board in document["artboards"]] == ["cards", "write", "shelf"] and [part["id"] for part in document["components"]] == ["plate"]
    assert document["name"] == "Postcards" and len({board["x"] for board in document["artboards"]}) == 3
    # A picture that is not there stays an open item with its description.
    assert digest["passed"] and any(one.startswith("The shelf") and MISSING in one for one in digest["issues"]) and digest["resultId"] == f"{document['projectId']}/cards"
    assert digest["results"] == [{"id": f"{document['projectId']}/{board['id']}", "name": board["name"]} for board in document["artboards"]]
    assert ui_vector.history_status(store, document["projectId"])["undoCount"] == 0


def test_an_element_that_was_forgotten_and_a_broken_answer_go_back_to_the_model(runtime, store, model):
    _, plan, drawn = postcards()
    forgotten, broken = copy.deepcopy(drawn["cards"]), copy.deepcopy(drawn["write"])
    forgotten["root"]["children"].pop()
    broken["root"]["children"][0]["size"] = 12
    nowhere = copy.deepcopy(plan)
    nowhere["layout"]["screens"][0]["focus"] = "heading"
    model.give(postcards(), **{})
    model.answers |= {("layout", None): [nowhere, plan], ("draw", "cards"): [forgotten, drawn["cards"]], ("draw", "write"): [broken, {"root": None}, drawn["write"]],
                      ("draw", "shelf"): [Unreadable("cut off", "没有答完", answer='{"root": {"id": "ro'), drawn["shelf"]]}
    run, _ = drive(runtime, "ui.standard", {"prompt": "x"})
    _, document = delivered(store, run)
    assert "layout.screens[0].focus" in model.of("layout", None)[1][1] and "screen.leave" in model.of("draw", "cards")[1][1]
    assert "artboards.write.heading: " in model.of("draw", "write")[1][1] and "artboards.write.root: " in model.of("draw", "write")[2][1] and len(model.of("draw", "write")) == 3
    assert {"leave", "read"} <= {node["id"] for node in walk(document["artboards"][0]["root"])} and len(run["output"]["digest"]["notices"]) == 4
    assert model.of("draw", "shelf")[1][1].endswith('{"root": {"id": "ro')


@pytest.mark.parametrize("rounds", [1, 3])
def test_one_screen_that_cannot_be_drawn_leaves_the_others_alone(runtime, store, model, tmp_path, rounds):
    model.give(postcards(), **{})
    model.answers["draw", "write"] = [{"root": {}}]
    with changed_limits(tmp_path, again__rework=rounds):
        run, _ = drive(runtime, "ui.standard", {"prompt": "x"})
    digest, document = delivered(store, run)
    assert [board["id"] for board in document["artboards"]] == ["cards", "shelf"]
    assert not digest["passed"] and digest["reasons"][0].startswith("Write one") and "Write one" in runtime.detail(run["run_id"])["doubts"][0]["componentId"]
    assert len(model.of("draw", "write")) == 3 * (1 + rounds) and len(model.of("draw", "cards")) == len(model.of("draw", "shelf")) == 1  # the other rounds are for this one alone


def test_a_person_sees_all_screens_and_decides_for_each(runtime, store, model):
    sample = postcards()
    taller = copy.deepcopy(sample[1])
    taller["layout"]["screens"][2]["height"] = 480
    model.give(sample)
    model.answers |= {("layout", None): [sample[1], taller], ("draw", "shelf"): [Problem(503, "busy"), sample[2]["shelf"]], ("change", "cards"): [{"operations": [patched("heading", text="All cards")]}]}

    def first(request):
        cards = {item["id"]: item for item in request["items"]}
        assert [item["label"] for item in request["items"]] == ["Postcards", "Write one", "The shelf"] and [option["action"] for option in request["options"]] == ["approve", "revise", "review", "replan", "abort"]
        assert cards["shelf"]["status"] == "error" and "busy" in cards["shelf"]["meta"]["audit"] and "imageUrl" not in cards["shelf"]
        assert all((store.root / "workflow_runs" / run_of(runtime) / view["path"]).is_file() for view in cards["cards"]["meta"]["views"])
        return {"action": "revise", "note": "shorter words", "itemDecisions": {"cards": {"accept": False, "note": "say all cards"}, "write": {"accept": True}}}

    run, asked = drive(runtime, "ui.standard", {"prompt": "x"}, answering(first, {"action": "review"}, {"action": "replan", "itemDecisions": {"shelf": {"note": "taller"}}}, APPROVE), mode="key", maxRework=3)
    digest, document = delivered(store, run)
    assert digest["passed"] and [board["height"] for board in document["artboards"]] == [360, 360, 480]
    assert text_of(document, "cards", "heading") == "All cards" and model.of("change", "cards")[0][0]["change"] == "say all cards; shorter words"
    # What came back the same from the layout is not drawn again, and what a person asked for is not looked at again when nothing is wrong.
    assert (len(model.of("draw", "cards")), len(model.of("draw", "write")), len(model.of("draw", "shelf")), len(model.of("look", "cards"))) == (1, 1, 3, 1)
    assert model.of("layout", None)[1][0]["change"] == "- shelf: taller" and model.of("draw", "shelf")[2][0]["change"] == "- shelf: taller"
    # Whoever changes the layout or draws a screen anew sees what the person saw.
    assert "pictures" not in model.of("layout", None)[0][0] and marks(model.of("layout", None)[1][0]) == ["CURRENT Postcards", "CURRENT Write one", "CURRENT The shelf"]
    assert ["EARLIER DRAWING" in marks(job) for job, _ in model.of("draw", "shelf")] == [False, False, True] and "The picture EARLIER DRAWING shows this one" in model.of("draw", "shelf")[2][1]


def test_other_values_of_the_look_reach_every_screen_without_drawing_it_again(runtime, store, model):
    sample = postcards()
    darker = copy.deepcopy(sample[1])
    darker["layout"]["look"]["colors"]["paper"] = "#201D19"
    model.give(sample)
    model.answers |= {("layout", None): [sample[1], darker], ("look", "write"): [Problem(503, "busy")]}

    def first(request):
        write = next(item for item in request["items"] if item["id"] == "write")
        assert write["status"] == "pending" and "busy" in " ".join(request["data"]["notes"])  # drawn and measured, only not looked at again
        return {"action": "replan", "note": "a dark ground"}

    run, _ = drive(runtime, "ui.standard", {"prompt": "x"}, answering(first, APPROVE), mode="key")
    _, document = delivered(store, run)
    assert document["colors"]["paper"] == "#201D19" and len(document["artboards"]) == 3
    assert sorted(model.kinds(), key=str) == sorted([("layout", None)] * 2 + [(kind, name) for kind in ("draw", "look") for name in ("cards", "write", "shelf")], key=str)


def test_a_person_confirms_the_layout_when_every_step_asks(runtime, store, model):
    model.give(postcards())

    def plan(request):
        assert request["kind"] == "form_confirm" and [item["id"] for item in request["items"]] == ["cards", "write", "shelf"] and not model.of("draw", "cards")
        return {"action": "replan", "note": "fewer words"}

    run, _ = drive(runtime, "ui.standard", {"prompt": "x"}, answering(plan, {"action": "abort"}), mode="every")
    assert run["status"] == "cancelled" and model.kinds() == [("layout", None)] * 2 and model.of("layout", None)[1][0]["change"] == "fewer words"
    assert "pictures" not in model.of("layout", None)[1][0]  # nothing is drawn yet
    assert not ui_vector.list_projects(store)["projects"]


def test_a_decision_without_words_is_refused_and_words_alone_are_about_every_screen(runtime, store, model):
    model.give(postcards())
    model.answers |= {("change", name): [{"operations": []}] for name in ("cards", "write", "shelf")}
    run_id = runtime.start("ui.standard", {"prompt": "x"}, policy={"mode": "key"})["run_id"]

    def refused(request):
        for wrong in ({"action": "revise"}, {"action": "revise", "itemDecisions": {"cards": {"accept": False}}}, {"action": "replan"}):
            with pytest.raises(Problem) as err:
                runtime.resume(run_id, wrong, "in_app")
            assert err.value.status == 422
        return {"action": "revise", "note": "larger", "itemDecisions": {"write": {"accept": True}}}

    assert follow(runtime, run_id, answering(refused, {"action": "abort"}))[0]["status"] == "cancelled" and not ui_vector.list_projects(store)["projects"]
    assert [model.of("change", name)[0][0]["change"] for name in ("cards", "write", "shelf")] == ["larger"] * 3


# ------------------------------------------------------------------------------------------------------------- into a project
def test_new_screens_fit_the_open_project_and_leave_it_as_it_was(runtime, store, model):
    before = project(store, ui_documents.settings())
    picture = staged(store, "stamp.png")
    sample = postcards()
    asset = files.keep(store, Path(workshop_pictures(store, [picture])[0]["path"]).read_bytes())["id"]
    sample[2]["cards"]["root"]["children"].append({"id": "stamp", "type": "image", "width": 64, "height": 48, "fit": "contain", "asset": asset, "shows": "a red stamp"})
    model.give(sample)
    run, _ = drive(runtime, "ui.standard", {"prompt": "x", "context": {"projectId": before["projectId"]}, "attachments": [picture]})
    _, after = delivered(store, run)
    asked = model.of("layout", None)[0][0]
    assert marks(asked) == ["REFERENCE 1", "PROJECT Settings"] and asked["project"]["colors"] == before["colors"] and asked["project"]["artboards"] == [{"id": "settings", "name": "Settings"}]
    assert asked["files"][asset]["sentAs"] == "REFERENCE 1" and model.files[0]["picture-1.png"] == Path(workshop_pictures(store, [picture])[0]["path"]).read_bytes()  # as it is, not made small
    assert after["artboards"][0] == before["artboards"][0] and all(after["colors"][name] == value for name, value in before["colors"].items())
    assert [board["id"] for board in after["artboards"]] == ["settings", "cards", "write", "shelf"] and [part["id"] for part in after["components"]] == [*(part["id"] for part in before["components"]), "plate"]
    # One step of undo takes all of it back.
    assert ui_vector.undo_project(store, before["projectId"])["document"]["artboards"] == before["artboards"]


def test_an_empty_artboard_is_filled_in_its_place(runtime, store, model):
    empty = ui_vector.create_project(store, name="Mail", width=640, height=360)["document"]
    board = empty["artboards"][0]
    sample = postcards()
    sample[1]["layout"]["screens"] = [{**sample[1]["layout"]["screens"][0], "id": board["id"]}]
    model.give((sample[0], sample[1], {board["id"]: sample[2]["cards"]}))
    run, _ = drive(runtime, "ui.standard", {"prompt": "x", "context": {"projectId": empty["projectId"], "artboardId": board["id"], "artboardName": board["name"]}})
    digest, after = delivered(store, run)
    assert model.of("layout", None)[0][0]["artboard"]["width"] == 640 and [one["id"] for one in after["artboards"]] == [board["id"]] == digest["artboardIds"]
    assert after["artboards"][0]["root"]["children"] and set(after["colors"]) == {"paper", "ink", "stamp"}  # nothing of the start of an empty project is left


def test_a_finished_document_needs_no_model(page_browser, runtime, store, model):
    run, _ = drive(runtime, "ui.standard", {"document": ui_documents.dialogue(), "name": "Tower"})
    digest, document = delivered(store, run)
    assert not model.asked and document["name"] == "Tower" and digest["artboardIds"] == ["dialogue"]


def test_artboards_that_were_given_stay_where_they_lie(runtime, store, model):
    """Also when one of them is changed on the way."""
    given = {**ui_documents.dialogue(), "artboards": []}
    for name, x, y in (("won", 300, -40), ("lost", 0, 900), ("draw", 2000, 120)):
        given["artboards"].append({**ui_documents.dialogue()["artboards"][0], "id": name, "name": name, "x": x, "y": y})
    model.answers = {("change", "lost"): [{"operations": [{"on": "artboard", "op": "set", "artboardId": "lost", "fields": {"name": "Beaten"}}]}]}
    run, _ = drive(runtime, "ui.standard", {"document": given}, answering({"action": "revise", "itemDecisions": {"lost": {"accept": False, "note": "another name"}}}, APPROVE), mode="key")
    _, document = delivered(store, run)
    assert [(board["name"], board["x"], board["y"]) for board in document["artboards"]] == [("won", 300, -40), ("Beaten", 0, 900), ("draw", 2000, 120)]


# ----------------------------------------------------------------------------------------------------------------- changes
def test_a_change_touches_only_what_is_selected(page_browser, runtime, store, model):
    before = card_project(store)
    target = {"projectId": before["projectId"], "artboardId": "cards", "artboardName": "Postcards", "nodeIds": ["leave"]}
    words = [patched("leave", set={"plate-text": {"text": "Go home"}})]
    model.answers = {("change", "cards"): [
        {"operations": [*words, patched("heading", text="Mine")]},  # not selected
        {"operations": [{"on": "colors", "op": "set", "name": "ink", "value": "#000000"}]},  # shows everywhere
        {"operations": words}]}

    def look(request):
        item, = request["items"]
        assert item["id"] == "cards" and (store.root / "workflow_runs" / run_of(runtime) / request["data"]["referenceUrl"]).is_file()
        return APPROVE

    run, _ = drive(runtime, "ui.standard", {"prompt": "it says go home", "context": target}, answering(look), mode="key")
    _, after = delivered(store, run)
    first, second, third = model.of("change", "cards")
    assert "heading" in second[1] and len(model.of("look", "cards")) == 1 and "leave" in first[0]["onlyThese"]
    assert text_of(after, "cards", "leave", "plate-text") == "Go home"
    assert text_of(after, "cards", "heading") == "Postcards" and {name: after[name] for name in graph.make.scope.EVERY} == {name: before[name] for name in graph.make.scope.EVERY}
    assert after["artboards"][1:] == before["artboards"][1:]
    assert ui_vector.undo_project(store, before["projectId"])["document"]["artboards"] == before["artboards"]


@pytest.mark.parametrize("meanwhile, beside", [
    (patched("read", set={"plate-text": {"text": "Read all"}}), False),
    ({"on": "node", "op": "remove", "artboardId": "cards", "id": "heading"}, True)])
def test_what_a_person_does_during_the_run_stays(runtime, store, model, meanwhile, beside):
    before = card_project(store)
    model.answers = {("change", "cards"): [{"operations": [patched("heading", text="Mine")]}]}
    model.hooks["change", "cards"] = lambda: ui_vector.apply_operations(store, [meanwhile], project_id=before["projectId"])
    run, _ = drive(runtime, "ui.standard", {"prompt": "mine", "context": {"projectId": before["projectId"], "artboardId": "cards"}})
    digest, after = delivered(store, run)
    changed = ui_vector.undo_project(store, before["projectId"])["document"]["artboards"][0]
    made = next(board for board in after["artboards"] if board["id"] == digest["artboardId"])
    assert (made["id"] != "cards") is beside and digest["notices"] and text_of(after, made["id"], "heading") == "Mine"
    if beside:
        assert after["artboards"][0] == changed and len(after["artboards"]) == len(before["artboards"]) + 1
    else:
        assert text_of(after, "cards", "read", "plate-text") == "Read all"


@pytest.mark.parametrize("table, twin", [("node", "leave-2"), ("text", "word-2")])
def test_a_copy_a_person_made_meanwhile_is_not_taken_for_that_of_the_run(store, table, twin):
    """The later operations call the copy by the name it got when they were written."""
    before = card_project(store)
    if table == "text":
        before = ui_vector.apply_operations(store, [{"on": "texts", "op": "set", "name": "de", "value": {"word": "Karten"}}, patched("heading", key="word")])["document"]
        renamed = {"on": "texts", "op": "set", "name": "de", "value": {twin: "Anders"}}
        copied = {"on": "node", "op": "duplicate", "artboardId": "cards", "id": "heading"}
    else:
        renamed = patched(twin, set={"plate-text": {"text": "Of the run"}})
        copied = {"on": "node", "op": "duplicate", "artboardId": "cards", "id": "leave"}
    origin, done = make.scope.alone(before, "cards"), [copied, renamed]
    drawn, _, _ = make.operations.apply(origin, done)
    elsewhere = {**copied, "artboardId": "write", "id": "heading"} if table == "text" else copied
    if table == "text":  # the same key is taken by another artboard
        ui_vector.apply_operations(store, [{"on": "node", "op": "set", "artboardId": "write", "id": "heading", "fields": {"key": "word"}}], project_id=before["projectId"])
    mine = ui_vector.apply_operations(store, [elsewhere], project_id=before["projectId"])["document"]
    told = make.change(store, before["projectId"], "cards", [], done, drawn, origin=origin)
    after = ui_vector.load_document(store, before["projectId"])
    assert after["artboards"][:-1] == mine["artboards"] and after["texts"].get("de", {}).get(twin) == mine["texts"].get("de", {}).get(twin)
    assert told["notices"] and told["artboardIds"] == [after["artboards"][-1]["id"]]


def test_a_change_of_a_project_that_is_gone_meanwhile_becomes_a_new_one(runtime, store, model):
    project(store, ui_documents.settings())  # the last one cannot be deleted
    before = card_project(store)
    model.answers = {("change", "cards"): [{"operations": [patched("heading", text="Mine")]}]}
    model.hooks["change", "cards"] = lambda: ui_vector.delete_project(store, before["projectId"])
    run, _ = drive(runtime, "ui.standard", {"prompt": "mine", "context": {"projectId": before["projectId"], "artboardId": "cards"}})
    digest, after = delivered(store, run)
    assert after["projectId"] != before["projectId"] and digest["notices"] and [board["id"] for board in after["artboards"]] == ["cards"] and text_of(after, "cards", "heading") == "Mine"


def test_a_change_the_model_never_gets_right_changes_nothing(runtime, store, model):
    before = card_project(store)
    model.answers = {("change", "cards"): [{"operations": []}]}

    def nothing(request):
        assert [option["action"] for option in request["options"]] == ["review", "abort"] and request["personOnly"]
        return {"action": "abort"}

    run, _ = drive(runtime, "ui.standard", {"prompt": "x", "context": {"projectId": before["projectId"], "artboardId": "cards"}}, answering(nothing))
    assert run["status"] == "cancelled" and len(model.asked) == 3 and ui_vector.load_document(store, before["projectId"]) == before


# ------------------------------------------------------------------------------------------------------ interrupted and limited
def reopened(runtime):
    """The app ends while a run is under way, and starts again."""
    runtime.close()
    again = WorkflowRuntime(Store(runtime.store.root))
    again.startup()
    return again


def test_a_run_goes_on_after_a_restart_in_every_step_and_pays_nothing_twice(runtime, store, model, monkeypatch):
    """The app ends right after the work of a step, before its result is kept: once in every step of the run."""
    model.give(postcards())
    nodes = {node.id: node for one in registry.get("ui.standard").graphs.values() for node in one.nodes}
    steps, cut, reached = {"open", "layout", "wait_screens", "draw", "check", "confirm", "deliver"}, [], threading.Event()

    def cutting(name, work):
        def cut_off(state):
            out = work(state)
            if name not in cut:
                cut.append(name)
                reached.set()
                gates.context().cancel.wait(60)
                raise Cancelled()
            return out
        return cut_off

    for name in steps:
        monkeypatch.setitem(vars(nodes[name]), "fn", cutting(name, nodes[name].fn))
    run_id = runtime.start("ui.standard", {"prompt": "x"}, policy={"mode": "auto"})["run_id"]
    try:
        while set(cut) != steps:
            assert reached.wait(120), cut
            reached.clear()
            runtime = reopened(runtime)
        run, _ = follow(runtime, run_id)
    finally:
        runtime.close()
    _, document = delivered(store, run)
    assert [board["id"] for board in document["artboards"]] == ["cards", "write", "shelf"] and len(ui_vector.list_projects(store)["projects"]) == 1
    questions = [text for _, _, text in model.asked]
    assert len(questions) == len(set(questions)) == 7


def test_a_run_that_is_cancelled_asks_no_further_and_delivers_nothing(runtime, store, model):
    model.give(postcards())
    model.hooks["draw", "cards"] = lambda: runtime.cancel(run_of(runtime))
    run, asked = drive(runtime, "ui.standard", {"prompt": "x"})
    time.sleep(1)
    assert run["status"] == "cancelled" and not asked and model.kinds() == [("layout", None), ("draw", "cards")] and not ui_vector.list_projects(store)["projects"]


def test_the_cap_a_person_set_stops_the_run_before_the_next_request(runtime, store, model):
    model.give(postcards())
    model.hooks["layout", None] = lambda: gates.context().spend("tokens", 900)

    def capped(answer):
        def decide(request):
            assert request["data"]["reason"] == "spend_cap" and model.kinds() == [("layout", None)]
            return {"action": answer}
        return decide

    def nothing(request):
        assert request["personOnly"] and [option["action"] for option in request["options"]] == ["review", "abort"]
        return {"action": "abort"}

    run, _ = drive(runtime, "ui.standard", {"prompt": "x"}, answering(capped("abort"), nothing), spendCap={"tokens": 500})
    assert run["status"] == "cancelled" and len(model.asked) == 1 and not ui_vector.list_projects(store)["projects"]
    model.asked.clear()
    run, _ = drive(runtime, "ui.standard", {"prompt": "x"}, answering(capped("approve")), spendCap={"tokens": 500})
    assert len(delivered(store, run)[1]["artboards"]) == 3


def test_what_was_drawn_before_a_person_stopped_at_the_cap_is_delivered(runtime, store, model):
    model.give(postcards())
    model.hooks["look", "cards"] = lambda: gates.context().spend("tokens", 900)
    run, asked = drive(runtime, "ui.standard", {"prompt": "x"}, lambda request: {"action": "abort"}, spendCap={"tokens": 500})
    digest, document = delivered(store, run)
    assert {request["data"]["reason"] for request in asked} == {"spend_cap"} and model.kinds() == [("layout", None), ("draw", "cards"), ("look", "cards")]
    assert [board["id"] for board in document["artboards"]] == ["cards"] and not digest["passed"] and len(runtime.detail(run["run_id"])["doubts"]) == 2


def test_a_person_gets_another_round_whatever_the_limit(runtime, store, model):
    before = card_project(store)
    model.answers = {("change", "cards"): [{"operations": [patched("heading", text=words)]} for words in ("One", "Two", "Three")]}
    run_id = runtime.start("ui.standard", {"prompt": "x", "context": {"projectId": before["projectId"], "artboardId": "cards"}}, policy={"mode": "key", "maxRework": 0})["run_id"]
    again = {"action": "revise", "note": "again"}
    run, _ = follow(runtime, run_id, answering(again, again, APPROVE))
    _, after = delivered(store, run)
    assert text_of(after, "cards", "heading") == "Three" and len(model.of("change", "cards")) == 3
