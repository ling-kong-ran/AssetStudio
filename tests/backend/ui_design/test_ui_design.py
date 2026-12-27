"""Interface documents: the format, changes, the conversion of the first format, storage, and what is drawn of them."""

import asyncio
import base64
import contextlib
import io
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import ui_vector
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.ui_design import convert, files as ui_files, look, measure, operations, schema, scope
from core_daemon.ui_design.tree import expand, find, walk
from core_daemon.workflow.ui_steps import steps as ui_steps
from places import ROOT
from ui_documents import ALL, box, document, many_colors, text


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def at(doc, name):
    return next(node for board in doc["artboards"] for node in walk(board["root"]) if node["id"] == name)


# -------------------------------------------------------------------------------------------------------------- format
def test_screens_written_from_the_contract_are_in_order(subtests):
    for name in ALL:
        with subtests.test(name):
            assert schema.problems(ALL[name]()) == []


def test_the_shipped_examples_are_in_order():
    shipped = preset_store.bundled("ui")
    assert shipped
    for example in shipped:
        assert schema.problems(json.loads(preset_store.open(example))) == [], example


def test_what_is_wrong_is_told_with_its_place(subtests):
    for screen, change, place, words in [
        ("settings", lambda d: at(d, "root").update(blink=1), "artboards.settings.root", "blink"),
        ("settings", lambda d: at(d, "root").pop("layout"), "artboards.settings.root", "layout"),
        ("settings", lambda d: at(d, "root").update(ink="$gold"), "artboards.settings.root.ink", "$quiet"),
        ("settings", lambda d: at(d, "card").update(id="tabs"), "artboards.settings.tabs", "重复"),
        ("settings", lambda d: at(d, "speech-switch").update(component="lever"), "artboards.settings.speech-switch.component", "switch"),
        ("settings", lambda d: at(d, "speech-switch").update(component=["switch"]), "artboards.settings.speech-switch.component", "switch"),
        ("settings", lambda d: at(d, "root").update(ink=None), "artboards.settings.root.ink", "null"),
        ("settings", lambda d: at(d, "tabs")["items"][1].update(ghost={}), "artboards.settings.tabs.items[1]", "ghost"),
        ("settings", lambda d: at(d, "master-slider").update(value=500), "artboards.settings.master-slider.value", "100"),
        ("settings", lambda d: d["artboards"][0].update(focus="tabs/9"), "artboards.settings.focus", "tabs/9"),
        ("settings", lambda d: d["components"][0]["root"]["children"].append({"id": "again", "type": "use", "component": "switch"}), "components", "switch → switch"),
        ("dialogue", lambda d: at(d, "line").update(key="nowhere"), "artboards.dialogue.line.key", "nowhere"),
        ("dialogue", lambda d: at(d, "line").pop("lines") and at(d, "line").update(overflow="ellipsis"), "artboards.dialogue.line.lines", "行"),
        ("dialogue", lambda d: at(d, "who").update(color="red"), "artboards.dialogue.who.color", "#RRGGBB"),
        ("ring", lambda d: at(d, "pose-3")["states"].update(selected={}), "artboards.ring.pose-3.states", "pressed"),
        ("ring", lambda d: at(d, "pose-3")["states"]["focused"]["parts"].update({"name-4": {}}), "artboards.ring.pose-3.states.focused.parts", "name-4"),
        ("ring", lambda d: at(d, "wheel").update(gap=4), "artboards.ring.wheel", "gap"),
        ("recipes", lambda d: at(d, "filter-icon").update(icon="whisk"), "artboards.list.filter-icon.icon", "gear"),
    ]:
        with subtests.test(place=place, words=words):
            doc = ALL[screen]()
            change(doc)
            found = schema.problems(doc)
            assert any(problem.path == place and words in problem.message for problem in found), [str(problem) for problem in found]


def test_an_instance_can_go_without_an_optional_field_of_its_component():
    doc = nested()
    pad = next(part["root"] for part in doc["components"] if part["id"] == "pad")
    one = next(node for node in pad["children"] if node["id"] == "one")
    key = next(part["root"] for part in doc["components"] if part["id"] == "key")
    key["opacity"] = 0.5
    one["set"] = {"key": {"opacity": None}}
    assert schema.problems(doc) == []
    assert "opacity" not in find(expand(doc, doc["artboards"][0]["root"]), "all/0/one")
    one["set"] = {"key": {"layout": None}}  # every box has one
    assert any("layout" in problem.message for problem in schema.problems(doc))


def test_every_field_of_the_format_has_a_label():
    """The forms of the workshop are built from the tables; the labels are in src/uivector/labels.ts."""
    source = (ROOT / "src/uivector/labels.ts").read_text(encoding="utf-8")

    def table(name):
        return set(re.findall(r'^  "?([\w.]+)"?: \(\) =>', re.search(rf"const {name}: .*?= \{{(.*?)\n\}};", source, re.S)[1], re.M))

    labels, options, used = table("FIELDS"), table("OPTIONS"), set()

    def look_at(owner, fields, skip=()):
        for name, spec in fields.items():
            if name in skip:
                continue
            label = f"{owner}.{name}" if f"{owner}.{name}" in labels else name
            assert label in labels, f"{owner}.{name}"
            used.add(label)
            if spec["type"] == "choice" and name != "role":
                assert set(spec["options"]) <= options, name
            if spec["type"] in ("group", "rows"):
                look_at(name, spec["fields"])

    panels = schema.for_panels()
    fixed = ("id", "children", "root")
    look_at("artboard", panels["artboard"], (*fixed, "x", "y"))
    look_at("textStyle", panels["textStyle"])
    look_at("gradient", panels["gradient"], ("type",))
    for owner, fields in {"common": panels["common"], **panels["types"], **panels["roles"]}.items():
        look_at(owner, fields, fixed)
    look_at("state", panels["state"], ("parts",))
    look_at("part", panels["part"])
    assert labels == used
    assert table("STATES") == {state for states in panels["states"].values() for state in states}
    assert table("KINDS") == {*panels["types"], *panels["roles"]} - {"control"}


def in_the_front_end(module, code, given):
    """What `code`, with `api` for a module of the front end and `given` for the data, makes there."""
    node = shutil.which("node")
    if not node or not (ROOT / "node_modules/esbuild").is_dir():
        pytest.skip("needs Node and the packages of the front end")
    script = f"""import {{ buildSync }} from "esbuild";
import {{ readFileSync }} from "node:fs";
const {{ outputFiles }} = buildSync({{ entryPoints: ["{module}"], bundle: true, write: false, format: "esm", platform: "node", logLevel: "error" }});
const api = await import("data:text/javascript;base64," + Buffer.from(outputFiles[0].text).toString("base64"));
const given = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({code}));"""
    done = subprocess.run([node, "--input-type=module", "-e", script], cwd=ROOT, input=json.dumps(given).encode(), capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode()
    return json.loads(done.stdout)


def test_components_are_put_in_place_the_same_way_by_the_daemon_and_the_renderer():
    docs = [{"components": [], **make()} for make in ALL.values()] + [nested(), chosen()]
    there = in_the_front_end("src/uivector/tree.ts", "given.map((doc) => doc.artboards.map((board) => api.expand(doc, board.root)))", docs)
    assert there == [[expand(doc, board["root"]) for board in doc["artboards"]] for doc in docs]


def test_the_parts_a_person_adds_fit_the_format(store):
    doc = ui_vector.create_project(store, name="Parts", width=800, height=600)["document"]
    parts = in_the_front_end("src/uivector/parts.ts", "api.PARTS.map((kind) => api.adding(given, { kind: 'artboard', ...given.artboards[0] }, given.artboards[0].root, kind))", doc)
    assert len(parts) > 5
    for part in parts:  # each one after the other, as a person does
        done = ui_vector.apply_operations(store, part["operations"])
        assert done["notes"] == [] and at(done["document"], part["id"])


def nested():
    """An instance inside an instance, with links between the controls, and something of it changed from outside."""
    key = {"id": "key", "type": "control", "role": "button", "width": 40, "height": 40, "layout": "stack", "focus": {"right": "key"}, "states": {"pressed": {"parts": {"cap": {"opacity": 0.5}}}},
           "children": [text("cap", "?", "plain")]}
    pad = box("pad", "row", [{"id": "one", "type": "use", "component": "key"}, {"id": "two", "type": "use", "component": "key", "set": {"cap": {"text": "2"}, "key": {"focus": {"left": "one"}}}}], width="hug")
    row = {"id": "row", "type": "repeat", "component": "key", "width": "hug", "height": "hug", "layout": "row", "items": [{}, {"key": {"code": "start", "states": {"pressed": {"parts": {"cap": {"opacity": 0.2}}}}}}]}
    root = box("root", "column", [row, {"id": "left", "type": "use", "component": "pad", "width": 200, "set": {"pad": {"code": "left_pad"}, "one": {"set": {"cap": {"text": "1"}}}}}, {"id": "all", "type": "repeat", "component": "pad", "width": "hug", "height": "hug", "layout": "row", "items": [{}, {"pad": {"width": 90}}]}],
               height="fill", ink="#FFFFFF")
    return document("Pads", [{"id": "pads", "name": "Pads", "x": 0, "y": 0, "width": 640, "height": 360, "focus": "left/two", "root": root}], textStyles={"plain": {"size": 16, "weight": 400}},
                    components=[{"id": "key", "name": "Key", "root": key}, {"id": "pad", "name": "Pad", "root": pad}])


def chosen():
    """Groups of toggles: inside of a component, at its root, two components deep, and one that an instance gives to what is inside of it."""
    def toggle(id, group, **k):
        return {"id": id, "type": "control", "role": "toggle", "group": group, "width": 40, "height": 40, **k}

    def row(id, component, items):
        return {"id": id, "type": "repeat", "component": component, "width": "hug", "height": "hug", "layout": "row", "items": items}

    card = box("card", "row", [toggle("small", "size", on=True), toggle("large", "size"), row("pages", "tab", [{"tab": {"on": True}}, {}])], width="hug")
    root = box("root", "column", [
        {"id": "one", "type": "use", "component": "card"}, {"id": "two", "type": "use", "component": "card", "set": {"small": {"on": None}, "large": {"on": True}}},
        row("cards", "card", [{}, {"large": {"group": "size"}}]), box("line", "row", [toggle("mine", "size"), toggle("slow", "speed", on=True), toggle("fast", "speed")], width="hug"),
        row("tabs", "tab", [{}, {}]), *({"id": f"lead-{i}", "type": "use", "component": "lead", **({"set": {"first": {"set": {"tab": {"on": True}}}}} if i == 1 else {})} for i in (1, 2)),
    ], height="fill")
    return document("Chosen", [{"id": "chosen", "name": "Chosen", "x": 0, "y": 0, "width": 640, "height": 360, "root": root}], components=[
        {"id": "tab", "name": "Tab", "root": toggle("tab", "page")}, {"id": "card", "name": "Card", "root": card}, {"id": "lead", "name": "Lead", "root": {"id": "first", "type": "use", "component": "tab"}}])


def test_every_instance_has_the_groups_inside_of_it_for_itself():
    """The root of a component is in a group with what stands beside the instance, and so is what the instance gives a group."""
    def together(doc):
        out = {}
        for node in walk(expand(doc, doc["artboards"][0]["root"])):
            if "group" in node:
                out.setdefault(node["group"], []).append(node["id"])
        return list(out.values())

    doc = {**ui_vector.EMPTY, **chosen()}
    assert schema.problems(doc) == []
    inside = [[f"{card}/{one}" for one in ones] for card in ("one", "two", "cards/0") for ones in (("small", "large"), ("pages/0", "pages/1"))]
    assert together(doc) == [*inside, ["cards/1/small"], ["cards/1/large", "mine"], ["cards/1/pages/0", "cards/1/pages/1"], ["slow", "fast"], ["tabs/0", "tabs/1", "lead-1", "lead-2"]]
    # A toggle that is on goes into a component, which is then used twice.
    twice, done, notes = changed(doc, {"on": "node", "op": "extract", "artboardId": "chosen", "id": "line", "component": "line", "name": "Line"}, {"on": "node", "op": "duplicate", "artboardId": "chosen", "id": "line"})
    tree, twin = expand(twice, twice["artboards"][0]["root"]), done[1]["id"]
    assert find(tree, "line/slow")["on"] and find(tree, f"{twin}/slow")["on"] and notes == []
    assert ["cards/1/large", "line/mine", f"{twin}/mine"] in together(twice) and [f"{twin}/slow", f"{twin}/fast"] in together(twice)
    # Of one group only one is on: a copy goes without it, by the daemon and in the workshop, and keeps what is in a group of its own.
    copies = in_the_front_end("src/uivector/edits.ts", "api.copied(given, given.artboards[0].root.children.filter((node) => ['two', 'lead-1'].includes(node.id)), { kind: 'artboard', ...given.artboards[0] }).nodes.map((node) => node.set)", doc)
    for id, there, mine in (("two", {"small": {"on": None}, "large": {"on": True}}, copies[0]), ("lead-1", {"first": {"set": {"tab": {}}}}, copies[1])):
        made, done, _ = changed(doc, {"on": "node", "op": "duplicate", "artboardId": "chosen", "id": id})
        assert at(made, done[0]["id"])["set"] == there == mine
    at(doc, "lead-2")["set"] = {"first": {"set": {"tab": {"on": True}}}}
    assert [problem.path for problem in schema.problems(doc)] == ["artboards.chosen.lead-2.on"]


def test_a_copy_has_translations_of_its_own_and_a_language_can_go():
    doc, done, _ = changed(ALL["dialogue"](), {"on": "node", "op": "duplicate", "artboardId": "dialogue", "id": "speech"})
    copy = next(node for node in walk(at(doc, done[0]["id"])) if node.get("text") == at(doc, "line")["text"])
    assert copy["key"] != "line" and all(table[copy["key"]] == table["line"] for table in doc["texts"].values())
    doc, _, _ = changed(doc, {"on": "texts", "op": "set", "name": "de", "value": {copy["key"]: "Anders"}})
    assert doc["texts"]["de"]["line"] != "Anders"
    doc, _, _ = changed(doc, {"on": "artboard", "op": "duplicate", "artboardId": "dialogue"})
    first, second = ({node["key"] for node in walk(board["root"]) if "key" in node} for board in doc["artboards"])
    assert first and not first & second and all(first | second <= set(table) for table in doc["texts"].values())
    # Texts keep their key while one language has it, and lose it with the last one, in instances as well.
    doc, _, _ = changed(doc, {"on": "texts", "op": "remove", "name": "de"})
    assert at(doc, "line")["key"] == "line"
    doc, _, _ = changed(doc, {"on": "texts", "op": "remove", "name": "zh-CN"})
    assert "key" not in at(doc, "line") and not any("key" in change for item in at(doc, "answers")["items"] for change in item.values())


def test_what_an_instance_changes_inside_of_an_instance_is_reached():
    """Texts are listed, translated, copied and lose their key two components deep, and a name for the code stays with the original."""
    doc = {**ui_vector.EMPTY, **nested(), "texts": {"de": {"deep": "Tief", "own": "Eigen"}}}
    doc["components"][0]["root"] |= {"role": "toggle", "group": "keys"}
    del doc["components"][0]["root"]["states"]
    doc["components"][1]["root"]["children"][1]["set"]["cap"] = {"key": "own"}  # the word of the component, translated otherwise
    items = at(doc, "all")["items"]
    items[1] = {"one": {"set": {"cap": {"text": "9", "key": "deep"}, "key": {"on": True, "code": "nine"}}}}
    assert schema.problems(doc) == []
    listed = in_the_front_end("src/uivector/places.ts", "api.wordingsOf(given).map((one) => [one.id, one.text, one.key ?? null])", doc)
    assert ["all/1/one/cap", "9", "deep"] in listed and ["two/cap", "?", "own"] in listed
    # A copy goes without the links that lead out of it, and does not get those of the component for them.
    links = "api.copied(given, [{ ...given.components[1].root.children[1], id: 'twin' }], { kind: 'artboard', ...given.artboards[0] }).nodes[0].set.key"
    assert in_the_front_end("src/uivector/edits.ts", links, doc) == {"focus": None}
    # Renamed everywhere, in the workshop.
    doc["texts"]["de"]["deep"] = "Tief"
    done, _, _ = changed(doc, *in_the_front_end("src/uivector/edits.ts", "api.keyRenamed(api.assigned(given, api.keyRenamed(given, 'own', 'mine')), 'deep', 'below').concat(api.keyRenamed(given, 'own', 'mine'))", doc))
    assert at(done, "all")["items"][1]["one"]["set"]["cap"] == {"text": "9", "key": "below"} and set(done["texts"]["de"]) == {"below", "mine"}
    # A copy by the daemon, and a copy of one item in the workshop.
    twin, made, notes = changed(doc, {"on": "node", "op": "duplicate", "artboardId": "pads", "id": "all"})
    inner = at(twin, made[0]["id"])["items"][1]["one"]["set"]
    assert inner["cap"]["key"] == made[0]["keys"]["deep"] and inner["key"] == {"on": True} and len(notes) == 1
    copy = """(() => { const board = given.artboards[0], places = api.placesOf(given, board), list = api.subjectOf(given, board, places, "all", null);
        return api.rearranged(given, list.home, list, [0, 1, 1]); })()"""
    more, _, _ = changed(doc, *in_the_front_end("tests/fixtures/uiEdits.ts", copy, doc))
    first, second = (at(more, "all")["items"][i]["one"]["set"] for i in (1, 2))
    assert first["key"] == {"on": True, "code": "nine"} and first["cap"]["key"] == "deep" and second["key"] == {"on": True} and more["texts"]["de"][second["cap"]["key"]] == "Tief" and second["cap"]["key"] != "deep"
    # The last language goes.
    bare, _, _ = changed(doc, {"on": "texts", "op": "remove", "name": "de"})
    assert '"key": "' not in json.dumps(bare)


def test_nested_components_keep_their_own_links():
    doc = nested()
    assert schema.problems(doc) == []
    tree = expand(doc, doc["artboards"][0]["root"])
    assert find(tree, "left/two")["focus"] == {"left": "left/one"} and find(tree, "all/1/one")["focus"] == {"right": "all/1/one"}
    assert find(tree, "left/two/cap")["text"] == "2" and find(tree, "left/one/cap")["text"] == "1" and find(tree, "all/0/one/cap")["text"] == "?"
    assert find(tree, "left/one")["states"]["pressed"]["parts"] == {"left/one/cap": {"opacity": 0.5}}
    assert (find(tree, "left")["width"], find(tree, "all/1")["width"]) == (200, 90)
    # What an instance changes on one inside of it is written from there: beside `two` stands `one`.
    at(doc, "left")["set"]["two"] = {"set": {"key": {"focus": {"right": "one"}}}}
    assert schema.problems(doc) == [] and find(expand(doc, doc["artboards"][0]["root"]), "left/two")["focus"] == {"right": "left/one"}
    at(doc, "left")["set"]["two"]["set"]["key"]["focus"]["right"] = "left/one"
    assert [problem.path for problem in schema.problems(doc)] == ["artboards.pads.left.set.two.set.key.focus.right"]


# -------------------------------------------------------------------------------------------------------------- changes
def changed(doc, *changes):
    return operations.apply({**ui_vector.EMPTY, **doc}, list(changes))


def test_operations_are_carried_out_together_or_not_at_all(store):
    pid = ui_vector.save_document(store, ALL["settings"]())["projectId"]
    good = {"on": "colors", "op": "set", "name": "go", "value": "#123456"}
    with pytest.raises(Problem) as refused:
        ui_vector.apply_operations(store, [good, {"on": "node", "op": "set", "artboardId": "settings", "id": "card", "fields": {"radius": "$wide"}}])
    assert refused.value.code == "UI_FORMAT" and refused.value.extra["problems"][0]["path"] == "artboards.settings.card.radius"
    assert ui_vector.load_document(store, pid)["colors"]["go"] == "#0F6B5C"
    done = ui_vector.apply_operations(store, [good])
    assert (done["document"]["colors"]["go"], done["canUndo"]) == ("#123456", True)
    back = ui_vector.undo_project(store)
    assert (back["document"]["colors"]["go"], back["canRedo"]) == ("#0F6B5C", True)
    assert ui_vector.redo_project(store)["document"]["colors"]["go"] == "#123456"


def test_a_copy_has_names_and_links_of_its_own():
    doc, done, notes = changed(ALL["ring"](), {"on": "node", "op": "duplicate", "artboardId": "ring", "id": "pose-1"})
    twin = at(doc, done[0]["id"])
    inside = [node["id"] for node in walk(twin)]
    assert len(set(inside) & {node["id"] for node in walk(ALL["ring"]()["artboards"][0]["root"])}) == 0
    assert set(twin["states"]["focused"]["parts"]) == set(inside[1:])
    assert "code" not in twin and any("code" in note for note in notes)  # the game finds only one node under a name
    doc, done, _ = changed(nested(), {"on": "node", "op": "duplicate", "artboardId": "pads", "id": "left"})
    assert find(expand(doc, doc["artboards"][0]["root"]), "left")["code"] == "left_pad" and at(doc, done[0]["id"])["set"] == {"pad": {}, "one": {"set": {"cap": {"text": "1"}}}}


def test_what_an_operation_does(subtests):
    for screen, change, check in [
        # A field that is null goes away; one that is given is replaced as a whole.
        ("settings", {"on": "node", "op": "set", "artboardId": "settings", "id": "card", "fields": {"stroke": None, "radius": [1, 2, 3, 4]}}, lambda d, n: "stroke" not in at(d, "card") and at(d, "card")["radius"] == [1, 2, 3, 4]),
        ("settings", {"on": "node", "op": "set", "componentId": "switch", "id": "knob", "fields": {"fill": "$go"}}, lambda d, n: d["components"][0]["root"]["children"][0]["fill"] == "$go"),
        # Everything that uses a name follows it, in components and states as well.
        ("settings", {"on": "colors", "op": "rename", "name": "go", "to": "accent"}, lambda d, n: '"$go"' not in json.dumps(d) and at(d, "master-slider")["bar"]["fill"] == "$accent" and d["components"][0]["root"]["states"]["selected"]["fill"] == "$accent"),
        ("dialogue", {"on": "textStyles", "op": "rename", "name": "line", "to": "speech"}, lambda d, n: at(d, "line")["style"] == "speech"),
        ("dialogue", {"on": "texts", "op": "set", "name": "de", "value": {"who": "Die Wächterin"}}, lambda d, n: d["texts"]["de"]["who"] == "Die Wächterin" and "a0" in d["texts"]["de"]),
        # Links to what is gone are taken away and told.
        ("ring", {"on": "node", "op": "remove", "artboardId": "ring", "id": "pose-0"}, lambda d, n: "focus" not in d["artboards"][0] and len(n) == 1),
        # Children say nothing any more about a layout they are not in.
        ("ring", {"on": "node", "op": "set", "artboardId": "ring", "id": "wheel", "fields": {"layout": "column", "gap": 8}}, lambda d, n: "place" not in at(d, "pose-2") and len(n) == 1 and "pose-2" in n[0]),
        ("recipes", {"on": "node", "op": "move", "artboardId": "list", "id": "filter", "parent": "root", "index": 0}, lambda d, n: d["artboards"][0]["root"]["children"][0]["id"] == "filter"),
        # A state does not reach what was moved out of the control or is gone, and one that then says nothing is none.
        ("ring", {"on": "node", "op": "move", "artboardId": "ring", "id": "name-1", "parent": "centre"}, lambda d, n: set(at(d, "pose-1")["states"]["focused"]["parts"]) == {"sector-1"} and len(n) == 2 and "name-1" in "".join(n)),
        ("dialogue", {"on": "node", "op": "remove", "componentId": "answer", "id": "mark"}, lambda d, n: d["components"][0]["root"]["states"]["focused"] == {"fill": "$warm", "ink": "$night"} and "mark" in "".join(n)),
        ("settings", {"on": "node", "op": "remove", "componentId": "switch", "id": "knob"}, lambda d, n: d["components"][0]["root"]["states"]["selected"] == {"fill": "$go"}),
    ]:
        with subtests.test(screen=screen, change=change):
            doc, _, notes = changed(ALL[screen](), change)
            assert check(doc, notes), notes


def seen(doc):
    """The first artboard as a player has it: ids are places in the tree, so that only what they lead to counts."""
    tree = expand(doc, doc["artboards"][0]["root"])
    order, groups = {node["id"]: i for i, node in enumerate(walk(tree))}, {}
    for node in walk(tree):
        groups.setdefault(node.get("group"), order[node["id"]])

    def nameless(node):
        node = {k: v for k, v in node.items() if k not in ("from", "code")}
        links = {"id": order[node["id"]], "focus": {way: order[target] for way, target in node.get("focus", {}).items()},
                 "states": {state: {**look, "parts": {order[name]: change for name, change in look.get("parts", {}).items()}} for state, look in node.get("states", {}).items()},
                 "children": [nameless(child) for child in node.get("children", [])]}
        return {**node, **links, "group": groups[node["group"]] if "group" in node else None}

    return nameless(tree), order.get(doc["artboards"][0].get("focus"))


@pytest.mark.parametrize("make", [*ALL.values(), nested, chosen], ids=[*ALL, "nested", "chosen"])
def test_a_node_becomes_a_component_and_an_instance_nodes_again_without_a_visible_change(make):
    """Also inside of a component, whose instances keep what they have different."""
    doc, told = {**ui_vector.EMPTY, **make()}, []
    for kind, where in (("artboards", "artboardId"), ("components", "componentId")):
        for i, part in enumerate(doc[kind]):
            nodes = [*walk(part["root"])]
            inside = {name for node in nodes for look in node.get("states", {}).values() for name in look.get("parts", {})}
            for node in nodes[1:]:
                if node["type"] in ("use", "repeat"):
                    apart, _, _ = changed(doc, {"on": "node", "op": "detach", where: part["id"], "id": node["id"]})
                    assert find(apart[kind][i]["root"], node["id"]).get("component") != node["component"] and seen(apart) == seen(doc), node["id"]
                if not inside & {inner["id"] for inner in walk(node) if inner is not node}:
                    made, _, notes = changed(doc, {"on": "node", "op": "extract", where: part["id"], "id": node["id"], "component": "piece", "name": "Piece"})
                    assert find(made[kind][i]["root"], node["id"])["component"] == "piece" and (notes or seen(made) == seen(doc)), node["id"]
                    told += [node["id"]] * len(notes)
    # From inside of a component no link leads out, and an instance in it is in no group outside.
    assert told == {nested: ["two"], chosen: ["cards", "tabs", "large"]}.get(make, [])


def test_what_goes_from_a_component_goes_from_its_instances():
    doc, _, notes = changed(ALL["dialogue"](), {"on": "node", "op": "remove", "componentId": "answer", "id": "answer-text"})
    assert at(doc, "answers")["items"] == [{}, {}, {}] and len(notes) == 1 and "answer-text" in notes[0]
    doc = nested()
    doc["components"][1]["root"]["children"][0]["set"] = {"key": {"focus": {"right": "two"}}}
    doc, _, notes = changed(doc, {"on": "node", "op": "remove", "componentId": "pad", "id": "two"})
    assert "focus" not in doc["artboards"][0] and doc["components"][1]["root"]["children"][0]["set"]["key"] == {"focus": None} and len(notes) == 2


def test_a_node_of_another_document_brings_what_it_uses():
    """Pasted from project to project. A name that means something else here is not taken for it."""
    one, other = ({**ui_vector.EMPTY, **make()} for make in (ALL["settings"], ALL["dialogue"]))
    child = {**at(one, "card"), "ink": "$ink"}
    used, source = scope.uses(one, [child]), {name: value for name, value in one.items() if name != "artboards"}
    other["colors"]["paper"] = "#010203"
    other["artboards"] += [{"id": name, "name": name, "x": 0, "y": 2000, "width": 1920, "height": 1080, "root": box(name, "column", [], height="fill")} for name in ("first", "second")]
    paste = {"on": "node", "op": "add", "artboardId": "first", "parent": "first", "node": child}
    with pytest.raises(operations.Rejected):
        changed(other, paste)
    now, _, _ = changed(other, {**paste, "source": source})
    came = scope.uses(now, [at(now, "card")])
    assert {table for table, _ in came} == {"colors", "textStyles", "components"} and len(came) == len(used)
    assert now["colors"]["paper"] == "#010203" and ("colors", "paper") not in came and sorted(now["colors"][name] for table, name in came if table == "colors") == sorted(one["colors"][name] for table, name in used if table == "colors")
    assert [board["id"] for board in now["artboards"]] == [board["id"] for board in other["artboards"]]
    again, _, _ = changed(now, {**paste, "artboardId": "second", "parent": "second", "source": source})
    assert {name: value for name, value in again.items() if name != "artboards"} == {name: value for name, value in now.items() if name != "artboards"}


def test_what_goes_into_another_box_and_the_box_it_leaves_stay_as_they_are():
    """A color from the box around it, the room it filled, and the size of a box that is as large as its content: the new place may give none of them."""
    card = box("card", "row", [text("title", "Oats", "plain", width="fill"), {"id": "mark", "type": "vector", "width": 20, "height": 20, "icon": "flame"}], width=300, ink="#F0E0D0")
    doc = {**ui_vector.EMPTY, **document("Shelf", [{"id": "shelf", "name": "Shelf", "x": 0, "y": 0, "width": 400, "height": 300,
                                                    "root": box("root", "column", [card, box("tray", "row", [text("own", "Own", "plain", color="#FFFFFF")], width="hug")], height="fill")}],
                                         textStyles={"plain": {"size": 16, "weight": 400}})}
    code = """(() => {
      const [board] = given.artboards, places = api.placesOf(given, board), at = (id) => api.subjectOf(given, board, places, id, null), measure = () => ({ x: 0, y: 0, width: 120.4, height: 24 });
      const into = (names) => [...api.carried(names.map(at), at("tray"), measure), ...api.moved(at(names[0]), names, "tray", 0)];
      return { one: into(["title"]), both: into(["title", "mark"]), apart: api.ungrouped(given, at("card"), at, measure) };
    })()"""
    made = in_the_front_end("tests/fixtures/uiEdits.ts", code, doc)
    title = {"width": 120, "color": "#F0E0D0"}
    now, _, _ = changed(doc, *made["one"])
    assert at(now, "title").items() >= title.items() and at(now, "card")["height"] == "hug"
    now, _, _ = changed(doc, *made["both"])
    assert at(now, "title").items() >= title.items() and at(now, "mark")["ink"] == "#F0E0D0" and at(now, "card")["height"] == 24 and at(now, "card")["children"] == []
    now, _, _ = changed(doc, *made["apart"])
    assert [(node["id"], node.get("color") or node.get("ink")) for node in at(now, "root")["children"]] == [("title", "#F0E0D0"), ("mark", "#F0E0D0"), ("tray", None)] and at(now, "title")["width"] == "fill"


def test_a_component_made_from_a_control_can_be_used_again():
    doc, _, _ = changed(ALL["ring"](), {"on": "node", "op": "extract", "artboardId": "ring", "id": "pose-1", "component": "pose", "name": "Pose"},
                        {"on": "node", "op": "duplicate", "artboardId": "ring", "id": "pose-1"}, {"on": "node", "op": "set", "artboardId": "ring", "id": "pose-1", "fields": {"set": {"name-1": {"text": "Nod"}}}})
    tree = expand(doc, doc["artboards"][0]["root"])
    assert find(tree, "pose-1/name-1")["text"] == "Nod" and find(tree, "pose-1")["code"] == "pose_1"
    twin = next(node for node in walk(tree) if node.get("from") == "pose" and node["id"] != "pose-1")
    assert find(tree, f"{twin['id']}/name-1")["text"] == "Cheer" and "code" not in twin


def test_what_belongs_to_one_gesture_is_one_step_back(store):
    ui_vector.save_document(store, ALL["settings"]())

    def put(value, step=None):
        return ui_vector.apply_operations(store, [{"on": "numbers", "op": "set", "name": "gap", "value": value}], step=step)

    put(1), put(2, "drag 1"), put(3, "drag 1"), put(4, "drag 2")
    assert [ui_vector.undo_project(store)["document"]["numbers"].get("gap") for _ in range(3)] == [3, 1, None]
    ui_vector.redo_project(store)
    assert put(9, "drag 2")["undoCount"] == 2  # the name of an old step does not swallow what came after it
    # Dragged and put back is nothing to undo; dragged on, it is one step again.
    assert [put(value, "drag 3")["undoCount"] for value in (7, 9, 8)] == [3, 2, 3]
    assert ui_vector.undo_project(store)["document"]["numbers"]["gap"] == 9
    # It costs nothing that could be done again either.
    assert [put(value, "drag 4")["canRedo"] for value in (7, 9)] == [False, True]
    assert ui_vector.redo_project(store)["document"]["numbers"]["gap"] == 8


def test_a_new_name_is_a_step_of_its_own(store):
    pid = ui_vector.save_document(store, ALL["settings"]())["projectId"]
    ui_vector.apply_operations(store, [{"on": "numbers", "op": "set", "name": "gap", "value": 1}])
    assert ui_vector.rename_project(store, pid, name="Options", game_tag="Tea")["undoCount"] == 2
    ui_vector.undo_project(store)
    before = ui_vector.redo_project(store)["document"]
    assert (before["name"], before["gameTag"], before["numbers"]) == ("Options", "Tea", {"gap": 1})


def test_a_project_that_cannot_be_read_is_in_nobodys_way(store):
    good, bad, last = (ui_vector.save_document(store, ALL["settings"]())["projectId"] for _ in range(3))
    (store.root / "ui_projects" / f"{bad}.json").write_text('{"version": 2, "artb', encoding="utf-8")
    with pytest.raises(Problem) as unreadable:
        ui_vector.load_document(store, bad)
    assert unreadable.value.code == "UI_UNREADABLE" and bad in str(unreadable.value)
    left = ui_vector.delete_project(store, last)
    assert (left["document"]["projectId"], [row["projectId"] for row in left["projects"]]) == (good, [good])
    with pytest.raises(Problem):
        ui_vector.delete_project(store, good)  # the last one that can be opened
    assert ui_vector.delete_project(store, bad)["activeProjectId"] == good


def test_a_document_brings_what_its_artboards_use(store):
    """An entry whose name already means something else here gets a new name, and everything of the newcomer follows."""
    here, there = ({**ui_vector.EMPTY, **ALL[name]()} for name in ("settings", "results"))
    there["colors"]["go"] = "#FF0000"
    there["artboards"][0]["root"]["ink"] = "$go"
    doc, ids = operations.brought(here, there)
    assert schema.problems(doc) == []
    assert doc["colors"]["go"] == here["colors"]["go"]
    board = next(board for board in doc["artboards"] if board["id"] == ids[0])
    assert doc["colors"][board["root"]["ink"][1:]] == "#FF0000"
    assert board["x"] >= here["artboards"][0]["x"] + here["artboards"][0]["width"]
    again, more = operations.brought(doc, there)
    assert more != ids and set(again["colors"]) == set(doc["colors"])  # the same entries are not kept twice


def test_texts_with_one_key_that_have_no_language_in_common_stay_apart():
    def one(words, **texts):
        return {**ui_vector.EMPTY, **document(words, [{"id": "a", "name": "A", "x": 0, "y": 0, "width": 640, "height": 360, "root": box("root", "column", [text("title", words, "plain", key="title")], height="fill")}],
                                               textStyles={"plain": {"size": 16, "weight": 400}}, texts=texts)}

    market = one("Market", fr={"title": "Marché"}, de={"title": "Markt"})
    doc, _ = operations.brought(market, one("Farewell", ja={"title": "さらば"}))
    first, second = (at({"artboards": [board]}, "title")["key"] for board in doc["artboards"])
    assert first == "title" != second and doc["texts"]["ja"] == {second: "さらば"}
    doc, _ = operations.brought(market, one("Market", de={"title": "Markt"}))
    assert [at({"artboards": [board]}, "title")["key"] for board in doc["artboards"]] == ["title", "title"]


# -------------------------------------------------------------------------------------------------------------- the first format
def first_format(*artboards, **tokens):
    return {"projectId": "ui_old", "name": "Old", "gameTag": "Game", "themeId": "x", "revision": 7, "updatedAt": 1.0, "tokens": tokens, "artboards": list(artboards)}


def test_a_document_of_the_first_format_becomes_one_of_this(store):
    status = {"id": "a", "name": "Status", "x": 0, "y": 0, "width": 400, "height": 300, "backdrop": "void", "root": {
        "id": "a-root", "type": "frame", "layout": "vertical", "width": 400, "height": 300, "padding": 10, "gap": 6, "fill": "$panel", "radius": 8, "children": [
            {"id": "name", "type": "text", "text": "Ship", "fontSize": 20, "fontWeight": 700, "color": "$ink"},
            {"id": "hull", "type": "progress", "label": "Hull", "value": 30, "max": 40, "fill": "rgba(255, 0, 0, 0.5)", "height": 10, "width": 200},
            {"id": "mystery", "type": "hologram"}]}}
    map_ = {"id": "b", "name": "Map", "x": 440, "y": 0, "width": 300, "height": 300, "root": {
        "id": "b-root", "type": "frame", "layout": "absolute", "width": 300, "height": 300, "children": [
            {"id": "pin", "type": "rect", "x": 40, "y": 60, "width": 12, "height": 12, "fill": "$ink"}, {"id": "note", "type": "text", "text": "Harbour", "x": 60, "y": 58, "fontSize": 14, "color": "#abc"}]}}
    old = first_format(status, map_, ink="#FFEEDD", panel="#101820")
    folder = store.root / "ui_projects"
    folder.mkdir(parents=True)
    (folder / "ui_old.json").write_text(json.dumps(old), encoding="utf-8")
    (folder / "index.json").write_text(json.dumps({"activeProjectId": "ui_old", "order": ["ui_old"]}), encoding="utf-8")

    doc = ui_vector.load_document(store)
    assert schema.problems(doc) == [] and (doc["version"], doc["revision"], doc["gameTag"]) == (2, 7, "Game")
    assert (at(doc, "name")["text"], doc["colors"]["ink"], doc["artboards"][1]["x"]) == ("Ship", "#FFEEDD", 440)
    hull = next(node for node in walk(doc["artboards"][0]["root"]) if node.get("role") == "progress")
    assert (hull["range"], hull["value"], hull["bar"]["fill"].upper()) == ([0, 40], 30, "#FF000080")
    pin = at(doc, "pin")
    assert (pin["place"]["dx"], pin["place"]["dy"], pin["width"]) == (40, 60, 12)
    # What could not be taken over is told until the document is changed, and the old file stays.
    notes = ui_vector.conversion_notes(store, doc)
    assert len(notes) == 1 and "hologram" in notes[0]
    assert json.loads((folder / "ui_old.v1.json").read_text(encoding="utf-8"))["document"] == old
    later = ui_vector.apply_operations(store, [{"on": "artboard", "op": "set", "artboardId": "a", "fields": {"name": "Hull"}}])["document"]
    assert ui_vector.conversion_notes(store, later) == []


def test_names_and_sizes_the_first_format_let_through_do_not_lose_the_document():
    """It took any name, and said nothing about two artboards with one id."""
    def board(ident, *children):
        return {"id": ident, "name": "", "x": 0, "y": 0, "width": 400, "height": 300, "root": {"id": "r", "type": "frame", "layout": "vertical", "fill": "$my color", "radius": "$ecke 1", "children": list(children)}}

    huge = {"id": "t", "type": "text", "text": "Hi", "fontSize": 4000, "color": "$my-color"}
    none = {"id": "u", "type": "text", "text": "Ho", "fontSize": 0}
    doc, notes = convert.converted(first_format(board("仓库"), board("商店", huge, none), board("a"), board("a"), **{
        "my color": "#112233", "my-color": "#445566", "ecke 1": 6, "far": 1e10, "fontFamily": "Georgia, serif"}))
    assert schema.problems(doc) == []
    ids, (first, second, *_) = [one["id"] for one in doc["artboards"]], doc["artboards"]
    assert len(set(ids)) == 4 and ids[2] == "a"
    assert (doc["colors"][first["root"]["fill"][1:]], doc["numbers"][first["root"]["radius"][1:]], doc["colors"][at(doc, "t")["color"][1:]]) == ("#112233", 6, "#445566")
    assert [doc["textStyles"][at(doc, name)["style"]]["size"] for name in ("t", "u")] == [4000, 1]
    assert second["root"]["children"] and any("tokens.far" in note and "fontSize 0" in note and "4000" not in note for note in notes) and any("Georgia" in note for note in notes)


# -------------------------------------------------------------------------------------------------------------- storage and HTTP
def test_changes_from_several_sides_are_all_kept(store):
    pid = ui_vector.create_project(store, name="One", width=640, height=360)["document"]["projectId"]

    def write(i):
        ui_vector.apply_operations(store, [{"on": "numbers", "op": "set", "name": f"n{i}", "value": i}], project_id=pid)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, range(12)))
    saved = ui_vector.load_document(store, pid)
    assert all(saved["numbers"][f"n{i}"] == i for i in range(12))


@pytest.fixture
def client(store):
    return TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})


def test_the_routes_of_the_workshop(client):
    assert client.get("/ui/state").json()["document"] is None  # nothing is made for a person who has not asked for it
    assert client.get("/ui/format").json()["types"].keys() == schema.TYPES.keys()
    assert client.post("/ui/projects", json={"name": "A", "width": 800}).status_code == 422
    made = client.post("/ui/projects", json={"name": "A", "width": 800, "height": 600}).json()["document"]
    assert [(board["width"], board["height"], board["root"]["children"]) for board in made["artboards"]] == [(800, 600, [])]

    node = text("hello", "Hello", "body")
    answer = client.post("/ui/operations", json={"operations": [{"on": "node", "op": "add", "artboardId": "screen", "parent": "root", "node": node}]})
    assert answer.json()["applied"] == [{"op": "add", "on": "node", "id": "hello"}]
    refused = client.post("/ui/operations", json={"operations": [{"on": "node", "op": "set", "artboardId": "screen", "id": "hello", "fields": {"style": "huge"}}]})
    assert refused.status_code == 422 and refused.json()["problems"] == [{"path": "artboards.screen.hello.style", "message": refused.json()["problems"][0]["message"]}]

    picture = io.BytesIO()
    Image.new("RGB", (3, 2), "#336699").save(picture, "PNG")
    kept = client.post("/ui/files", content=picture.getvalue()).json()
    assert (kept["kind"], kept["width"], client.get(f"/ui/files/{kept['id']}").content) == ("picture", 3, picture.getvalue())
    assert client.post("/ui/files", content=b"no picture").status_code == 422
    font = client.post("/ui/files", content=next(iter(ui_files.shipped().values())).read_bytes()).json()
    assert "OFL" in font["licence"] and client.get(f"/ui/files/{font['id']}/about").json() == font

    export = client.post("/ui/export", json={"format": "json"}).json()
    whole = json.loads(base64.b64decode(export["contentBase64"]))
    assert find(whole["artboards"][0]["root"], "hello") == node and export["licence"] == "commercial"
    again = client.post("/ui/documents", json={"document": whole}).json()["document"]  # an exported document comes back as a project of its own
    assert again["projectId"] != made["projectId"] and again["artboards"] == whole["artboards"]
    assert client.post("/ui/export", json={"format": "fig"}).status_code == 422


@pytest.mark.parametrize("way", ["png", "svg", "tool", "sample"])
def test_a_picture_tells_what_it_was_drawn_without(store, monkeypatch, tmp_path, way):
    """Of the artboard that is drawn: a picture on it, one behind it, and a font."""
    monkeypatch.setattr(look.View, "draw", lambda self, name, **how: b"png")
    monkeypatch.setattr(look.View, "svg", lambda self, name, **how: ("<svg/>", []))
    monkeypatch.setattr(look, "view", lambda store, doc, **k: contextlib.nullcontext(look.View(store, doc, None, lambda: None)))
    gone = {name: f"{name}{'0' * 15}.{'ttf' if name == 'c' else 'png'}" for name in "abcd"}
    photo = {"id": "photo", "type": "image", "width": 40, "height": 40, "fit": "cover"}
    boards = [{"id": name, "name": name, "x": 0, "y": 0, "width": 64, "height": 64, "backdrop": {"type": "picture", "asset": back},
               "root": {**box("root", "stack", [{**photo, "asset": front}]), "width": "fill", "height": "fill"}} for name, front, back in (("one", gone["a"], gone["b"]), ("two", gone["d"], gone["d"]))]
    doc = ui_vector.save_document(store, {**document("Lost", boards, textStyles={"body": {"size": 16, "weight": 400, "font": "own"}}), "fonts": {"own": {"file": gone["c"]}}})
    if way == "tool":
        said = asyncio.run(create_compact_mcp(store).call_tool("ui", {"action": "draw", "artboard_id": "one"}))
        told = json.loads((said[0] if isinstance(said, tuple) else said)[0].text)["data"]["notes"]
    elif way == "sample":
        told = [ui_steps._samples(SimpleNamespace(store=store, new_dir=lambda: tmp_path, check_cancelled=None), doc, doc["artboards"][:1])[0]["label"]]
    else:
        told = ui_vector.export_ui(store, fmt=way, artboard_id="one")["notes"]
    words = "\n".join(told)
    assert gone["a"] in words and gone["b"] in words and "own" in words and gone["d"] not in words


# -------------------------------------------------------------------------------------------------------------- in a browser
def crowded():
    """A screen on which nearly everything is wrong once."""
    dark = {"id": "low", "type": "text", "width": "hug", "height": "hug", "text": "Faint", "style": "plain", "color": "#3A3A3A", "place": {"dx": 20, "dy": 300}}
    button = {"id": "tiny", "type": "control", "role": "button", "width": 12, "height": 12, "fill": "#FFFFFF", "place": {"dx": 20, "dy": 200}, "focus": {way: "tiny" for way in ("next", "up", "down", "left", "right")}}
    root = box("root", "stack", [
        text("one", "Over each other", "plain", place={"dx": 20, "dy": 20}), text("two", "Over each other", "plain", place={"dx": 30, "dy": 24}),
        {"id": "short", "type": "text", "width": 60, "height": "hug", "text": "Cut off in the middle", "style": "plain", "overflow": "clip", "place": {"dx": 20, "dy": 80}},
        box("frame", "row", [text("long", "Runs out of its frame", "plain")], width=60, height=30, fill="#333333", place={"dx": 20, "dy": 120}),
        text("gone", "Beyond", "plain", place={"dx": 380, "dy": 160}), button, {**button, "id": "alone", "width": 60, "height": 60, "place": {"dx": 200, "dy": 200}},
        dark, {"id": "photo", "type": "image", "width": 40, "height": 40, "fit": "cover", "asset": "0123456789abcdef.png", "place": {"dx": 300, "dy": 80}},
    ], height="fill", ink="#FFFFFF")
    return document("Crowded", [{"id": "crowded", "name": "Crowded", "x": 0, "y": 0, "width": 400, "height": 400, "target": 40, "backdrop": "#2A2A2A", "root": root}], textStyles={"plain": {"size": 16, "weight": 400}})


def test_an_artboard_is_drawn_measured_and_checked(store, page_browser):
    doc = ui_vector.save_document(store, ALL["settings"]())
    with look.view(store, doc) as view:
        wide = Image.open(io.BytesIO(view.draw("settings"))).convert("RGB")
        assert wide.size == (1920, 1080)
        rects = {row["id"]: row["rect"] for row in view.measure("settings")["nodes"]}
        # 1920 wide less 160 on both sides; the slider keeps its width and the texts take what is left.
        assert rects["card"][0:3:2] == [160, 1600] and rects["master-slider"][2:] == [420, 48]
        assert rects["speech-switch"][0] + 88 == rects["card"][0] + 1600 - 28
        narrow = {row["id"]: row["rect"] for row in view.measure("settings", size=(1280, 1080))["nodes"]}
        assert narrow["card"][2] == 1280 - 320 and narrow["master-slider"][2:] == [420, 48]

        # A switch that is on has its color and its knob on the other side; states can be asked for.
        def color(x, y, picture=wide):
            return "#%02X%02X%02X" % picture.getpixel((round(x), round(y)))

        on, off = rects["speech-switch"], rects["shake-switch"]
        assert (color(on[0] + 12, on[1] + 24), color(on[0] + 64, on[1] + 24)) == ("#0F6B5C", "#FFFFFF")
        assert (color(off[0] + 24, off[1] + 24), color(off[0] + 76, off[1] + 24)) == ("#FFFFFF", "#6B6459")
        asked = Image.open(io.BytesIO(view.draw("settings", states={"shake-switch": ["selected"]}))).convert("RGB")
        assert color(off[0] + 12, off[1] + 24, asked) == "#0F6B5C"

        # Paint of one node, without what is in it.
        paint = view.paint("settings", ["card"])["card"]
        pixels = np.asarray(Image.open(io.BytesIO(paint.png)).convert("RGBA"))
        assert paint.rect == tuple(rects["card"]) and (pixels[60:-60, 60:-60] == 255).all()

        svg, notes = view.svg("settings")
        assert "Camera shake" in svg and "<image" not in svg and notes == []
    assert [row for row in measure.findings(store, doc) if row["level"] == "failed"] == []


def test_a_design_of_any_size_is_drawn(store, page_browser):
    """Many colors, a wide screen, long distances: nothing of it ends at a number we thought of."""
    ramp = many_colors()
    root = box("root", "stack", [
        {"id": "band", "type": "box", "width": 8200, "height": 60, "fill": {"type": "linear", "angle": 0, "stops": ramp}},
        {"id": "frame", "type": "box", "width": 1500, "height": 900, "stroke": {"color": "#22CC88", "width": 260}, "place": {"dx": 9000, "dy": 100}},
        {"id": "deep", "type": "box", "width": 200, "height": 200, "fill": "#FFFFFF", "shadow": {"x": 700, "y": 0, "blur": 0, "spread": 250, "color": "#CC2266"}, "place": {"dx": 1000, "dy": 500}},
        {**text("word", "Wide", "huge"), "outline": {"color": "#000000", "width": 0}, "place": {"dx": 3000, "dy": 200}},
    ], height="fill", fill="#101418", ink="#FFFFFF")
    doc = ui_vector.save_document(store, document("Wide", [{"id": "wide", "name": "Wide", "x": 0, "y": 0, "width": 12000, "height": 1200, "root": root}],
                                                  textStyles={"huge": {"size": 640, "weight": 600, "lineHeight": 5, "spacing": 140}}))
    with look.view(store, doc) as view:
        drawn = np.asarray(Image.open(io.BytesIO(view.draw("wide"))).convert("RGB")).astype(int)
    assert drawn.shape == (1200, 12000, 3)
    for at, color in ramp[1:-1]:
        assert np.abs(drawn[30, round(at * 8200)] - [int(color[i:i + 2], 16) for i in (1, 3, 5)]).max() <= 6, at
    assert tuple(drawn[500, 9250]) == tuple(drawn[500, 9010]) == (0x22, 0xCC, 0x88) and tuple(drawn[500, 9270]) == (0x10, 0x14, 0x18)
    assert tuple(drawn[600, 1800]) == tuple(drawn[600, 1460]) == (0xCC, 0x22, 0x66)


def test_a_language_and_what_a_player_could_not_use_are_seen(store, page_browser):
    spoken = ui_vector.save_document(store, ALL["dialogue"]())
    lines = {locale: {row["id"]: row for row in look.measure(store, spoken, "dialogue", locale=locale)["nodes"]} for locale in (None, "de")}
    assert lines["de"]["who"]["text"] == "Die Turmwächterin" and lines["de"]["who"]["rect"][2] != lines[None]["who"]["rect"][2]
    assert len(lines["de"]["line"]["lines"]) > 1

    found = {row["kind"]: row for row in measure.findings(store, ui_vector.save_document(store, crowded()))}
    failed = {kind: row["nodes"] for kind, row in found.items() if row["level"] == "failed"}
    assert failed == {"overlapping-texts": ["one", "two"], "cut": ["short"], "spills": ["long"], "outside": ["gone"], "small": ["tiny"], "unreachable": ["alone"], "picture-missing": ["photo"]}
    assert found["contrast"]["nodes"] == ["low"] and found["contrast"]["level"] == "said"


def test_what_only_looks_wrong_is_said(store, page_browser):
    """A figure that is wider than its row, a word that is torn apart, and letters that vanish once their button has the focus."""
    vanishing = {"id": "press", "type": "control", "role": "button", "layout": "row", "align": "center", "width": 200, "height": 48, "fill": "#111111", "states": {"focused": {"fill": "#FFFFFF"}},
                 "children": [text("press-text", "Press", "plain", color="#FFFFFF")]}
    root = box("root", "column", [
        box("narrow", "row", [{"id": "map", "type": "vector", "width": 300, "height": 20, "view": [300, 20], "paths": [{"d": "M0 0H300V20H0Z"}]}], width=200),
        text("word", "Donaudampfschiff", "plain", width=60, wrap=True), text("cjk", "\u8fd9\u662f\u4e00\u6bb5\u5f88\u957f\u7684\u6587\u5b57", "plain", width=60, wrap=True),
        text("tight", "Fits", "tight", width=200, overflow="shrink"), text("long", "Does not fit at all", "tight", width=200, overflow="shrink"),
        text("two", "Two lines are enough for a name", "plain", width=80, wrap=True, lines=2, overflow="ellipsis"), vanishing], height="fill", gap=8, ink="#FFFFFF")
    doc = document("Squeezed", [{"id": "a", "name": "A", "x": 0, "y": 0, "width": 640, "height": 480, "target": 40, "backdrop": "#2A2A2A", "root": root}],
                   textStyles={"plain": {"size": 16, "weight": 400}, "tight": {"size": 40, "weight": 500, "lineHeight": 1}})
    rows = measure.findings(store, ui_vector.save_document(store, doc))
    found = {row["kind"]: row["nodes"] for row in rows}
    assert not [row for row in rows if row["level"] == "failed"], rows
    assert found["too-large"] == ["map", "narrow"] and found["torn"] == ["word"] and found["shrunk"] == ["long"] and found["cut"] == ["two"] and found["contrast"] == ["press-text"]


def test_what_is_turned_raised_or_laid_over_each_other_is_measured_as_it_is_seen(store, page_browser):
    def leaf(name, dx, turn=0, **more):
        return {"id": name, "type": "control", "role": "button", "layout": "row", "width": 120, "height": 60, "fill": "#101010", "turn": turn, "place": {"dx": dx},
                "states": {"focused": {"move": [0, -120], "scale": 1.2}}, "children": [text(f"{name}-text", "Leaf", "plain")], **more}

    root = box("root", "stack", [
        box("fan", "stack", [leaf("a", 0, -90), leaf("b", 60, 4), leaf("c", 120, 8)], height=60, place={"dy": 200}),
        box("pile", "stack", [leaf("d", 0), leaf("e", 10)], height=60, place={"dy": 340}),
        leaf("left", 20, place={"dx": 20, "dy": 400}), leaf("right", 0, place={"x": "end", "dx": -20, "dy": 400})], height="fill", ink="#FFFFFF")
    doc = document("Leaves", [{"id": "a1", "name": "A", "x": 0, "y": 0, "width": 640, "height": 480, "also": [[260, 480]], "target": 40, "backdrop": "#FFFFFF", "root": root}],
                   textStyles={"plain": {"size": 16, "weight": 400}})
    rows = measure.findings(store, ui_vector.save_document(store, doc))
    # Enough of the lower one is free in the fan and not in the pile; the last two only meet where the screen is narrow.
    assert {(row["level"], row["kind"], *row["nodes"]) for row in rows} == {
        ("said", "laid-over", "a", "b"), ("said", "laid-over", "b", "c"), ("failed", "overlapping-controls", "d", "e"), ("failed", "overlapping-controls", "left", "right")}, rows


@pytest.mark.parametrize("overflow", [None, "ellipsis", "shrink"])
def test_letters_that_hang_out_of_a_tight_line_are_whole_and_break_no_edge(store, page_browser, overflow):
    line = text("line", "gypsy", "tight", width=300, **({"overflow": overflow} if overflow else {}))
    doc = document("Tight", [{"id": "a", "name": "A", "x": 0, "y": 0, "width": 400, "height": 200, "safe": [48, 48, 48, 48], "backdrop": "#101010",
                              "root": box("root", "column", [line], height="fill", padding=48, ink="#FFFFFF")}], textStyles={"tight": {"size": 60, "weight": 500, "lineHeight": 1}})
    saved = ui_vector.save_document(store, doc)
    assert not [row for row in measure.findings(store, saved) if row["kind"] in ("unsafe", "cut", "shrunk")]
    picture = np.asarray(Image.open(io.BytesIO(look.draw(store, saved, "a"))).convert("L"))
    assert picture[48 + 60:48 + 64, 48:348].max() > 200  # the tail of the g, below the line
