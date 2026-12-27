"""The reader of workflow packages: the sample is accepted, and every rule refuses a broken copy and names the place."""

from __future__ import annotations

import copy
import json
import random
import re
import time

import pytest

import workflow_package_fixture as fx
from workflow_package_fixture import faults, step
from core_daemon.workflow.package import front, read as reader, types as t

F = lambda path: {"from": path}
GIVEN = lambda path, there=True: {"value": F(path), "given": there}
LABEL = {"zh-CN": "名称", "en": "Name"}


def test_the_sample_is_accepted_and_uses_everything():
    doc, _ = fx.sample()
    package = fx.read_sample()
    assert set(package.versions["kinds"]) == set(fx.PRODUCT.kinds) and set(doc) == set(reader.KEYS)
    steps = [one for graph in doc["graphs"].values() for one in graph["steps"]]
    ways = [way for one in steps if isinstance(one["next"], list) for way in one["next"]]
    assert {key for way in ways for key in way} == set(reader.WAY_KEYS) and set(doc["outcome"]) == set(reader.OUTCOME)
    for kind in fx.PRODUCT.kinds.values():
        used = {name for one in steps if one["kind"] == kind.name for name in one["settings"]}
        assert used == set(kind.settings), kind.name
    text = json.dumps(doc)
    for word in ("from", "file", "fill", "cases", "join", "is", "in", "atLeast", "atMost", "given", "all", "any", "not", *t._KEYS, *(
            "enum format minLength maxLength minimum maximum minItems maxItems unique null box names default label".split())):
        assert f'"{word}"' in text, word
    for word in reader.WORDS:
        assert f'{{"from": "{word}' in text, word


def test_without_the_part_the_app_lacks_it_is_refused():
    doc, files = fx.sample()
    with pytest.raises(t.Refused) as refused:
        reader.read(fx.packed(doc, files))
    assert [fault.place for fault in refused.value.faults] == [
        "graphs.main.steps.title_read.settings.workflow", "graphs.main.steps.parts.settings.parts.voice.workflow", "workflows.demo.voice"]


# ---------------------------------------------------------------- one mistake at a time

def setting(name, /, **values):
    return lambda doc, files: step(doc, name)["settings"].update(values)


def inner(name, key, /, **values):
    return lambda doc, files: step(doc, name)["settings"][key].update(values)


def without(name, *keys):
    return lambda doc, files: [step(doc, name)["settings"].pop(key) for key in keys]


def top(**values):
    return lambda doc, files: doc.update(values)


def file(path, text=None):
    return lambda doc, files: files.pop(path) if text is None else files.update({path: text if isinstance(text, bytes) else text.encode()})


def script(text, path="scripts/order.py"):
    return file(path, text + "\n\ndef run(values, files, out):\n    return {}\n")


def on(name, ways):
    return lambda doc, files: step(doc, name).update(next=ways)


def both(*changes):
    return lambda doc, files: [change(doc, files) for change in changes]


def in_input(name, /, **values):
    return lambda doc, files: doc["input"][name].update(values)


def result(name, /, **properties):
    key = {"ask": "answer", "agent": "makes"}
    return lambda doc, files: step(doc, name)["settings"][key.get(step(doc, name)["kind"], "result")]["properties"].update(properties)


def many_choices(doc, files):
    names = [f"extra{n}" for n in range(7)]
    doc["input"].update({name: {"type": "boolean", "label": LABEL} for name in names})
    step(doc, "keep")["next"] = [{"when": {"all": [{"value": F(f"input.{name}"), "is": True} for name in names]}, "to": "also"}, {"to": "hand"}]


def itself_through_another(doc, files):
    doc["graphs"]["cover"]["steps"].append({
        "id": "more", "kind": "run", "stage": "pages", "label": LABEL, "next": None, "settings": {
            "graph": "page", "failed": "stop", "title": LABEL, "input": {
                "id": F("input.title"), "name": F("input.title"), "look": F("input.look"), "ink": F("input.ink"), "lead": F("input.title"),
                "note": F("input.title"), "before": None, "nothing": None}}})
    step(doc, "front")["next"] = "more"
    doc["graphs"]["page"]["steps"].append({
        "id": "again", "kind": "run", "stage": "pages", "label": LABEL, "next": None, "settings": {
            "graph": "cover", "failed": "stop", "title": LABEL, "input": {"title": F("input.name"), "look": F("input.look"), "ink": F("input.ink")}}})
    step(doc, "look_at")["next"][1]["to"] = "again"


def measured_behind_an_export(doc, files):
    again = {**copy.deepcopy(step(doc, "measure")), "id": "weigh", "next": "hand"}
    doc["graphs"]["main"]["steps"].append(again)
    step(doc, "also")["next"] = "weigh"


def saved_in_a_part(doc, files):
    """The page keeps its model before it is looked at, and another page is painted again at that moment."""
    doc["graphs"]["page"]["steps"].append({"id": "store", "kind": "tool", "stage": "pages", "label": LABEL, "next": "look_at", "settings": {
        "operation": "save_asset", "input": {"file": F("frame.model"), "name": "Page", "category": "scene_prop"}}})
    result("frame", model={"type": "string", "format": "model"})(doc, files)
    step(doc, "frame")["next"] = "store"


MAIN, PAGE = "graphs.main.steps", "graphs.page.steps"
BROKEN = {
    # 1: keys, kinds, settings, words, comparisons, files, places
    "another format": (top(format=2), "format", "reads format 3"),
    "an unknown key": (top(author="me"), "workflow.json", "no key author"),
    "a key is missing": (lambda doc, files: doc.pop("stages"), "workflow.json", "lacks stages"),
    "an unknown workshop": (top(domain="kitchen"), "domain", "motion"),
    "the text box fills nothing": (top(promptField="spoken"), "promptField", "request"),
    "an unknown kind": (lambda doc, files: step(doc, "keep").update(kind="wait"), f"{MAIN}.keep.kind", "one of agent, ask"),
    "a step with another key": (lambda doc, files: step(doc, "keep").update(note="x"), "graphs.main.steps[15]", "no key note"),
    "two steps with one id": (lambda doc, files: step(doc, "front").update(id="paint"), f"{PAGE}.paint", "another step"),
    "a step called like a word": (lambda doc, files: (step(doc, "keep").update(id="note"), step(doc, "build").update(next="note")), f"{MAIN}.note",
                                  "cannot be called"),
    "an unknown stage": (lambda doc, files: step(doc, "keep").update(stage="end"), f"{MAIN}.keep.stage", "one of pages, plan, result"),
    "a stage nobody uses": (lambda doc, files: doc["stages"].append({"id": "end", "label": LABEL}), "stages", "'end'"),
    "an unknown setting": (setting("plan", mood="calm"), f"{MAIN}.plan.settings", "no key mood here; there are answer"),
    "a limit for calculations": (setting("measure", most=20), f"{MAIN}.measure.settings", "no key most here"),
    "a setting is missing": (without("plan", "answer"), f"{MAIN}.plan.settings", "lacks answer"),
    "a setting of another type": (setting("looks", count="3"), f"{MAIN}.looks.settings.count", "a whole number"),
    "a setting out of its limits": (setting("looks", count=1), f"{MAIN}.looks.settings.count", "1 is below minimum 2"),
    "an unknown shape": (setting("looks", shape="round"), f"{MAIN}.looks.settings.shape", "square, tall, wide"),
    "an unknown tool scope": (setting("build", scope="all"), f"{MAIN}.build.settings.scope", "model_3d"),
    "an unknown operation": (setting("keep", operation="send"), f"{MAIN}.keep.settings.operation", "save_asset"),
    "another version of a kind": (lambda doc, files: doc["kinds"].update(ask=2), "kinds.ask", "has version 1, the package names 2"),
    "a kind that is not used": (lambda doc, files: doc["kinds"].update(wait=1), "kinds.wait", "no step uses it"),
    "a kind without its version": (lambda doc, files: doc["kinds"].pop("ask"), "kinds.ask", "names None"),
    "another version of a workflow": (lambda doc, files: doc["workflows"].update({"demo.voice": 3}), "workflows.demo.voice", "has version 4"),
    "an unknown comparison": (on("order", [{"when": {"value": F("order.faults"), "like": "x"}, "to": "plan"}, {"to": "agree"}]),
                              f"{MAIN}.order.next[0].when", "atLeast, atMost, given, in, is"),
    "a comparison with a value of the run": (on("order", [{"when": {"value": F("order.faults"), "is": F("input.request")}, "to": "plan"}, {"to": "agree"}]),
                                             f"{MAIN}.order.next[0].when.is", "must be a text"),
    "a comparison with null": (on("order", [{"when": {"value": F("order.faults"), "is": None}, "to": "plan"}, {"to": "agree"}]),
                               f"{MAIN}.order.next[0].when.is", "ask \"given\""),
    "an unknown word": (setting("plan", minutes=5, files={"reference": F("before.picture")}), f"{MAIN}.plan.settings.files.reference", "begins with no step"),
    "a word where it means nothing": (setting("keep", input={"file": F("item.book"), "name": "x", "category": "scene_prop"}),
                                      f"{MAIN}.keep.settings.input.file", "begins with no step and no word"),
    "a reference in a wrong form": (inner("arrange", "values", margin=F("measure..margin")), f"{MAIN}.arrange.settings.values.margin", "must be a reference"),
    "a number in a path": (inner("arrange", "files", cover=F("arrange.pages.0.picture")), f"{MAIN}.arrange.settings.files.cover", "must be a reference"),
    "a form with another key": (setting("hand", name={"from": "agree.fields.title", "or": "x"}), f"{MAIN}.hand.settings.name", "stands with from alone"),
    "a file nobody names": (file("files/unused.txt", "x"), "files/unused.txt", "no step names this file"),
    "a prompt nobody names": (file("prompts/old.md", "x"), "prompts/old.md", "no step names this file"),
    "a name without a prompt": (file("prompts/cover.md"), "graphs.cover.steps.front.settings.prompt", "there is no text 'prompts/cover.md'"),
    "a name without a file": (file("files/border.png"), f"{PAGE}.paint.settings.references.cases[1].use[1]", "there is no 'files/border.png'"),
    "a name without a script": (file("scripts/arrange.py"), f"{MAIN}.arrange.settings.script", "scripts/border.py"),
    "a file outside the folders": (file("notes/x.md", "x"), "notes/x.md", "prompts, skills, scripts, files, programs"),
    "a file name that leaves the folder": (file("files/../x", "x"), "files/../x", "is named with"),
    "a file name Windows keeps": (file("files/aux.txt", "x"), "files/aux.txt", "as Windows reserves it"),
    "two files that are one on Windows": (file("prompts/Cover.md", "x"), "prompts/cover.md", "only in capital letters"),
    "a place without a value": (file("prompts/cover.md", "{{title}} {{ink}} {{size}}"), "graphs.cover.steps.front.settings.prompt", "places without a value: size"),
    "a value without a place": (file("prompts/cover.md", "{{title}}"), "graphs.cover.steps.front.settings.prompt", "no place for ink"),
    "a place that is none": (file("prompts/cover.md", "{{title}} {{ink}} {{ ink }}"), "prompts/cover.md", "is written {{name}}"),
    "a prompt that is no text": (file("prompts/cover.md", b"\xff\xfe"), "prompts/cover.md", "UTF-8"),
    "a wrong key of an output": (lambda doc, files: doc["graphs"]["cover"].update(output={}), "graphs.cover.output", "hands on"),
    # 2: references, by step, field, type and order
    "a step that is not there": (setting("keep", input={"file": F("bake.book"), "name": "x", "category": "scene_prop"}), f"{MAIN}.keep.settings.input.file",
                                 "'bake.book' begins with no step"),
    "a step of another graph": (setting("keep", input={"file": F("paint.picture"), "name": "x", "category": "scene_prop"}), f"{MAIN}.keep.settings.input.file",
                                "begins with no step"),
    "a field that is not there": (inner("arrange", "files", cover=F("parts.cover.output.sound")), f"{MAIN}.arrange.settings.files.cover", "there is picture"),
    "a field of the form that is not there": (inner("arrange", "values", size=F("input.size")), f"{MAIN}.arrange.settings.values.size", "no 'size' there"),
    "a field of a list": (inner("arrange", "values", ids=F("order.entries.id")), f"{MAIN}.arrange.settings.values.ids", "* goes on with every entry"),
    "* on what is no list": (inner("arrange", "values", ids=F("order.*.id")), f"{MAIN}.arrange.settings.values.ids", "* needs a list"),
    "the wrong type": (setting("keep", input={"file": F("arrange.sheet"), "name": "x", "category": "scene_prop"}), f"{MAIN}.keep.settings.input.file",
                       "takes a model, this is a picture"),
    "a word that is not among the choices": (setting("keep", input={"file": F("build.book"), "name": "x", "category": "kitchen"}),
                                             f"{MAIN}.keep.settings.input.category", "scene_prop"),
    "a file where a value goes": (inner("arrange", "values", sheet=F("parts.cover.output.picture")), f"{MAIN}.arrange.settings.values.sheet", "hand it over with"),
    "a file that is filled in": (lambda doc, files: step(doc, "judge")["settings"]["instruction"]["cases"][1]["use"]["values"].update(title=F("arrange.sheet")),
                                 f"{MAIN}.judge.settings.instruction.cases[1].use.values.title", "takes no files"),
    "something that may be missing": (setting("measure", values={"weights": F("order.entries.*.weight"), "ids": F("order.entries.*.id"), "paper": F("input.paper"),
                                                                 "stand": F("before.x")}), f"{MAIN}.measure.settings.values.stand", "begins with no step"),
    "null where a file is needed": (setting("back_page", input={"title": F("agree.fields.title"), "look": F("input.paper"), "ink": F("measure.ink")}),
                                    f"{MAIN}.back_page.settings.input.look", "may be missing; ask with \"given\" first"),
    "a step that comes later": (inner("arrange", "values", score=F("judge.answer.score")), f"{MAIN}.arrange.settings.values.score", "has not run on every way"),
    "a step that only runs with another choice": (inner("arrange", "values", back=F("back_page.error")), f"{MAIN}.arrange.settings.values.back",
                                                  "has not run on every way"),
    "the picked entry after another answer": (on("look", [{"when": {"value": F("look.action"), "is": "again"}, "to": "pages"}, {"to": "pages"}]),
                                              f"{MAIN}.pages.settings.input.look", "may be missing"),
    "too many choices of the form": (many_choices, "graphs.main", "more than 64 combinations"),
    "a result that depends on itself": (both(setting("pages", each=F("sample.picked.more")), setting("sample", ask="pick", auto={"action": "approve", "picked": "cup"})),
                                        f"{MAIN}.pages", "depends on itself"),
    # 3: what never happens
    "a step nobody reaches": (on("build", "also"), f"{MAIN}.keep", "no way leads to this step"),
    "a comparison that never comes": (on("sample", [{"when": {"value": F("sample.action"), "is": "revise"}, "to": "pages", "times": 1, "then": "parts"}, {"to": "parts"}]),
                                      f"{MAIN}.sample.next[0].when.value", "never 'revise'"),
    "a number that is never reached": (on("look_at", [{"when": {"value": F("look_at.answer.score"), "atLeast": 11}, "to": "paint", "times": 1, "then": None}, {"to": None}]),
                                       f"{PAGE}.look_at.next[0].when.value", "never atLeast 11"),
    "asking whether something is there that always is": (on("measure", [{"when": GIVEN("measure.ink", False), "to": "looks"}, {"to": "looks"}]),
                                                         f"{MAIN}.measure.next[0].when.value", "is always there at this place"),
    # 4 and 5: runs that do not end
    "a circle that is not counted": (on("keep", "build"), f"{MAIN}.keep.next", "does not end: build > keep > build"),
    "a step that leads to itself": (on("arrange", "arrange"), f"{MAIN}.arrange.next", "does not end"),
    "a graph that runs itself through another": (itself_through_another, "graphs.cover", "cover > page > cover"),
    "a graph nobody runs": (lambda doc, files: doc["graphs"].update(spare=json.loads(json.dumps(doc["graphs"]["cover"]).replace('"front', '"rear'))), "graphs.spare",
                            "no step that can be reached runs this graph"),
    "times without then": (on("sample", [{"to": "pages", "times": 1}]), f"{MAIN}.sample.next[0]", "stand together"),
    "a way back that is never taken": (on("sample", [{"to": "pages", "times": 0, "then": "parts"}]), f"{MAIN}.sample.next[0].times", "1 or more"),
    "a last case with a condition": (on("order", [{"when": GIVEN("order.faults"), "to": "agree"}]), f"{MAIN}.order.next[0]", "last case has no \"when\""),
    "a case nobody comes past": (on("order", [{"to": "agree"}, {"to": "agree"}]), f"{MAIN}.order.next[0]", "only the last case"),
    "a way to nowhere": (on("order", "away"), f"{MAIN}.order.next", "a step of this graph, or null"),
    # 6: what a child graph gets
    "a child graph gets less": (lambda doc, files: step(doc, "back_page")["settings"]["input"].pop("ink"), f"{MAIN}.back_page.settings.input", "an object with ink, look, title"),
    "a child graph gets more": (lambda doc, files: step(doc, "back_page")["settings"]["input"].update(size=F("input.entries")), f"{MAIN}.back_page.settings.input",
                                "this has ink, look, size, title"),
    "a child graph gets a text of the package": (lambda doc, files: step(doc, "back_page")["settings"]["input"].update(title="Kitchen"),
                                                 f"{MAIN}.back_page.settings.input.title", "references and null only"),
    "a child graph gets a filled text": (lambda doc, files: step(doc, "back_page")["settings"]["input"].update(
        title={"fill": "prompts/voice.md", "values": {"entries": F("input.request")}}), f"{MAIN}.back_page.settings.input.title", "references and null only"),
    "a filled text is said on a way": (on("arrange", [{"to": "judge", "say": {"note": {"fill": "prompts/voice.md", "values": {"entries": F("input.request")}}}}]),
                                       f"{MAIN}.arrange.next[0].say.note", "records of the run"),
    "a list without unique keys": (lambda doc, files: step(doc, "order")["settings"]["result"]["properties"]["entries"].pop("unique"),
                                   f"{MAIN}.pages.settings.each", "needs a list with unique: 'id'"),
    "another key": (setting("pages", key="name"), f"{MAIN}.pages.settings.each", "unique: 'name'"),
    "failures nobody reads": (lambda doc, files: (step(doc, "arrange")["settings"]["values"].pop("failed"), step(doc, "sample")["settings"].update(
        show={"items": F("order.entries"), "key": "id", "label": "name"})), f"{MAIN}.pages.settings", "or nobody learns of a failure"),
    "never asked, though it always waits": (lambda doc, files: (step(doc, "front").update(next="ask_first"), doc["graphs"]["cover"]["steps"].append(
        {"id": "ask_first", "kind": "person", "stage": "pages", "label": LABEL, "next": None, "settings": {"ask": "confirm", "stop": "always", "title": LABEL}})),
                                            f"{MAIN}.parts.settings", "'ask_first' below it waits for a person"),
    "a delivery in a child graph": (lambda doc, files: step(doc, "front").update(kind="deliver", settings={"name": "x", "target": "files", "files": [
        {"name": "x.json", "data": 1}]}), "graphs.cover.steps.front.kind", "stands only in \"main\""),
    # 7: scripts, skills, programs, texts
    "an import that is not allowed": (script("import requests"), "scripts/order.py", "line 1: requests cannot be imported"),
    "Blender in a Python script": (script("import bpy"), "scripts/order.py", "that runs in python"),
    "a relative import": (script("from . import shared"), "scripts/order.py", "cannot be imported"),
    "a guarded import that is not named": (script("import socket"), "scripts/order.py", "line 1: socket can reach the network"),
    "a guarded module nobody uses": (top(modules=["subprocess", "socket"]), "modules", "no script imports socket"),
    "an unknown guarded module": (top(modules=["subprocess", "requests"]), "modules", "asyncio"),
    "eval": (script("x = eval('1')"), "scripts/order.py", "line 1: eval runs a text"),
    "exec in a script that is imported": (file("scripts/shared.py", "def remark(key, note):\n    exec(note)\n"), "scripts/shared.py", "line 2: exec"),
    "a script that is no Python": (script("def broken(:"), "scripts/order.py", "line 1: "),
    "a script without its function": (file("scripts/order.py", "import shared\n"), "scripts/order.py", "def run(values, files, out)"),
    "a script called like a module": (both(file("scripts/json.py", "x = 1\n")), "scripts/json.py", "a module of this name exists already"),
    "a skill without SKILL.md": (file("skills/plain-pages/SKILL.md"), "skills/plain-pages", "a folder with a SKILL.md"),
    "a skill that is not there": (setting("build", skills=[{"file": "skills/other"}]), f"{MAIN}.build.settings.skills[0]", "there are skills/plain-pages"),
    "a chapter that is not there": (setting("plan", skills=[{"file": "skills/plain-pages/paper.md"}]), f"{MAIN}.plan.settings.skills[0]", "margins.md"),
    "a program without one platform": (file("programs/press/windows-x64/press.exe"), "programs/press", "nothing for windows-x64"),
    "a program for a platform that is not named": (file("programs/press/macos-arm64/press", "x"), "programs/press/macos-arm64/press", "for one of the \"platforms\""),
    "platforms without programs": (both(*(file(f"programs/press/{path}") for path in ("windows-x64/press.exe", "linux-x64/press")), lambda doc, files:
                                        step(doc, "arrange")["settings"]["files"].pop("press")), "platforms", "stands only in a package that has programs/"),
    "a label in one language": (lambda doc, files: step(doc, "keep")["label"].pop("en"), f"{MAIN}.keep.label", "at least en, zh-CN"),
    "a label in a language the app lacks": (lambda doc, files: step(doc, "keep")["label"].update(la="Liber"), f"{MAIN}.keep.label", "no language la"),
    "a title that is written once": (setting("back_page", title={"cases": [{"when": GIVEN("input.stand"), "use": "Back"}, {"use": F("agree.fields.title")}]}),
                                     f"{MAIN}.back_page.settings.title.cases[0].use", "needs en, zh-CN"),
    "a choice without a name": (lambda doc, files: doc["input"]["binding"].pop("names"), "input.binding.names", "every choice needs a name"),
    "a type that is too large": (setting("arrange", result={"type": "object", "properties": {f"f{n}": {"type": "string"} for n in range(t.MOST_PARTS)}}),
                                 f"{MAIN}.arrange.settings.result", f"at most {t.MOST_PARTS} can be compared"),
    # what else a kind demands
    "an ending without a reason": (lambda doc, files: step(doc, "agree")["next"][0].pop("why"), f"{MAIN}.agree.next[0]", "\"why\" has to say"),
    "a reason where nothing ends": (lambda doc, files: step(doc, "accept")["next"][2].update(why=LABEL), f"{MAIN}.accept.next[2]", "stands only where"),
    "a reason in a child graph": (lambda doc, files: step(doc, "look_at")["next"][0].update(why=LABEL), f"{PAGE}.look_at.next[0]", "stands only where"),
    "an answer with a file": (result("plan", picture={"type": "string", "format": "picture"}), f"{MAIN}.plan.settings.answer", "holds no files"),
    "an agent that makes nothing": (setting("build", makes={"type": "object", "properties": {"report": {"type": "string"}}}), f"{MAIN}.build.settings.makes", "at least one file or asset"),
    "no answer without a person": (without("accept", "auto"), f"{MAIN}.accept.settings.auto", "when nobody is asked"),
    "an answer without a person where one is always asked": (setting("agree", auto={"action": "approve"}), f"{MAIN}.agree.settings.auto", "\"stop\" is \"always\""),
    "an automatic pick without an entry": (lambda doc, files: step(doc, "look")["settings"]["auto"].pop("picked"), f"{MAIN}.look.settings.auto.picked", "needs it"),
    "an automatic answer without its fields": (lambda doc, files: step(doc, "accept")["settings"]["auto"].pop("fields"), f"{MAIN}.accept.settings.auto.fields", "needs it"),
    "a list that is not shown": (without("look", "show"), f"{MAIN}.look.settings.show", "asks to pick shows the entries"),
    "a card with a picture that is none": (lambda doc, files: step(doc, "accept")["settings"]["show"].update(picture="name"), f"{MAIN}.accept.settings.show.picture", "takes a picture"),
    "a package file is shown": (lambda doc, files: step(doc, "accept")["settings"]["show"].update(whole=[{"file": "files/border.png"}]),
                                f"{MAIN}.accept.settings.show.whole[0]", "not shown to a person"),
    "a graph and a workflow at once": (lambda doc, files: step(doc, "parts")["settings"]["parts"]["voice"].update(graph="cover"), f"{MAIN}.parts.settings.parts.voice",
                                       "either graph or workflow"),
    "parts beside a graph": (setting("parts", graph="cover"), f"{MAIN}.parts.settings", "graph cannot stand beside them"),
    "first without a list": (setting("back_page", first="sample"), f"{MAIN}.back_page.settings.first", "belongs to a list"),
    "first names no question": (setting("pages", first="order"), f"{MAIN}.pages.settings.first", "asks a person; there are accept, agree, look, sample"),
    "one file name for all": (lambda doc, files: step(doc, "hand")["settings"]["files"][5].update(name="page.png"), f"{MAIN}.hand.settings.files[5].name", "a name of its own"),
    "one file name twice": (lambda doc, files: step(doc, "hand")["settings"]["files"][1].update(name="Sheet.png"), f"{MAIN}.hand.settings.files[1].name", "there already"),
    "a file name with a folder": (lambda doc, files: step(doc, "hand")["settings"]["files"][1].update(name="../table.json"), f"{MAIN}.hand.settings.files[1].name", "without a folder"),
    "neither a file nor data": (lambda doc, files: step(doc, "hand")["settings"]["files"][1].pop("data"), f"{MAIN}.hand.settings.files[1]", "either \"file\""),
    "lists that cannot become one": (on("accept", [{"to": "hand", "say": {"items": {"join": [F("accept.rejected"), F("order.entries")], "by": "key"}}}]),
                                     f"{MAIN}.accept.next[0].say.items.join[1]", "only texts beside it"),
    "cases of different types": (lambda doc, files: step(doc, "hand")["settings"]["files"][4]["each"]["cases"][1].update(use=[{"name": "x"}]),
                                 f"{MAIN}.hand.settings.files[4].each.cases", "different types"),
    "a default of another type": (in_input("entries", default="two"), "input.entries.default", "a whole number"),
    "a default that names a file": (in_input("references", default=[{"type": "picture", "path": "/etc/x"}]), "input.references.default", "cannot be known beforehand"),
    "a field that is an object": (in_input("spoken", type="object", properties={}), "input.spoken", "a person fills in"),
    "a box for a number": (in_input("entries", box="text"), "input.entries.box", "\"text\" for a text"),
    "a mark of another kind than the workshop has": (top(domain="motion"), "input.stand.box", "\"mark\" for a motion of the library"),
    "a mark where no entry of the library is marked": (top(domain="vfx"), "input.stand.box", "must be \"text\""),
    "two fields for what is marked": (lambda doc, files: doc["input"].update(other=doc["input"]["stand"]), "input", "only one field gets what is marked"),
    "a question for what is marked": (inner("agree", "fields", old={"type": "string", "format": "model-asset", "box": "mark", "label": LABEL}),
                                      f"{MAIN}.agree.settings.fields.old.box", "must be \"text\""),
    "a named type that contains itself": (lambda doc, files: doc["types"]["entry"]["properties"].update(more={"type": "entry"}), "types.entry.properties.more", "contains itself"),
    "a named type with more": (lambda doc, files: step(doc, "plan")["settings"]["answer"]["properties"].update(one={"type": "entry", "maxLength": 3}),
                               f"{MAIN}.plan.settings.answer.properties.one", "stands alone"),
    "choices from what is no list": (result("judge", best={"type": "string", "enum": F("arrange.table.pages")}), f"{MAIN}.judge.settings.answer", "must be a list of texts"),
    "an outcome that reads what was said": (lambda doc, files: doc["outcome"].update(reasons=F("back.items.*.note")), "outcome.reasons", "begins with no step"),
    "an outcome that asks a step that may not have run": (lambda doc, files: doc["outcome"].update(passed={"value": F("accept.by"), "is": "person"}), "outcome.passed.value",
                                                          "has not run on every way"),
    "an outcome without an asset": (lambda doc, files: doc["outcome"].update(asset=F("build.book")), "outcome.asset", "an asset of the library or null"),
    # 8: nothing is done again once something was exported
    "a way back behind an export": (on("also", [{"when": GIVEN("input.paper"), "to": "arrange", "times": 1, "then": "hand"}, {"to": "hand"}]),
                                    f"{MAIN}.also.next[0]", "leads back to a step that has run, but by then keep has exported something"),
    "an export that comes round again": (on("keep", [{"when": GIVEN("input.paper"), "to": "keep", "times": 1, "then": "also"}, {"to": "also"}]),
                                         f"{MAIN}.keep.next[0]", "by then keep has exported something"),
    "a circle further behind an export": (on("also", [{"when": GIVEN("input.paper"), "to": "also", "times": 1, "then": "hand"}, {"to": "hand"}]),
                                          f"{MAIN}.also.next[0]", "by then keep has exported something"),
    "a calculation behind an export": (measured_behind_an_export, f"{MAIN}.weigh", "nothing is worked out on our server any more once keep has exported"),
    "a part that exports beside one that is made again": (saved_in_a_part, f"{PAGE}.look_at.next[0]", "by then pages has exported something"),
    # 9: the cloud
    "free words from our server": (result("measure", advice={"type": "string"}), f"{MAIN}.measure.settings.result", "no free text"),
    "a file from our server": (result("measure", plan={"type": "string", "format": "file"}), f"{MAIN}.measure.settings.result", "holds no files"),
    "a choice that was not sent": (result("measure", first={"type": "string", "enum": F("order.entries.*.name")}), f"{MAIN}.measure.settings.result", "among the values that are sent"),
    "only a few different inputs": (both(setting("measure", values={"binding": F("input.binding"), "spoken": F("input.spoken"), "again": F("input.spoken")}), lambda doc, files:
                                         step(doc, "measure")["settings"]["result"]["properties"].update(first={"type": "string", "enum": ["a"]})),
                                    f"{MAIN}.measure.settings.values", "only 4 different inputs"),
    "a picture before our server": (both(on("agree", "looks"), on("looks", "measure"), on("measure", "look"), without("look", "auto"), setting("look", stop="always"), setting(
        "looks", prompt={"fill": "prompts/look.md", "values": {"title": "x", "ink": "x", "change": "x"}})), f"{MAIN}.looks", "before it only ask, person, script may stand"),
    "no step on our server": (lambda doc, files: (doc["kinds"].pop("cloud"), step(doc, "measure").update(kind="script", settings={
        "script": {"file": "scripts/order.py"}, "in": "python", "result": step(doc, "measure")["settings"]["result"]})), "graphs.main", "worked out on our server"),
}


def test_a_broken_package_is_refused_with_its_place(subtests):
    for name, (change, place, text) in BROKEN.items():
        with subtests.test(name):
            found = faults(change)
            assert any(fault.place == place and text in fault.text for fault in found), "\n".join(map(str, found)) or "accepted"


def test_a_way_back_behind_an_export_is_said_once():
    """Every step between the two would run again because of it. Only the way itself has to be changed."""
    change, place, _ = BROKEN["a way back behind an export"]
    assert [fault.place for fault in faults(change)] == [place]


# ---------------------------------------------------------------- one thing written wrong: where, what, and what the place is told

def put(doc, path, value):
    """Steps and stages are found by their id, entries of other lists by their number."""
    *way, last = path.split("/")
    here = doc
    for name in way:
        if isinstance(here, list):
            here = next((one for one in here if isinstance(one, dict) and one.get("id") == name), None) or here[int(name)]
        else:
            here = here[name]
    here[int(last) if isinstance(here, list) else last] = value


TEXT, PLAN, PLAN_AT = {"type": "string"}, "graphs/main/steps/plan/settings", f"{MAIN}.plan.settings"
ANSWER, ANSWER_AT = f"{PLAN}/answer/properties/title", f"{PLAN_AT}.answer.properties.title"
ORDER, ORDER_AT = "graphs/main/steps/order/settings/values", f"{MAIN}.order.settings.values"
WAY, WAY_AT = "graphs/main/steps/order/next/0", f"{MAIN}.order.next[0]"
NOTES = {"type": "array", "maxItems": 2, "unique": "key", "items": {"type": "object", "properties": {"key": TEXT, "note": TEXT, "more": TEXT}}}
MISWRITTEN = [
    # types
    ("types", [], "types", "name of a type -> type"),
    ("types/string", TEXT, "types.string", "a type is named with"),
    (ANSWER, "string", ANSWER_AT, "an object with the key 'type'"),
    (ANSWER, {"type": "text"}, f"{ANSWER_AT}.type", "one of array, boolean, entry, integer, number, object, remark, string"),
    (ANSWER, {"type": ["string", "integer"]}, f"{ANSWER_AT}.type", "a list of one of them and 'null'"),
    (ANSWER, {"type": "string", "maximum": 3}, ANSWER_AT, "string takes no maximum"),
    (ANSWER, {"type": "string", "minLength": 9, "maxLength": 3}, ANSWER_AT, "minLength is above maxLength"),
    (ANSWER, {"type": "string", "maxLength": -1}, f"{ANSWER_AT}.maxLength", "a whole number of 0 or more"),
    (ANSWER, {"type": "number", "minimum": "1"}, f"{ANSWER_AT}.minimum", "must be a number"),
    (ANSWER, {"type": "string", "format": "email"}, f"{ANSWER_AT}.format", "one of color, effect"),
    (ANSWER, {"type": "string", "format": "file", "maxLength": 9}, ANSWER_AT, "has no enum and no length"),
    (ANSWER, {"type": "string", "enum": {"of": "x"}}, f"{ANSWER_AT}.enum", "a list of values, or for a text"),
    (ANSWER, {"type": "string", "enum": ["a", "a"]}, f"{ANSWER_AT}.enum", "different values of the type string"),
    (ANSWER, {"type": "integer", "enum": [1, "a"]}, f"{ANSWER_AT}.enum", "different values of the type integer"),
    (ANSWER, {"type": "object"}, f"{ANSWER_AT}.properties", "name of a field -> type"),
    (ANSWER, {"type": "object", "properties": {"a b": TEXT}}, f"{ANSWER_AT}.properties.a b", "a field is named with"),
    (ANSWER, {"type": "array", "items": TEXT, "unique": "id"}, f"{ANSWER_AT}.unique", "always a text"),
    (f"{PLAN}/answer", TEXT, f"{PLAN_AT}.answer", "an object with \"properties\""),
    # the form and what a person is asked
    ("input", {}, "input", "name of a field -> type"),
    ("input/a b", {**TEXT, "label": LABEL}, "input.a b", "a field is named with"),
    ("input/more", "string", "input.more", "a type with a label"),
    ("input/expectedCredits", {"type": "integer", "label": LABEL}, "input.expectedCredits", "taken by the app"),
    ("input/input", {**TEXT, "label": LABEL}, "input.input", "taken by the app"),
    ("input/more", {"type": "string", "enum": F("plan.answer.title"), "label": LABEL}, "input.more", "write them down"),
    ("input/binding/names", {"folded": LABEL}, "input.binding.names", "exactly the choices of \"enum\": folded, ring"),
    ("input/entries/label/en", "", "input.entries.label.en", "must be a text"),
    ("graphs/main/steps/accept/settings/show/warning", "output.*", f"{MAIN}.accept.settings.show.warning", "names a field of the entries"),
    ("graphs/main/steps/accept/settings/auto/picked", "1", f"{MAIN}.accept.settings.auto.picked", "nothing asks for it"),
    # stages, graphs, steps, ways
    ("kinds", [], "kinds", "name -> version"),
    ("stages/result/id", "plan", "stages[2].id", "is there already"),
    ("stages/result/id", "The End", "stages[2].id", "a name in small letters"),
    ("graphs", {"other": {}}, "graphs", "an object with \"main\""),
    ("graphs/cover/steps", {}, "graphs.cover.steps", "a list of steps"),
    ("graphs/cover/steps/0", "front", "graphs.cover.steps[0]", "an object with id, kind"),
    ("graphs/main/steps/plan/next", [], f"{MAIN}.plan.next", "or a list of cases"),
    (f"{WAY}/say", {"text": "x"}, f"{WAY_AT}.say", "\"note\" (a text)"),
    (f"{WAY}/say", {"note": {"file": "files/border.png"}}, f"{WAY_AT}.say.note", "named where it is used"),
    ("outcome/values", {"from": "hand"}, "outcome.values", "for the places in \"summary\""),
    # settings
    ("graphs/main/steps/hand/settings/files", {}, f"{MAIN}.hand.settings.files", "a list of objects with"),
    ("graphs/main/steps/parts/settings/parts", [], f"{MAIN}.parts.settings.parts", "name -> an object with"),
    (f"{PLAN}/skills", [], f"{PLAN_AT}.skills", "a list, or be left out"),
    ("graphs/main/steps/pages/settings/key", None, f"{MAIN}.pages.settings.key", "must be a text, it is null"),
    ("graphs/main/steps/back_page/settings", {"graph": "cover", "input": {}, "failed": "stop"}, f"{MAIN}.back_page.settings.title", "is missing"),
    ("graphs/main/steps/back_page/settings/key", "id", f"{MAIN}.back_page.settings.key", "belongs to \"each\""),
    # values
    (f"{ORDER}/a b", 1, f"{ORDER_AT}.a b", "a field is named with"),
    (f"{ORDER}/paper", {"join": [["a", 1], F("back.items")], "by": "key"}, f"{ORDER_AT}.paper.join[0]", "have to be of one type"),
    (f"{ORDER}/paper", {"cases": [{"use": 1}]}, f"{ORDER_AT}.paper.cases", "a list of two cases or more"),
    (f"{ORDER}/paper", {"cases": [{"use": 1}, {"use": 2}]}, f"{ORDER_AT}.paper.cases[0]", "\"when\" and \"use\""),
    (f"{ORDER}/paper", {"cases": [{"when": GIVEN("input.paper"), "use": 1}, {"when": GIVEN("input.paper"), "use": 2}]}, f"{ORDER_AT}.paper.cases[1]", "only \"use\""),
    (f"{ORDER}/paper", {"join": [F("back.items")], "by": "key"}, f"{ORDER_AT}.paper", "two lists or more"),
    (f"{ORDER}/paper", {"join": [F("back.items"), F("plan.answer.notes")], "by": "key"}, f"{ORDER_AT}.paper.join[1]", "the same fields"),
    (f"{ORDER}/paper", {"cases": [{"when": {"value": F("input.references"), "is": "x"}, "use": 1}, {"use": 2}]}, f"{ORDER_AT}.paper.cases[0].when.value", "cannot be compared"),
    (f"{ORDER}/paper", {"cases": [{"when": {"value": F("input.request"), "atLeast": 1}, "use": 1}, {"use": 2}]}, f"{ORDER_AT}.paper.cases[0].when.value", "atLeast: takes a number"),
    (f"{PLAN}/instruction", {"fill": "prompts/plan.md", "values": []}, f"{PLAN_AT}.instruction", "{<place>: <value>}"),
    (f"{PLAN}/files/chart", {"file": 7}, f"{PLAN_AT}.files.chart.file", "the path of a file or a folder"),
]


def test_what_is_written_wrong_is_told_with_its_place(subtests):
    assert not [fault for fault in faults(lambda doc, files: put(doc, f"{PLAN}/answer/properties/notes", NOTES))]
    for path, value, place, text in MISWRITTEN:
        def change(doc, files):
            step(doc, "plan")["settings"]["answer"]["properties"]["notes"] = NOTES
            put(doc, path, value)

        with subtests.test(place=place, text=text):
            found = faults(change)
            assert any(fault.place == place and text in fault.text for fault in found), "\n".join(map(str, found)) or "accepted"


def rounds(times):
    """Four ways back, each over a good part of the graph, taken as often as said."""
    return lambda doc, files: [step(doc, name).update(next=[{"when": GIVEN("input.stand"), "to": "keep", "times": times, "then": "hand"}, {"to": "also"}])
                               for name in ("also", "build")]


@pytest.mark.parametrize("change, place, text", [
    (rounds(2000), "graphs.main", f"the app ends a run that takes more than {reader.MOST_STEPS}"),
    (file("files/" + "x" * reader.MOST_PATH + ".txt", "x"), "files/" + "x" * reader.MOST_PATH + ".txt", "Windows limits the length"),
    (lambda doc, files: doc["graphs"]["cover"]["steps"].append({**step(doc, "front"), "id": "f" * 41}), f"graphs.cover.steps.{'f' * 41}", "at most 40 characters"),
    (setting("arrange", values={"n": 2**53}), "workflow.json", "whole numbers are exact up to"),
])
def test_what_windows_the_page_or_the_base_cannot_take_is_told_with_the_reason(change, place, text):
    found = faults(change)
    assert any(fault.place == place and text in fault.text for fault in found), "\n".join(map(str, found))


def test_a_package_may_be_as_large_as_the_work_needs():
    def large(doc, files):
        files.update({f"skills/plain-pages/more{n}.md": b"x" for n in range(2100)})
        files["prompts/plan.md"] += b"x" * 1_100_000
        step(doc, "arrange")["settings"]["values"]["text"] = {"cases": [
            *({"when": {"any": [GIVEN(f"input.more{n}"), GIVEN(f"input.more{n + 100}")]}, "use": "x" * 1000} for n in range(100)), {"use": "x" * 100_000}]}
        doc["graphs"].update({f"cover{n}": json.loads(json.dumps(doc["graphs"]["cover"]).replace('"front', f'"front{n}')) for n in range(60)})
        step(doc, "parts")["settings"]["parts"].update({f"cover{n}": {**step(doc, "parts")["settings"]["parts"]["cover"], "graph": f"cover{n}"} for n in range(60)})
        doc["input"].update({f"more{n}": {"type": ["string", "null"], "label": LABEL} for n in range(200)})

    assert [str(one) for one in faults(large)] == []


# ---------------------------------------------------------------- the ways round the rules that an earlier reader let through

def advice(doc):
    step(doc, "measure")["settings"]["result"]["properties"]["advice"] = {"type": "string"}


def words_for_an_agent_through_a_child_graph(doc, files):
    advice(doc)
    doc["graphs"]["cover"]["input"]["advice"] = {"type": "string"}
    step(doc, "back_page")["settings"]["input"]["advice"] = F("measure.advice")
    step(doc, "parts")["settings"]["parts"]["cover"]["input"]["advice"] = F("measure.advice")
    work = {**json.loads(json.dumps(step(doc, "build"))), "id": "work", "next": "front"}
    work["settings"].update(instruction=F("input.advice"), files={}, skills=[{"file": "skills/plain-pages"}])
    doc["graphs"]["cover"]["steps"].append(work)
    doc["graphs"]["cover"]["entry"] = "work"


def words_for_an_agent_by_say(doc, files):
    advice(doc)
    step(doc, "keep")["next"] = [{"to": "also", "say": {"note": F("measure.advice")}}]
    step(doc, "accept")["next"][1]["say"] = {"note": F("measure.advice")}


def words_for_an_agent_by_an_automatic_answer(doc, files):
    advice(doc)
    step(doc, "accept")["settings"]["auto"]["rejected"] = [{"key": "cup", "note": F("measure.advice")}]


def then_leads_back(doc, files):
    step(doc, "accept")["next"][0]["then"] = "arrange"


def then_leads_back_by_a_detour(doc, files):
    step(doc, "sample")["next"][0]["then"] = "pages"


def a_graph_that_runs_itself(doc, files):
    more = json.loads(json.dumps(step(doc, "back_page")))
    more.update(id="more", next="front")
    more["settings"]["input"] = {name: F(f"input.{name}") for name in ("title", "look", "ink")}
    doc["graphs"]["cover"]["steps"].append(more)
    doc["graphs"]["cover"]["entry"] = "more"


def an_endless_list(doc, files):
    entries = step(doc, "order")["settings"]["result"]["properties"]["entries"]
    entries.pop("maxItems"), entries.pop("unique")  # as long as it likes, and nobody could tell its entries apart


def only_asked_whether_it_is_there(doc, files):
    """Every field of the answer is replaced by a value of the package, and one step still asks for the answer."""
    ink = {"cases": [{"when": GIVEN("measure"), "use": "#101010"}, {"use": "#101010"}]}
    look = step(doc, "looks")["settings"]
    look["prompt"]["values"]["ink"] = ink
    for name in ("pages", "back_page"):
        step(doc, name)["settings"]["input"]["ink"] = F("order.paper")
    step(doc, "pages")["settings"]["input"]["lead"] = F("order.paper")
    step(doc, "parts")["settings"]["parts"]["cover"]["input"]["ink"] = F("order.paper")
    step(doc, "arrange")["settings"]["values"].update(margin=0.1, grid="one")


ATTACKS = {
    words_for_an_agent_through_a_child_graph: (f"{MAIN}.measure.settings.result", "no free text"),
    words_for_an_agent_by_say: (f"{MAIN}.measure.settings.result", "no free text"),
    words_for_an_agent_by_an_automatic_answer: (f"{MAIN}.measure.settings.result", "no free text"),
    then_leads_back: (f"{MAIN}", "this circle does not end"),
    then_leads_back_by_a_detour: (f"{MAIN}", "this circle does not end"),
    a_graph_that_runs_itself: ("graphs.cover", "runs itself: cover > cover"),
    an_endless_list: (f"{MAIN}.pages.settings.each", "unique"),
    only_asked_whether_it_is_there: (f"{MAIN}.hand", "without a step that uses a field of a cloud answer"),
}


def test_the_attacks_on_the_first_reader_are_refused(subtests):
    for attack, (place, text) in ATTACKS.items():
        with subtests.test(attack.__name__):
            found = faults(attack)
            assert any(fault.place.startswith(place) and text in fault.text for fault in found), "\n".join(map(str, found)) or "accepted"


# ---------------------------------------------------------------- names mean nothing

def renamed(doc, files):
    """Every id, label, file and name the author may choose, called something else."""
    doc, ids = json.loads(json.dumps(doc)), {}
    for graph in doc["graphs"].values():
        ids.update({one["id"]: f"s{len(ids) + n}" for n, one in enumerate(graph["steps"])})
    graphs = {name: name if name == "main" else f"g{n}" for n, name in enumerate(doc["graphs"])}
    stages = {stage["id"]: f"part{n}" for n, stage in enumerate(doc["stages"])}
    paths = {path: f"{path.split('/')[0]}/t{n}.md" for n, path in enumerate(files) if path.startswith("prompts/")}

    def change(value, key=""):
        if isinstance(value, dict):
            if set(value) == {"zh-CN", "en"}:
                return {locale: "wait for the cloud, then deliver" + "".join(re.findall(r"\{\{\w+\}\}", text)) for locale, text in value.items()}
            return {name: change(one, name) for name, one in value.items()}
        if isinstance(value, list):
            return [change(one, key) for one in value]
        if key == "from":
            head, dot, rest = value.partition(".")
            return ids.get(head, head) + dot + rest
        table = {"to": ids, "then": ids, "next": ids, "entry": ids, "id": ids, "first": ids, "graph": graphs, "stage": stages, "fill": paths}.get(key, {})
        return table.get(value, value) if isinstance(value, str) else value

    outcome = doc["outcome"]
    doc["graphs"] = {graphs[name]: change(graph) for name, graph in doc["graphs"].items()}
    doc.update(stages=[{"id": stages[one["id"]], "label": change(one["label"])} for one in doc["stages"]], input=change(doc["input"]), outcome=change(outcome))
    return doc, {paths.get(path, path): content for path, content in files.items()}, ids, graphs


def shape(package, ids=None, graphs=None):
    """What the reader made of a package, with its ids put back."""
    old, old_graph = {new: name for name, new in (ids or {}).items()}, {new: name for name, new in (graphs or {}).items()}
    public = front.front(package)
    found = {old_graph.get(name, name): [(old.get(one["id"], one["id"]), one["kind"], [old.get(there, there) for there in one["leads"]], one["stop"], one["reads"],
                                          [old_graph.get(child, child) for child in one["runs"]]) for one in graph["steps"]] for name, graph in public["graphs"].items()}
    return found, public["needs"], [old.get(name, name) for name in public["cloud"]["first"]]


def test_other_names_and_labels_change_nothing():
    doc, files = fx.sample()
    changed, moved, ids, graphs = renamed(doc, files)
    again = reader.read(fx.packed(changed, moved), product=fx.PRODUCT)
    assert "plan.answer" not in json.dumps(changed)
    assert shape(again, ids, graphs) == shape(fx.read_sample())
    # And a mistake stays the same mistake.
    step(changed, ids["accept"])["next"][0]["then"] = ids["arrange"]
    with pytest.raises(t.Refused) as refused:
        reader.read(fx.packed(changed, moved), product=fx.PRODUCT)
    assert [fault.text.partition(":")[0] for fault in refused.value.faults] == [fault.text.partition(":")[0] for fault in faults(then_leads_back)]


# ---------------------------------------------------------------- what is no package at all

def test_a_file_that_is_no_package(subtests):
    for content, text in ((None, "is missing"), (b"", "Expecting value"), (b"\xff{}", "utf-8"), (b"[]", "must be an object"), (b'{"format": 3, "format": 3}', "stands twice"),
                          (b'{"format": NaN}', "NaN is no number"), (b'{"format": 1e400}', "too large"), (b'{"format": ' + b"9" * 5000 + b"}", "too large"),
                          (b'{"x": ' + b"[" * 100_000 + b"]" * 100_000 + b"}", "nested")):
        with subtests.test(content and content[:30]):
            with pytest.raises(t.Refused) as refused:
                reader.read({"workflow.json": content} if content is not None else {})
            assert refused.value.faults[0].place == "workflow.json" and text in str(refused.value)


def test_values_of_every_other_type_never_break_the_reader():
    """Whatever JSON stands anywhere, the answer is a list of mistakes."""
    doc, files = fx.sample()
    dice = random.Random(3)
    places = []

    def collect(value, path):
        places.append(path)
        for key, one in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
            collect(one, (*path, key))

    collect(doc, ())
    accepted = 0
    for path in dice.sample(places[1:], 400):
        copy = json.loads(json.dumps(doc))
        inside = copy
        for key in path[:-1]:
            inside = inside[key]
        inside[path[-1]] = dice.choice([None, 0, -1.5, True, "", "x", "plan", [], [[]], [None], {}, {"from": "plan"}, {"from": 3}, {"type": ["null"]}, {"x": {"x": []}}])
        try:
            reader.read(fx.packed(copy, files), product=fx.PRODUCT)
            accepted += 1
        except t.Refused as refused:
            assert all(fault.place and fault.text for fault in refused.faults)
    assert accepted < 60


# ---------------------------------------------------------------- the largest packages end quickly

def a_long_chain(doc, files):
    """As many steps, ways and conditions as fit, every step asking about results far away."""
    steps = [step(doc, "keep")]
    for n in range(170):
        ways = [{"when": {"any": [{"all": [GIVEN(f"c{n - m}" if n >= m else "plan"), GIVEN("input.stand"), GIVEN("back.note")]} for m in range(1, 4)]}, "to": f"c{n + 1}"},
                {"to": f"c{n + 1}"}]
        steps.append({"id": f"c{n}", "kind": "script", "stage": "result", "label": LABEL, "next": ways, "settings": {
            "script": {"file": "scripts/order.py"}, "in": "python", "result": {"type": "object", "properties": {"x": {"type": "string"}}}}})
    steps[-1]["next"] = "also"
    steps[0]["next"] = "c0"
    main = doc["graphs"]["main"]["steps"]
    main[main.index(steps[0]) + 1:main.index(steps[0]) + 1] = steps[1:]


def many_worlds(doc, files):
    """Six choices that are all asked about at every step of a chain."""
    a_long_chain(doc, files)
    names = [f"extra{n}" for n in range(5)]
    doc["input"].update({name: {"type": "boolean", "label": LABEL} for name in names})
    for n in range(169):
        step(doc, f"c{n}")["next"][0]["when"] = {"all": [{"value": F(f"input.{names[m % 5]}"), "is": bool(n >> m & 1)} for m in range(5)]}


def nested_conditions(doc, files):
    deep = GIVEN("order.faults")
    for n in range(16):
        deep = {"all": [deep, GIVEN("input.stand")]} if n % 2 else {"any": [deep, GIVEN("input.paper")]}
    step(doc, "order")["next"][0]["when"] = deep


def nested_types(doc, files):
    """Every type holds the next one twice: 2 to the power of 15 parts."""
    doc["types"].update({f"t{n}": {"type": "object", "properties": {"a": {"type": f"t{n + 1}"}, "b": {"type": f"t{n + 1}"}}} for n in range(15)})
    doc["types"]["t15"] = {"type": "string"}


def nested_scripts(doc, files):
    files["scripts/order.py"] = ("x = " + "(" * 50_000 + "1" + ")" * 50_000).encode()


def a_large_script(doc, files):
    files["scripts/order.py"] = b"x = [1, 2, 3]\n" * 70_000 + b"def run(values, files, out): pass\n"


@pytest.mark.parametrize("change", [a_long_chain, many_worlds, nested_conditions, nested_types, nested_scripts, a_large_script], ids=lambda one: one.__name__)
def test_a_hostile_package_is_read_quickly(change):
    before = time.process_time()
    faults(change)
    assert time.process_time() - before < 15
