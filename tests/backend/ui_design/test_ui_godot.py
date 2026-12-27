"""Interfaces as scenes of Godot: the tree, names and values of the document in the engine's own controls and containers, what
is different is said, and a project keeps what it knows of them when they are sent again. The last test needs
ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor."""

import base64
import csv
import io
import json
import os
import posixpath
import re
import subprocess
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import ui_vector
from core_daemon.api import create_app
from core_daemon.store import Store
from core_daemon.ui_design import engines, look
from core_daemon.ui_design.engines import abilities
from core_daemon.ui_design.tree import expand, parents, walk
from places import HELPERS
from ui_documents import ALL, box, document, many_colors, text

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
CONTROLS = {"button": {"Button"}, "toggle": {"Button"}, "slider": {"HSlider", "VSlider"}, "progress": {"ProgressBar"}, "input": {"LineEdit"}}
CONTAINERS = {"row": {"HBoxContainer", "HFlowContainer"}, "column": {"VBoxContainer"}, "grid": {"GridContainer"}}
SMALL = {"plain": {"size": 16, "weight": 400}}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


def project(store, name):
    """A document of the tests or a shipped example, as a project of the library."""
    return ui_vector.save_document(store, ALL[name]()) if name in ALL else ui_vector.open_example(store, name)["document"]


def one_screen(children, **k):
    return document("Small", [{"id": "small", "name": "Small", "x": 0, "y": 0, "width": 400, "height": 300, "root": box("root", "column", children, height="fill", ink="#FFFFFF")}],
                    textStyles=SMALL, **k)


def package(store, doc, **more) -> tuple[dict[str, bytes], dict]:
    """The files of a package, its own ones by their paths below its folder, and what it says of itself."""
    made = ui_vector.export_ui(store, fmt="godot", project_id=doc["projectId"], **more)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(made["contentBase64"]))) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    folder = next(name for name in contents if name.endswith("/interface.json")).removesuffix("interface.json")
    contents = {name.removeprefix(folder): content for name, content in contents.items()}
    told = json.loads(contents["interface.json"])
    assert told["notes"] == made["notes"]
    return contents, told


def scene(contents, place) -> dict[str, dict]:
    """The nodes of a scene by their paths, in their order, with those of the scenes that are used in it."""
    written = contents[place].decode()
    refs = {name: posixpath.normpath(posixpath.join(posixpath.dirname(place), path)) for path, name in re.findall(r'^\[ext_resource .*?path="([^"]+)" id="([^"]+)"', written, re.M)}
    nodes: dict[str, dict] = {}
    for head, body in re.findall(r"^\[node ([^\n]*)\]\n(.*?)(?=^\[|\Z)", written, re.M | re.S):
        said = dict(re.findall(r'(\w+)="([^"]*)"', head))
        at = "." if "parent" not in said else posixpath.normpath(posixpath.join(said["parent"], said["name"]))
        if used := re.search(r'instance=ExtResource\("([^"]+)"\)', head):
            nodes |= {posixpath.normpath(posixpath.join(at, path)): {"type": one["type"], "props": dict(one["props"]), "from": refs[used[1]]}
                      for path, one in scene(contents, refs[used[1]]).items()}
        nodes.setdefault(at, {"type": said.get("type"), "props": {}})["props"] |= dict(re.findall(r"^([\w/]+) = (.*)$", body, re.M))
    return nodes


# -------------------------------------------------------------------------------------------------------------- packages
def test_a_gradient_keeps_every_color(store):
    doc = ui_vector.save_document(store, one_screen([box("band", "stack", [], height=40, fill={"type": "linear", "angle": 0, "stops": many_colors()})]))
    contents, _ = package(store, doc)
    written = "".join(content.decode() for name, content in contents.items() if name.endswith(".tscn"))
    at = re.search(r"PackedFloat32Array\(([^)]*)\)", written)[1].split(", ")
    assert [float(one) for one in at] == [one for one, _ in many_colors()]
    assert len(re.search(r"PackedColorArray\(([^)]*)\)", written)[1].split(", ")) == 4 * len(at)


@pytest.mark.parametrize("name", [*ALL, "ui.inventory_backpack", "ui.combat_hud"])
def test_a_screen_is_the_tree_of_the_document(store, page_browser, name):
    doc = project(store, name)
    contents, told = package(store, doc)
    assert [screen["id"] for screen in told["screens"]] == [board["id"] for board in doc["artboards"]]
    for screen, board in zip(told["screens"], doc["artboards"]):
        root, places, made = expand(doc, board["root"]), screen["nodes"], scene(contents, screen["path"])
        above = parents(root)
        assert list(places) == [node["id"] for node in walk(root)]
        assert [path for path in made if path in places.values()] == list(places.values()), "the order of the tree is that of the focus"
        for node in walk(root):
            here, parent = made[places[node["id"]]], above[node["id"]]
            if parent:
                assert places[node["id"]].startswith(places[parent["id"]] + "/")
                if parent["layout"] != "stack":  # a container puts it into its place
                    at = posixpath.dirname(places[node["id"]])
                    if parent["layout"] == "grid" and any(node[side] == "fill" and most is not None for side, most in zip(("width", "height"), node.get("max") or ())):
                        at = posixpath.dirname(at)  # it has a cell of its own, or the whole column would keep to its limit
                    holder = made[at]
                    assert holder["type"] in CONTAINERS[parent["layout"]] and not any(prop.startswith(("anchor_", "offset_l", "offset_r", "offset_b", "offset_to")) for prop in here["props"])
            if node["type"] == "control":
                assert here["type"] in CONTROLS[node["role"]]
                if "range" in node:
                    known = {"min_value": "0", "max_value": "100", "value": "0", **here["props"]}
                    assert [float(known[prop]) for prop in ("min_value", "max_value", "value")] == [*node["range"], node["value"]]
                assert here["props"].get("button_pressed", "false") == ("true" if node.get("on") else "false")
            if "code" in node and "/" not in node["id"]:
                assert places[node["id"]].endswith(node["code"]) and here["props"]["unique_name_in_owner"] == "true"
    parts = {part["id"] for part in doc["components"]}
    assert len([path for path in contents if path.startswith("components/")]) == len(parts)
    assert not any(b"StyleBoxTexture" in content for content in contents.values()), "no control is a picture"


def going_without():
    """An instance that goes without much of what its component has: a button as large as its word has a fixed size here, and changes at once."""
    word = text("word", "Go", "plain", width="fill", overflow="shrink", color="#FFFFFF")
    part = {"id": "go", "type": "control", "role": "button", "width": "hug", "height": "hug", "min": [80, None], "max": [200, None], "layout": "row", "children": [word],
            "change": {"ms": 120, "ease": "out"}, "states": {"hover": {"opacity": 0.5}}}
    changes = {"go": {"max": None, "min": None, "change": None}, "word": {"overflow": None, "width": "hug"}}
    return one_screen([{"id": "one", "type": "use", "component": "go", "width": 160, "height": 48, "set": changes}, {"id": "two", "type": "use", "component": "go"}],
                      components=[{"id": "go", "name": "Go", "root": part}])


def test_an_instance_goes_without_what_its_component_has(store):
    """Its scene has to say so for every property, or it would have those of the component."""
    doc = ui_vector.save_document(store, going_without())
    contents, told = package(store, doc)
    made, nodes = scene(contents, told["screens"][0]["path"]), told["screens"][0]["nodes"]
    look_ = made[nodes["one"] + "/Look"]["props"]
    assert (look_["seconds"], look_["content"], look_["wider"]) == ("0.0", 'NodePath("")', "false")
    assert made[nodes["one/word"]]["props"]["script"] == "null" and made[nodes["two"] + "/Look"]["props"]["seconds"] == "0.12"


@pytest.mark.parametrize("name", ["dialogue", "recipes", "ui.combat_hud"])
def test_a_package_has_everything_it_refers_to(store, page_browser, name):
    contents, told = package(store, project(store, name))
    made_by_the_import = {f"texts.{column}.translation" for column in next(csv.reader(io.StringIO(contents["texts.csv"].decode())))[2:]} if "texts.csv" in contents else set()
    for place in contents:
        if place.endswith((".tscn", ".tres")):
            for path in re.findall(r'^\[ext_resource .*?path="([^"]+)"', contents[place].decode(), re.M):
                path = path.removeprefix("res://") if path.startswith("res://") else posixpath.normpath(posixpath.join(posixpath.dirname(place), path))
                assert path in contents or path in made_by_the_import, (place, path)
    fonts = [path for path in contents if path.endswith(".ttf")]
    assert fonts and b"SIL Open Font License" in contents["fonts/OFL.txt"] and told["licence"] == "commercial"


def test_texts_keep_their_key_and_come_in_every_language(store):
    field = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "placeholder": "Your name", "key": "ask"}
    small = one_screen([text("same", "Open", "plain", key="verb"), text("other", "Open", "plain", key="state"), field],
                       texts={"de": {"verb": "Öffnen", "state": "Offen", "ask": "Dein Name"}, "pt-BR": {"verb": "Abrir", "ask": "Seu nome"}})
    for doc, words in ((small, {"verb": ["Open", "Öffnen", "Abrir"], "state": ["Open", "Offen", ""], "ask": ["Your name", "Dein Name", "Seu nome"]}),
                       (ALL["dialogue"](), {"a0": ["There was nothing there.", *(texts["a0"] for texts in ALL["dialogue"]()["texts"].values())]})):
        contents, told = package(store, ui_vector.save_document(store, doc))
        head, *rows = csv.reader(io.StringIO(contents["texts.csv"].decode()))
        assert head == ["keys", "?context", *(locale.replace("-", "_") for locale in doc["texts"])]
        found = {key: [message, *others] for message, key, *others in rows}
        assert {key: found[key] for key in words} == words
        assert {node["props"]["translation_context"] for node in scene(contents, told["screens"][0]["path"]).values() if "translation_context" in node["props"]} == {f'&"{key}"' for key in found}


BUTTON = {"id": "it", "type": "control", "role": "button", "width": 120, "height": 40, "layout": "row", "children": [text("words", "Go", "plain")]}
SLIDER = {"id": "it", "type": "control", "role": "slider", "width": 40, "height": 200, "range": [0, 1], "value": 0, "step": 0.1, "toward": "up", "track": {"size": 4, "fill": "#FFFFFF"},
          "thumb": {"width": 20, "height": 20, "fill": "#FF0000"}}


@pytest.mark.parametrize("plain, change", [
    (BUTTON, {"blur": 8}), (BUTTON, {"fill": "#336699", "opacity": 0.5}), (SLIDER, {"toward": "down"}), (SLIDER, {"step": 0}),
    (SLIDER, {"thumb": {**SLIDER["thumb"], "shadow": {"x": 0, "y": 2, "blur": 9, "color": "#000000"}}}),
    ({"id": "it", "type": "image", "width": 40, "height": 40, "fit": "cover"}, {"shows": "a lamp in the rain"}),
    (text("it", "Half", "plain"), {"style": "half"}), (text("it", "Tower", "plain"), {"text": "塔"}),
], ids=["blur", "opacity", "down", "any-value", "thumb-shadow", "picture", "half-px", "letters"])
def test_what_an_engine_shows_differently_is_said(store, plain, change):
    def notes(node):
        contents, told = package(store, ui_vector.save_document(store, {**one_screen([node]), "textStyles": {**SMALL, "half": {"size": 16.5, "weight": 400}}}))
        assert all(note in contents["README.md"].decode() for note in told["notes"])
        return told["notes"]

    if plain["type"] != "image":  # a place for a picture says what belongs there from the beginning
        assert notes(plain) == []
    (note,) = notes({**plain, **change})
    assert "it" in note or change.get("text", "?") in note


def test_every_engine_answers_for_every_feature():
    assert abilities.words().keys() == abilities.FEATURES.keys()
    for maker in engines.ENGINES.values():
        assert maker.ABILITIES.keys() == abilities.FEATURES.keys()


@pytest.mark.parametrize("look_", [{"radius": 16, "shadow": {"x": 0, "y": 6, "blur": 20, "color": "#00000080"}},
                                   {"radius": [0, 40, 0, 40], "shadow": {"x": 12, "y": -4, "blur": 6, "spread": 3, "color": "#FF0000"}}])
def test_a_shadow_is_a_small_picture_that_stretches(store, page_browser, look_):
    large = {"id": "it", "type": "box", "width": "fill", "height": 220, "fill": "#FFFFFF", **look_}
    contents, told = package(store, ui_vector.save_document(store, one_screen([large, {**large, "id": "small", "height": 160}])))
    (picture,) = [path for path in contents if path.endswith(".png")]  # one for both
    drawn = Image.open(io.BytesIO(contents[picture])).convert("RGBA")
    style = contents[told["screens"][0]["path"]].decode()
    left, top, right, bottom = map(float, re.search(r"shadow_slice = Vector4\(([^)]*)\)", style)[1].split(","))
    assert left + right < drawn.width < 400 and top + bottom < drawn.height < 220
    # White, so that the engine gives it the color; empty where the box is and at the rim.
    alpha = drawn.getchannel("A")
    assert alpha.getpixel((drawn.width // 2, drawn.height // 2)) == 0 and max(alpha.crop((0, 0, drawn.width, 1)).getextrema()) <= 8 < max(alpha.getextrema())
    assert look_["shadow"]["color"][1:3] != "FF" or "shadow_color = Color(1, 0, 0, 1)" in style


# -------------------------------------------------------------------------------------------------------------- into a project
def test_a_project_knows_an_interface_that_is_sent_again(store, tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    (game / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})

    def send(**more):
        return client.post("/ui/send/godot", json={"projectPath": str(game), **more})

    def identities(folder):
        return {path.relative_to(folder).as_posix(): re.search(r"uid://\w+", path.read_text(encoding="utf-8"))[0]
                for path in Path(folder).rglob("*") if path.suffix in (".tscn", ".tres", ".import")}

    doc = project(store, "ring")
    whole, board = {"projectId": doc["projectId"]}, doc["artboards"][0]["id"]
    first = send(**whole).json()
    assert (first["ident"], first["reused"], first["shared"]) == (doc["projectId"], False, ["addons/assetstudio_ui"])
    assert send(**whole).json()["reused"] is True
    known = identities(first["path"])
    client.post("/ui/operations", json={**whole, "operations": [{"on": "node", "op": "remove", "artboardId": "ring", "id": "pose-7"}]}).raise_for_status()
    second = send(**whole).json()
    assert (second["path"], second["updated"]) == (first["path"], True) and second["files"] != first["files"]
    now = identities(second["path"])
    assert now == {path: known[path] for path in now} and any(path.endswith(".tscn") for path in now)

    alone = send(**whole, artboardId=board).json()
    assert alone["ident"] == f"{doc['projectId']}/{board}" and alone["path"] != first["path"]
    assert not set(identities(alone["path"]).values()) & set(now.values())
    there = client.get("/production/placed/godot", params={"kind": "ui", "ident": alone["ident"], "projectPath": str(game)}).json()
    assert there["delivered"] is True

    # What someone made of it in the game is not written over.
    (Path(first["path"]) / f"{board}.tscn").write_text("mine", encoding="utf-8")
    refused = send(**whole)
    assert (refused.status_code, refused.json()["code"]) == (409, "FILES_CHANGED") and "重新发送" in (Path(first["path"]) / "README.md").read_text(encoding="utf-8")
    assert send(artboardId="nowhere").status_code in (404, 422)
    unknown = client.post("/ui/send/blender", json={"projectPath": str(game)})
    assert unknown.status_code == 422 and all(engine in unknown.text for engine in ("unity", "godot", "unreal"))


# -------------------------------------------------------------------------------------------------------------- in the engine
FREE = {**SLIDER, "id": "any", "width": 200, "height": 40, "range": [-10, 30], "value": 10, "step": 0, "toward": "left"}
NAME = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "most": 3}
SCREENS = {**ALL, "without": going_without, "keys": lambda: one_screen([{**BUTTON, "id": "off", "disabled": True}, {**box("away", "column", [{**BUTTON, "id": "gone", "children": []}]), "hidden": True}, FREE, NAME])}
PLAYS = {
    "settings": ([["click", "tabs/1"], ["click", "reset-button"], ["focus", "master-slider"], ["ui_right", ""], ["hover", "apply-button"]],
                 [["tabs/0", "toggled", False], ["tabs/1", "toggled", True], ["reset-button", "pressed", None], ["master-slider", "value_changed", 75]],
                 {"tabs/0": False, "tabs/1": True, "tabs/2": False}),
    "recipes": ([["click", "go-likes"], ["click", "filter"]], [["go-book", "toggled", False], ["go-likes", "toggled", True], ["filter", "pressed", None]],
                {"go-book": False, "go-fire": False, "go-likes": True}),
    # The focus starts where it can be. A value that has no steps moves with the keys all the same, and to the left it grows here. No more than three letters fit.
    "keys": ([["focus", "any"], ["ui_left", ""], ["click", "name"], ["type Ada B", ""]], [["any", "value_changed", 12], ["name", "text_changed", "Ada"]], {}),
}


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor")
def test_godot_lays_it_out_as_the_workshop_does_and_answers_a_player(store, tmp_path, page_browser):
    game = tmp_path / "game"
    game.mkdir()
    (game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="t"\n[rendering]\nrenderer/rendering_method="gl_compatibility"\n', encoding="utf-8")
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})
    jobs, wanted = [], []
    for name in SCREENS:
        doc = ui_vector.save_document(store, SCREENS[name]())
        sent = client.post("/ui/send/godot", json={"projectId": doc["projectId"], "projectPath": str(game)}).json()
        folder = Path(sent["path"])
        rounded = {node for note in sent["notes"] if note.startswith(abilities.words()["text-between-px"]) for node in re.findall(r"[\w/-]+", note)}
        with look.view(store, doc) as view:
            for screen, board in zip(json.loads((folder / "interface.json").read_text(encoding="utf-8"))["screens"], doc["artboards"]):
                sizes = [(board["width"], board["height"]), *map(tuple, board.get("also", []))]
                for size, locale, times in [*((size, None, 1) for size in sizes), *((sizes[0], locale, 1) for locale in doc["texts"] if locale == "de"), (sizes[0], None, 2)]:
                    jobs.append({"scene": f"res://{folder.relative_to(game).as_posix()}/{screen['path']}", "nodes": screen["nodes"], "size": [side * times for side in size],
                                 "locale": locale or "en", "do": PLAYS[name][0] if name in PLAYS and times == 2 else []})
                    wanted.append((name, times, view.measure(board["id"], size=size, locale=locale)["nodes"], board.get("focus"), list(walk(expand(doc, board["root"]))), rounded))
    (game / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    (game / "probe.gd").write_bytes((HELPERS / "godot_ui_probe.gd").read_bytes())
    for args in (["--editor", "--import"], ["-s", "res://probe.gd"]):
        done = subprocess.run([GODOT, "--headless", "--path", str(game), *args], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert "SCRIPT ERROR" not in done.stdout + done.stderr
    for job, (name, times, rows, focus, tree, rounded), answer in zip(jobs, wanted, json.loads((game / "out.json").read_text(encoding="utf-8")), strict=True):
        where = (name, job["size"], job["locale"])
        usable = [node["id"] for node in tree if node["type"] == "control" and node["role"] != "progress" and not node.get("disabled")]
        assert {node for node, got in answer["nodes"].items() if got["focusable"]} == {*usable}, where
        assert (answer["scale"], answer["first"]) == (times, focus or next(node for node in usable if answer["nodes"][node]["visible"])), where
        if not job["do"]:
            for row in rows:
                got = answer["nodes"][row["id"]]
                assert got["visible"] or not row["visible"], (*where, row["id"])
                # The width of a text whose letter spacing the engine rounds is said to differ.
                compared = [0, 1, 3] if row["id"] in rounded else range(4)
                assert all(abs(got["rect"][i] - row["rect"][i]) <= 2 for i in compared), (*where, row["id"], got["rect"], row["rect"])
        else:
            _, heard, on = PLAYS[name]
            assert [event for event in answer["heard"] if event in heard] == heard, answer["heard"]
            assert {node: answer["nodes"][node]["on"] for node in on} == on
    settings = next(answer for job, answer in zip(jobs, json.loads((game / "out.json").read_text(encoding="utf-8"))) if job["do"] == PLAYS["settings"][0])
    assert settings["nodes"]["apply-button"]["fill"] != settings["nodes"]["reset-button"]["fill"]
