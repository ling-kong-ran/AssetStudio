"""Interfaces for Unreal: the file its plugin makes widget blueprints from has the tree, names and values of the document in
the engine's own controls, what is different is said, and a project keeps its assets when they are sent again. With
ASSET_STUDIO_UNREAL naming the UnrealEditor-Cmd of Unreal Engine 5.8, the screens are also sent into a project and opened in a
game there: every node lies where the workshop shows it, and the controls answer a player."""

import base64
import io
import json
import os
import re
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import engine_place, ui_vector
from core_daemon.api import create_app
from core_daemon.editors import save_editor_override
from core_daemon.store import Store
from core_daemon.ui_design import files as ui_files, look
from core_daemon.ui_design.engines.pictures import Painter
from core_daemon.ui_design.engines.unreal_blueprint import TAKEN
from core_daemon.ui_design.tree import children_of, expand, parents, walk
from core_daemon.vfx import native
from places import HELPERS
from ui_documents import ALL, box, document, many_colors, text

UNREAL = os.environ.get("ASSET_STUDIO_UNREAL")
CONTROLS = {"button": "StudioButton", "toggle": "StudioToggle", "slider": "StudioSlider", "progress": "StudioProgress", "input": "StudioInput"}
PANELS = {"row": ("HorizontalBox", "StudioStackBox", "WrapBox"), "column": ("VerticalBox", "StudioStackBox"), "grid": ("GridPanel",), "stack": ("CanvasPanel", "Overlay")}
PLUGIN, ROOT = "Plugins/AssetStudioVfx", "{root}/"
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


def package(store, doc, **more) -> tuple[dict[str, bytes], dict, dict[str, dict]]:
    """The files of a package by their paths below its folder, what it says of itself, and its assets by their paths."""
    made = ui_vector.export_ui(store, fmt="unreal", project_id=doc["projectId"], **more)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(made["contentBase64"]))) as archive:
        whole = {name: archive.read(name) for name in archive.namelist()}
    folder = next(name for name in whole if name.endswith("/interface.json")).removesuffix("interface.json")
    assert all(name.startswith((folder, PLUGIN + "/")) for name in whole) and f"{PLUGIN}/AssetStudioVfx.uplugin" in whole
    contents = {name.removeprefix(folder): content for name, content in whole.items() if name.startswith(folder)}
    told = json.loads(contents["interface.json"])
    assert told["notes"] == made["notes"]
    rows = json.loads(contents["interface.studioui"])["assets"]
    assets = {row["path"].removeprefix(ROOT): row for row in rows}
    assert len({path.casefold() for path in assets}) == len(rows), "no two assets are one file"
    return contents, told, assets


class Widget:
    """A widget as Unreal makes it, with those of the parts in it."""

    def __init__(self, row, assets):
        self.name, self.variable, self.props, self.slot = row["name"], row["variable"], dict(row["props"]), dict(row.get("slot", {}))
        self.type, self.part = row["class"].rpartition(".")[2], row["class"].startswith(ROOT)
        self.children = [Widget(child, assets) for child in row.get("children", ())]
        if self.part:
            asset = assets[row["class"].removeprefix(ROOT).rpartition(".")[0]]
            inner = Widget(asset["tree"], assets)
            self.children = [inner]
            for one in asset["variables"]:
                if one["name"] in self.props:
                    target = self.find(one["widget"])
                    (target.slot if one["slot"] else target.props)[one["property"]] = self.props.pop(one["name"])
            assert self.props.keys() <= {"Visibility"}, "a use sets nothing but variables"

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, path):
        """What StudioWidget.FindWidget finds."""
        at = self
        for name in path.split("/"):
            at = at.within(name)
        return at

    def within(self, name):
        for child in self.children:
            if child.name == name:
                return child
            if not child.part and (found := child.within(name)):
                return found
        return None


def loaded(assets, path) -> Widget:
    """The screen itself, around its first widget."""
    return Widget({"class": f"{ROOT}{path}.{path}_C", "name": path, "variable": False, "props": {}}, assets)


# -------------------------------------------------------------------------------------------------------------- packages
def test_a_gradient_keeps_every_color(store):
    doc = ui_vector.save_document(store, one_screen([box("band", "stack", [], height=40, fill={"type": "linear", "angle": 0, "stops": many_colors()})]))
    _, _, assets = package(store, doc)
    (gradient,) = (row for path, row in assets.items() if path.startswith("Gradients/"))
    assert [stop["Position"] for stop in gradient["props"]["Stops"]] == [at for at, _ in many_colors()]


@pytest.mark.parametrize("name", [*ALL, "ui.inventory_backpack", "ui.combat_hud"])
def test_a_screen_is_the_tree_of_the_document(store, page_browser, name):
    doc = project(store, name)
    _, told, assets = package(store, doc)
    assert [screen["id"] for screen in told["screens"]] == [board["id"] for board in doc["artboards"]]
    for screen, board in zip(told["screens"], doc["artboards"]):
        root, made = expand(doc, board["root"]), loaded(assets, screen["path"])
        above, order = parents(root), list(made.walk())
        around = {child: widget for widget in order for child in widget.children}
        found = {id: made.find(path) for id, path in screen["nodes"].items()}
        assert list(found) == [node["id"] for node in walk(root)] and len(set(found.values())) == len(found)
        assert [order.index(one) for one in found.values()] == sorted(order.index(one) for one in found.values()), "the order of the tree is that of the focus"
        for node in walk(root):
            here, parent = found[node["id"]], above[node["id"]]
            if parent:
                assert found[parent["id"]] in _above(here, around)
                outer = here
                while around[outer].part or around[outer].type in ("StudioBox", "StudioBlur") and around[outer] not in found.values():
                    outer = around[outer]
                assert around[outer].type in PANELS[parent["layout"]], "Unreal puts it into its place"
                along = {"row": "width", "column": "height"}.get(parent["layout"])
                if along and node[along] == "fill" and (most := (node.get("max") or (None, None))[along == "height"]) is not None:
                    assert outer.slot["Most"] == most, "what it does not take goes to the others"
            if node["type"] == "control":
                assert here.type == CONTROLS[node["role"]]
                assert all("ResourceObject" not in brush or "Gradients/" in brush["ResourceObject"] for brush in here.props.get("WidgetStyle", {}).values() if isinstance(brush, dict)), "no control is a picture"
                if node["role"] == "slider":
                    assert [here.props[key] for key in ("MinValue", "MaxValue", "Value")] == [*node["range"], node["value"]]
                elif node["role"] == "toggle":
                    assert (here.props.get("CheckedState") == "Checked") is bool(node.get("on")) and here.props.get("Group") == node.get("group")
                assert here.props.get("bIsEnabled", True) is not bool(node.get("disabled"))
            if node["type"] == "text" and node["text"]:
                assert node["text"] == said(here.props["Text"], assets)
            if "code" in node and "/" not in node["id"]:
                assert here.name == node["code"] and here.variable
        assert assets[screen["path"]]["defaults"]["Sizes"] == [{"X": width, "Y": height} for width, height in [(board["width"], board["height"]), *board.get("also", [])]]
    assert len([path for path in assets if path.startswith("Parts/")]) == len(doc["components"])


def _above(widget, around):
    while widget := around.get(widget):
        yield widget


def said(value, assets):
    """The words of a text, directly or by the string table."""
    if found := re.fullmatch(r'LOCTABLE\("(.*)", (".*")\)', value):
        assert found[1] == f"{ROOT}Texts.Texts"
        return assets["Texts"]["entries"][json.loads(found[2])]
    return json.loads(re.fullmatch(r"INVTEXT\((.*)\)", value)[1])


@pytest.mark.parametrize("name", ["dialogue", "recipes", "ui.combat_hud"])
def test_a_package_has_everything_it_refers_to(store, page_browser, name):
    contents, told, assets = package(store, project(store, name))
    rows = json.loads(contents["interface.studioui"])["assets"]
    there = set()
    for row in rows:
        used = {path.partition(".")[0] for path in re.findall(r'\{root\}/([^"\\]+)', json.dumps({key: value for key, value in row.items() if key not in ("path", "faces")}))}
        assert used <= there, "an asset is made after everything it uses"
        there |= {row["path"].removeprefix(ROOT)}
    files = {row["file"] for row in rows if "file" in row} | {face["file"] for row in rows for face in row.get("faces", ())}
    assert files == {path for path in contents if path.startswith(("pictures/", "fonts/"))} - {"fonts/OFL.txt"}
    assert {screen["path"] for screen in told["screens"]} <= assets.keys() and any(path.endswith(".ttf") for path in files)
    assert b"SIL Open Font License" in contents["fonts/OFL.txt"] and told["licence"] == "commercial"


def test_texts_keep_their_key_and_come_in_every_language(store):
    field = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "placeholder": "Your name", "key": "ask"}
    small = one_screen([text("same", "Open", "plain", key="verb"), text("other", "Open", "plain", key="state"), field],
                       texts={"de": {"verb": "Öffnen", "state": "Offen", "ask": "Dein Name"}, "pt-BR": {"verb": "Abrir", "ask": "Seu nome"}})
    for doc in (small, ALL["dialogue"]()):
        _, told, assets = package(store, ui_vector.save_document(store, doc))
        table, rows = assets["Texts"], assets["Translations"]["props"]["Texts"]
        assert {row["Namespace"] for row in rows} == {table["namespace"]} and all(row["NativeString"] == table["entries"][row["Key"]] for row in rows)
        assert {locale: {row["Key"]: row["LocalizedStrings"][locale] for row in rows if locale in row["LocalizedStrings"]} for locale in doc["texts"]} == doc["texts"]
        shown = [value for one in loaded(assets, told["screens"][0]["path"]).walk() for key, value in one.props.items() if key in ("Text", "HintText") and value.startswith("LOCTABLE")]
        assert {said(value, assets) for value in shown} == {*table["entries"].values()}


BUTTON = {"id": "it", "type": "control", "role": "button", "width": 120, "height": 40, "layout": "row", "children": [text("words", "Go", "plain")]}

def test_words_and_names_of_people_mean_nothing_to_unreal(store):
    """{root} is how the file names the folder of the assets, None how Unreal writes that a name is empty, and to it start and
    START are the same. It passes over the translations of a text that is empty itself."""
    place = 'Goes to {root}/Content or \\{root} "now"'
    names = [{**BUTTON, "id": id, "code": id, "children": []} for id in ("None", "start", "START")]
    small = one_screen([text("place", place, "plain"), text("later", "", "plain", key="late"), *names], texts={"de": {"late": "Später"}})
    contents, told, _ = package(store, ui_vector.save_document(store, small))
    rows = json.loads(contents["interface.studioui"].decode().replace("{root}", "/Game/Menus"))["assets"]
    tree = next(row["tree"] for row in rows if row["path"] == "/Game/Menus/WBP_small")
    shown = {child["name"]: child["props"].get("Text") for child in tree["children"]}
    assert json.loads(shown["Text_place"].removeprefix("INVTEXT(").removesuffix(")")) == place
    assert len(shown) == 5 and len({name.casefold() for name in shown} - {"none"}) == 5
    assert {told["screens"][0]["nodes"][id] for id in ("None", "start", "START")} < shown.keys()
    (words,) = next(row["props"]["Texts"] for row in rows if row["path"].endswith("/Translations"))
    assert words["NativeString"] == "\u200b" and words["LocalizedStrings"] == {"de": "Später"}


def test_a_font_for_every_file_and_a_place_for_the_one_that_is_not_ours(store):
    shipped = ui_files.DEFAULT_FACES[400].read_bytes()
    bound = bytearray(shipped)
    rights, = next(struct.unpack_from(">L", bound, place + 8) for place in range(12, len(bound), 16) if bound[place:place + 4] == b"OS/2")
    struct.pack_into(">H", bound, rights + 8, 2)  # fsType: no embedding
    fonts = {name: {"file": ui_files.keep(store, bytes(data))["id"]} for name, data in (("theirs", shipped + bytes(4)), ("bound", bound))}
    doc = one_screen([text("a", "Go", "theirs"), text("b", "Go", "plain"), text("c", "Go", "bound")], fonts=fonts)
    doc["textStyles"] = {**SMALL, **{name: {"size": 16, "weight": 400, "font": name} for name in fonts}}
    contents, told, assets = package(store, ui_vector.save_document(store, doc))
    font, = (row for row in assets.values() if row["kind"] == "font")
    made = loaded(assets, "WBP_small")
    said = [made.find(f"Text_{id}").props["Font"]["TypefaceFontName"] for id in "abc"]
    assert [face["name"] for face in font["faces"]] == said and len({*said}) == 3
    files = [contents[face["file"]] for face in font["faces"] if "file" in face]
    assert files == [shipped + bytes(4), shipped] and len({face["path"].casefold() for face in font["faces"] if "path" in face}) == 2
    (note,) = told["notes"]
    assert f"`{said[2]}`" in note and f"`{font['path'].removeprefix(ROOT)}`" in note


SLIDER = {"id": "it", "type": "control", "role": "slider", "width": 40, "height": 200, "range": [0, 1], "value": 0, "step": 0.1, "toward": "up", "track": {"size": 4, "fill": "#FFFFFF"},
          "thumb": {"width": 20, "height": 20, "fill": "#FF0000"}}


@pytest.mark.parametrize("plain, change", [
    ({**BUTTON, "fill": "#336699"}, {"opacity": 0.5}), (SLIDER, {"step": 0}), ({"id": "it", "type": "image", "width": 40, "height": 40, "fit": "cover"}, {"shows": "a lamp in the rain"}), (text("it", "Tower", "plain"), {"text": "塔"}),
    (text("it", "Tower", "plain"), {"outline": {"color": "#000000", "width": 1.5}}),
], ids=["opacity", "any-value", "picture", "letters", "outline"])
def test_what_an_engine_shows_differently_is_said(store, plain, change):
    def notes(node):
        contents, told, _ = package(store, ui_vector.save_document(store, one_screen([node])))
        assert all(note in contents["README.md"].decode() for note in told["notes"])
        return told["notes"]

    if plain["type"] != "image":  # a place for a picture says what belongs there from the beginning
        assert notes({**plain, "turn": 5}) == []
    (note,) = notes({**plain, **change})
    assert "it" in note or change.get("text", "?") in note


def test_nothing_changes_where_a_painted_picture_is_cut(store, page_browser):
    """What lies between the cuts is stretched, and engines blend it with what lies beside it."""
    painter = Painter()
    made = [painter.box(stroke={"color": "#FFFFFF", "width": [0, 0, 1, 0]}), painter.box(shadow={"x": 3, "y": -2, "blur": 6, "color": "#FFFFFF"}, radius=[8, 8, 0, 0], size=(None, 90)),
            painter.box(fill="#336699", stroke={"color": "#FFFFFF", "width": [1, 4, 2, 0]}, radius=[3, 9, 0, 20], scale=2)]
    files = painter.files(store)
    for picture in made:
        with Image.open(io.BytesIO(files[picture.name])) as image:
            painted = np.asarray(image.convert("RGBA")).astype(int)
        left, top, right, bottom = picture.slice
        for rows, cuts in ((painted.transpose(1, 0, 2), (left, image.width - right)), (painted, (top, image.height - bottom))):
            assert all(abs(rows[cut - 1] - rows[cut]).max() <= 1 for cut in cuts), picture


PLATE = {"id": "plate", "name": "Plate", "root": {**BUTTON, "id": "plate", "fill": "#336699", "states": {"hover": {"fill": "#224466"}, "pressed": {"scale": 0.9}}, "children": [text("plate-text", "Go", "plain")]}}


def used(id, **changes):
    return {"id": id, "type": "use", "component": "plate", **({"set": changes} if changes else {})}


def test_a_component_is_a_blueprint_and_a_use_says_what_is_different(store, page_browser):
    parts = [used("same"), used("words", **{"plate-text": {"text": "Stop"}}), used("red", plate={"fill": "#AA2222"}), used("glass", plate={"blur": 8}), used("tall", plate={"layout": "column"})]
    _, told, assets = package(store, ui_vector.save_document(store, one_screen(parts, components=[PLATE])))
    made = loaded(assets, "WBP_small")
    found = {id: made.find(path.partition("/")[0]) for id, path in told["screens"][0]["nodes"].items() if id != "root" and id.count("/") == 0}
    assert {id: one.part for id, one in found.items()} == {"same": True, "words": True, "red": True, "glass": True, "tall": False}
    assert [said(found[id].find("Text_plate_text").props["Text"], assets) for id in ("same", "words")] == ["Go", "Stop"]
    # A blur takes a widget of its own, which the component has for all of its uses.
    assert [found[id].children[0].props["BlurStrength"] for id in ("same", "glass")] == [0, 8]
    # The states of the component stay, on whatever a use changes.
    plain, red = (found[id].find("Button_plate").props for id in ("same", "red"))
    assert plain["States"] == red["States"] and plain["WidgetStyle"]["Hovered"] == red["WidgetStyle"]["Hovered"] and plain["WidgetStyle"]["Normal"] != red["WidgetStyle"]["Normal"]
    (note,) = told["notes"]
    assert "tall" in note and "red" not in note and "glass" not in note


def test_no_widget_takes_a_name_that_the_screen_around_it_has():
    header = (engine_place.bridge_scripts() / "vfx/unreal/Source/AssetStudioUi/Public/StudioWidget.h").read_text(encoding="utf-8")
    members = set()
    for kind in ("UStudioWidget", "UStudioScreen"):
        body = header.partition(f"class ASSETSTUDIOUI_API {kind} :")[2].partition("\n};")[0]
        members |= {*re.findall(r"^\t(?:UPROPERTY|UFUNCTION)\(.*?\) [^(=;]*?(\w+)(?: =|;|\()", body, re.M)}
    assert {"FindWidget", "Settings", "bScaled", "Texts"} <= members <= TAKEN


# -------------------------------------------------------------------------------------------------------------- into a project
def test_a_project_knows_an_interface_that_is_sent_again(store, tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    (game / "Game.uproject").write_text('{"FileVersion": 3, "EngineAssociation": "5.8"}', encoding="utf-8")

    def editor(editor, descriptor, script, env, reads):
        """What bridges/ui/unreal/build_interface.py does with the plugin."""
        job = json.loads(Path(env["ASSETSTUDIO_JOB"]).read_text(encoding="utf-8"))
        assert script.name == "build_interface.py" and Path(job["file"]) in reads  # big files get more time
        answer = []
        for row in json.loads(Path(job["file"]).read_text(encoding="utf-8"))["assets"]:
            path = row["path"].replace("{root}", job["destination"])
            file = game / f"Content/{path.removeprefix('/Game/')}.uasset"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(row), encoding="utf-8")
            answer.append({"path": f"{path}.{path.rpartition('/')[2]}", "class": row["kind"]})
        Path(env["ASSETSTUDIO_ANSWER"]).write_text(json.dumps({"assets": answer}), encoding="utf-8")

    monkeypatch.setattr(engine_place, "editor_path", lambda kind, store=None: kind)  # `editor` stands in for it
    monkeypatch.setattr(engine_place, "run_in_unreal", editor)
    monkeypatch.setattr(native, "check_plays_in_unreal", lambda store: None)
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})

    def send(**more):
        return client.post("/ui/send/unreal", json={"projectPath": str(game), **more})

    doc = project(store, "ring")
    whole, board = {"projectId": doc["projectId"]}, doc["artboards"][0]["id"]
    first = send(**whole).json()
    assert (first["ident"], first["reused"], first["shared"]) == (doc["projectId"], False, [PLUGIN])
    assert send(**whole).json()["reused"] is True
    known = {row["path"] for row in first["assets"]}
    client.post("/ui/operations", json={**whole, "operations": [{"on": "node", "op": "remove", "artboardId": "ring", "id": "pose-7"}]}).raise_for_status()
    second = send(**whole).json()
    assert (second["path"], second["updated"]) == (first["path"], True) and second["files"] != first["files"]
    now = {row["path"] for row in second["assets"]}
    assert now <= known and any(path.endswith(f".WBP_{board}") for path in now)

    alone = send(**whole, artboardId=board).json()
    assert alone["ident"] == f"{doc['projectId']}/{board}" and not now & {row["path"] for row in alone["assets"]}

    # What someone made of it in the game is not written over.
    path = next(path for path in now if path.endswith(f".WBP_{board}"))
    (game / f"Content/{path.removeprefix('/Game/').partition('.')[0]}.uasset").write_text("mine", encoding="utf-8")
    refused = send(**whole)
    assert (refused.status_code, refused.json()["code"]) == (409, "FILES_CHANGED")


# ------------------------------------------------------------------------------------------------------------- in the engine
FREE = {**SLIDER, "id": "any", "width": 200, "height": 40, "range": [-10, 30], "value": 10, "step": 0, "toward": "left"}
NAME = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "most": 3, "focus": {"left": "on", "down": "off"}}
SWITCH = {"id": "on", "type": "control", "role": "toggle", "width": 60, "height": 30, "fill": "#334455", "focus": {"down": "any"}}
LAMP = {**BUTTON, "id": "lamp", "width": 160, "height": 80, "layout": "stack", "fill": "#336699", "children": [{"id": "dot", "type": "box", "width": 40, "height": 20, "place": {"x": "center", "y": "end"}}],
        "states": {"hover": {"parts": {"dot": {"fill": "#FFCC00"}}}, "disabled": {"fill": "#555555"}}}
NAMED = {"id": "named", "name": "Named", "root": {"id": "named", "type": "control", "role": "toggle", "width": 60, "height": 30, "layout": "row", "children": [text("said", "A", "plain")]}}
SCREENS = {**ALL, "keys": lambda: one_screen([{**BUTTON, "id": "off", "disabled": True}, {**box("away", "column", [{**BUTTON, "id": "gone", "children": []}]), "hidden": True}, FREE, NAME, SWITCH]),
           "parts": lambda: one_screen([used("plain"), used("red", plate={"fill": "#AA2222"}), used("still", plate={"fill": "#AA2222"})], components=[PLATE]),
           "given": lambda: one_screen([box("shelf", "row", [LAMP, {**BUTTON, "id": "other", "fill": "#FFFFFF", "children": []}], gap=20),
                                         *({"id": id, "type": "use", "component": "named", "set": {"said": {"text": id}}} for id in ("one", "two"))], components=[NAMED])}
# Steps, some of what is heard, which toggles are on in the end, and which control has the focus then.
PLAYS = {
    "settings": ([["click", "tabs/1"], ["click", "reset-button"], ["drag", ["master-slider", 0.5, 0.9]], ["focus", "master-slider"], ["key", "Gamepad_DPad_Right"]],
                 [["tabs/0", False], ["tabs/1", True], ["reset-button", None]], {"tabs/0": False, "tabs/1": True, "tabs/2": False}, "master-slider"),
    "recipes": ([["click", "go-likes"], ["click", "filter"]], [["go-book", False], ["go-likes", True], ["filter", None]],
                {"go-book": False, "go-fire": False, "go-likes": True}, "filter"),
    "dialogue": ([["focus", "answers/0"], ["key", "Down"], ["key", "Enter"], ["key", "Gamepad_FaceButton_Bottom"]], [["answers/1", None], ["answers/1", None]], {}, "answers/1"),
    # A value that has no steps moves with the keys all the same, and to the left it grows here. A person can type three letters. When
    # the game sets more, they can take one away and add none. Down leads out of the field, although the control that it names cannot
    # have the focus, and from the last one to the first, which it names.
    "keys": ([["focus", "any"], ["key", "Left"], ["focus", "name"], ["type", "Ada B"], ["text", ["name", "Ada Lo"]], ["type", "\bx"], ["key", "Down"], ["key", "SpaceBar"],
              ["key", "Down"], ["key", "Left"]],
             [["any", 12], ["name", "Ada"], ["name", "Ada L"], ["on", True], ["any", 14]], {"on": True}, "any"),
    "parts": ([["colors", ["plain", "red", "still"]], ["hover", "red"], ["colors", ["plain", "red", "still"]]],
              [{"plain": "#336699", "red": "#AA2222", "still": "#AA2222"}, {"plain": "#336699", "red": "#224466", "still": "#AA2222"}], {}, None),
    # What the game gives stays when the states have come and gone, and a control in something that is not in use is not either.
    # New words for a component leave alone what the player has done in it.
    "given": ([["paint", ["dot", "#00AA55"]], ["hover", "lamp"], ["colors", ["dot"]], ["hover", "other"], ["colors", ["dot"]], ["paint", ["lamp", "#883311"]], ["tint", ["other", "#3366FF"]],
               ["colors", ["lamp", "other"]], ["disable", "shelf"], ["colors", ["lamp"]], ["click", "two"], ["rename", ["two/said", "B"]]],
              [{"dot": "#FFCC00"}, {"dot": "#00AA55"}, {"lamp": "#883311", "other": "#3366FF"}, {"lamp": "#555555"}, ["two", True], {"two/said": "B"}], {"one": False, "two": True}, None),
}


def lies_as_measured(where, times, rows, tree, nodes):
    """Within 2 px. In Unreal every letter is whole pixels wide, so a text may be wider or narrower by half a pixel and a bit for
    each, and what is around and beside such texts is off by as much as they are together, and no more."""
    assert not [row["id"] for row in rows if row["visible"] and not nodes[row["id"]]["visible"]], where
    off = {row["id"]: [a / times - b for a, b in zip(nodes[row["id"]]["rect"], row["rect"])] for row in rows if row["visible"]}
    free = [node for node in tree if node["type"] == "text" and node["width"] == "hug" and node["id"] in off]
    assert not [(node["id"], off[node["id"]]) for node in free if abs(off[node["id"]][2]) > 2 + 0.6 * len(nodes[node["id"]]["text"])], where
    assert not [(id, one) for id, one in off.items() if max(abs(one[1]), abs(one[3])) > 2] and max(map(abs, off[tree[0]["id"]])) <= 2, where
    for node in tree:
        inside = {one["id"] for one in walk(node)}
        room = 2 + sum(abs(off[one["id"]][2]) for one in free if one["id"] in inside)
        for child in children_of(node):
            if child["id"] in off:
                aside, wider = off[child["id"]][0] - off[node["id"]][0], off[child["id"]][2]
                assert max(abs(aside), abs(wider)) <= room, (*where, child["id"], off[child["id"]], off[node["id"]], room)


@pytest.mark.skipif(not UNREAL, reason="needs ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal Engine 5.8")
def test_unreal_lays_it_out_as_the_workshop_does_and_answers_a_player(store, tmp_path, page_browser):
    game = tmp_path / "game"
    game.mkdir()
    descriptor = game / "Game.uproject"
    descriptor.write_text(json.dumps({"FileVersion": 3, "EngineAssociation": "5.8", "Plugins": [{"Name": "PythonScriptPlugin", "Enabled": True}]}), encoding="utf-8")
    (game / "Config").mkdir()
    (game / "Config/DefaultEngine.ini").write_text("[/Script/EngineSettings.GameMapsSettings]\nGameDefaultMap=/Engine/Maps/Entry\n", encoding="utf-8")
    save_editor_override(store, "unreal", UNREAL)
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})
    jobs, wanted = [], []
    for name in SCREENS:
        doc = ui_vector.save_document(store, SCREENS[name]())
        whole = {"projectId": doc["projectId"]}
        sent = client.post("/ui/send/unreal", json={**whole, "projectPath": str(game)}).json()
        if name == "settings":  # is changed and sent again, over what the engine made of it before
            client.post("/ui/operations", json={**whole, "operations": [{"on": "node", "op": "set", "artboardId": "settings", "id": "title", "fields": {"text": "Options"}}]}).raise_for_status()
            doc, sent = ui_vector.load_document(store, doc["projectId"]), client.post("/ui/send/unreal", json={**whole, "projectPath": str(game)}).json()
            assert sent["updated"]
        blueprints = {row["path"].rpartition("/")[2].partition(".")[0]: row["path"] for row in sent["assets"]}
        with look.view(store, doc) as view:
            for screen, board in zip(json.loads((Path(sent["path"]) / "interface.json").read_text(encoding="utf-8"))["screens"], doc["artboards"]):
                sizes = [(board["width"], board["height"]), *map(tuple, board.get("also", []))]
                for size, locale, times in [*((size, None, 1) for size in sizes), *((sizes[0], locale, 1) for locale in doc["texts"] if locale == "de"), (sizes[0], None, 2)]:
                    plays = name in PLAYS and times == 2
                    jobs.append({"screen": blueprints[screen["path"]] + "_C", "nodes": screen["nodes"], "size": [side * times for side in size], "locale": locale or "en",
                                 "do": PLAYS[name][0] if plays else []})
                    first = {board["focus"]: ["focused"]} if board.get("focus") else None
                    tree, words = list(walk(expand(doc, board["root"]))), doc["texts"].get(locale, {})
                    said = {node["id"]: words.get(node.get("key"), node["text"]) for node in tree if node["type"] == "text"}
                    wanted.append((name, times, view.measure(board["id"], size=size, locale=locale, states=first, flat=False)["nodes"], board.get("focus"), tree, said))
    (game / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    script = (HELPERS / "unreal_ui_probe.py").as_posix()
    done = subprocess.run([UNREAL, str(descriptor), "-game", "-ForceEnablePython", "-RenderOffscreen", "-windowed", "-ResX=640", "-ResY=360", "-ForceRes", f"-ExecCmds=py {script}",
                           "-unattended", "-nop4", "-nosplash", "-nosound", "-stdout"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    assert (game / "out.json").is_file(), done.stdout[-4000:]
    answers = json.loads((game / "out.json").read_text(encoding="utf-8"))
    assert "error" not in answers, answers["error"]
    for job, (name, times, rows, focus, tree, said), answer in zip(jobs, wanted, answers, strict=True):
        where = (name, job["size"], job["locale"])
        usable = [node["id"] for node in tree if node["type"] == "control" and node["role"] != "progress" and not node.get("disabled")]
        assert {node for node, got in answer["before"].items() if got["focusable"]} == {*usable}, where
        assert answer["first"] == [focus or next(node for node in usable if answer["before"][node]["visible"])], where
        assert {id: answer["before"][id]["text"] for id in said} == said, where
        lies_as_measured(where, times, rows, tree, answer["before"])
        if job["do"]:
            _, heard, on, last = PLAYS[name]
            assert [event for event in answer["heard"] if event in heard] == heard, (where, answer["heard"])
            assert {node: answer["after"][node]["on"] for node in on} == on
            assert last is None or answer["after"][last]["focused"], where
            assert name != "keys" or answer["after"]["name"]["text"] == "Ada L", answer["heard"]
