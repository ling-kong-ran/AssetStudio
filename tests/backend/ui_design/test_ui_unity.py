"""Interfaces as UXML, USS and prefabs of Unity: the tree, names and values of the document in the engine's own controls, what
is different is said, and a project keeps what it knows of them when they are sent again. The last test needs
ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor."""

import base64
import io
import json
import os
import posixpath
import re
import struct
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageChops

from core_daemon import ui_vector
from core_daemon.api import create_app
from core_daemon.store import Store
from core_daemon.ui_design import files as ui_files, look
from core_daemon.ui_design.engines import paths
from core_daemon.ui_design.tree import expand, parents, walk
from places import HELPERS
from ui_documents import ALL, box, document, many_colors, text

UNITY = os.environ.get("ASSET_STUDIO_UNITY")
CONTROLS = {"button": "Button", "toggle": "StudioToggle", "slider": "StudioSlider", "progress": "StudioProgress", "input": "StudioInput"}
OWN, SHARED = "Assets/AssetStudioUi/Screens/", "Assets/AssetStudioUi/Runtime/"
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


def package(store, doc, **more) -> tuple[dict[str, bytes], dict, dict[str, bytes]]:
    """The files of a package by their paths below its folder, what it says of itself, and everything that is unpacked."""
    made = ui_vector.export_ui(store, fmt="unity", project_id=doc["projectId"], **more)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(made["contentBase64"]))) as archive:
        whole = {name: archive.read(name) for name in archive.namelist()}
    folder = next(name for name in whole if name.endswith("/interface.json")).removesuffix("interface.json")
    assert all(name.startswith((folder, SHARED)) for name in whole) and folder.startswith(OWN)
    contents = {name.removeprefix(folder): content for name, content in whole.items() if name.startswith(folder)}
    told = json.loads(contents["interface.json"])
    assert told["notes"] == made["notes"]
    return contents, told, whole


class Uxml:
    """An element as Unity makes it, with those of the templates in it."""

    def __init__(self, type, attrs, children, instance=False):
        self.type, self.attrs, self.children, self.instance = type, attrs, children, instance
        self.name, self.classes = attrs.get("name"), attrs.get("class", "").split()

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, path):
        """What StudioScreen.Find finds."""
        at = self
        for name in path.split("/"):
            at = at.within(name)
        return at

    def within(self, name):
        for child in self.children:
            if child.name == name:
                return child
            if not child.instance and (found := child.within(name)):
                return found
        return None

    @property
    def itself(self):
        return self.children[0].itself if self.instance else self


REFERENCE = re.compile(r'(?:url\(|src=)"\?fileID=(\d+)&(?:amp;)?guid=(\w{32})&(?:amp;)?type=3#([^"]+)"')


def by_guid(files) -> dict[str, str]:
    return {re.search(rb"^guid: (\w{32})$", content, re.M)[1].decode(): place.removesuffix(".meta") for place, content in files.items() if place.endswith(".meta")}


def loaded(contents, place) -> Uxml:
    root, ids = ElementTree.fromstring(contents[place]), by_guid(contents)
    templates = {}

    def made(node, changes):
        kind = node.tag.rpartition("}")[2]
        if kind == "Instance":
            mine = {one.get("element-name"): {key: value for key, value in one.attrib.items() if key != "element-name"} for one in node}
            inner = {name: {**mine.get(name, {}), **changes.get(name, {})} for name in {*mine, *changes}}
            return Uxml("TemplateContainer", node.attrib, [made(child, inner) for child in templates[node.get("template")]], instance=True)
        return Uxml(kind, {**node.attrib, **changes.get(node.get("name"), {})}, [made(child, changes) for child in node])

    for node in root:
        if node.tag.endswith("}Template"):
            templates[node.get("name")] = [one for one in ElementTree.fromstring(contents[ids[re.search(r"guid=(\w+)", node.get("src"))[1]]]) if elements(one)]
    return Uxml("TemplateContainer", {}, [made(node, {}) for node in root if elements(node)])


def elements(node) -> bool:
    return not node.tag.endswith(("Template", "Style"))


def rules(contents) -> dict[str, dict[str, str]]:
    """All style sheets of a package. No two of them say something about the same class."""
    out = {}
    for place in contents:
        if place.endswith(".uss"):
            for selector, body in re.findall(r"^(\S[^{\n]*) \{\n(.*?)^\}", contents[place].decode(), re.M | re.S):
                assert selector not in out or out[selector] == body, selector
                out[selector] = body
    return {selector: dict(re.findall(r"^    ([\w-]+): (.*);$", body, re.M)) for selector, body in out.items()}


def styled(element, sheet) -> dict[str, str]:
    return {name: value for one in element.classes for name, value in sheet.get("." + one, {}).items()}


# -------------------------------------------------------------------------------------------------------------- packages
def test_a_gradient_keeps_every_color(store, page_browser):
    doc = ui_vector.save_document(store, one_screen([box("band", "stack", [], height=40, fill={"type": "linear", "angle": 0, "stops": many_colors()})]))
    contents, _, _ = package(store, doc)
    (picture,) = (content for name, content in contents.items() if name.endswith(".png"))
    drawn = np.asarray(Image.open(io.BytesIO(picture)).convert("RGB")).astype(float)
    line, places = drawn[len(drawn) // 2], (np.arange(drawn.shape[1]) + 0.5) / drawn.shape[1]
    at, colors = [one for one, _ in many_colors()], np.array([[int(color[i:i + 2], 16) for i in (1, 3, 5)] for _, color in many_colors()])
    wanted = np.stack([np.interp(places, at, colors[:, i]) for i in range(3)], axis=1)
    assert np.abs(line - wanted).max() <= 12  # the px in which a color ends mixes both sides of it


@pytest.mark.parametrize("name", [*ALL, "ui.inventory_backpack", "ui.combat_hud"])
def test_a_screen_is_the_tree_of_the_document(store, page_browser, name):
    doc = project(store, name)
    contents, told, _ = package(store, doc)
    sheet = rules(contents)
    assert [screen["id"] for screen in told["screens"]] == [board["id"] for board in doc["artboards"]]
    for screen, board in zip(told["screens"], doc["artboards"]):
        root, made = expand(doc, board["root"]), loaded(contents, screen["path"].replace(".prefab", ".uxml"))
        above, order = parents(root), list(made.walk())
        around = {child: element for element in order for child in element.children}
        found = {id: made.find(path) for id, path in screen["nodes"].items()}
        assert list(found) == [node["id"] for node in walk(root)] and len(set(found.values())) == len(found)
        assert [order.index(one) for one in found.values()] == sorted(order.index(one) for one in found.values()), "the order of the tree is that of the focus"
        for node in walk(root):
            here, parent = found[node["id"]], above[node["id"]]
            if parent:
                assert found[parent["id"]].itself in _above(here, around)
                if parent["layout"] in ("row", "column"):  # Unity puts it into its place
                    assert styled(around[here], sheet)["flex-direction"] == parent["layout"] and not {"position", *"left top right bottom".split()} & styled(here, sheet).keys()
                elif parent["layout"] == "grid":
                    assert around[here].type == "StudioGrid" and around[here].attrs["columns"] == str(parent["columns"])
            if node["type"] == "control":
                assert here.itself.type == CONTROLS[node["role"]]
                assert "url" not in styled(here.itself, sheet).get("background-image", ""), "no control is a picture"
                if "range" in node:
                    assert [float(here.itself.attrs[key]) for key in ("low-value", "high-value", "value")] == [*node["range"], node["value"]]
                elif node["role"] == "toggle":
                    assert here.itself.attrs.get("value", "false") == ("true" if node.get("on") else "false") and here.itself.attrs.get("group") == node.get("group")
                assert here.itself.attrs.get("enabled", "true") == ("false" if node.get("disabled") else "true")
            if node["type"] == "text":
                assert here.attrs["text"] == node["text"]
            if "code" in node and "/" not in node["id"]:
                assert here.name == node["code"]
    assert {path for path in contents if path.startswith("components/") and path.endswith(".uxml")} == {f"components/{part['id']}.uxml" for part in doc["components"]}


def _above(element, around):
    while element := around.get(element):
        yield element


@pytest.mark.parametrize("name", ["dialogue", "recipes", "ui.combat_hud"])
def test_a_package_has_everything_it_refers_to(store, page_browser, name):
    contents, told, whole = package(store, project(store, name))
    ids = by_guid(whole)
    # Unity takes no notice of a file whose name begins with a dot.
    assert sorted(ids.values()) == sorted(place for place in whole if not place.endswith(".meta") and not posixpath.basename(place).startswith(".")), "every file has an identity of its own"
    classes = {one for place in contents if place.endswith(".uxml") for element in loaded(contents, place).walk() for one in element.classes}
    for place, content in contents.items():
        if place.endswith((".prefab", ".asset", ".uxml")):
            used = {guid for guid in re.findall(r"guid[:=] ?(\w{32})", content.decode()) if not re.fullmatch("0{16}[ef]0{15}", guid)}
            assert used <= ids.keys(), place
        if place.endswith((".uxml", ".uss")):
            found = REFERENCE.findall(content.decode())
            assert len(found) == len(re.findall(r"url\(|src=", content.decode())) and all(PurePosixPath(ids[guid]).stem == name for _, guid, name in found), place
            assert len({(PurePosixPath(ids[guid]).suffix, number) for number, guid, _ in found}) == len({PurePosixPath(ids[guid]).suffix for _, guid, _ in found})
        if place.endswith(".uss"):
            assert {one for selector in rules({place: content}) for one in re.findall(r"\.([\w-]+)", selector) if not one.startswith(("unity-", "studio-"))} <= classes, place
    assert {screen["path"] for screen in told["screens"]} <= contents.keys() and any(path.endswith(".ttf") for path in contents)
    assert b"SIL Open Font License" in contents["fonts/OFL.txt"] and told["licence"] == "commercial"


def test_texts_keep_their_key_and_come_in_every_language(store):
    field = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "placeholder": "Your name", "key": "ask"}
    small = one_screen([text("same", "Open", "plain", key="verb"), text("other", "Open", "plain", key="state"), field],
                       texts={"de": {"verb": "Öffnen", "state": "Offen", "ask": "Dein Name"}, "pt-BR": {"verb": "Abrir", "ask": "Seu nome"}})
    for doc in (small, ALL["dialogue"]()):
        contents, told, _ = package(store, ui_vector.save_document(store, doc))
        assert {table["language"]: {word["key"]: word["text"] for word in table["texts"]} for table in json.loads(contents["texts.json"])["languages"]} == doc["texts"]
        made = {one.attrs["text-key"]: one.attrs.get("text", one.attrs.get("placeholder-text")) for one in loaded(contents, told["screens"][0]["path"].replace(".prefab", ".uxml")).walk() if "text-key" in one.attrs}
        assert made.keys() == {key for words in doc["texts"].values() for key in words}
        assert made.get("verb") in (None, "Open") and made.get("ask") in (None, "Your name")


BUTTON = {"id": "it", "type": "control", "role": "button", "width": 120, "height": 40, "layout": "row", "children": [text("words", "Go", "plain")]}
SLIDER = {"id": "it", "type": "control", "role": "slider", "width": 40, "height": 200, "range": [0, 1], "value": 0, "step": 0.1, "toward": "up", "track": {"size": 4, "fill": "#FFFFFF"},
          "thumb": {"width": 20, "height": 20, "fill": "#FF0000"}}


@pytest.mark.parametrize("plain, change", [
    (BUTTON, {"blur": 8}), (SLIDER, {"step": 0}), ({"id": "it", "type": "image", "width": 40, "height": 40, "fit": "cover"}, {"shows": "a lamp in the rain"}), (text("it", "Tower", "plain"), {"text": "塔"}),
    (text("it", "Tower", "plain"), {"color": "#FFFFFF80"}), (BUTTON, {"opacity": 0.5}),
], ids=["blur", "any-value", "picture", "letters", "color", "opacity"])
def test_what_an_engine_shows_differently_is_said(store, plain, change):
    def notes(node):
        contents, told, _ = package(store, ui_vector.save_document(store, one_screen([node])))
        assert all(note in contents["README.md"].decode() for note in told["notes"])
        return told["notes"]

    if plain["type"] != "image":  # a place for a picture says what belongs there from the beginning
        assert notes({**plain, "turn": 5}) == []
    (note,) = notes({**plain, **change})
    assert "it" in note or change.get("text", "`Gamma`") in note


def test_letters_are_looked_for_as_they_are_shown(store):
    """The bundled font has the small letters, but not the one that Turkish makes of an i."""
    loud = {"big": {"size": 20, "weight": 600, "upper": True}}
    doc = document("Loud", [{"id": "loud", "name": "Loud", "x": 0, "y": 0, "width": 200, "height": 100, "root": box("root", "column", [text("it", "ili", "big", key="k")], height="fill", ink="#FFFFFF")}],
                   textStyles=loud, texts={"es": {"k": "ili"}})
    assert package(store, ui_vector.save_document(store, doc))[1]["notes"] == []
    (note,) = package(store, ui_vector.save_document(store, {**doc, "texts": {"tr": {"k": "ili"}}}))[1]["notes"]
    assert "İ" in note


def test_a_font_that_must_not_be_passed_on_is_only_named(store):
    data = bytearray(ui_files.DEFAULT_FACES[600].read_bytes())
    tables = {struct.unpack_from(">4s", data, place)[0]: place for place in range(12, 12 + 16 * struct.unpack_from(">H", data, 4)[0], 16)}
    rights, = struct.unpack_from(">L", data, tables[b"OS/2"] + 8)
    struct.pack_into(">H", data, rights + 8, 2)  # fsType: no embedding
    # Its names in Catalan, which come first by their number, and in English, by which systems know it.
    said = [(0x403, 1, "Seva"), (0x403, 2, "Negreta"), (0x409, 1, "Theirs"), (0x409, 2, "Bold")]
    names, words = struct.pack(">HHH", 0, len(said), 6 + 12 * len(said)), b""
    for language, kind, word in said:
        names += struct.pack(">HHHHHH", 3, 1, language, kind, 2 * len(word), len(words))
        words += word.encode("utf-16-be")
    struct.pack_into(">LL", data, tables[b"name"] + 8, len(data), len(names + words))
    font = ui_files.keep(store, bytes(data) + names + words)
    assert (font["family"], font["style"]) == ("Theirs", "Bold")
    doc = one_screen([text("free", "Open", "plain"), text("bound", "Open", "own")], fonts={"theirs": {"file": font["id"]}})
    doc["textStyles"] = {**SMALL, "own": {"size": 16, "weight": 600, "font": "theirs"}, "own2": {"size": 20, "weight": 600, "font": "theirs"}}
    contents, told, _ = package(store, ui_vector.save_document(store, doc))
    sheet = rules(contents)
    assert [path for path in contents if path.startswith("fonts/") and path.endswith(".ttf")] == ["fonts/IBM_Plex_Sans-400.ttf"]
    assert (sheet[".text-own"]["--studio-font-family"], sheet[".text-own"]["--studio-font-style"]) == ('"Theirs"', '"Bold"') and "-unity-font-definition" not in sheet[".text-own"]
    (note,) = told["notes"]
    assert "Theirs" in note and note in contents["README.md"].decode()


def test_lines_with_square_ends_look_the_same_with_flat_ones(store, page_browser):
    d = "M8 8l20 6h20M8 30a14 9 20 0 1 28 0m16 8s6 -20 14 0 14 0 14 0M60 8L80 8L70 20Zm30 4h0M88 30v14"

    def drawn(d, cap):
        line = {"id": "it", "type": "vector", "width": 400, "height": 200, "view": [100, 50], "ink": "#FFFFFF", "paths": [{"d": d, "stroke": {"width": 5, "cap": cap}}]}
        with look.view(store, {**ui_vector.EMPTY, **one_screen([line])}) as view:
            return Image.open(io.BytesIO(view.draw("small", size=(400, 300)))).convert("RGBA").getchannel("A")

    flat, longer = (ImageChops.difference(drawn(d, "square"), drawn(other, "butt")).getextrema()[1] for other in (d, paths.long_ends(d, 2.5)))
    assert flat == 255 and longer < 64  # smooth edges


STATES = {"hover": {"fill": "#224466"}, "pressed": {"scale": 0.9}}
PLATE = {"id": "plate", "name": "Plate", "root": {**BUTTON, "id": "plate", "fill": "#336699", "states": STATES, "children": [text("plate-text", "Go", "plain")]}}


def used(id, **changes):
    return {"id": id, "type": "use", "component": "plate", **({"set": changes} if changes else {})}


def test_a_component_is_a_template_and_an_instance_says_what_is_different(store, page_browser):
    parts = [used("same"), used("words", **{"plate-text": {"text": "Stop"}}), used("red", plate={"fill": "#AA2222"}), used("deep", plate={"shadow": {"x": 0, "y": 4, "blur": 0, "color": "#000000"}})]
    contents, told, _ = package(store, ui_vector.save_document(store, one_screen(parts, components=[PLATE])))
    made, sheet = loaded(contents, "small.uxml"), rules(contents)
    found = {id: made.find(path) for id, path in told["screens"][0]["nodes"].items() if "/" not in id}
    assert {id: one.instance for id, one in found.items() if id != "root"} == {"same": True, "words": True, "red": True, "deep": False}
    assert [one.itself.children[0].attrs["text"] for one in (found["same"], found["words"])] == ["Go", "Stop"]
    # What the states of the component say about the same property is said again: the rule of an instance would win over it.
    (outer,), (inner,) = found["red"].classes, [one for one in found["red"].itself.classes if one != "studio-control"]
    assert (sheet[f".{outer} .{inner}"]["background-color"], sheet[f".{outer} .{inner}:hover"]) == ("#AA2222", {"background-color": "#224466"})
    assert f".{outer} .{inner}:active" not in sheet and not any(selector.startswith("." + one + " ") for selector in sheet for one in found["same"].classes)
    # A shadow is one more element, which no template has room for.
    (note,) = told["notes"]
    assert "deep" in note and "red" not in note


# -------------------------------------------------------------------------------------------------------------- into a project
@pytest.mark.parametrize("version, status", [("2022.3.62f1", 422), ("6000.0.30f1", 422), ("6000.3.0f1", 200), ("6001.1.2f1", 200)])
def test_a_project_whose_editor_cannot_compile_the_scripts_is_left_alone(store, tmp_path, version, status):
    game = tmp_path / "game"
    (game / "ProjectSettings").mkdir(parents=True)
    (game / "ProjectSettings/ProjectVersion.txt").write_text(f"m_EditorVersion: {version}\n", encoding="utf-8")
    doc = ui_vector.save_document(store, one_screen([text("same", "Open", "plain")]))
    answer = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"}).post("/ui/send/unity", json={"projectId": doc["projectId"], "projectPath": str(game)})
    assert answer.status_code == status and (game / "Assets").exists() == (status == 200)
    assert status == 200 or answer.json()["code"] == "UI_UNITY_VERSION" and version in answer.json()["detail"]


def test_a_project_knows_an_interface_that_is_sent_again(store, tmp_path):
    game = tmp_path / "game"
    (game / "ProjectSettings").mkdir(parents=True)
    (game / "ProjectSettings/ProjectVersion.txt").write_text("m_EditorVersion: 6000.3.27f1\n", encoding="utf-8")
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})

    def send(**more):
        return client.post("/ui/send/unity", json={"projectPath": str(game), **more})

    def identities(folder):
        return {path.relative_to(folder).as_posix(): re.search(r"^guid: (\w+)", path.read_text(encoding="utf-8"), re.M)[1] for path in Path(folder).rglob("*.meta")}

    doc = project(store, "ring")
    whole, board = {"projectId": doc["projectId"]}, doc["artboards"][0]["id"]
    first = send(**whole).json()
    assert (first["ident"], first["reused"], first["shared"]) == (doc["projectId"], False, [SHARED.rstrip("/")])
    assert send(**whole).json()["reused"] is True
    known = identities(first["path"])
    client.post("/ui/operations", json={**whole, "operations": [{"on": "node", "op": "remove", "artboardId": "ring", "id": "pose-7"}]}).raise_for_status()
    second = send(**whole).json()
    assert (second["path"], second["updated"]) == (first["path"], True) and second["files"] != first["files"]
    now = identities(second["path"])
    assert now == {path: known[path] for path in now} and any(path.endswith(".prefab.meta") for path in now)

    # A project may have it a second time: as one screen alone, or unpacked from an archive.
    alone = send(**whole, artboardId=board).json()
    assert alone["ident"] == f"{doc['projectId']}/{board}" and alone["path"] != first["path"]
    unpacked = {re.search(rb"^guid: (\w+)", content, re.M)[1].decode(): path for path, content in package(store, doc)[2].items() if path.endswith(".meta")}
    assert not set(identities(alone["path"]).values()) & set(now.values())
    # The one with other identities refers to its own files.
    for folder in (first["path"], alone["path"]):
        mine = {*identities(folder).values(), *identities(game / SHARED).values()}
        for path in Path(folder).rglob("*.u[sx]*"):
            assert {guid for _, guid, _ in REFERENCE.findall(path.read_text(encoding="utf-8"))} <= mine
    assert {path for guid, path in unpacked.items() if guid in {*now.values(), *identities(game / SHARED).values()}} == {path for path in unpacked.values() if path.startswith(SHARED)}

    # What someone made of it in the game is not written over.
    (Path(first["path"]) / f"{board}.uss").write_text("mine", encoding="utf-8")
    refused = send(**whole)
    assert (refused.status_code, refused.json()["code"]) == (409, "FILES_CHANGED") and "重新发送" in (Path(first["path"]) / "README.md").read_text(encoding="utf-8")


# -------------------------------------------------------------------------------------------------------------- in the engine
FREE = {**SLIDER, "id": "any", "width": 200, "height": 40, "range": [-10, 30], "value": 10, "step": 0, "toward": "left"}
NAME = {"id": "name", "type": "control", "role": "input", "width": 200, "height": 40, "style": "plain", "most": 3}
SWITCH = {"id": "on", "type": "control", "role": "toggle", "width": 60, "height": 30, "fill": "#334455"}


def block(id, width, height, fill, **k):
    return {"id": id, "type": "box", "width": width, "height": height, "fill": fill, **k}


def shapes():
    """Paint that reaches past its box, ends sharply or lies in round corners, without a text, and nothing to see through."""
    past = {**BUTTON, "id": "past", "layout": "stack", "fill": "#D9E2EC", "radius": 14, "shadow": {"x": 4, "y": 6, "blur": 0, "spread": 2, "color": "#102A43"},
            "children": [block("wing", 180, 16, "#3EBD93", place={"x": "center", "y": "center"})]}
    ends = {"type": "linear", "angle": 0, "stops": [[0, "#DE3A11"], [0.5, "#DE3A11"], [0.5, "#FFFFFF"], [1, "#2E86AB"]]}
    fine = {"color": "#102A43", "width": 1.5}
    clipped = box("window", "stack", [block("leaf", 90, 40, "#DE3A11", turn=35, place={"x": "end", "y": "end", "dx": 10})], width=120, height=60, clip=True, radius=[30, 0, 30, 0], fill="#F0B429", stroke=fine)
    ring = {"id": "ring", "type": "vector", "width": 100, "height": 60, "view": [100, 60], "ink": "#102A43",
            "paths": [{"d": "M5 5H95V55H5Z M25 15H75V45H25Z", "evenodd": True}, {"d": "M35 30h30", "stroke": {"width": 12, "cap": "square"}}]}
    spike = {"id": "spike", "type": "vector", "width": 80, "height": 60, "view": [80, 60], "ink": "#DE3A11", "paths": [{"d": "M5 22L45 30L5 38", "stroke": {"width": 20}}]}
    lean = {**ends, "angle": 150}
    rows = [box("top", "row", [past, block("flat", "fill", 40, ends, radius=12, stroke=fine), block("lean", "fill", 40, lean, stroke={"color": "#102A43", "width": [12, 1, 1, 4]})], gap=40, padding=[40, 0, 0, 0]), box("low", "row", [clipped, ring, spike], gap=16)]
    return picture("shapes", rows)


def veils():
    """Paint that lets through what is behind it."""
    ring = {"id": "ring", "type": "vector", "width": 100, "height": 60, "view": [100, 60], "ink": "#102A4380", "paths": [{"d": "M5 5H95V55H5Z M25 15H75V45H25Z", "evenodd": True}]}
    pale = box("pale", "stack", [block("one", 60, 40, "#DE3A11"), block("two", 60, 40, "#2E86AB", place={"dx": 30, "dy": 15})], width=100, height=60, opacity=0.5)
    soft = block("soft", 100, 60, "#FFFFFF", radius=12, shadow={"x": 0, "y": 8, "blur": 20, "spread": -2, "color": "#000000A0"})
    glow = block("glow", "fill", 50, {"type": "radial", "stops": [[0, "#FFFFFF"], [0.6, "#829AB1"], [0.6, "#DE3A11"], [1, "#102A4300"]]})
    return picture("veils", [box("top", "row", [ring, pale, soft], gap=16), glow])


def picture(name, rows):
    return document(name, [{"id": name, "name": name, "x": 0, "y": 0, "width": 400, "height": 200, "root": box("root", "column", rows, height="fill", gap=30, padding=20, fill="#EEF2F6")}])


def words():
    """Texts and cells that have more or less in them than there is room for."""
    long = "A text that goes on and on, and has to end with dots in the last of the three lines that it may have here"
    cell = box("cell", "column", [text("cap", "Cap", "plain")], width="fill", padding=4)
    grid = {"id": "cells", "type": "repeat", "component": "cell", "layout": "grid", "columns": 3, "gap": 8, "width": "fill", "height": "hug", "items": [{"cap": {"text": one}} for one in ("a", "A caption that does not fit", "c", "d")]}
    row = box("row", "row", [text(f"w{i}", word, "plain") for i, word in enumerate(("one", "word", "beside", "the", "other", "and", "so", "on"))], gap=6)
    return one_screen([text("none", "", "plain"), text("long", long, "plain", width=180, wrap=True, lines=3, overflow="ellipsis"), text("most", "Words up to a limit", "plain", wrap=True, max=[90, None]), grid, row,
                       text("snug", "Large enough", "plain", overflow="shrink"), text("tall", "An extraordinary word", "plain", width=80, wrap=True, lines=3, overflow="shrink")],
                      components=[{"id": "cell", "name": "Cell", "root": cell}])


SCREENS = {**ALL, "keys": lambda: one_screen([{**BUTTON, "id": "off", "disabled": True}, {**box("away", "column", [{**BUTTON, "id": "gone", "children": []}]), "hidden": True}, FREE,
                                              {**NAME, "focus": {"left": "on", "down": "off"}}, SWITCH]),
           "parts": lambda: one_screen([used("plain"), used("red", plate={"fill": "#AA2222"}), used("still", plate={"fill": "#AA2222"})], components=[PLATE]), "shapes": shapes, "veils": veils, "words": words}
ORDER = ["tabs/1", "tabs/2", "master-slider", "speech-switch", "shake-switch", "size-slider", "callsign-field", "reset-button", "apply-button"]
# Steps, some of what is heard, values in the end, and which control has the focus then.
PLAYS = {
    "settings": ([*[["Next", ""]] * len(ORDER), ["click", "tabs/1"], ["click", "reset-button"], ["focus", "master-slider"], ["Right", ""], ["Up", ""], ["Down", ""]],
                 [*([id, "focused", True] for id in ORDER), ["tabs/1", "value", True], ["tabs/0", "value", False], ["tabs/1", "focused", True],
                  ["reset-button", "clicked", None], ["reset-button", "focused", True], ["master-slider", "focused", True], ["master-slider", "value", 75],
                  ["tabs/2", "focused", True], ["master-slider", "focused", True]],  # the nearest ones, although they do not lie straight ahead
                 {"tabs/0": False, "tabs/1": True, "tabs/2": False}, "master-slider"),
    "recipes": ([["click", "go-likes"], ["click", "filter"]], [["go-likes", "value", True], ["go-book", "value", False], ["filter", "clicked", None]],
                {"go-book": False, "go-fire": False, "go-likes": True}, "filter"),
    "dialogue": ([["Down", ""], ["submit", ""]], [["answers/1", "clicked", None]], {}, "answers/1"),
    # The focus starts where it can be. A value that has no steps moves with the keys all the same, and to the left it grows here. No more than three letters fit.
    # Down leads out of the field, although the control that it names cannot have the focus.
    "keys": ([["focus", "any"], ["Left", ""], ["focus", "name"], ["type Ada B", ""], ["Down", ""], ["submit", ""]], [["any", "value", 12], ["name", "value", "Ada"], ["on", "focused", True], ["on", "value", True]], {"on": True}, "on"),
    "parts": ([["hover", "red"]], [], {}, "plain"),
}


@pytest.mark.skipif(not UNITY, reason="needs ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor")
def test_unity_lays_it_out_as_the_workshop_does_and_answers_a_player(store, tmp_path, page_browser):
    game = tmp_path / "game"
    for folder in ("Assets", "Packages", "ProjectSettings"):
        (game / folder).mkdir(parents=True)
    (game / "ProjectSettings/ProjectVersion.txt").write_text("m_EditorVersion: 6000.3.27f1\n", encoding="utf-8")
    modules = ("uielements", "vectorgraphics", "imageconversion", "jsonserialize")
    (game / "Packages/manifest.json").write_text(json.dumps({"dependencies": {f"com.unity.modules.{name}": "1.0.0" for name in modules}}), encoding="utf-8")
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})
    jobs, wanted, drawn = [], [], {}
    for name in SCREENS:
        doc = ui_vector.save_document(store, SCREENS[name]())
        sent = client.post("/ui/send/unity", json={"projectId": doc["projectId"], "projectPath": str(game)}).json()
        folder = Path(sent["path"])
        with look.view(store, doc) as view:
            if name in ("shapes", "veils"):
                drawn[name] = Image.open(io.BytesIO(view.draw(name))).convert("RGB")
            for screen, board in zip(json.loads((folder / "interface.json").read_text(encoding="utf-8"))["screens"], doc["artboards"]):
                sizes = [(board["width"], board["height"]), *map(tuple, board.get("also", []))]
                for size, locale, times in [*((size, None, 1) for size in sizes), *((sizes[0], locale, 1) for locale in doc["texts"] if locale == "de"), (sizes[0], None, 2)]:
                    jobs.append({"prefab": f"{folder.relative_to(game).as_posix()}/{screen['path']}", "nodes": [{"id": id, "path": path} for id, path in screen["nodes"].items()],
                                 "width": size[0] * times, "height": size[1] * times, "locale": locale or "", "png": f"{name}.png" if name in drawn and times == 1 else "", "linear": name == "shapes",
                                 "steps": [{"what": what, "on": on} for what, on in PLAYS[name][0]] if name in PLAYS and times == 2 else []})
                    rows, tree = view.measure(board["id"], size=size, locale=locale)["nodes"], list(walk(expand(doc, board["root"])))
                    letters = {node["id"]: doc["textStyles"][node["style"]]["size"] for node in tree if node.get("overflow") == "shrink"}
                    wanted.append((name, times, [{**row, "size": letters.get(row["id"])} for row in rows], board.get("focus"), tree))
    (game / "jobs.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    (game / "Assets/Probe.cs").write_bytes((HELPERS / "unity_ui_probe.cs").read_bytes())
    subprocess.run([UNITY, "-batchmode", "-projectPath", str(game), "-executeMethod", "Probe.Run", "-logFile", str(game / "log.txt")], timeout=900)
    out = json.loads((game / "out.json").read_text(encoding="utf-8"))
    # The search index of the editor stumbles over a project that is as small as this one.
    assert [one for one in out["wrong"] if "UnityEditor.Search." not in one] == []
    done = {}
    for job, (name, times, rows, focus, tree), answer in zip(jobs, wanted, out["answers"], strict=True):
        where = (name, job["width"], job["locale"])
        usable = [node["id"] for node in tree if node["type"] == "control" and node["role"] != "progress" and not node.get("disabled")]
        assert {node for node, got in answer["nodes"].items() if got["focusable"]} == {*usable}, where
        assert (answer["scale"], answer["first"]) == (times, focus or next((node for node in usable if answer["nodes"][node]["visible"]), None)), where
        if not job["steps"]:
            for row in rows:
                got = answer["nodes"][row["id"]]
                assert got["visible"] or not row["visible"], (*where, row["id"])
                near = [2, 2, max(2, 0.015 * row["rect"][2]) if row["type"] == "text" else 2, 2]  # letters are not equally wide in both
                assert not row["visible"] or all(abs(a - b) <= most for a, b, most in zip(got["rect"], row["rect"], near)), (*where, row["id"], got["rect"], row["rect"])
                if row["size"]:  # smaller only where it has to be; the letters are not equally wide in both
                    assert abs(got["size"] / row["size"] - row["shrunk"]) <= (0.08 if row["shrunk"] < 0.999 else 0), (*where, row["id"], got["size"], row["shrunk"])
        else:
            _, heard, on, last = PLAYS[name]
            assert [event for event in answer["heard"] if event in heard] == heard, answer["heard"]
            assert {node: answer["nodes"][node]["value"] for node in on} == on
            assert answer["last"] == last, where
            done[name] = answer["nodes"]
    assert [done["parts"][id]["fill"] for id in ("plain", "red", "still")] == ["#336699FF", "#224466FF", "#AA2222FF"]
    for name, picture in drawn.items():
        apart = ImageChops.difference(picture, Image.open(game / f"{name}.png").convert("RGB")).convert("L")
        assert sum(apart.histogram()[40:]) < 0.003 * apart.width * apart.height, (name, "the same picture but for the edges")
