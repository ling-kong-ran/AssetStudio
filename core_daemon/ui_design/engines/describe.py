"""One description of an interface that all engines start from: every name looked up, every component in its place.

    design = describe(store, document, board_ids)

Nodes are those of `tree.expand`, with the fields of the format in one plain shape each, so that an engine never asks how a
person wrote them:

    color                   "#RRGGBBAA"
    fill                    None is not there; a color, or {type, angle?, stops: [[position, color], ...]}
    padding, slice, stroke.width    [left, top, right, bottom]
    radius                  [top left, top right, bottom right, bottom left]
    gap                     [between columns, between rows]
    min, max                [width or None, height or None]
    text color, input ink   always there. `inherits` says that it came from the ink around the node
    vector                  `view` and `paths`, also for an icon; a path without its own color has none, and `ink` is that color
    from                    id of the component this is an instance of
    repeats                 id of the component whose instances are the children

`Component.root` is the component as it is before any instance changes it, with the ink of its first use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from ...i18n import tr
from ...store import Problem, Store
from .. import files
from ..schema import STATE, fields_of, icons
from ..tree import children_of, expand, parents, walk

LINE_HEIGHT = 1.25
STATE_ORDER = ("selected", "hover", "focused", "pressed", "disabled")
Node = dict[str, Any]


@dataclass(frozen=True)
class Face:
    """A font file. One that must not be passed on is only named, and the game needs a font of that family itself."""
    name: str
    family: str
    style: str
    weight: int
    source: Path
    embeddable: bool
    licence: str
    ascent: float  # as shares of the size
    descent: float


@dataclass(frozen=True)
class Style:
    face: Face
    size: float
    line: float  # px from one line to the next
    spacing: float
    upper: bool


@dataclass(frozen=True)
class Screen:
    id: str
    name: str
    sizes: list[tuple[float, float]]  # the one it was drawn for, then the others it has to work on, all in the same px
    focus: str | None
    root: Node


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    root: Node


@dataclass
class Design:
    ident: str
    name: str
    screens: list[Screen]
    components: list[Component]  # one that is inside of another comes before it
    styles: dict[str, Style]
    texts: dict[str, dict[str, str]]  # by language and key, only what the screens show
    pictures: dict[str, Path]  # by file id
    notes: list[str] = field(default_factory=list)
    lacking: dict[str, str] = field(default_factory=dict)  # letters of the texts that a font does not have, by family

    def trees(self) -> Iterator[Node]:
        for part in (*self.components, *self.screens):
            yield part.root


def describe(store: Store, document: dict[str, Any], board_ids: Sequence[str] | None = None) -> Design:
    boards = {board["id"]: board for board in document["artboards"]}
    unknown = [name for name in board_ids or () if name not in boards]
    if unknown:
        raise Problem(404, tr("没有画板 {id}", id=", ".join(unknown)), code="UI_ARTBOARD")
    inks: dict[str, str | None] = {}
    screens = [_screen(document, boards[name], inks) for name in board_ids or boards]
    parts = {part["id"]: part for part in document["components"]}
    components = [Component(name, parts[name]["name"], _tree(document, parts[name]["root"], inks.get(name), {})) for name in _in_order(parts, inks)]
    used = [node for screen in screens for node in walk(screen.root)]
    design = Design(document["projectId"], document["name"], screens, components, _styles(store, document, used), _texts(document, used), {})
    _pictures(store, design, used)
    _letters(design, used)
    return design


def _screen(document, board, inks) -> Screen:
    root = _tree(document, board["root"], None, inks)
    sizes = [(board["width"], board["height"]), *(tuple(size) for size in board.get("also") or ())]
    return Screen(board["id"], board["name"], list(dict.fromkeys(sizes)), board.get("focus") or _first(root), root)


def _first(node: Node) -> str | None:
    """The first control that can have the focus."""
    if node.get("hidden"):
        return None
    if node["type"] == "control" and node["role"] != "progress" and not node.get("disabled"):
        return node["id"]
    return next(filter(None, map(_first, children_of(node))), None)


def _in_order(parts, used) -> list[str]:
    """These components and those inside of them, which come first."""
    done: list[str] = []

    def add(name):
        for node in walk(parts[name]["root"]):
            if node["type"] in ("use", "repeat"):
                add(node["component"])
        if name not in done:
            done.append(name)

    for name in used:
        add(name)
    return done


# -------------------------------------------------------------------------------------------------------------- nodes
def _tree(document, root, ink, inks) -> Node:
    """`inks` learns the ink that lies around the first use of every component."""
    tree = expand(document, root)
    plain = _Plain(document)

    def visit(node, ink):
        if node.get("from") and any(child.get("from") == node["from"] for child in children_of(node)):
            node["repeats"] = node.pop("from")  # a component never holds itself, so these are the items of a repeat
        if "from" in node:
            inks.setdefault(node["from"], ink)
        icon = icons()[node.pop("icon")] if "icon" in node else {}
        fields = fields_of(node)
        for name, value in [*icon.items(), *node.items()]:
            node[name] = plain.value(value, fields[name]) if name in fields else value
        own = "color" if node["type"] == "text" else "ink"
        if own in node:
            ink = node[own]
        elif ink is not None and (node["type"] in ("text", "vector") or node.get("role") == "input"):
            node |= {own: ink, "inherits": True}
        for child in children_of(node):
            visit(child, ink)

    visit(tree, ink)
    return tree


class _Plain:
    """Values of the fields as the head of this module says them, by the kind that the tables of the format give a field."""

    def __init__(self, document):
        self.colors, self.numbers = document["colors"], document["numbers"]
        self.kinds = dict(tone=self.tone, paint=self.paint, amount=self.amount, size=self.size, sides=self.four, corners=self.four, gaps=self.two,
                          limits=lambda value, spec: [None if one is None else self.amount(one, spec) for one in value],
                          group=lambda value, spec: self.fields(value, spec["fields"]), rows=lambda value, spec: [self.fields(row, spec["fields"]) for row in value],
                          states=lambda value, spec: {state: self.fields(look, STATE) for state, look in value.items()},
                          parts=lambda value, spec: {name: self.fields(look, STATE) for name, look in value.items()})

    def value(self, value, spec):
        return self.kinds[spec["type"]](value, spec) if spec["type"] in self.kinds and value is not None else value

    def fields(self, value, specs):
        return {name: self.value(one, specs[name]) for name, one in value.items()}

    def tone(self, value, spec=None):
        value = self.colors[value[1:]] if value.startswith("$") else value
        return (value + "FF" if len(value) == 7 else value).upper()

    def paint(self, value, spec):
        return self.tone(value) if isinstance(value, str) else {**value, "stops": [[at, self.tone(color)] for at, color in value["stops"]]}

    def amount(self, value, spec=None):
        return self.numbers[value[1:]] if isinstance(value, str) else value

    def size(self, value, spec):
        return value if value in ("fill", "hug") else self.amount(value)

    def four(self, value, spec):
        return [self.amount(one) for one in (value if isinstance(value, list) else [value] * 4)]

    def two(self, value, spec):
        return [self.amount(one) for one in (value if isinstance(value, list) else [value] * 2)]


# -------------------------------------------------------------------------------------------------------------- states
def looks(control: Node) -> list[tuple[str, dict[str, Node]]]:
    """What the states of a control change, as [(state, {id of a node: fields})], to be applied from first to last for the
    states it is in, later ones over earlier ones. The ink of a state stands at the texts, vectors and inputs that take it.

    A state comes twice when that is the only way to say it: the ink of a part goes before the ink around it, whatever the
    order of the two states."""
    rows = []  # (depth, order of the state, id, fields)
    above = parents(control)
    depth = {None: -1}
    for node in walk(control):
        depth[node["id"]] = depth[above[node["id"]] and above[node["id"]]["id"]] + 1
    for order, state in enumerate(STATE_ORDER):
        patch = (control.get("states") or {}).get(state)
        if patch is None:
            continue
        parts = {control["id"]: {name: value for name, value in patch.items() if name != "parts"}, **patch.get("parts", {})}
        for node in walk(control):
            change = dict(parts.get(node["id"], {}))
            ink = change.pop("ink", None)
            if change:
                rows.append((0, order, node["id"], change))
            for taker, name in _takers(node) if ink else ():
                rows.append((depth[node["id"]], order, taker, {name: ink}))
    set_at: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for deep, order, name, change in rows:
        for one in change:
            set_at.setdefault((name, one), []).append((deep, order))
    apart = any(a[0] < b[0] and a[1] > b[1] for places in set_at.values() for a in places for b in places)
    out: dict[tuple[int, int], dict[str, Node]] = {}
    for deep, order, name, change in rows:
        out.setdefault((deep if apart else 0, order), {}).setdefault(name, {}).update(change)
    return [(STATE_ORDER[order], changes) for (_, order), changes in sorted(out.items())]


def _takers(node) -> Iterator[tuple[str, str]]:
    """The nodes that show the ink of this one, each with the field it is in."""
    if node["type"] == "text":
        yield node["id"], "color"
    elif node["type"] == "vector" or node.get("role") == "input":
        yield node["id"], "ink"
    for child in children_of(node):
        if child.get("inherits") or "ink" not in child and "color" not in child:
            yield from _takers(child)


# -------------------------------------------------------------------------------------------------------------- texts, fonts, pictures
def _texts(document, used) -> dict[str, dict[str, str]]:
    keys = dict.fromkeys(node["key"] for node in used if "key" in node)
    return {locale: {key: table[key] for key in keys if key in table} for locale, table in document["texts"].items() if keys}


def _styles(store, document, used) -> dict[str, Style]:
    faces: dict[str, Face] = {}
    out = {}
    for name in dict.fromkeys(node["style"] for node in used if "style" in node):
        style = document["textStyles"][name]
        if style.get("font"):
            file_id = document["fonts"][style["font"]]["file"]
            source = files.find(store, file_id)
            if source is None:
                raise Problem(409, tr("字体文件不见了：{font}。请重新添加，或给文字样式换一个字体", font=style["font"]), code="UI_FILE")
        else:
            source = files.DEFAULT_FACES[min(files.DEFAULT_FACES, key=lambda weight: abs(weight - style["weight"]))]
        face = faces.get(str(source)) or faces.setdefault(str(source), _face(source, faces.values()))
        out[name] = Style(face, style["size"], style["size"] * style.get("lineHeight", LINE_HEIGHT), style.get("spacing", 0), bool(style.get("upper")))
    return out


def _face(source: Path, others) -> Face:
    data = source.read_bytes()
    about, (ascent, descent) = files.font(data), files.extents(data)
    name = f"{file_name(about['family'])}-{about['weight']}"
    taken = {face.name for face in others}
    name = next(one for one in (name, f"{name}-{source.stem}") if one + source.suffix not in taken)
    return Face(name + source.suffix, about["family"], about["style"], about["weight"], source, about["embeddable"], files.licence(data), ascent, descent)


def file_name(text: str) -> str:
    """Letters and digits of any script, for files that every system can hold."""
    return "_".join("".join(c if c.isalnum() or c == "-" else " " for c in text).split())[:60].strip("_-") or "_"


def _pictures(store, design, used):
    lost = {}
    for node in used:
        if node["type"] != "image":
            continue
        source = files.find(store, node["asset"]) if "asset" in node else None
        if source:
            design.pictures[node["asset"]] = source
        else:
            lost[node["id"]] = node.get("shows") or node["asset"]
    design.notes += [tr("还没有图片，留了空位：{node}（{shows}）", node=name, shows=shows) for name, shows in lost.items()]


def _letters(design, used):
    """Letters that no font of the document has."""
    lacking: dict[str, set[str]] = {}
    for node in used:
        words = {None: (node.get("text") or "") + (node.get("placeholder") or ""), **{language: table.get(node.get("key"), "") for language, table in design.texts.items()}}
        if "style" in node:
            face = design.styles[node["style"]].face
            if design.styles[node["style"]].upper and node["type"] == "text":  # an input shows what is typed
                words = {language: _capitals(word, language) for language, word in words.items()}
            known = files.letters(face.source)
            lacking.setdefault(face.family, set()).update(c for word in words.values() for c in word if c.isprintable() and ord(c) not in known)
    design.lacking = {family: "".join(sorted(letters))[:40] for family, letters in lacking.items() if letters}


def _capitals(word: str, language: str | None) -> str:
    """As Unicode says it for the languages (SpecialCasing.txt)."""
    return (word.replace("i", "İ") if language and language.split("-")[0] in ("tr", "az") else word).upper()


# -------------------------------------------------------------------------------------------------------------- helpers for engines
def spots(stops: list, steps: int = 8) -> list[tuple[float, str]]:
    """Stops of a gradient for engines that mix color and alpha apart: where the color changes together with the alpha,
    there are stops between, so that it looks as in the document, which mixes them multiplied."""
    out = []
    for (at, one), (to, two) in zip(stops, stops[1:]):
        a, b = channels(one), channels(two)
        out.append((at, one))
        if a[3] != b[3] and a[:3] != b[:3]:
            for i in range(1, steps):
                t = i / steps
                alpha = a[3] + (b[3] - a[3]) * t
                mixed = [(x * a[3] * (1 - t) + y * b[3] * t) / alpha for x, y in zip(a[:3], b[:3])] if alpha else a[:3]
                out.append((at + (to - at) * t, tone(*mixed, alpha)))
    return [*out, (stops[-1][0], stops[-1][1])]


def channels(color: str) -> tuple[float, float, float, float]:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5, 7))


def tone(*parts: float) -> str:
    return "#" + "".join(f"{round(max(0.0, min(1.0, part)) * 255):02X}" for part in parts)


def whole(value: float) -> int:
    """Nearest whole px, halves up, as browsers round."""
    return math.floor(value + 0.5)
