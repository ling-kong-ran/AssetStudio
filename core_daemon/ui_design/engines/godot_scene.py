"""Scenes and resources of Godot as text. The makers in godot.py put `Item`s into each other; what a component's scene already
says is left out where an instance of it stands, so that only the differences are written there."""

from __future__ import annotations

import json
import posixpath
from dataclasses import dataclass, field
from typing import Any, Iterator


class Raw(str):
    """A value as Godot writes it."""


@dataclass(frozen=True)
class File:
    """A file of the package, by its path below the folder, or of the project (res://)."""
    path: str
    type: str


@dataclass
class Made:
    """A resource inside of the file. Equal ones are written once; `own` keeps one apart that is changed while the game runs."""
    type: str
    props: dict[str, Any]
    own: str = ""


@dataclass
class Item:
    type: str
    name: str
    props: dict[str, Any] = field(default_factory=dict)
    children: list[Item] = field(default_factory=list)
    id: str | None = None  # of the node of the document it stands for
    of: str | None = None  # component it is an instance of
    scene: File | None = None  # scene of its own that it is an instance of, with these properties and children added
    nodes: tuple[str, ...] = ()  # properties of a script that hold a node, given by its path

    def walk(self, path: str = ".") -> Iterator[tuple[str, Item]]:
        """Every item with its path as seen from this one."""
        yield path, self
        for child in self.children:
            yield from child.walk(child.name if path == "." else f"{path}/{child.name}")


def color(value: str) -> Raw:
    return Raw("Color(" + ", ".join(f"{int(value[i:i + 2], 16) / 255:.6g}" for i in (1, 3, 5, 7)) + ")")


def name(value: str) -> Raw:
    return Raw("&" + json.dumps(value, ensure_ascii=False))


def path(value: str) -> Raw:
    return Raw(f"NodePath({json.dumps(value, ensure_ascii=False)})")


# What a property is when a scene does not say it, for those that differ between a component and an instance of it.
_SHARED = {
    "visible": True, "modulate": Raw("Color(1, 1, 1, 1)"), "self_modulate": Raw("Color(1, 1, 1, 1)"), "clip_contents": False, "clip_children": 0, "material": None,
    "unique_name_in_owner": False, "custom_minimum_size": (0, 0), "custom_maximum_size": (-1, -1), "propagate_maximum_size": True, "size_flags_horizontal": 1, "size_flags_vertical": 1,
    "size_flags_stretch_ratio": 1, "anchor_left": 0, "anchor_top": 0, "anchor_right": 0, "anchor_bottom": 0, "offset_left": 0, "offset_top": 0, "offset_right": 0,
    "offset_bottom": 0, "grow_horizontal": 1, "grow_vertical": 1, "mouse_filter": 0, "focus_mode": 0, "layout_direction": 0, "theme_type_variation": Raw('&""'),
    "translation_context": Raw('&""'), "offset_transform_enabled": False, "offset_transform_position": (0, 0), "offset_transform_rotation": 0,
    "offset_transform_visual_only": True, "offset_transform_scale": (1, 1), "show_behind_parent": False, "theme": None, "script": None, "texture": None,
    "focus_next": Raw('NodePath("")'), "focus_previous": Raw('NodePath("")'), "focus_neighbor_left": Raw('NodePath("")'), "focus_neighbor_top": Raw('NodePath("")'),
    "focus_neighbor_right": Raw('NodePath("")'), "focus_neighbor_bottom": Raw('NodePath("")'),
}
_BUTTON = {"focus_mode": 2, "toggle_mode": False, "button_pressed": False, "button_group": None, "disabled": False}
_RANGE = {"min_value": 0, "max_value": 100, "value": 0}
_BOX = {"alignment": 0}
_TYPES = {
    "Button": _BUTTON,
    "Label": {"text": "", "mouse_filter": 2, "size_flags_vertical": 4, "horizontal_alignment": 0, "uppercase": False, "autowrap_mode": 0, "text_overrun_behavior": 0,
              "clip_text": False, "max_lines_visible": -1, "largest": 16, "wide": False, "high": False},  # the last three: studio_fit_label.gd
    "LineEdit": {"text": "", "placeholder_text": "", "max_length": 0, "editable": True, "focus_mode": 2},
    "HSlider": {**_RANGE, "step": 1, "editable": True, "focus_mode": 2, "size_flags_vertical": 0},
    "VSlider": {**_RANGE, "step": 1, "editable": True, "focus_mode": 2, "size_flags_horizontal": 0},
    "ProgressBar": {**_RANGE, "step": 0.01, "fill_mode": 0, "show_percentage": True, "size_flags_vertical": 0},
    "HBoxContainer": {**_BOX, "mouse_filter": 1}, "VBoxContainer": {**_BOX, "mouse_filter": 1}, "HFlowContainer": {**_BOX, "mouse_filter": 1},
    "GridContainer": {"columns": 1, "mouse_filter": 1}, "MarginContainer": {"mouse_filter": 1}, "ScrollContainer": {"mouse_filter": 1, "clip_contents": True, "follow_focus": False, "horizontal_scroll_mode": 1, "vertical_scroll_mode": 1},
    "TextureRect": {"expand_mode": 0, "stretch_mode": 0, "mouse_filter": 1}, "NinePatchRect": {"mouse_filter": 2}, "Panel": {}, "PanelContainer": {}, "Control": {},
    # studio_look.gd
    "Node": {"looks": [], "styles": {}, "keeps": {}, "seconds": 0.0, "transition": 0, "ease": 2, "content": Raw('NodePath("")'), "least": (0, 0), "wider": False, "higher": False},
}


def default(kind: str, prop: str) -> Any:
    if prop.startswith("theme_override_"):
        return None  # takes the override away
    return _TYPES[kind][prop] if prop in _TYPES[kind] else _SHARED[prop]


# -------------------------------------------------------------------------------------------------------------- text
class _Text:
    """One file: collects the resources its values need."""

    def __init__(self, place: str):
        self.folder = posixpath.dirname(place)
        self.outside: dict[File, str] = {}
        self.inside: dict[str, tuple[str, str]] = {}  # type and lines of a resource -> its id, the text

    def value(self, value: Any) -> str:
        if isinstance(value, Raw):
            return value
        if isinstance(value, File):
            number = self.outside.setdefault(value, str(len(self.outside) + 1))
            return f'ExtResource("{number}")'
        if isinstance(value, Made):
            return self.made(value)
        if isinstance(value, tuple):
            return f"Vector{len(value)}(" + ", ".join(map(self.value, value)) + ")"
        if isinstance(value, dict):
            return "{" + ", ".join(f"{self.value(key)}: {self.value(one)}" for key, one in value.items()) + "}"
        if isinstance(value, list):
            return "[" + ", ".join(map(self.value, value)) + "]"
        if isinstance(value, float):
            return f"{value:.6g}" if value != int(value) else f"{value:.1f}"
        return json.dumps(value, ensure_ascii=False)

    def lines(self, props: dict[str, Any]) -> list[str]:
        return [f"{prop} = {self.value(value)}" for prop, value in props.items()]

    def made(self, one: Made) -> str:
        lines = self.lines(one.props)
        key = "\n".join((one.type, one.own, *lines))
        if key not in self.inside:
            ident = f"{one.type}_{len(self.inside) + 1}"
            self.inside[key] = (ident, "\n".join((f'[sub_resource type="{one.type}" id="{ident}"]', *lines, "")))
        return f'SubResource("{self.inside[key][0]}")'

    def whole(self, head: str, body: list[str]) -> bytes:
        def address(file):
            return file.path if file.path.startswith("res://") else posixpath.relpath(file.path, self.folder or ".")

        outside = [f'[ext_resource type="{file.type}" path="{address(file)}" id="{number}"]' for file, number in self.outside.items()]
        return "\n".join([head, "", *outside, "", *(text for _, text in self.inside.values()), *body, ""]).encode()


def resource(place: str, one: Made) -> bytes:
    text = _Text(place)
    return text.whole(f'[gd_resource type="{one.type}" format=3]', ["[resource]", *text.lines(one.props)])


def scene(place: str, root: Item, components: dict[str, tuple[str, Item]]) -> bytes:
    """`components`: the scenes that are there already, by id, each with its path and nodes."""
    text, body, opened = _Text(place), [], []

    def write(item, parent):
        here = item.name if parent == "." else f"{parent}/{item.name}"
        here = "." if parent is None else here
        where = "" if parent is None else f' parent="{parent}"'
        known = components.get(item.of)
        if known and _alike(item, known[1]):
            head = f"[node name={json.dumps(item.name, ensure_ascii=False)}{where} instance={text.value(File(known[0], 'PackedScene'))}]"
            body.extend([head, *text.lines(_changed(item, known[1])), ""])
            changes = [(path, one, changed) for (path, one), (_, base) in zip(item.walk(), known[1].walk()) if path != "." and (changed := _changed(one, base))]
            for at, one, changed in changes:
                below = posixpath.dirname(at)
                full = "/".join(part for part in (here, below) if part and part != ".") or "."
                body.extend([f"[node name={json.dumps(one.name, ensure_ascii=False)} parent={json.dumps(full, ensure_ascii=False)}]", *text.lines(changed), ""])
                opened.extend(path for path in _instances(item, at, here) if path != "." and path not in opened)
            return
        kind = f"instance={text.value(item.scene)}" if item.scene else f'type="{item.type}"'
        held = f' node_paths=PackedStringArray({", ".join(map(json.dumps, item.nodes))})' if item.nodes else ""
        body.extend([f"[node name={json.dumps(item.name, ensure_ascii=False)} {kind}{where}{held}]", *text.lines(item.props), ""])
        for child in item.children:
            write(child, "." if parent is None else here)

    write(root, None)
    return text.whole("[gd_scene format=3]", [*body, *(f"[editable path={json.dumps(path, ensure_ascii=False)}]" for path in opened)])


def _alike(one: Item, base: Item) -> bool:
    """Whether the scene of a component has the same nodes in the same places."""
    return (one.type == base.type and len(one.children) == len(base.children)
            and all(a.name == b.name and a.of == b.of and _alike(a, b) for a, b in zip(one.children, base.children)))


def _changed(one: Item, base: Item) -> dict[str, Any]:
    missing = {prop: default(one.type, prop) for prop in base.props if prop not in one.props}
    return {**{prop: value for prop, value in one.props.items() if prop not in base.props or base.props[prop] != value}, **missing}


def _instances(item: Item, at: str, here: str) -> list[str]:
    """Paths of the instances one has to look into to come to the node at `at`."""
    out, one, path = [here], item, []
    for part in at.split("/")[:-1]:
        one = next(child for child in one.children if child.name == part)
        path.append(part)
        if one.of:
            out.append("/".join((*([] if here == "." else [here]), *path)))
    return out
