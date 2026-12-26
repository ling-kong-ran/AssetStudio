"""The nodes of Godot for a tree of the document."""

from __future__ import annotations

import math
import posixpath
from typing import Any

from PIL import Image

from ..tree import children_of, parents, walk
from . import paths
from .describe import Node, looks, spots, whole
from .godot_scene import File, Item, Made, Raw, color, name, path

ADDON = "addons/assetstudio_ui"
SIDES = ("width", "height")
EDGES = ("left", "top", "right", "bottom")
CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
PAINT = ("fill", "stroke", "shadow")
SHRINK = {"start": 0, "center": 4, "end": 8}
FILL, EXPAND_FILL = 1, 3
IGNORE_MOUSE = 2
NONE4 = [0, 0, 0, 0]
CLEAR, WHITE = "#00000000", "#FFFFFFFF"
OUTLINE = 4  # Godot's outline_size for one px of outline outside of the letters
EASES = {"linear": (0, 2), "in": (7, 0), "out": (7, 1), "smooth": (7, 2)}  # Tween.TransitionType, Tween.EaseType
# Theme styles in which Godot itself keeps the look of a state. studio_look.gd has the same table; it keeps the others itself.
SLOTS = {"button": {"hover": "hover", "focused": "focus", "pressed": "pressed", "disabled": "disabled"},
         "toggle": {"selected": "pressed", "hover": "hover", "focused": "focus", "disabled": "disabled"},
         "input": {"focused": "focus", "disabled": "read_only"}, "slider": {}, "progress": {}}
PANEL, TINT, CONSTANT, STYLE = "theme_override_styles/panel", "theme_override_colors/", "theme_override_constants/", "theme_override_styles/"
WHOLE = {"anchor_right": 1.0, "anchor_bottom": 1.0}


def script(file: str) -> File:
    return File(f"res://{ADDON}/{file}.gd", "Script")


def number(value: float) -> float | int:
    return int(value) if value == int(value) else float(value)


def four(values) -> Raw:
    return Raw("Vector4(" + ", ".join(f"{value:g}" for value in values) + ")")


def margins(style: Made, inside) -> Made:
    """Sets the space inside the edge. Where it is not said, Godot takes the width of the line."""
    style.props |= {f"content_margin_{edge}": float(side) for edge, side in zip(EDGES, inside)}
    return style


class Maker:
    """Makes the nodes of one tree. `whole_screen`: a screen; otherwise the scene of a component, whose place is not known."""

    def __init__(self, package, root: Node, whole_screen: bool):
        self.package, self.design, self.root, self.whole_screen = package, package.design, root, whole_screen
        self.nodes = {node["id"]: node for node in walk(root)}
        self.above = parents(root)
        self.items: dict[str, Item] = {}
        self.roots = {part.id: part.root["id"] for part in self.design.components}
        self.changes: dict[str, list[Node]] = {}  # paint that the states of the control being made give to its parts
        self.clipped = False  # whether what is being made lies inside of round corners that clip
        self.turned = False  # whether it, or a box around it, is turned

    def made(self) -> Item:
        item = self.item(self.root, NONE4 if self.whole_screen else None, (True, True))
        self._focus({one.id: at for at, one in item.walk() if one.id})
        return item

    # -------------------------------------------------------------------------------------------------- a node in its place
    def item(self, node: Node, room, solid) -> Item:
        """`room`: the edge that the parent keeps free when nodes are anchored in it, None in a container. `solid`: whether the
        width and height of the parent stay the same whatever is in it."""
        solid = tuple(solid[i] if node[side] == "fill" else node[side] != "hug" for i, side in enumerate(SIDES))
        makers = dict(box=self._box, text=self._text, image=self._image, vector=self._vector, button=self._button, toggle=self._button, input=self._input,
                      slider=self._slider, progress=self._progress)
        around, self.turned = self.turned, self.turned or bool(node.get("turn"))
        item: Item = makers[node.get("role", node["type"])](node, solid)
        item.id, item.of, item.name = node["id"], node.get("from"), self._name(node)
        place = self._anchored(node, room) if room is not None else self._contained(node, self.above[node["id"]])
        item.props = {**self._flags(node), **self._sized(node, item), **place, **item.props}
        self.items[node["id"]] = item
        if node["type"] == "control":
            item.children += self._look(node, item, solid)
        self.turned = around
        return item

    def _name(self, node) -> str:
        last = node["id"].rpartition("/")[2]
        # The items of a repeat have only a number of their own.
        return node.get("code") or (f"{self.roots[node['from']]}_{last}" if last.isdecimal() and "from" in node else last)

    @staticmethod
    def _flags(node) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if node.get("code") and not ("from" in node and "/" in node["id"]):  # the items of a repeat would all have the same name
            out["unique_name_in_owner"] = True
        if node.get("hidden"):
            out["visible"] = False
        if "opacity" in node:
            out["modulate"] = Raw(f"Color(1, 1, 1, {node['opacity']:g})")
        if node.get("turn"):
            out |= {"offset_transform_enabled": True, "offset_transform_rotation": math.radians(node["turn"]), "offset_transform_visual_only": False}
        return out

    def _sized(self, node, item) -> dict[str, Any]:
        least, most = [0, 0], [-1, -1]
        # Whether what is inside could make it larger than it is meant to be.
        grows = item.type != "Panel" and bool(item.children) or node["type"] == "text" or node.get("role") in ("slider", "progress", "input")
        for i, side in enumerate(SIDES):
            low, high = ((node.get(limit) or (None, None))[i] for limit in ("min", "max"))
            if node[side] in ("fill", "hug"):
                least[i], most[i] = low or 0, -1 if high is None else high
            else:
                least[i] = max(low or 0, node[side] if high is None else min(node[side], high))
                most[i] = least[i] if grows else -1
        return {**({"custom_minimum_size": tuple(map(number, least))} if any(least) else {}), **({"custom_maximum_size": tuple(map(number, most))} if most != [-1, -1] else {}),
                # Otherwise a text that wraps inside gives the boxes around this one, too, the size it would like to have.
                **({"propagate_maximum_size": False} if most != [-1, -1] and item.children else {})}

    @staticmethod
    def _anchored(node, room) -> dict[str, Any]:
        """In a parent that is no container, as in a stack whose size does not come from what is in it."""
        out: dict[str, Any] = {}
        place = node.get("place") or {}
        for i, axis in enumerate("xy"):
            before, after, shift, value, way = room[i], room[i + 2], place.get("d" + axis, 0), node[SIDES[i]], place.get(axis, "start")
            if value == "fill":
                anchors, offsets = (0.0, 1.0), (before + shift, shift - after)
            else:
                length = 0 if value == "hug" else value
                first = shift + {"start": before, "center": (before - after - length) / 2, "end": -after - length}[way]
                anchors, offsets = ({"start": 0.0, "center": 0.5, "end": 1.0}[way],) * 2, (first, first + length)
                if value == "hug" and way != "start":
                    out[("grow_horizontal", "grow_vertical")[i]] = {"center": 2, "end": 0}[way]
            for edge, anchor, offset in zip(EDGES[i::2], anchors, offsets):
                out |= {**({f"anchor_{edge}": anchor} if anchor else {}), **({f"offset_{edge}": float(offset)} if offset else {})}
        return out

    @staticmethod
    def _contained(node, parent) -> dict[str, Any]:
        if parent is None:
            return {}
        layout, place, out = parent["layout"], node.get("place") or {}, {}
        ways = {"row": ("start", parent.get("align")), "column": (parent.get("align"), "start"), "grid": (parent.get("justify"), parent.get("align")), "stack": (None, None)}[layout]
        for i, axis in enumerate(("horizontal", "vertical")):
            if node[SIDES[i]] == "fill":
                flag = EXPAND_FILL if layout in ("grid", ("row", "column")[i]) else FILL
            else:
                flag = SHRINK[place.get("xy"[i]) or ways[i] or "start"]
            out[f"size_flags_{axis}"] = flag
        if "share" in node:
            out["size_flags_stretch_ratio"] = number(node["share"])
        if place.get("dx") or place.get("dy"):
            out |= {"offset_transform_enabled": True, "offset_transform_position": (number(place.get("dx", 0)), number(place.get("dy", 0))), "offset_transform_visual_only": False}
        return out

    def _focus(self, places) -> None:
        """Where keyboard and pad go. Godot finds the way itself where nothing is said: in the order of the tree, or to the nearest one."""
        properties = {"next": "focus_next", "up": "focus_neighbor_top", "down": "focus_neighbor_bottom", "left": "focus_neighbor_left", "right": "focus_neighbor_right"}
        for here, node in self.nodes.items():
            for way, target in (node.get("focus") or {}).items():
                self.items[here].props[properties[way]] = path(posixpath.relpath(places[target], places[here]))
                if way == "next":
                    self.items[target].props.setdefault("focus_previous", path(posixpath.relpath(places[here], places[target])))

    # -------------------------------------------------------------------------------------------------- boxes
    def _box(self, node, solid) -> Item:
        return self._arranged(node, solid, paint=True)[0]

    def _arranged(self, node, solid, paint: bool) -> tuple[Item, list[float]]:
        """A box with what is in it: one panel for each thing that needs one, around the container that lays out the children.
        Without `paint` it is the inside of a control. Also the padding that is still to be kept by whoever puts it into its place."""
        free = not children_of(node) or node["layout"] == "stack" and all(solid) and "scroll" not in node
        overlay = not free and node["layout"] == "stack"
        frame = "Panel" if free else "PanelContainer"
        inside, radius = node.get("padding") or NONE4, node.get("radius") or NONE4
        layers: list[Item] = []
        if paint and node.get("blur"):
            glass = Made("ShaderMaterial", {"shader": File(f"res://{ADDON}/studio_blur.gdshader", "Shader"), "shader_parameter/radius": float(node["blur"])})
            layers.append(Item(frame, "Blur", {"material": glass, PANEL: self.style({"fill": WHITE, "radius": radius})}))
        changes = self.changes.get(node["id"], ())
        if paint and (changes or any(node.get(one) for one in PAINT)):
            layers.append(Item(frame, "Paint", {PANEL: self.style(node, changes, own=node["id"] if changes else "")}))
        around = self.clipped
        if (node.get("clip") or node.get("scroll")) and any(radius) and not around:
            layers.append(Item(frame, "Clip", {"clip_children": 1, PANEL: self.style({"fill": WHITE, "radius": radius})}))
            self.clipped = True
        elif node.get("clip"):
            layers = layers or [Item("Control" if free else "MarginContainer", "Clip")]
            layers[0].props["clip_contents"] = True
        if node.get("scroll"):
            across, along = ("vertical", "horizontal") if node["scroll"] == "x" else ("horizontal", "vertical")
            layers.append(Item("ScrollContainer", "Scroll", {"theme_type_variation": name("StudioScroll"), "follow_focus": True, f"{across}_scroll_mode": 0, f"{along}_scroll_mode": 3}))
        left = NONE4
        if not free and (any(inside) or overlay):
            if layers and layers[-1].type == "PanelContainer":
                margins(layers[-1].props[PANEL], inside)
            elif layers or paint or overlay:
                layers.append(Item("MarginContainer", "Margin", {f"{CONSTANT}margin_{edge}": whole(side) for edge, side in zip(EDGES, inside) if side}))
            else:
                left = inside
        if free or overlay:
            layers = layers or [Item("Control", "Stack")]
            layers[-1].children = self._children(node, inside if free else None, solid)
        else:
            layers.append(self._layout(node, solid))
        self.clipped = around
        for outer, inner in zip(layers, layers[1:]):
            outer.children = [inner]
            if free:
                inner.props |= WHOLE
            elif outer.type == "ScrollContainer":
                inner.props[f"size_flags_{across}"] = EXPAND_FILL
        for one in layers:
            if one.type != "ScrollContainer":
                one.props["mouse_filter"] = IGNORE_MOUSE
        return layers[0], left

    def _inside(self, node, solid) -> list[Item]:
        """What is in a control, which is no container: anchored in it, and measured by its StudioLook where it gives the size."""
        if not children_of(node):
            return []
        inner, room = self._arranged(node, solid, paint=False)
        if inner.type == "Control" and "clip_contents" not in inner.props:
            return inner.children
        inner.name = "Content"
        inner.props |= {**WHOLE, **{f"offset_{edge}": float(side if i < 2 else -side) for i, (edge, side) in enumerate(zip(EDGES, room)) if side}}
        return [inner]

    def _layout(self, node, solid) -> Item:
        layout, gap, justify = node["layout"], [whole(side) for side in node.get("gap") or (0, 0)], node.get("justify", "start")
        children = self._children(node, None, solid)
        aligned = {"alignment": {"center": 1, "end": 2}[justify]} if layout != "grid" and justify in ("center", "end") else {}
        if layout == "grid" or node.get("wrap"):
            columns = {"columns": node["columns"]} if layout == "grid" else {}
            children = [self._celled(child, item) if columns else item for child, item in zip(children_of(node), children)]
            return Item("GridContainer" if columns else "HFlowContainer", "Layout",
                        {**columns, **aligned, CONSTANT + "h_separation": gap[0], CONSTANT + "v_separation": gap[1]}, children)
        spread = {"script": script("studio_spread")} if justify == "between" else {}
        return Item("HBoxContainer" if layout == "row" else "VBoxContainer", "Layout", {**spread, **aligned, CONSTANT + "separation": gap[0]}, children)

    @staticmethod
    def _celled(node, item) -> Item:
        """What fills its cell only up to a limit is in a cell of its own: Godot would give the whole column that limit."""
        fills = [node[side] == "fill" for side in SIDES]
        if not any(fills[i] and (node.get("max") or (None, None))[i] is not None for i in (0, 1)):
            return item
        return Item("MarginContainer", item.name, {**({} if item.props.get("visible", True) else {"visible": False}), "script": script("studio_cell"), "mouse_filter": IGNORE_MOUSE,
                                                   **{f"size_flags_{axis}": EXPAND_FILL if fills[i] else FILL for i, axis in enumerate(("horizontal", "vertical"))}}, [item])

    def _children(self, node, room, solid) -> list[Item]:
        out: list[Item] = []
        for child in children_of(node):
            item = self.item(child, room, solid)
            taken = {one.name.casefold() for one in out}
            item.name = next(one for one in (item.name, *(f"{item.name}_{i}" for i in range(2, len(taken) + 3))) if one.casefold() not in taken)
            out.append(item)
        return out

    # -------------------------------------------------------------------------------------------------- paint
    def style(self, look: Node, changes=(), *, own: str = "", inset=NONE4, thick: tuple[float, bool] | None = None) -> Made:
        """`changes`: what states make of the same box, so that all its styles are of one kind and can turn into each other.
        `own`: whose it is alone. `inset`: how far it lies inside of the place it is drawn in; `thick`: (px, upright) of a bar in the
        middle of a place that may be of any size."""
        fill, stroke, shadow, radius = (look.get(one) for one in ("fill", "stroke", "shadow", "radius"))
        radius, widths = radius or NONE4, stroke["width"] if stroke else NONE4
        kept = {"resource_local_to_scene": True} if own else {}
        if thick is None and not self.turned and all(_is_flat({**look, **change}) for change in ({}, *changes)):
            made = Made("StyleBoxFlat", {
                **kept, "bg_color": color(fill or CLEAR), **{f"border_width_{edge}": int(width) for edge, width in zip(EDGES, widths) if width},
                **({"border_color": color(stroke["color"])} if stroke else {}), **{f"corner_radius_{corner}": whole(side) for corner, side in zip(CORNERS, radius) if side},
                **({"anti_aliasing_size": 0.75} if any(radius) else {}), **({"corner_detail": min(20, math.ceil(max(radius) / 3))} if max(radius) > 24 else {}),
                **{f"expand_margin_{edge}": -float(side) for edge, side in zip(EDGES, inset) if side}}, own)
        else:
            blend = isinstance(fill, dict)
            props = {**kept, "script": script("studio_box"), "fill": color(CLEAR if blend or not fill else fill)}
            if blend:
                stops = spots(fill["stops"])
                props |= {"gradient": Made("Gradient", {"offsets": Raw("PackedFloat32Array(" + ", ".join(f"{at:g}" for at, _ in stops) + ")"),
                                                        "colors": Raw("PackedColorArray(" + ", ".join(color(one)[6:-1] for _, one in stops) + ")")}),
                          "radial": fill["type"] == "radial", "angle": float(fill.get("angle", 0))}
            if stroke:
                props |= {"line": color(stroke["color"]), "line_widths": four(widths)}
            if shadow:
                picture = self.package.painter.box(shadow={**shadow, "color": WHITE}, radius=radius, size=_known(look))
                props |= {"shadow": self.package.painted(picture), "shadow_color": color(shadow["color"]), "shadow_slice": four(picture.slice), "shadow_reach": four(picture.reach)}
            props |= {**({"radii": four(radius)} if any(radius) else {}), **({"inset": four(inset)} if any(inset) else {}),
                      **({"thickness": float(thick[0]), "upright": thick[1]} if thick else {})}
            made = Made("StyleBox", props, own)
        return margins(made, NONE4) if stroke or any("stroke" in change for change in changes) else made

    # -------------------------------------------------------------------------------------------------- texts and pictures
    def _text(self, node, solid) -> Item:
        style = self.design.styles[node["style"]]
        outline, shadow, align = node.get("outline"), node.get("shadow"), node.get("align", "start")
        # A label that may cut its text asks for no width at all, so one that is as wide as its text would vanish.
        overflow = node.get("overflow") if node["width"] != "hug" or (node.get("max") or (None,))[0] is not None else None
        size = max(1, whole(style.size))
        line = whole(outline["width"] * OUTLINE) if outline else 0
        return Item("Label", "", {
            "theme_type_variation": name(self.package.text_type(node["style"])), "text": node["text"], **({"translation_context": name(node["key"])} if "key" in node else {}),
            **({TINT + "font_color": color(node["color"])} if "color" in node else {}), **({"horizontal_alignment": {"center": 1, "end": 2}[align]} if align != "start" else {}),
            **({"uppercase": True} if style.upper else {}), **({"autowrap_mode": 3} if node.get("wrap") else {}),
            **({"text_overrun_behavior": 3} if overflow == "ellipsis" else {}), **({"clip_contents" if node.get("wrap") else "clip_text": True} if overflow in ("clip", "shrink") else {}),
            **({"max_lines_visible": node["lines"]} if "lines" in node else {}),
            **({"script": script("studio_fit_label"), "largest": size, "wide": node["width"] == "fill", "high": node["height"] == "fill"} if overflow == "shrink" else {}),
            **({CONSTANT + "outline_size": line, TINT + "font_outline_color": color(outline["color"])} if outline else {}),
            **({TINT + "font_shadow_color": color(shadow["color"]), CONSTANT + "shadow_offset_x": whole(shadow["x"]), CONSTANT + "shadow_offset_y": whole(shadow["y"]),
                **({CONSTANT + "shadow_outline_size": line} if line else {})} if shadow else {})})

    def _image(self, node, solid) -> Item:
        source = self.design.pictures.get(node.get("asset"))
        props = {**({"texture": self.package.picture(node["asset"])} if source else {}), **({"self_modulate": color(node["tint"])} if "tint" in node else {}), "mouse_filter": IGNORE_MOUSE}
        if node["fit"] == "slice":
            item = Item("NinePatchRect", "", {**props, **{f"patch_margin_{edge}": whole(side) for edge, side in zip(EDGES, node["slice"]) if side}})
        else:
            item = Item("TextureRect", "", {**props, "expand_mode": 1, "stretch_mode": {"cover": 6, "contain": 5, "stretch": 0}[node["fit"]]})
        if source:
            with Image.open(source) as picture:
                self._natural(node, item, picture.size)
        return item

    @staticmethod
    def _natural(node, item, size):
        """A side that is as large as the content: as large as the picture, or by its proportions to the other side."""
        for i, side in enumerate(SIDES):
            other = node[SIDES[1 - i]]
            if node[side] != "hug":
                continue
            if other == "fill" and item.type == "TextureRect":
                item.props["expand_mode"] = (3, 5)[i]  # as wide as the height asks for, and the other way round
            else:
                node[side] = size[i] if other in ("hug", "fill") else other * size[i] / size[1 - i]

    def _vector(self, node, solid) -> Item:
        node |= {side: node["view"][i] for i, side in enumerate(SIDES) if node[side] == "hug"}
        one_ink = _one_ink(node)
        picture = {"texture": self._drawing(node, WHITE if one_ink else node.get("ink")), **({"self_modulate": color(node["ink"])} if one_ink and "ink" in node else {}),
                   "expand_mode": 1, "stretch_mode": 5, "mouse_filter": IGNORE_MOUSE}
        around = self._around(node)
        if not any(around):
            return Item("TextureRect", "", picture)
        # What lies past the edge is a share of the size, as anchors are.
        left, top, right, bottom = (side / node["view"][i % 2] for i, side in enumerate(around))
        return Item("Control", "", {"mouse_filter": IGNORE_MOUSE}, [Item("TextureRect", "Shape", {
            **picture, "anchor_left": -left, "anchor_top": -top, "anchor_right": 1 + right, "anchor_bottom": 1 + bottom})])

    def _around(self, node) -> tuple[float, float, float, float]:
        """What a vector needs around its view: 0 when it stays inside but for a hair, and room for soft edges when it is turned."""
        hair = 0.01 * max(node["view"])
        over = paths.overhang(node)
        return tuple(max(side, hair) for side in over) if self.turned else over if max(over) > hair else (0, 0, 0, 0)

    def _drawing(self, node, ink) -> File:
        # One that fills has no size yet. Godot draws it anew in the size it is shown in, so any middling one will do.
        scale = min((256 if node[side] == "fill" else node[side]) / view for side, view in zip(SIDES, node["view"]))
        around = self._around(node)
        size = tuple((view + around[i] + around[i + 2]) * scale for i, view in enumerate(node["view"]))
        return self.package.vector(self._name(node), paths.svg(node, size, ink, around))

    # -------------------------------------------------------------------------------------------------- controls
    def _button(self, node, solid) -> Item:
        toggle = {"toggle_mode": True, **({"button_pressed": True} if node.get("on") else {})} if node["role"] == "toggle" else {}
        # Written by the screen, not by the component. A group that is local to its scene would be another one in every instance.
        group = {"button_group": Made("ButtonGroup", {"resource_local_to_scene": False}, node["group"])} if "group" in node and self.whole_screen else {}
        self.changes = {name_: painted for name_, changes in self._changes_of(node).items() if (painted := [change for change in changes if set(change) & {*PAINT}])}
        inside = self._inside(node, solid)
        self.changes = {}
        return Item("Button", "", {"theme_type_variation": name("StudioButton"), **toggle, **group, **({"disabled": True, "focus_mode": 0} if node.get("disabled") else {}),
                                   **self._slots(node)}, inside)

    @staticmethod
    def _changes_of(control) -> dict[str, list[Node]]:
        out: dict[str, list[Node]] = {}
        for _, changes in looks(control):
            for node_id, change in changes.items():
                out.setdefault(node_id, []).append(change)
        return out

    def _slots(self, node) -> dict[str, Any]:
        """The style of the control at rest and in the states for which its theme has a place."""
        slots = {None: "normal", **SLOTS[node["role"]]}
        return {STYLE + slots[state]: style for state, style in self._state_styles(node).items() if state in slots}

    def _state_styles(self, node) -> dict[str | None, Made]:
        states = {state: change for state, look in (node.get("states") or {}).items() if (change := {one: look[one] for one in PAINT if one in look})}
        if not states and not any(node.get(one) for one in PAINT):
            return {}
        return {state: self.style({**node, **change}, list(states.values())) for state, change in ({None: {}} | states).items()}

    def _input(self, node, solid) -> Item:
        style, inside = self.design.styles[node["style"]], node.get("padding") or NONE4
        inks = {**dict.fromkeys(("font_color", "caret_color", "font_uneditable_color"), node["ink"]), "font_placeholder_color": node.get("placeholderColor", node["ink"])}
        slots = self._slots(node) or {STYLE + "normal": Made("StyleBoxEmpty", {}), STYLE + "read_only": Made("StyleBoxEmpty", {})}
        return Item("LineEdit", "", {
            "theme_type_variation": name("StudioInput"), "theme_override_fonts/font": File(self.package.font(node["style"]), "FontVariation"),
            "theme_override_font_sizes/font_size": max(1, whole(style.size)), **{TINT + one: color(ink) for one, ink in inks.items()},
            **({"placeholder_text": node["placeholder"]} if "placeholder" in node else {}), **({"translation_context": name(node["key"])} if "key" in node else {}),
            **({"max_length": node["most"]} if "most" in node else {}), **({"editable": False, "focus_mode": 0} if node.get("disabled") else {}),
            **{slot: margins(made, inside) for slot, made in slots.items()}})

    def _behind(self, node) -> list[Item]:
        """The box of a control whose theme has no place for one, drawn behind it."""
        styles = self._state_styles(node)
        return [Item("Panel", "Box", {"show_behind_parent": True, **WHOLE, "mouse_filter": IGNORE_MOUSE, PANEL: styles[None]})] if styles else []

    def _slider(self, node, solid) -> Item:
        upright, thumb = node.get("toward") in ("up", "down"), node["thumb"]
        left, top, right, bottom = node.get("padding") or NONE4
        outer = _known(node)[0 if upright else 1]
        room = thumb[SIDES[0 if upright else 1]] if outer is None else outer - (left + right if upright else top + bottom)
        thick = node.get("track", {}).get("size", room)
        # The track keeps to the padding, and so does the thumb: its picture has the padding as free space at both ends, and
        # Godot moves the edges of that picture from one end of the control to the other.
        backwards = node.get("toward") == "left"
        first, last = ("bottom", "top") if upright else ("right", "left") if backwards else ("left", "right")
        padding = dict(zip(EDGES, (left, top, right, bottom)))
        sides = ("left", "right") if upright else ("top", "bottom")
        off = (padding[sides[0]] - padding[sides[1]]) / 2

        def bar(part, end):
            inset = {first: padding[first], last: end, sides[0]: off, sides[1]: -off}
            made = self.style(part, inset=[inset[edge] for edge in EDGES]) if part else Made("StyleBoxEmpty", {})
            return margins(made, [thick / 2 if edge in sides else 0 for edge in EDGES])

        area = bar(node.get("bar"), (padding[last] - padding[first]) / 2)
        knob = self.package.vector(self._name(node) + "-thumb", _thumb(thumb, (0, top, 0, bottom) if upright else (left, 0, right, 0)))
        low, high = node["range"]
        kind = "VSlider" if upright else "HSlider"
        return Item(kind, "", {
            "theme_type_variation": name(f"Studio{kind}"), "min_value": number(low), "max_value": number(high), "step": number(node.get("step", 0)), "value": number(node["value"]),
            **({"layout_direction": 3} if backwards else {}), **({"editable": False, "focus_mode": 0} if node.get("disabled") else {}),
            **{f"theme_override_icons/{one}": knob for one in ("grabber", "grabber_highlight", "grabber_disabled")}, **({CONSTANT + "grabber_offset": whole(off)} if whole(off) else {}),
            STYLE + "slider": bar(node.get("track"), padding[last]), STYLE + "grabber_area": area, STYLE + "grabber_area_highlight": area}, self._behind(node))

    def _progress(self, node, solid) -> Item:
        upright, inside = node.get("toward") in ("up", "down"), node.get("padding") or NONE4
        across = (0, 2) if upright else (1, 3)
        outer, thick = _known(node)[across[0]], node.get("track", {}).get("size")
        inset, loose = [*inside], None
        if thick is not None and outer is None:
            loose = (thick, upright)
        elif thick is not None:
            for i in across:
                inset[i] += (outer - inside[across[0]] - inside[across[1]] - thick) / 2
        # Godot draws at least the space inside the edge of the bar, which here is the padding that it does not cover.
        bar = margins(self.style(node["bar"], inset=inset, thick=loose), [0 if i in across else side for i, side in enumerate(inside)])
        track = {STYLE + "background": margins(self.style(node["track"], inset=inset, thick=loose), NONE4)} if "track" in node else {}
        low, high = node["range"]
        return Item("ProgressBar", "", {
            "theme_type_variation": name("StudioProgress"), "min_value": number(low), "max_value": number(high), "step": 0, "value": number(node["value"]), "show_percentage": False,
            "fill_mode": {"right": 0, "left": 1, "down": 2, "up": 3}[node.get("toward", "right")], "mouse_filter": IGNORE_MOUSE, **track, STYLE + "fill": bar},
            [*self._behind(node), *self._inside(node, solid)])

    # -------------------------------------------------------------------------------------------------- states
    def _look(self, node, item, solid) -> list[Item]:
        """The node that shows the states of a control and makes it as large as its content, where there is something to do for it."""
        props: dict[str, Any] = {}
        places = {**{one.id: at for at, one in item.walk() if one.id}, node["id"]: "."}
        rows = [{"state": state, "set": put} for state, changes in looks(node)
                if (put := {f"{places[one]}:{prop}": value for one, change in changes.items() for prop, value in self._changed(node, one, change, item).items()})]
        if rows:
            props["looks"] = rows
        styles = self._state_styles(node)
        if len(styles) > 1:
            loose = {state: style for state, style in styles.items() if state is not None and state not in SLOTS[node["role"]]}
            if node["role"] == "input":
                loose = {state: margins(style, node.get("padding") or NONE4) for state, style in loose.items()}
            props |= {**({"styles": loose} if loose else {}), **({"keeps": kept} if (kept := _kept(node, styles)) else {})}
        if props and "change" in node:
            way, ease = EASES[node["change"]["ease"]]
            props |= {"seconds": number(node["change"]["ms"] / 1000), "transition": way, "ease": ease}
        if not all(solid) and any(child.name == "Content" for child in item.children):
            props |= {"content": path("../Content"), "least": item.props.get("custom_minimum_size", (0, 0)), "wider": not solid[0], "higher": not solid[1]}
        by_keys = node["role"] == "slider" and not node.get("step")
        return [Item("Node", "Look", {"script": script("studio_look"), **props})] if props or by_keys else []

    def _changed(self, control, node_id, change, control_item) -> dict[str, Any]:
        """The properties a state sets on the control or a node inside, without its own style."""
        item = control_item if node_id == control["id"] else self.items[node_id]
        out: dict[str, Any] = {}
        if "opacity" in change:
            item.props.setdefault("modulate", Raw("Color(1, 1, 1, 1)"))
            out["modulate:a"] = float(change["opacity"])
        if "scale" in change or "move" in change:
            item.props.setdefault("offset_transform_enabled", True)
            x, y = item.props.get("offset_transform_position", (0, 0))
            out |= {**({"offset_transform_scale": (number(change["scale"]),) * 2} if "scale" in change else {}),
                    **({"offset_transform_position": (number(x + change["move"][0]), number(y + change["move"][1]))} if "move" in change else {})}
        if "color" in change:
            out[TINT + "font_color"] = color(change["color"])
        if "ink" in change and item.type == "LineEdit":
            out |= {TINT + one: color(change["ink"]) for one in ("font_color", "caret_color", *(() if "placeholderColor" in control else ("font_placeholder_color",)))}
        elif "ink" in change:
            node, shape = self.nodes[node_id], "" if item.type == "TextureRect" else "Shape:"
            out |= {shape + "self_modulate": color(change["ink"])} if _one_ink(node) else {shape + "texture": self._drawing(node, change["ink"])}
        if node_id != control["id"] and (paint := {one: change[one] for one in PAINT if one in change}):
            at, layer = next((at, one) for at, one in item.walk() if PANEL in one.props and one.props[PANEL].own == node_id)
            fresh = self.style({**self.nodes[node_id], **paint}, self._changes_of(control)[node_id])
            out |= {f"{'' if at == '.' else at + ':'}{PANEL}:{prop}": fresh.props.get(prop, _UNSAID.get(prop)) for prop in _properties(fresh.type, paint)}
        return out


# What a style has where nothing is said, for the properties that states change.
_UNSAID = {**{f"border_width_{edge}": 0 for edge in EDGES}, "border_color": color(CLEAR), "line": color(CLEAR), "line_widths": four(NONE4), "radial": False, "angle": 0.0,
           "shadow_color": color(CLEAR), "shadow_slice": four(NONE4), "shadow_reach": four(NONE4)}


def _properties(kind: str, change) -> list[str]:
    """Properties of a style that a change of the paint sets."""
    flat = {"fill": ["bg_color"], "stroke": ["border_color", *(f"border_width_{edge}" for edge in EDGES)], "shadow": []}
    drawn = {"fill": ["fill", "gradient", "radial", "angle"], "stroke": ["line", "line_widths"], "shadow": ["shadow", "shadow_color", "shadow_slice", "shadow_reach"]}
    return [prop for one in PAINT if one in change for prop in (flat if kind == "StyleBoxFlat" else drawn)[one]]


def _kept(node, styles) -> dict[str, list[str]]:
    """Properties a state sets to what they are at rest while another state changes them: comparing the styles would not tell."""
    rest = styles[None]
    changed = {state: {prop for prop in {*style.props, *rest.props} if style.props.get(prop) != rest.props.get(prop)} for state, style in styles.items() if state is not None}
    out = {}
    for state, mine in changed.items():
        others = {prop for other, theirs in changed.items() if other != state for prop in theirs}
        if said := [prop for prop in _properties(rest.type, node["states"][state]) if prop in others - mine]:
            out[state] = said
    return out


def _is_flat(look) -> bool:
    """Whether Godot's own flat style, whose straight edges are hard, can show it: whole px, no gradient or soft shadow, and no
    line that lets the fill through."""
    stroke, fill = look.get("stroke"), look.get("fill")
    return (not isinstance(fill, dict) and not look.get("shadow")
            and (not stroke or all(width == int(width) for width in stroke["width"]) and (not fill or stroke["color"][7:] == "FF")))


def _known(look) -> tuple[float | None, float | None]:
    """Width and height as far as they are numbers."""
    return tuple(None if look.get(side) in (None, "fill", "hug") else look[side] for side in SIDES)


def _one_ink(node) -> bool:
    """Whether all of a vector has the ink, so that a white picture can take its color."""
    return not any("fill" in one or "color" in one.get("stroke", {}) for one in node["paths"])


# -------------------------------------------------------------------------------------------------------------- the thumb
def _thumb(part: Node, room) -> str:
    """What is dragged, as an SVG with `room` around it. Its shadow is left out where that is too narrow for it."""
    width, height, radius = part["width"], part["height"], part.get("radius") or NONE4
    fill, stroke, shadow, (left, top, right, bottom) = part["fill"], part.get("stroke"), part.get("shadow"), room
    defs, body = "", ""
    if shadow:
        spread = shadow.get("spread", 0)
        reach = [shadow["blur"] + spread + way for way in (-shadow["x"], -shadow["y"], shadow["x"], shadow["y"])]
        ends = (0, 2) if left or right else (1, 3)
        if all(reach[i] <= room[i] for i in ends):
            top, bottom, left, right = (max(side, math.ceil(reach[i])) for i, side in ((1, top), (3, bottom), (0, left), (2, right)))
            defs += f'<filter id="soft" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="{shadow["blur"] / 2:g}"/></filter>'
            shape = paths.rounded(left + shadow["x"] - spread, top + shadow["y"] - spread, width + 2 * spread, height + 2 * spread, [side + spread if side else 0 for side in radius])
            body += f'<path d="{shape}" {_svg_tone(shadow["color"])} filter="url(#soft)"/>'
    if isinstance(fill, dict):
        defs += _svg_gradient(fill, left, top, width, height)
    outline = paths.rounded(left, top, width, height, radius)
    body += f'<path d="{outline}" ' + ('fill="url(#blend)"' if isinstance(fill, dict) else _svg_tone(fill)) + "/>"
    if stroke:
        body += f'<path d="{outline}{paths.rounded(left, top, width, height, radius, stroke["width"])}" fill-rule="evenodd" {_svg_tone(stroke["color"])}/>'
    size = f"{width + left + right:g}", f"{height + top + bottom:g}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" viewBox="0 0 {size[0]} {size[1]}">'
            + (f"<defs>{defs}</defs>" if defs else "") + body + "</svg>\n")


def _svg_tone(value: str, field: str = "fill") -> str:
    return f'{field}="{value[:7]}"' + (f' {field}-opacity="{int(value[7:], 16) / 255:.4g}"' if value[7:] != "FF" else "")


def _svg_gradient(fill, x, y, width, height) -> str:
    stops = "".join(f'<stop offset="{at:g}" stop-color="{one[:7]}" stop-opacity="{int(one[7:], 16) / 255:.4g}"/>' for at, one in spots(fill["stops"]))
    middle = (x + width / 2, y + height / 2)
    if fill["type"] == "radial":
        return (f'<radialGradient id="blend" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" '
                f'gradientTransform="translate({middle[0]:g} {middle[1]:g}) scale({width / 2:g} {height / 2:g})">{stops}</radialGradient>')
    way = math.cos(math.radians(fill["angle"])), math.sin(math.radians(fill["angle"]))
    half = (abs(way[0]) * width + abs(way[1]) * height) / 2
    first, last = ((middle[0] + sign * way[0] * half, middle[1] + sign * way[1] * half) for sign in (-1, 1))
    return f'<linearGradient id="blend" gradientUnits="userSpaceOnUse" x1="{first[0]:g}" y1="{first[1]:g}" x2="{last[0]:g}" y2="{last[1]:g}">{stops}</linearGradient>'
