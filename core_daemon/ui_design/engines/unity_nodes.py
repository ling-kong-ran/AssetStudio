"""The elements of Unity's UI Toolkit for a tree of the document."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import Image

from ..tree import children_of, parents
from . import paths
from .describe import Node, looks
from .unity_files import CORNERS, Element, Moved, Style, color, edges, number, px

SIDES = ("width", "height")
ENDS = ("left", "top", "right", "bottom")  # as the document orders them
NONE4 = [0, 0, 0, 0]
CLEAR, WHITE = "#00000000", "#FFFFFFFF"
FLEX = {"start": "flex-start", "center": "center", "end": "flex-end", "between": "space-between"}
EASES = {"linear": "linear", "in": "ease-in", "out": "ease-out", "smooth": "ease-in-out"}
FILLED = {"flex-grow": "1", "flex-shrink": "1", "align-self": "stretch"}
TINT = "-unity-background-image-tint-color"
WHOLE = {"background-size": "100% 100%", "background-position": "center", "background-repeat": "no-repeat"}
RAMP = 256  # px of a picture of a gradient that is stretched
FINE = 4  # times as many px, for edges that have to stay sharp when the screen is a large one
# What Unity makes inside of its own controls.
TRACK, BAR, THUMB, GLOW = (f" .unity-base-slider__{one}" for one in ("tracker", "fill", "dragger", "dragger-border"))
ROOM, PROGRESS_TRACK, PROGRESS_BAR = (f" > .studio-progress__room{one}" for one in ("", " > .studio-progress__track", " > .studio-progress__bar"))
TYPED, EMPTY = " .unity-base-text-field__input", " .unity-base-text-field__input--placeholder > .unity-text-element"


@dataclass
class Painted:
    """What a node is drawn with."""
    node: Node
    main: Element
    fill: Element
    line: Element | None = None  # draws the stroke, where that is not the border of `main`
    shadow: Element | None = None
    inside: list[float] | None = None  # padding, where there is something that keeps it
    blends: bool = False  # whether it has a gradient at some time
    grouped: bool = False  # whether it fades as a whole


class Maker:
    """Makes the elements of one screen or component."""

    def __init__(self, package, root: Node):
        self.package, self.design, self.root = package, package.design, root
        self.above = parents(root)
        self.painted: dict[str, Painted] = {}
        self.changes: dict[str, list[Node]] = {}  # what the states of the controls around a node make of it
        self.controls = 0  # how many of them there are around the one being made

    def made(self) -> Element:
        return self.element(self.root, (True, True))

    # -------------------------------------------------------------------------------------------------- a node in its place
    def element(self, node: Node, around: tuple[bool, bool]) -> Element:
        """`around`: whether the width and height of the parent stay the same whatever is in it."""
        solid = tuple(around[i] if node[side] == "fill" else node[side] != "hug" for i, side in enumerate(SIDES))
        makers = dict(box=self._box, text=self._text, image=self._image, vector=self._vector, button=self._button, toggle=self._toggle, input=self._input,
                      slider=self._slider, progress=self._progress)
        rows = looks(node) if node["type"] == "control" else []
        for _, changes in rows:
            for name, change in changes.items():
                self.changes.setdefault(name, []).append(change)
        self.controls += node["type"] == "control"
        element = makers[node.get("role", node["type"])](node, solid)
        self.controls -= node["type"] == "control"
        element.id, element.of, element.name = node["id"], node.get("from"), node.get("code") or self._called(node, "_")
        for target, inner, style in self._look(self.painted[node["id"]], node):
            target.put(style, inner)
        if node.get("turn"):
            element.put({"rotate": f"{number(node['turn'])}deg"})
        self._sized(node, element, around)
        element.looks = [(state, [part for name, change in changes.items() for part in self._look(self.painted[name], change, state=True)]) for state, changes in rows]
        if "change" in node:
            self._slowly(element, node["change"])
        return element

    def _called(self, node, joint: str) -> str:
        """The last part of its id. The items of a repeat have only a number of their own."""
        above, name = self.above[node["id"]], node["id"].rpartition("/")[2]
        return f"{self._called(above, joint)}{joint}{name}" if above and "repeats" in above else name

    def _part(self, node, more: str = "") -> str:
        above = self.above[node["id"]]
        name = "" if above is None else self._called(above, "-") + "-item" if "repeats" in above else self._called(node, "-")
        return "-".join(filter(None, (name, more)))

    def _sized(self, node, element, solid) -> None:
        parent = self.above[node["id"]]
        layout = parent["layout"] if parent else None
        for i, side in enumerate(SIDES):
            limits = {f"{limit}-{side}": px(node[limit][i]) for limit in ("min", "max") if node.get(limit) and node[limit][i] is not None}
            element.put(limits)
            if node[side] == "fill":
                element.limits |= limits
                element.fit |= {"flex-grow": "1", "flex-shrink": "1"} if i else {"align-self": "stretch"}
                if layout == ("row", "column")[i]:
                    element.place |= {"flex-grow": number(node.get("share", 1)), "flex-shrink": "1", "flex-basis": "0" if solid[i] else "auto"}
                elif layout in ("row", "column"):
                    element.place["align-self"] = "stretch"
                elif layout:
                    element.marks += (f"studio-fill-{'xy'[i]}",)
            elif node[side] != "hug":
                element.put({side: px(node[side])})
        if parent is None:
            element.place |= FILLED
        elif layout == "stack":
            self._laid_over(node, element, parent)
        elif layout == "grid":
            element.marks += tuple(f"studio-{axis}-{way}" for axis, way in (node.get("place") or {}).items() if node[SIDES["xy".index(axis)]] != "fill")
        else:
            self._apart(node, element, parent)
        if node.get("hidden"):
            element.place["display"] = "none"

    @staticmethod
    def _laid_over(node, element, parent) -> None:
        """In a stack. Unity puts what keeps to no side into the middle, as the styles of the stack say."""
        inside, place = parent.get("padding") or NONE4, node.get("place") or {}
        element.place["position"] = "absolute"
        shift = [0.0, 0.0]
        for i, axis in enumerate("xy"):
            before, after, way, off = inside[i], inside[i + 2], place.get(axis, "start"), place.get("d" + axis, 0)
            kept = (True, True) if node[SIDES[i]] == "fill" else (way == "start", way == "end")
            for side, value, wanted in ((ENDS[i], before + off, kept[0]), (ENDS[i + 2], after - off, kept[1])):
                if wanted:
                    element.place[side] = px(value)
            if not any(kept):
                shift[i] = (before - after) / 2 + off
                element.place |= {"align-self": "center"} if i else {}
        element.shift = tuple(shift)

    @staticmethod
    def _apart(node, element, parent) -> None:
        """The gap of a row or column, which USS does not know: a margin on all children but the first that is shown. One that is
        hidden before it has its margin on the other side, for when the game shows it."""
        across, down = parent.get("gap") or (0, 0)
        if parent.get("wrap"):
            element.place |= {**({"margin-right": px(across)} if across else {}), **({"margin-bottom": px(down)} if down else {})}
            return
        children = children_of(parent)
        first = next((i for i, child in enumerate(children) if not child.get("hidden")), 0)
        at = next(i for i, child in enumerate(children) if child is node)
        if across and at != first:
            element.place["margin-" + ENDS[(2 if at < first else 0) + (parent["layout"] == "column")]] = px(across)

    # -------------------------------------------------------------------------------------------------- boxes
    def _box(self, node, solid, main: Element | None = None) -> Element:
        """A box with what is in it. `main`: the control whose box it is."""
        main = main or Element("ui:VisualElement", self._part(node), shared=("studio-box",))
        rows = [node, *self.changes.get(node["id"], ())]
        fills, strokes, shadows = ([row[one] for row in rows if row.get(one)] for one in ("fill", "stroke", "shadow"))
        cut, layout, inside = node.get("clip") or node.get("scroll"), node.get("layout"), node.get("padding") or NONE4
        slanted = None in _known(node) and any(map(_is_slanted, fills))
        filled = bool(children_of(node)) or node.get("role") in ("slider", "progress", "input")
        # A border takes space from what is inside and adds to the least size, so it has to fit into the padding, or into a fixed size with nothing in it.
        border = not (cut or shadows or slanted) and layout in (None, "row", "column") and node.get("role") != "progress" and (
            not filled and None not in _known(node) or all(width <= room for stroke in strokes for width, room in zip(stroke["width"], inside)))
        painted = self.painted[node["id"]] = Painted(node, main, main, inside=inside if filled else None, blends=any(isinstance(fill, dict) for fill in fills), grouped=_is_group(node, rows))
        if shadows:
            painted.shadow = self._behind(main, node, "shadow")
        if slanted:
            painted.fill = self._behind(main, node, "blend", "studio:StudioBlend", _round(node))
        if strokes and not border:
            painted.line = self._behind(main, node, "line", style=_round(node))
        main.put(_round(node))
        inner = main
        if cut and shadows:  # a shadow would be cut off as well
            inner = self._within(main, node, "inside", style=_round(node))
        if cut:
            inner.put({"overflow": "hidden"})
        if node.get("scroll"):
            inner = self._scrolled(node, inner)
        if layout:
            self._arrange(node, inner, solid)
        elif filled and any(inside) and node["role"] != "progress":
            main.put(edges("padding-*", inside))
        if node["type"] == "box" and (self.controls or not (fills or strokes or node.get("scroll"))):
            main.attrs["picking-mode"] = "Ignore"  # the control around it gets the pointer, or the game behind it
        return main

    def _behind(self, main, node, what: str, type: str = "ui:VisualElement", style: Style | None = None) -> Element:
        """Something drawn over the whole of `main`, below what is in it."""
        part = Element(type, self._part(node, what), attrs={"picking-mode": "Ignore"}, shared=("studio-part",), style={"": {**(style or {})}})
        main.children.append(part)
        return part

    def _within(self, outer, node, what: str, type: str = "ui:VisualElement", style: Style | None = None) -> Element:
        """A box that fills `outer` and gives it its size."""
        part = Element(type, self._part(node, what), attrs={"picking-mode": "Ignore"}, shared=("studio-box",), style={"": {**FILLED, **(style or {})}})
        outer.children.append(part)
        return part

    def _scrolled(self, node, inner) -> Element:
        if inner.type != "ui:VisualElement" or inner.children:
            inner = self._within(inner, node, "scroll")
            del inner.attrs["picking-mode"]
        inner.type = "ui:ScrollView"
        inner.attrs |= {"mode": {"x": "Horizontal", "y": "Vertical"}[node["scroll"]], "horizontal-scroller-visibility": "Hidden", "vertical-scroller-visibility": "Hidden"}
        inner.shared += ("studio-scroll",)
        return self._within(inner, node, "content")

    def _arrange(self, node, inner, solid) -> None:
        layout, inside, gap = node["layout"], node.get("padding") or NONE4, node.get("gap") or (0, 0)
        kind = {"grid": "studio:StudioGrid", "stack": None if all(solid) else "studio:StudioStack"}.get(layout)
        if kind and inner.type != "ui:VisualElement":
            inner = self._within(inner, node, "content")
        if kind:
            inner.type = kind
        if layout == "grid":
            inner.attrs |= {"columns": str(node["columns"]), **{name: number(value) for name, value in zip(("column-gap", "row-gap"), gap) if value},
                            **{name: node[name].capitalize() for name in ("justify", "align") if node.get(name, "start") != "start"}}
        inner.put(edges("padding-*", inside) if any(inside) else {})
        if layout == "stack":
            inner.put({"flex-direction": "row", "justify-content": "center", "align-items": "flex-start"})
        elif layout != "grid":
            if node.get("wrap") and any(gap):  # the margins of the last ones lie outside
                inner = self._within(inner, node, "lines", style={"flex-grow": "0", **{f"margin-{edge}": px(-side) for edge, side in zip(("right", "bottom"), gap) if side}})
            inner.put({"flex-direction": layout, "align-items": FLEX[node.get("align", "start")], **({"justify-content": FLEX[node["justify"]]} if node.get("justify", "start") != "start" else {}),
                       **({"flex-wrap": "wrap", "align-content": "flex-start"} if node.get("wrap") else {})})
        inner.children += [self.element(child, solid) for child in children_of(node)]

    # -------------------------------------------------------------------------------------------------- paint
    def _look(self, painted: Painted, look: Node, state: bool = False) -> list[tuple[Element, str, Style]]:
        """The styles for what `look` says, a node as it is at rest or what a state makes of it."""
        makers = {"fill": self._fill, "stroke": self._stroke, "shadow": self._shadow, "opacity": self._opacity, "scale": self._scale, "move": self._move, "color": self._ink, "ink": self._ink}
        return [row for field, make in makers.items() if field in look and (state or look[field] is not None) for row in make(painted, look[field]) if row[2]]

    def _fill(self, painted, value):
        if not isinstance(value, dict):
            return [(painted.fill, "", {"background-color": color(value or CLEAR), **({"background-image": "none"} if painted.blends else {})})]
        if painted.fill is not painted.main and _is_slanted(value):
            return [(painted.fill, "", self._slanted(value))]
        return [(painted.fill, "", {"background-color": color(CLEAR), **self._gradient(value, _known(painted.node)), **({"--studio-angle": "0"} if painted.fill is not painted.main else {})})]

    def _gradient(self, fill, known) -> Style:
        """A picture as large as the box, or one that stretches: along an axis a gradient is the same however long it is."""
        if None in known:
            ramp = _ramp(fill)
            known = (ramp, ramp) if fill["type"] == "radial" else (8, ramp) if fill["angle"] % 180 else (ramp, 8)
        return {"background-image": self.package.painted(self.package.painter.box(fill=fill, size=known)), **WHOLE}

    def _slanted(self, fill) -> Style:
        """A picture that StudioBlend lays over the box, larger than it: a square with the gradient at 45 degrees in the middle
        half of its diagonal, for the quarter in which the angle is."""
        angle = fill["angle"] % 360
        square = {**fill, "angle": 45 + 90 * (angle // 90), "stops": [[0.25 + at / 2, tone] for at, tone in fill["stops"]]}
        return {"background-color": color(CLEAR), "background-image": self.package.painted(self.package.painter.box(fill=square, size=(_ramp(fill),) * 2)), **WHOLE, "--studio-angle": number(angle)}

    def _stroke(self, painted, value):
        widths, tone = (_lines(value), color(value["color"])) if value else (NONE4, color(CLEAR))
        line = {**edges("border-*-width", widths), **{f"border-{edge}-color": tone for edge in ("top", "right", "bottom", "left")}}
        if painted.line:
            return [(painted.line, "", line)]
        room = edges("padding-*", [side - width for side, width in zip(painted.inside, widths)]) if painted.inside and any(painted.inside) else {}
        return [(painted.main, "", {**line, **room})]

    def _shadow(self, painted, value):
        if not painted.shadow:  # that of a text belongs to its letters
            return []
        if not value:
            return [(painted.shadow, "", {TINT: color(CLEAR)})]
        picture = self.package.painter.box(shadow={**value, "color": WHITE}, radius=painted.node.get("radius") or NONE4, size=_known(painted.node), scale=1 if value["blur"] >= FINE else FINE)
        return [(painted.shadow, "", {**{edge: px(-side) for edge, side in zip(ENDS, picture.reach)}, "background-image": self.package.painted(picture), **WHOLE,
                                      **_slices(picture.slice, picture.scale), TINT: color(value["color"])})]

    def _opacity(self, painted, value):
        value = 1 if value is None else value
        return [(painted.main, "", {"filter": f"opacity({number(value * 100)}%)" if value < 1 else "none"} if painted.grouped else {"opacity": number(value)})]

    def _scale(self, painted, value):
        return [(painted.main, "", {"scale": " ".join([number(1 if value is None else value)] * 2)})]

    def _move(self, painted, value):
        return [(painted.main, "", {"translate": Moved(*(value or (0, 0)))})]

    def _ink(self, painted, value):
        node = painted.node
        if node["type"] == "text":
            return [(painted.main, "", {"color": color(value)})]
        if node["type"] == "vector":
            return [(painted.fill, "", {TINT: color(value)} if _one_ink(node) else {"background-image": self._drawing(node, value)})]
        if node.get("role") == "input":
            return [(painted.main, "", {"color": color(value), "--unity-cursor-color": color(value)}),
                    *([(painted.main, EMPTY, {"color": color(value)})] if "placeholderColor" not in node else [])]
        return []

    @staticmethod
    def _slowly(control: Element, change) -> None:
        """Lets everything that the states change take its time."""
        found: dict[tuple[Element, str], dict[str, None]] = {}
        for _, rows in control.looks:
            for target, inner, style in rows:
                found.setdefault((target, inner), {}).update(dict.fromkeys(name for name in style if name in ANIMATED))
        for (target, inner), names in found.items():
            if names and change["ms"]:
                target.put({"transition-property": ", ".join(names), "transition-duration": f"{number(change['ms'])}ms", "transition-timing-function": EASES[change["ease"]]}, inner)

    # -------------------------------------------------------------------------------------------------- texts and pictures
    def _text(self, node, solid) -> Element:
        style = self.design.styles[node["style"]]
        overflow, lines, outline, shadow, align = (node.get(one) for one in ("overflow", "lines", "outline", "shadow", "align"))
        element = Element("studio:StudioText", self._part(node), shared=("studio-text", self.package.text_class(node["style"])), attrs={
            "text": node["text"], **({"text-key": node["key"]} if "key" in node else {}), **({"upper": "true"} if style.upper else {}), **({"max-lines": str(lines)} if lines and overflow in ("ellipsis", "shrink") else {}),
            **({"shrink": "true"} if overflow == "shrink" else {}), "picking-mode": "Ignore"})
        element.put({**({"white-space": "pre-wrap"} if node.get("wrap") else {}), **({"-unity-text-align": {"center": "upper-center", "end": "upper-right"}[align]} if align in ("center", "end") else {}),
                     **({"overflow": "hidden"} if overflow else {}), **({"text-overflow": "ellipsis"} if overflow == "ellipsis" and not node.get("wrap") else {}),
                     **({"max-height": px(lines * style.line)} if lines and overflow != "ellipsis" else {}),
                     **({"-unity-text-outline-width": px(2 * outline["width"]), "-unity-text-outline-color": color(outline["color"])} if outline else {}),
                     **({"text-shadow": f"{px(shadow['x'])} {px(shadow['y'])} 0 {color(shadow['color'])}"} if shadow else {})})
        self.painted[node["id"]] = Painted(node, element, element)
        return element

    def _image(self, node, solid) -> Element:
        source = self.design.pictures.get(node.get("asset"))
        element = Element("ui:VisualElement", self._part(node), attrs={"picking-mode": "Ignore"}, shared=("studio-box",))
        self.painted[node["id"]] = Painted(node, element, element)
        if source:
            with Image.open(source) as picture:
                self._natural(node, element, picture.size)
            element.put({"background-image": self.package.picture(node["asset"]), **WHOLE, "background-size": {"cover": "cover", "contain": "contain"}.get(node["fit"], "100% 100%"),
                         **(_slices(node["slice"]) if node["fit"] == "slice" else {}), **({TINT: color(node["tint"])} if "tint" in node else {})})
        return element

    @staticmethod
    def _natural(node, element, size):
        """A side that is as large as the content: as large as the picture, or by its proportions to the other side."""
        for i, side in enumerate(SIDES):
            other = node[SIDES[1 - i]]
            if node[side] == "hug" and other == "fill" and node["fit"] != "slice":
                element.put({"aspect-ratio": f"{number(size[0])} / {number(size[1])}"})
            elif node[side] == "hug":
                node[side] = size[i] if other in ("hug", "fill") or node["fit"] == "slice" else other * size[i] / size[1 - i]

    def _vector(self, node, solid) -> Element:
        node |= {side: node["view"][i] for i, side in enumerate(SIDES) if node[side] == "hug"}
        element = shape = Element("ui:VisualElement", self._part(node), attrs={"picking-mode": "Ignore"}, shared=("studio-box",))
        if any(around := _framed(node)[0]):  # what lies past the edge is a share of the size
            shape = self._behind(element, node, "shape", style={edge: f"{number(-100 * side / node['view'][i % 2])}%" for i, (edge, side) in enumerate(zip(ENDS, around))})
        shape.put({**WHOLE, "background-size": "contain", **({"background-image": self._drawing(node, WHITE if _one_ink(node) else None)} if _one_ink(node) or "ink" not in node else {})})
        self.painted[node["id"]] = Painted(node, element, shape)
        return element

    def _drawing(self, node, ink) -> str:
        around, scale = _framed(node)
        if paths.spiky(node):  # Unity does not cut off a miter
            return self.package.painted(self.package.painter.vector({**node, **({"ink": ink} if ink else {})}, tuple(side * scale for side in node["view"]), FINE))
        size = tuple((view + around[i] + around[i + 2]) * scale for i, view in enumerate(node["view"]))
        # Unity ends lines round or flat.
        drawn = {**node, "paths": [{**one, "d": paths.long_ends(one["d"], one["stroke"]["width"] / 2)} if one.get("stroke", {}).get("cap") == "square" else one for one in node["paths"]]}
        return self.package.vector(self._called(node, "-"), paths.svg(drawn, size, ink, around))

    # -------------------------------------------------------------------------------------------------- controls
    def _control(self, node, type: str, attrs: Style | None = None) -> Element:
        return Element(type, self._part(node), attrs={**(attrs or {}), **({"enabled": "false"} if node.get("disabled") else {})}, shared=("studio-control",))

    def _button(self, node, solid) -> Element:
        return self._box(node, solid, self._control(node, "ui:Button"))

    def _toggle(self, node, solid) -> Element:
        return self._box(node, solid, self._control(node, "studio:StudioToggle", {**({"group": node["group"]} if "group" in node else {}), **({"value": "true"} if node.get("on") else {})}))

    def _input(self, node, solid) -> Element:
        main = self._control(node, "studio:StudioInput", {**({"placeholder-text": node["placeholder"]} if "placeholder" in node else {}), **({"text-key": node["key"]} if "key" in node else {}),
                                                          **({"max-length": str(node["most"])} if "most" in node else {})})
        main.shared += (self.package.text_class(node["style"]),)
        main.put({"min-height": px(self.design.styles[node["style"]].line)}, TYPED)
        if "placeholderColor" in node:
            main.put({"color": color(node["placeholderColor"])}, EMPTY)
        return self._box(node, solid, main)

    @staticmethod
    def _range(node) -> Style:
        low, high = node["range"]
        return {"low-value": number(low), "high-value": number(high), "value": number(node["value"])}

    def _slider(self, node, solid) -> Element:
        toward, thumb, track = node.get("toward", "right"), node["thumb"], node.get("track", {})
        upright = toward in ("up", "down")
        main = self._control(node, "studio:StudioSlider", {**self._range(node), **({"step": number(node["step"])} if node.get("step") else {}), **({"direction": "Vertical"} if upright else {}),
                                                           **({"inverted": "true"} if toward in ("left", "down") else {})})
        main.put({**(self._drawn(track) if track else {}), **_middle(track.get("size"), upright)}, TRACK)
        if "bar" in node:  # it lies on the track, and in it for Unity
            main.put({**self._drawn(node["bar"]), **(edges("*", [-width for width in _lines(track["stroke"])]) if track.get("stroke") else {})}, BAR)
        size = tuple(thumb[side] for side in SIDES)
        main.put({**self._drawn(thumb, size), **{side: px(value) for side, value in zip(SIDES, size)}, **_middle(size[0 if upright else 1], upright, sized=False)}, THUMB)
        if thumb.get("shadow"):
            picture = self.package.painter.box(shadow=thumb["shadow"], radius=thumb.get("radius") or NONE4, size=size)
            left, top, right, bottom = picture.reach
            main.put({"display": "flex", "width": px(size[0] + left + right), "height": px(size[1] + top + bottom), "left" if upright else "top": "50%",
                      "margin-left": px(-left - (size[0] / 2 if upright else 0)), "margin-top": px(-top - (0 if upright else size[1] / 2)),
                      "background-image": self.package.painted(picture), **WHOLE}, GLOW)
        return self._box(node, solid, main)

    def _progress(self, node, solid) -> Element:
        toward, inside, thick = node.get("toward", "right"), node.get("padding") or NONE4, node.get("track", {}).get("size")
        main = self._control(node, "studio:StudioProgress", {**self._range(node), **({"toward": toward.capitalize()} if toward != "right" else {})})
        room = {edge: px(side) for edge, side in zip(ENDS, inside)}
        if thick is not None:
            i = 0 if toward in ("up", "down") else 1
            room |= {ENDS[i]: "50%", ENDS[i + 2]: "auto", SIDES[i]: px(thick), f"margin-{ENDS[i]}": px((inside[i] - inside[i + 2] - thick) / 2)}
        main.put(room, ROOM)
        for part, inner in (("track", PROGRESS_TRACK), ("bar", PROGRESS_BAR)):
            if part in node:
                main.put(self._drawn(node[part]), inner)
        return self._box(node, solid, main)

    def _drawn(self, part, size=(None, None)) -> Style:
        """The paint of a part of a slider or progress."""
        fill, stroke = part["fill"], part.get("stroke")
        paint = self._gradient(fill, size) if isinstance(fill, dict) else {"background-color": color(fill)}
        return {**paint, **_round(part), **({**edges("border-*-width", _lines(stroke)), "border-color": color(stroke["color"])} if stroke else {})}


ANIMATED = {"background-color", TINT, "opacity", "filter", "scale", "translate", "color", *ENDS,
            *(one.replace("*", edge) for edge in ENDS for one in ("border-*-width", "border-*-color", "padding-*"))}


def _lines(stroke) -> list[float]:
    """The widths of a stroke. Of half a px on the screen the workshop draws nothing and Unity a whole one, unless it is a little less."""
    return [width - 0.01 if width > 1 and width % 1 == 0.5 else width for width in stroke["width"]]


def _round(look) -> Style:
    return {f"border-{corner}-radius": px(side) for corner, side in zip(CORNERS, look["radius"])} if any(look.get("radius") or ()) else {}


def _slices(widths, scale: float = 1) -> Style:
    """With half px where Unity wants whole ones, the picture would be cut elsewhere than the element. `scale`: px of the
    picture for one of the interface."""
    return {**{f"-unity-slice-{edge}": number(side) for edge, side in zip(ENDS, widths)}, "-unity-slice-scale": px(1 / scale)} if any(widths) else {}


def _middle(thick: float | None, upright: bool, sized: bool = True) -> Style:
    """In the middle of a slider, across the way of its value; over the whole of it without a thickness."""
    i = 0 if upright else 1
    if thick is None:
        return {ENDS[i]: "0", ENDS[i + 2]: "0", SIDES[i]: "auto", f"margin-{ENDS[i]}": "0"}
    return {ENDS[i]: "50%", ENDS[i + 2]: "auto", f"margin-{ENDS[i]}": px(-thick / 2), **({SIDES[i]: px(thick)} if sized else {})}


def _framed(node) -> tuple[tuple[float, float, float, float], float]:
    """What the drawing of a vector has around its view, and how many px a unit of the view gets. Nothing is around it while it
    stays inside but for a hair; a painted one has whole px there."""
    scale = min((RAMP if node[side] == "fill" else node[side]) / view for side, view in zip(SIDES, node["view"]))
    over = paths.overhang(node)
    if paths.spiky(node):
        return tuple(math.ceil(side * scale) / scale for side in over), scale
    return over if max(over) > 0.01 * max(node["view"]) else (0, 0, 0, 0), scale


def _known(look) -> tuple[float | None, float | None]:
    """Width and height as far as they are numbers."""
    return tuple(None if look.get(side) in (None, "fill", "hug") else look[side] for side in SIDES)


def _ramp(fill) -> int:
    """px of a picture of this gradient that is stretched: more where a color ends without a passage."""
    return RAMP * (FINE if any(b[0] - a[0] < 2 / RAMP for a, b in zip(fill["stops"], fill["stops"][1:])) else 1)


def _is_slanted(fill) -> bool:
    return isinstance(fill, dict) and fill["type"] == "linear" and bool(fill["angle"] % 90)


def _is_group(node, rows) -> bool:
    """Whether several parts fade together at some time. With `opacity` Unity would let every one of them fade by itself."""
    return any(0 < row["opacity"] < 1 for row in rows if row.get("opacity") is not None) and (bool(children_of(node)) or node.get("role") in ("slider", "progress"))


def _one_ink(node) -> bool:
    """Whether all of a vector has the ink, so that a white picture can take its color."""
    return not any("fill" in one or "color" in one.get("stroke", {}) for one in node["paths"])
