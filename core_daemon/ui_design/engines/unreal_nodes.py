"""The widgets of Unreal for a tree of the document."""

from __future__ import annotations

import json
from typing import Any, Iterator

from PIL import Image

from ..tree import children_of, walk
from .describe import Design, Node, channels, looks, whole
from .unreal_blueprint import STUDIO, UMG, At, Item

SIDES = ("width", "height")
EDGES = ("Left", "Top", "Right", "Bottom")
PAINT = ("fill", "stroke", "shadow")
NONE4 = [0, 0, 0, 0]
CLEAR, WHITE = "#00000000", "#FFFFFFFF"
ACROSS = {"start": "HAlign_Left", "center": "HAlign_Center", "end": "HAlign_Right", "fill": "HAlign_Fill"}
DOWN = {"start": "VAlign_Top", "center": "VAlign_Center", "end": "VAlign_Bottom", "fill": "VAlign_Fill"}
SHARE = {"start": 0.0, "center": 0.5, "end": 1.0}
STATES = {"selected": "Selected", "hover": "Hover", "focused": "Focused", "pressed": "Pressed", "disabled": "Disabled"}
EASES = {"linear": "Linear", "in": "In", "out": "Out", "smooth": "Smooth"}
TOWARD = {"right": "Right", "left": "Left", "up": "Up", "down": "Down"}
WAYS = {"next": "Next", "up": "Up", "down": "Down", "left": "Left", "right": "Right"}
# Brushes in the style of a control, each with the states in which it shows.
SLOTS: dict[str, dict[str, tuple[str, ...]]] = {
    "button": {"Normal": (), "Hovered": ("hover",), "Pressed": ("pressed",), "Disabled": ("disabled",)},
    "toggle": {"UncheckedImage": (), "UncheckedHoveredImage": ("hover",), "UncheckedPressedImage": ("pressed",),
               "CheckedImage": ("selected",), "CheckedHoveredImage": ("selected", "hover"), "CheckedPressedImage": ("selected", "pressed")},
    "input": {"BackgroundImageNormal": (), "BackgroundImageHovered": ("hover",), "BackgroundImageFocused": ("focused",), "BackgroundImageReadOnly": ()},
    "slider": {}, "progress": {},
}
KINDS = {"text": "Text", "image": "Image", "vector": "Icon", "button": "Button", "toggle": "Toggle", "slider": "Slider", "progress": "Progress", "input": "Input"}
LAYOUTS = {"row": "Row", "column": "Column", "grid": "Grid", "stack": "Stack", None: "Box"}
SEEN = {"Visibility": "SelfHitTestInvisible"}  # it lets the mouse through to what lies behind
NOTHING = {"DrawAs": "NoDrawType"}


# -------------------------------------------------------------------------------------------------------------- values
def linear(color: str) -> dict[str, float]:
    *light, alpha = channels(color)
    return {**{name: round(one / 12.92 if one <= 0.04045 else ((one + 0.055) / 1.055) ** 2.4, 7) for name, one in zip("RGB", light)}, "A": round(alpha, 7)}


def slate(color: str) -> dict[str, Any]:
    return {"SpecifiedColor": linear(color), "ColorUseRule": "UseColor_Specified"}


def margin(sides) -> dict[str, float]:
    return {edge: round(float(side), 4) for edge, side in zip(EDGES, sides)}


def xy(x: float, y: float) -> dict[str, float]:
    return {"X": round(float(x), 4), "Y": round(float(y), 4)}


def quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def words(text: str) -> str:
    """A text that is the same in every language, as Unreal writes it."""
    return f"INVTEXT({quoted(text)})"


def is_even(stroke: Node | None) -> bool:
    return not stroke or len(set(stroke["width"])) == 1


# -------------------------------------------------------------------------------------------------------------- components
class Kin:
    """The nodes that are the same node of a component, in it and wherever it is used. What one of them needs, the widgets of
    all have, so that they differ in values only."""

    def __init__(self, design: Design):
        self._key: dict[int, Any] = {}
        self._nodes: dict[Any, list[Node]] = {}
        self._rows: dict[Any, list[Node]] = {}
        for part in design.components:
            self._enter(part.root, part.id, "", {}, top=True)
        for screen in design.screens:
            self._enter(screen.root, None, "", {}, top=False)

    def _enter(self, node, part, inner, changes, top):
        """`inner` stands in front of the ids of the component `part`, whose root is the node that is `top`."""
        if "from" in node and not top:
            part, inner, top = node["from"], node["id"] + "/", True
        key = (part, "" if top else node["id"].removeprefix(inner)) if part else id(node)
        self._key[id(node)] = key
        if node["type"] == "control":
            changes = {}
            for _, rows in looks(node):
                for name, change in rows.items():
                    changes.setdefault(name, []).append(change)
        self._nodes.setdefault(key, []).append(node)
        self._rows.setdefault(key, []).extend([node, *changes.get(node["id"], ())])
        for child in children_of(node):
            self._enter(child, part, inner, changes, top=False)

    def nodes(self, node: Node) -> list[Node]:
        return self._nodes[self._key[id(node)]]

    def values(self, node: Node, *fields: str) -> Iterator[Any]:
        """What any of them has there, at rest or in a state."""
        return (row[one] for row in self._rows[self._key[id(node)]] for one in fields if row.get(one))

    def has(self, node: Node, *fields: str) -> bool:
        return any(True for _ in self.values(node, *fields))


# -------------------------------------------------------------------------------------------------------------- nodes
class Maker:
    """Makes the widgets of one tree of the document: a screen, or, as `part`, a component by itself."""

    def __init__(self, package, root: Node, part: bool):
        self.package, self.design, self.kin, self.part = package, package.design, package.kin, root if part else None
        self.nodes = {node["id"]: node for node in walk(root)}
        self.items: dict[str, Item] = {}  # what shows the node
        self.outer: dict[str, Item] = {}  # what holds all of it, for opacity and moving
        self.root = self._item(root, (True, True))

    def _item(self, node: Node, solid) -> Item:
        """`solid`: whether width and height of the parent stay the same whatever is in it."""
        use = node["from"] if "from" in node and node is not self.part else None
        fixed = [all(one[side] not in ("fill", "hug") for one in self.kin.nodes(node)) for side in SIDES]
        # A component does not know the place it will stand in.
        solid = tuple(fixed[i] or node[side] == "fill" and solid[i] and not use and node is not self.part for i, side in enumerate(SIDES))
        item: Item = getattr(self, "_" + node.get("role", node["type"]))(node, solid)
        name, inner = self._name(node), self.package.root_names[use] if use else ""
        item.id, item.code, item.name = node["id"], bool(node.get("code")), inner or name
        self.items[node["id"]] = outer = item
        if node.get("role") == "progress" and children_of(node):
            content = self._content(node, solid)
            item.slot = content.slot = {"HorizontalAlignment": ACROSS["fill"], "VerticalAlignment": DOWN["fill"]}
            outer = Item(UMG + "Overlay", {**SEEN}, [item, content], tail="_Inside")
        if self.kin.has(node, "blur"):
            outer = Item(STUDIO + "StudioBlur", {**SEEN, "BlurStrength": float(node.get("blur", 0)), "CornerRadius": _corners(node), "Padding": margin(NONE4)}, [outer], tail="_Blur")
        for one in outer.walk():
            one.name, one.tail = one.name or item.name + one.tail, ""
        outer.part, outer.inner, outer.name = use, outer.name if use else "", name if use else outer.name
        outer.hidden, outer.label = bool(node.get("hidden")), node.get("name")
        self.outer[node["id"]] = outer
        if node["type"] == "control":
            self._states(node, item)
        if "opacity" in node:
            outer.props["RenderOpacity"] = float(node["opacity"])
        if node.get("turn"):
            outer.props["RenderTransform"] = {"Translation": xy(0, 0), "Angle": float(node["turn"])}
        return outer

    def _name(self, node) -> str:
        return widget_name(node, self.package.roots.get(node.get("from")))

    @staticmethod
    def _size(node) -> dict[str, Any]:
        least, most = [0.0, 0.0], [0.0, 0.0]
        for i, side in enumerate(SIDES):
            low, high = _limits(node, i)
            if node[side] not in ("fill", "hug"):
                least[i] = most[i] = max(low or 0, node[side] if high is None else min(node[side], high), 0.01)
            elif node[side] == "fill" and high is not None:
                least[i] = most[i] = high  # its place may be smaller, and then it is, too
            else:
                least[i], most[i] = low or 0, high or 0
        return {"Least": xy(*least), "Most": xy(*most)}

    # -------------------------------------------------------------------------------------------------- places
    @staticmethod
    def _way(node, i, otherwise) -> str:
        """Which side of its place a node keeps to. One that fills, but only up to a limit, begins where its place does."""
        if node[SIDES[i]] == "fill":
            return "fill" if _limits(node, i)[1] is None else "start"
        return (node.get("place") or {}).get("xy"[i]) or otherwise or "start"

    def _aligned(self, node, across=None, down=None) -> dict[str, Any]:
        return {"HorizontalAlignment": ACROSS[self._way(node, 0, across)], "VerticalAlignment": DOWN[self._way(node, 1, down)]}

    def _anchored(self, node, size) -> dict[str, Any]:
        """`size`: of the widget, where it is a number."""
        place = node.get("place") or {}
        low, high, offsets, own = [0.0, 0.0], [0.0, 0.0], [0.0] * 4, [0.0, 0.0]
        for i, axis in enumerate("xy"):
            way, shift = self._way(node, i, None), place.get("d" + axis, 0)
            if way == "fill":
                high[i], offsets[i], offsets[i + 2] = 1.0, shift, -shift
            else:
                low[i] = high[i] = own[i] = SHARE[way]
                offsets[i], offsets[i + 2] = shift, size["Least"]["XY"[i]]
        by_content = "hug" in (node["width"], node["height"])
        return {"LayoutData": {"Anchors": {"Minimum": xy(*low), "Maximum": xy(*high)}, "Offsets": margin(offsets), "Alignment": xy(*own)}, "bAutoSize": by_content}

    # -------------------------------------------------------------------------------------------------- boxes
    def _box(self, node, solid) -> Item:
        inside, kin = self._panel(node, solid), self.kin
        sized = any(one[side] not in ("fill", "hug") or _limits(one, i) != (None, None) for one in kin.nodes(node) for i, side in enumerate(SIDES))
        round_ = any(node.get("radius") or ())
        clip = {"Clipping": "ClipToBounds"} if node.get("clip") and not round_ else {}
        if inside and not (sized or kin.has(node, *PAINT, "padding", "radius") or any(map(_ends, kin.nodes(node)))):
            inside.props |= clip
            inside.tail = ""
            return inside
        return Item(STUDIO + "StudioBox", {**SEEN, "Background": self.brush(node), **self._extras(node), "Size": self._size(node), **clip, **({"bClipRound": True} if round_ and (node.get("clip") or node.get("scroll")) else {}),
                                           **self._inset(node)}, [inside] if inside else [])

    @staticmethod
    def _inset(node) -> dict[str, Any]:
        """Where what is in a box or control lies in it. What scrolls takes the free space around it along."""
        across, down = _ends(node) or ("fill", "fill")
        return _slot(NONE4 if node.get("scroll") else node.get("padding") or NONE4, across, down)

    def _content(self, node, solid) -> Item | None:
        """What is in a control that cannot have free space around its content."""
        inside = self._panel(node, solid)
        if inside and (self.kin.has(node, "padding") or any(map(_ends, self.kin.nodes(node)))):
            inside = Item(STUDIO + "StudioBox", {**SEEN, "Background": NOTHING, **self._inset(node)}, [inside], tail="_Content")
        return inside

    def _panel(self, node, solid) -> Item | None:
        """The panel that lays out the children, in what makes it scroll."""
        if not children_of(node):
            return None
        made = [(child, self._item(child, solid)) for child in children_of(node)]
        panel: Item = getattr(self, "_lay_" + node["layout"])(node, made, solid)
        panel.tail, panel.props = "_Layout", {**SEEN, **panel.props}
        if not node.get("scroll"):
            return panel
        sideways = node["scroll"] == "x"
        panel.slot = {"Padding": margin(node.get("padding") or NONE4), "HorizontalAlignment": ACROSS["start" if sideways else "fill"], "VerticalAlignment": DOWN["fill" if sideways else "start"]}
        return Item(UMG + "ScrollBox", {
            "Visibility": "Visible", "Orientation": "Orient_Horizontal" if sideways else "Orient_Vertical", "ScrollBarVisibility": "Collapsed", "bIsFocusable": False,
            "NavigationDestination": "IntoView", "WidgetStyle": {f"{edge}ShadowBrush": NOTHING for edge in EDGES}}, [panel], tail="_Scroll")

    def _lay_stack(self, node, made, solid) -> Item:
        limited = any(child[side] == "fill" and _limits(child, i)[1] is not None for child, _ in made for i, side in enumerate(SIDES))
        free = all(solid) and not limited and not node.get("scroll")
        for child, item in made:
            place = child.get("place") or {}
            if free:
                item.slot = self._anchored(child, self.items[child["id"]].props.get("Size", self._size(child)))
                continue
            item.slot = self._aligned(child)
            if place.get("dx") or place.get("dy"):  # which takes no space
                item.props["RenderTransform"] = {"Translation": xy(place.get("dx", 0), place.get("dy", 0)), "Angle": float(child.get("turn", 0))}
        return Item(UMG + ("CanvasPanel" if free else "Overlay"), children=[item for _, item in made])

    def _lay_row(self, node, made, solid) -> Item:
        return self._wrapping(node, made) if node.get("wrap") else self._line(node, made, 0)

    def _lay_column(self, node, made, solid) -> Item:
        return self._line(node, made, 1)

    def _line(self, node, made, along) -> Item:
        gap, own = (node.get("gap") or [0, 0])[along], any(map(_beyond, self.kin.nodes(node)))
        shown = [not child.get("hidden") for child, _ in made]
        first = shown.index(True) if True in shown else len(made)
        for i, (child, item) in enumerate(made):
            fills, (low, high) = child[SIDES[along]] == "fill", _limits(child, along)
            # What is hidden before the first one keeps its gap on the other side, for when the game shows it.
            sides = [0, 0, 0, 0]
            sides[along if i > first else along + 2] = 0 if i == first else gap
            item.slot = {"Size": {"Value": float(child.get("share", 1)) if fills else 1.0, "SizeRule": "Fill" if fills else "Automatic"}, "Padding": margin(sides),
                         **({"Least": float(fills and low or 0), "Most": float(fills and high or 0)} if own else {}),
                         **self._aligned(child, *((None, node.get("align")) if along == 0 else (node.get("align"), None)))}
        way = {"Orientation": ("Orient_Horizontal", "Orient_Vertical")[along], "Justify": node.get("justify", "start").capitalize()} if own else {}
        return Item(STUDIO + "StudioStackBox" if own else UMG + ("HorizontalBox", "VerticalBox")[along], way, [item for _, item in made])

    def _wrapping(self, node, made) -> Item:
        for child, item in made:
            item.slot = {**self._aligned(child, None, node.get("align")), "bFillEmptySpace": child["width"] == "fill"}
        across = node.get("justify", "start")
        return Item(UMG + "WrapBox", {"InnerSlotPadding": xy(*(node.get("gap") or (0, 0))), "HorizontalAlignment": ACROSS["start" if across == "between" else across]}, [item for _, item in made])

    def _lay_grid(self, node, made, solid) -> Item:
        columns, gap = node["columns"], node.get("gap") or [0, 0]
        # Hidden ones take no cell. They come last, for when the game shows them.
        made = sorted(made, key=lambda one: bool(one[0].get("hidden")))
        cells = [child for child, _ in made if not child.get("hidden")]
        rows = max(1, -(-len(cells) // columns))

        def room(column, row):
            """The gaps, shared out so that every column, and every row, loses the same to them."""
            row = min(row, rows - 1)
            return [gap[0] * column / columns, gap[1] * row / rows, gap[0] * (columns - 1 - column) / columns, gap[1] * (rows - 1 - row) / rows]

        for i, (child, item) in enumerate(made):
            row, column = divmod(i, columns)
            item.slot = {"Column": column, "Row": row, **_slot(room(column, row), self._way(child, 0, node.get("justify")), self._way(child, 1, node.get("align")))}
        empty = [Item(UMG + "Spacer", {**SEEN, "Size": xy(0, 0)}, slot={"Column": column, "Row": 0, "Padding": {**margin(room(column, 0)), "Top": 0.0, "Bottom": 0.0}}, tail=f"_Column_{column}")
                 for column in range(len(made), columns)]
        fills = {"ColumnFill": [float(any(child["width"] == "fill" for child in cells[column::columns])) for column in range(columns)],
                 "RowFill": [float(any(child["height"] == "fill" for child in cells[row * columns:(row + 1) * columns])) for row in range(rows)]}
        return Item(UMG + "GridPanel", fills, [*(item for _, item in made), *empty])

    # -------------------------------------------------------------------------------------------------- paint
    def brush(self, look: Node) -> dict[str, Any]:
        """Fill, corners and a line that is the same on all sides."""
        fill, stroke = look.get("fill"), look.get("stroke")
        line = stroke if stroke and is_even(stroke) and stroke["width"][0] else None
        gradient = {"ResourceObject": self.package.gradient(fill)} if isinstance(fill, dict) else {}
        return {"DrawAs": "RoundedBox", "TintColor": slate(WHITE if gradient else fill or CLEAR), **gradient, "OutlineSettings": {
            "CornerRadii": _corners(look), "RoundingType": "FixedRadius", "Color": slate(line["color"] if line else CLEAR), "Width": float(line["width"][0]) if line else 0.0}}

    def _extras(self, look: Node) -> dict[str, Any]:
        """What a brush cannot draw: a line that is not the same on all sides, and a soft shadow."""
        return {"Edge": self._edge(look), "Shadow": self._shadow(look)}

    def _edge(self, look) -> dict[str, Any]:
        stroke = look.get("stroke")
        if is_even(stroke):
            return NOTHING
        picture = self.package.painter.box(stroke={**stroke, "color": WHITE}, radius=look.get("radius") or NONE4, size=_known(look), scale=self.package.scale)
        return self._sliced(picture, stroke["color"])

    def _shadow(self, look) -> dict[str, Any]:
        shadow = look.get("shadow")
        if not shadow:
            return {"Image": NOTHING, "Reach": margin(NONE4)}
        picture = self.package.painter.box(shadow={**shadow, "color": WHITE}, radius=look.get("radius") or NONE4, size=_known(look))
        return {"Image": self._sliced(picture, shadow["color"]), "Reach": margin(picture.reach)}

    def _sliced(self, picture, color) -> dict[str, Any]:
        """A painted picture whose edges keep their size."""
        size = [whole((picture.size[i] + picture.reach[i] + picture.reach[i + 2]) * picture.scale) for i in (0, 1)]
        return {"DrawAs": "Box", "ResourceObject": self.package.painted(picture), "TintColor": slate(color), "ImageSize": xy(*(side / picture.scale for side in size)),
                "Margin": {edge: round(side / size[i % 2], 6) for i, (edge, side) in enumerate(zip(EDGES, picture.slice))}}

    def _part(self, control: Node, part: Node | None) -> dict[str, Any]:
        """Track, bar or thumb."""
        if not part:
            return NOTHING
        if is_even(part.get("stroke")):
            return self.brush(part)
        if isinstance(part["fill"], dict):
            self.package.uneven[control["id"]] = True
            return self.brush(part)
        return self._sliced(self.package.painter.box(fill=part["fill"], stroke=part["stroke"], radius=part.get("radius") or NONE4, size=_known(part), scale=self.package.scale), WHITE)

    # -------------------------------------------------------------------------------------------------- texts and pictures
    def _words(self, node, text) -> str:
        return self.package.text(node["key"], text) if "key" in node else words(text)

    def _text(self, node, solid) -> Item:
        style = self.design.styles[node["style"]]
        outline, shadow, face, most = node.get("outline"), node.get("shadow"), style.face, _limits(node, 0)[1]
        limited = node["width"] != "hug" or most is not None
        overflow, wraps = node.get("overflow") if limited else None, bool(node.get("wrap")) and limited
        wide = node["width"] if node["width"] not in ("fill", "hug") else most
        above, below = whole(face.ascent * style.size), whole(face.descent * style.size)
        return Item(STUDIO + "StudioText", {
            **SEEN, "Text": self._words(node, node["text"]), "Font": self.package.font(node["style"], outline), "ColorAndOpacity": slate(node["color"]), "Size": self._size(node),
            "LineHeight": round(style.line, 4), "Baseline": round((style.line - above - below) / 2 + above, 4), "TextTransformPolicy": "ToUpper" if style.upper else "None",
            **({"Justification": {"center": "Center", "end": "Right"}[node["align"]]} if node.get("align", "start") != "start" else {}),
            "WrappingPolicy": "AllowPerCharacterWrapping" if wraps and overflow != "shrink" else "DefaultWrapping",
            **({"AutoWrapText": True} if wraps and node["width"] == "fill" else {}), **({"WrapTextAt": float(wide)} if wraps and wide is not None else {}),
            **({"TextOverflowPolicy": "MultilineEllipsis" if wraps else "Ellipsis"} if overflow == "ellipsis" else {}), **({"Clipping": "ClipToBounds"} if overflow else {}),
            **({"MostLines": node["lines"]} if "lines" in node else {}), **({"bShrink": True} if overflow == "shrink" else {}),
            "ShadowOffset": xy(shadow["x"], shadow["y"]) if shadow else xy(0, 0), "ShadowColorAndOpacity": linear(shadow["color"] if shadow else CLEAR)})

    def _image(self, node, solid) -> Item:
        source, size = self.design.pictures.get(node.get("asset")), self._size(node)
        brush, follow = NOTHING, {}
        if source:
            with Image.open(source) as picture:
                natural = picture.size
            brush = {"DrawAs": "Image", "ResourceObject": self.package.picture(node["asset"], cut=node["fit"] == "slice"), "ImageSize": xy(*natural)}
            if node["fit"] == "slice":
                brush |= {"DrawAs": "Box", "Margin": {edge: round(side / natural[i % 2], 6) for i, (edge, side) in enumerate(zip(EDGES, node["slice"]))}}
            follow = self._natural(node, natural, size)
        return Item(STUDIO + "StudioImage", {**SEEN, "Brush": brush, "ColorAndOpacity": linear(node.get("tint", WHITE)), "Size": size, **follow,
                                             "Fit": {"cover": "Cover", "contain": "Contain", "stretch": "Stretch", "slice": "Stretch"}[node["fit"]]})

    @staticmethod
    def _natural(node, natural, size) -> dict[str, Any]:
        """A side that is as large as the content is as large as the picture, or by its proportions to the other side."""
        for i, side in enumerate(SIDES):
            other = node[SIDES[1 - i]]
            if node[side] != "hug":
                continue
            if other == "fill":
                return {"Follow": ("Width", "Height")[i]}
            length, axis = natural[i] if other == "hug" else other * natural[i] / natural[1 - i], "XY"[i]
            least, most = size["Least"], size["Most"]
            least[axis] = most[axis] = round(max(least[axis], min(length, most[axis] or length)), 4)
        return {}

    def _vector(self, node, solid) -> Item:
        inked = _one_ink(node) and "ink" in node
        return Item(STUDIO + "StudioImage", {**SEEN, "Fit": "Contain", "Size": self._size({**node, **_view_sized(node)}), "ColorAndOpacity": linear(node["ink"] if inked else WHITE), **self._drawn(node, node.get("ink"))})

    def _drawn(self, node, ink) -> dict[str, Any]:
        known = {**node, **_view_sized(node)}
        # One that fills has no size yet, so it is painted in a middling one.
        scale = min((256 if known[side] == "fill" else max(known[side], 1)) / view for side, view in zip(SIDES, node["view"]))
        size = tuple(side * scale for side in node["view"])
        picture = self.package.painter.vector({**node, **({"ink": WHITE if _one_ink(node) else ink} if ink else {})}, size, self.package.scale)
        return {"Brush": {"DrawAs": "Image", "ResourceObject": self.package.painted(picture), "ImageSize": xy(*size)}, "Reach": margin(picture.reach)}

    # -------------------------------------------------------------------------------------------------- controls
    def _control(self, node, cls, style, **props) -> Item:
        return Item(STUDIO + cls, {"Visibility": "Visible", "WidgetStyle": style, **self._extras(node), "Size": self._size(node), **({"bIsEnabled": False} if node.get("disabled") else {}),
                                   **({"Clipping": "ClipToBounds"} if node.get("clip") else {}), **props})

    def _faces(self, node) -> dict[str, Any]:
        """The brushes of the style of a control."""
        states = node.get("states") or {}
        return {name: self.brush({**node, **{field: value for state in stands for field, value in states.get(state, {}).items() if field in PAINT}}) for name, stands in SLOTS[node["role"]].items()}

    def _button(self, node, solid) -> Item:
        inside = self._panel(node, solid)
        if inside:
            inside.slot = self._inset(node)
        item = self._control(node, "StudioButton", {**self._faces(node), "NormalPadding": margin(NONE4), "PressedPadding": margin(NONE4)}, IsFocusable=True)
        item.children = [inside] if inside else []
        return item

    def _toggle(self, node, solid) -> Item:
        inside = self._content(node, solid)
        item = self._control(node, "StudioToggle", {"CheckBoxType": "ToggleButton", "Padding": margin(NONE4), **self._faces(node)}, IsFocusable=True, HorizontalAlignment=ACROSS["fill"],
                             **({"CheckedState": "Checked"} if node.get("on") else {}), **({"Group": node["group"]} if "group" in node else {}))
        item.children = [inside] if inside else []
        return item

    def _input(self, node, solid) -> Item:
        ink, hint = slate(node["ink"]), node.get("placeholderColor")
        style = {**self._faces(node), "Padding": margin(node.get("padding") or NONE4), "TextStyle": {"Font": self.package.font(node["style"], None)},
                 **{f"{which}ForegroundColor": ink for which in ("", "Focused", "ReadOnly")}, "BackgroundColor": slate(WHITE)}
        return self._control(node, "StudioInput", style, HintText=self._words(node, node.get("placeholder", "")), bOverride_HintColor=hint is not None, HintColor=linear(hint or node["ink"]),
                             **({"MostCharacters": node["most"]} if "most" in node else {}))

    def _measured(self, node, cls, style, **props) -> Item:
        """A slider or progress."""
        rail = {"Toward": TOWARD[node.get("toward", "right")], "Padding": margin(node.get("padding") or NONE4), "Thickness": float(node.get("track", {}).get("size", 0))}
        low, high = node["range"]
        return self._control(node, cls, style, Rail=rail, Background=self.brush(node), MinValue=float(low), MaxValue=float(high), Value=float(node["value"]), **props)

    def _slider(self, node, solid) -> Item:
        thumb = node["thumb"]
        image = {**self._part(node, thumb), "ImageSize": xy(thumb["width"], thumb["height"])}
        return self._measured(node, "StudioSlider", {"NormalBarImage": self._part(node, node.get("track")), **{f"{which}ThumbImage": image for which in ("Normal", "Hovered", "Disabled")}},
                              Bar=self._part(node, node.get("bar")), ThumbShadow=self._shadow(thumb), StepSize=float(node.get("step", 0)), IsFocusable=True)

    def _progress(self, node, solid) -> Item:
        return self._measured(node, "StudioProgress", {"BackgroundImage": self._part(node, node.get("track")), "FillImage": self._part(node, node["bar"])}, **SEEN)

    # -------------------------------------------------------------------------------------------------- states
    def _states(self, node, item):
        """What the style of the control has no place for: the looks of what is in it, and states it does not know."""
        rows = []
        for state, changes in looks(node):
            for name, change in changes.items():
                target, outer = self.items[name], self.outer[name]
                painted = self._changed(self.nodes[name], self._own(node, state, change) if target is item else change)
                moved = _moved(change)
                for where, row in ((target, {**painted, **moved}),) if target is outer else ((target, painted), (outer, moved)):
                    if row:
                        rows.append({"State": STATES[state], "Widget": "" if where is item else At(where), **row})
        if rows or "change" in node and node.get("states"):
            change = node.get("change") or {"ms": 0, "ease": "out"}
            item.props["States"] = {"Changes": rows, "Seconds": round(change["ms"] / 1000, 4), "Ease": EASES[change["ease"]]}

    @staticmethod
    def _own(node, state, change) -> Node:
        """What a state changes on the control itself, without what its style says already."""
        states, slots = node["states"], {one for stands in SLOTS[node["role"]].values() for one in stands}
        out = dict(change)
        for field in ("fill", "stroke"):
            if field not in change or state not in slots:
                continue
            others = [other[field] for name, other in states.items() if name != state and field in other]
            even = field == "fill" or all(map(is_even, (node.get(field), change[field], *others)))
            # A style shows a state by what is different in it, so one that goes back to what the control has at rest needs a row.
            if even and not (others and change[field] in (node.get(field), states.get("selected", {}).get(field))):
                del out[field]
        return out

    def _changed(self, node, change) -> dict[str, Any]:
        out: dict[str, Any] = {}
        look = {**node, **change}
        if "fill" in change:
            out |= {"bOverride_Fill": True, "Fill": self.brush({**look, "stroke": None})}
        if "stroke" in change:
            line = self.brush(look)["OutlineSettings"]
            out |= {"bOverride_Line": True, "LineColor": line["Color"]["SpecifiedColor"], "LineWidth": line["Width"]}
            if not all(map(is_even, self.kin.values(node, "stroke"))):
                out |= {"bOverride_Edge": True, "Edge": self._edge(look)}
        if "shadow" in change:
            out |= {"bOverride_Shadow": True, "Shadow": self._shadow(look)}
        color = change.get("color") or change.get("ink")
        if color and node["type"] == "vector" and not _one_ink(node):
            out |= {"bOverride_Fill": True, "Fill": self._drawn(node, color)["Brush"]}
        elif color:
            out |= {"bOverride_Ink": True, "Ink": linear(color)}
        return out

    def links(self, paths: dict[str, str]) -> list[dict[str, str]]:
        """Where keyboard and pad go, where the document says it. Unreal finds the other ways itself."""
        rows = {(here, WAYS[way]): target for here, node in self.nodes.items() for way, target in (node.get("focus") or {}).items()}
        for (here, way), target in list(rows.items()):
            if way == "Next":
                rows.setdefault((target, "Previous"), here)
        return [{"From": paths[here], "Way": way, "To": paths[target]} for (here, way), target in rows.items()]


def widget_name(node, component_root) -> str:
    """`component_root`: of the component this node is a use of."""
    last = node["id"].rpartition("/")[2]
    item_of_repeat = component_root is not None and last.isdecimal()
    if node.get("code"):
        return f"{node['code']}_{last}" if item_of_repeat else node["code"]
    kind = KINDS.get(node.get("role", node["type"])) or LAYOUTS[node.get("layout")]
    return f"{kind}_{component_root['id'] + '_' if item_of_repeat else ''}{last}".replace("-", "_")


def _limits(node, i) -> tuple[float | None, float | None]:
    return tuple((node.get(limit) or (None, None))[i] for limit in ("min", "max"))


def _slot(room, across, down) -> dict[str, Any]:
    """`room`: around what lies there. Where it centres, Unreal moves it by the whole difference between the two sides instead of half of it."""
    sides = list(room)
    for i, way in enumerate((across, down)):
        if way == "center":
            less = (room[i] - room[i + 2]) / 4
            sides[i], sides[i + 2] = room[i] - less, room[i + 2] + less
    return {"Padding": margin(sides), "HorizontalAlignment": ACROSS[across], "VerticalAlignment": DOWN[down]}


def _beyond(node) -> bool:
    """Whether a row or column needs what the boxes of Unreal do not have: free space between the children, or children that fill it within limits."""
    along = {"row": 0, "column": 1}.get(node.get("layout"))
    return along is not None and (node.get("justify") == "between" or any(child[SIDES[along]] == "fill" and _limits(child, along) != (None, None) for child in children_of(node)))


def _ends(node) -> tuple[str, str] | None:
    """Where the row or column in a box lies when it does not begin at its start."""
    way, layout = node.get("justify"), node.get("layout")
    if layout not in ("row", "column") or way not in ("center", "end") or node.get("wrap") or node.get("scroll"):
        return None
    along = 0 if layout == "row" else 1
    if any(child[SIDES[along]] == "fill" and not child.get("hidden") for child in children_of(node)):
        return None  # there is no free space left, or a box of ours lays it out
    return (way, "fill") if along == 0 else ("fill", way)


def _moved(change) -> dict[str, Any]:
    return {**({"bOverride_Opacity": True, "Opacity": float(change["opacity"])} if "opacity" in change else {}), **({"bOverride_Scale": True, "Scale": float(change["scale"])} if "scale" in change else {}),
            **({"bOverride_Move": True, "Move": xy(*change["move"])} if "move" in change else {})}


def _corners(look) -> dict[str, float]:
    return {axis: float(side) for axis, side in zip("XYZW", look.get("radius") or NONE4)}


def _known(look) -> tuple[float | None, float | None]:
    """Width and height as far as they are numbers."""
    return tuple(None if look.get(side) in (None, "fill", "hug") else look[side] for side in SIDES)


def _view_sized(node) -> dict[str, float]:
    """The sides of a vector that are as large as its content."""
    return {side: node["view"][i] for i, side in enumerate(SIDES) if node[side] == "hug"}


def _one_ink(node) -> bool:
    """Whether all of a vector has the ink, so that a white picture can take its color."""
    return not any("fill" in one or "color" in one.get("stroke", {}) for one in node["paths"])
