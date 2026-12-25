"""Documents of the first format (no `version`) as documents of this one."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ..i18n import tr
from . import files
from .schema import ID, LARGEST, TEXT_STYLE, VERSION, icons, problems
from .tree import find, parents

RGB = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+)\s*)?\)")
SHORT = re.compile(r"#[0-9a-fA-F]{3}")
LONG = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
NOTHING = ("none", "transparent", "")
ICON_BOX = [24, 24]
LINE = 1.35
BACKDROPS = {
    "factory": {"type": "linear", "angle": 55, "stops": [[0, "#1B222C"], [0.52, "#0E131B"], [1, "#191716"]]},
    "dark_scene": {"type": "linear", "angle": 90, "stops": [[0, "#121824"], [1, "#090C12"]]},
    "void": "#080A0F",
}
# Lines of the slots of a grid, which the first format knew by these names.
RARITIES = {"legendary": "#F59E0B", "epic": "#A855F7", "rare": "#38BDF8"}


def converted(old: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The document, and what a person has to know about it: every thing that could not be taken over is counted."""
    work = _Conversion(old)
    document = work.document()
    _repaired(document, work.lost)
    notes = [tr("旧文档里有 {n} 处读不出来，没有带过来：{what}", n=sum(work.lost.values()), what="、".join(sorted(work.lost)))] if work.lost else []
    if work.faces:
        notes.append(tr("旧文档只写了字体的名称（{names}），现在用自带的字体显示。要用别的字体，请在「样式」里添加字体文件", names="; ".join(work.faces)))
    return document, notes


def _repaired(document, lost):
    """Takes out the nodes that do not fit the format, until it is whole."""
    while found := problems(document):
        kind, owner, node_id = [*found[0].path.split("."), "", ""][:3]
        part = next((part for part in document.get(kind, ()) if isinstance(part, dict) and part["id"] == owner), None) if kind in ("artboards", "components") else None
        node = find(part["root"], node_id) if part and node_id else None
        if node is None:
            raise found[0]
        lost[node.get("name") or node["type"]] += 1
        above = parents(part["root"])[node_id]
        if above is None:
            part["root"] = {"id": node_id, "type": "box", "width": "fill", "height": "fill"}
        else:
            above["children"] = [child for child in above["children"] if child is not node]


def _number(value, otherwise):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else otherwise


def _tidy(value):
    value = round(float(value), 3)
    return int(value) if value.is_integer() else value


class _Conversion:
    def __init__(self, old: dict[str, Any]):
        self.old = old
        self.lost: Counter[str] = Counter()
        self.faces: list[str] = []  # names of fonts that may or may not be on a computer
        self.tokens: dict[str, str] = {}  # what an entry is called now, by its old name
        self.boards: set[str] = set()
        self.colors: dict[str, str] = {}
        self.numbers: dict[str, float] = {}
        self.styles: dict[str, dict[str, Any]] = {}
        self.fonts: dict[str, dict[str, str]] = {}
        self.components: list[dict[str, Any]] = []
        self.taken: set[str] = set()

    def document(self) -> dict[str, Any]:
        tokens = self.old.get("tokens") or {}
        self.taken = {name for name in tokens if ID.fullmatch(name)}
        for name, value in tokens.items():
            if name in ("fontFamily", "monoFont"):
                self.faces.append(str(value))
                continue
            now, color = name if ID.fullmatch(name) else self.fresh(name, "token"), self.plain_color(value)
            if color:
                self.colors[now] = color
            elif abs(_number(value, math.inf)) <= LARGEST:
                self.numbers[now] = value
            else:
                self.lost[f"tokens.{name}"] += 1
                continue
            self.tokens[name] = now
        boards = [self.artboard(board) for board in self.old.get("artboards") or []]
        return {
            "version": VERSION, "projectId": self.old["projectId"], "name": str(self.old.get("name") or "")[:120],
            "gameTag": str(self.old.get("gameTag") or "")[:80], "revision": self.old.get("revision", 1), "updatedAt": self.old.get("updatedAt", 0),
            "colors": self.colors, "numbers": self.numbers, "fonts": self.fonts, "textStyles": self.styles, "texts": {},
            "components": self.components, "artboards": boards,
        }

    # ---------------------------------------------------------------- values
    @staticmethod
    def plain_color(value) -> str | None:
        if not isinstance(value, str):
            return None
        value = value.strip()
        if LONG.fullmatch(value):
            return value.upper()
        if SHORT.fullmatch(value):
            return "#" + "".join(letter * 2 for letter in value[1:]).upper()
        found = RGB.fullmatch(value)
        if not found or any(int(part) > 255 for part in found.groups()[:3]):
            return None
        alpha = min(1.0, float(found[4])) if found[4] else 1.0
        return "#" + "".join(f"{int(part):02X}" for part in found.groups()[:3]) + (f"{round(alpha * 255):02X}" if alpha < 1 else "")

    def color(self, value, what: str) -> str | None:
        if value is None or isinstance(value, str) and value.strip() in NOTHING:
            return None
        if isinstance(value, str) and value.startswith("$") and self.tokens.get(value[1:]) in self.colors:
            return "$" + self.tokens[value[1:]]
        plain = self.plain_color(value)
        if plain is None:
            self.lost[f"{what} {value}"] += 1
        return plain

    def length(self, value, what: str):
        """A number or the name of one."""
        if isinstance(value, str) and value.startswith("$") and self.tokens.get(value[1:]) in self.numbers:
            return "$" + self.tokens[value[1:]]
        if isinstance(value, str) and re.fullmatch(r"[\d.]+px", value):
            return _tidy(value[:-2])
        if _number(value, None) is None:
            self.lost[f"{what} {value}"] += 1
            return None
        return _tidy(value)

    def style(self, size, weight, mono=False) -> str:
        limits = TEXT_STYLE["size"]
        fits = min(limits["max"], max(limits["min"], size))
        if fits != size:
            self.lost[f"fontSize {size}"] += 1
        size, weight = _tidy(fits), int(min(900, max(100, _number(weight, 500))))
        name = f"{'mono' if mono else 'text'}-{str(size).replace('.', '_')}-{weight}"
        if mono:
            self.fonts["mono"] = {"file": next(name for name, place in files.shipped().items() if place == files.MONOSPACED)}
        self.styles[name] = {**({"font": "mono"} if mono else {}), "size": size, "weight": weight, "lineHeight": LINE}
        return name

    def fresh(self, wanted: str, otherwise="node") -> str:
        base = re.sub(r"[^A-Za-z0-9_-]+", "-", wanted).strip("-")[:56] or otherwise
        name, n = base, 2
        while name in self.taken:
            name, n = f"{base}-{n}", n + 1
        self.taken.add(name)
        return name

    # ---------------------------------------------------------------- artboards and nodes
    def artboard(self, old) -> dict[str, Any]:
        self.taken, ident = self.boards, str(old.get("id") or "")
        if not ID.fullmatch(ident) or ident in self.taken:
            ident = self.fresh(ident, "artboard")
        self.taken.add(ident)
        self.taken = set()
        width, height = (_tidy(min(LARGEST, max(16, _number(old.get(side), 0)))) for side in ("width", "height"))
        root = self.node(old.get("root") or {}, None)
        if root is None or root["type"] != "box":
            root = {"id": self.fresh("root"), "type": "box", "width": "fill", "height": "fill", "layout": "stack", "children": [root] if root else []}
        root |= {"width": "fill", "height": "fill"}
        root.pop("place", None)
        board = {"id": ident, "name": str(old.get("name") or "")[:80],
                 "x": _tidy(_number(old.get("x"), 0)), "y": _tidy(_number(old.get("y"), 0)), "width": width, "height": height}
        if old.get("backdrop") in BACKDROPS:
            board["backdrop"] = BACKDROPS[old["backdrop"]]
        elif old.get("backdrop"):
            self.lost[f"backdrop {old['backdrop']}"] += 1
        return {**board, "root": root}

    def node(self, old, parent) -> dict[str, Any] | None:
        """`parent`: the new node it goes into."""
        make = {"frame": self.frame, "text": self.text, "path": self.vector, "progress": self.progress, "radial": self.radial,
                "slot_grid": self.slots, "rect": self.shape, "ellipse": self.shape}.get(old.get("type"))
        if make is None:
            self.lost[str(old.get("type"))] += 1
            return None
        node = {"id": self.fresh(str(old.get("id") or old["type"])), "type": "box", **({"name": str(old["name"])[:80]} if old.get("name") else {})}
        node |= self.extent(old, parent)
        if parent is not None and parent["layout"] == "stack":
            node["place"] = {"dx": _tidy(_number(old.get("x"), 0)), "dy": _tidy(_number(old.get("y"), 0))}
        if "opacity" in old:
            node["opacity"] = min(1, max(0, _number(old["opacity"], 1)))
        return make(old, node)

    def extent(self, old, parent) -> dict[str, Any]:
        out: dict[str, Any] = {}
        along = {"row": "width", "column": "height"}.get(parent["layout"]) if parent else None
        for side in ("width", "height"):
            value = old.get(side)
            if side == along and _number(old.get("flex"), 0) > 0:
                out[side] = "fill"
                if old["flex"] != 1:
                    out["share"] = old["flex"]
            elif _number(value, None) is not None:
                out[side] = _tidy(min(LARGEST, max(0, value)))
            elif value == "100%":
                out[side] = "fill"
            else:
                if value is not None:
                    self.lost[f"{side} {value}"] += 1
                across = parent is not None and parent["layout"] in ("row", "column") and side != along and "align" not in parent
                out[side] = "fill" if across else "hug"
            if out[side] == "fill" and side == along and parent.get(side) == "hug":
                out[side] = "hug"  # nothing to share out there: it was as large as its content
                out.pop("share", None)
        return out

    def painted(self, old, fill) -> dict[str, Any]:
        out = {"fill": self.color(fill, "fill")}
        width = _number(old.get("strokeWidth"), 0)
        line = self.color(old.get("stroke"), "stroke") if width > 0 else None
        if line:
            out["stroke"] = {"color": line, "width": _tidy(width)}
        if old.get("radius") not in (None, 0):
            out["radius"] = self.length(old["radius"], "radius")
        return {name: value for name, value in out.items() if value is not None}

    def frame(self, old, node):
        node["layout"] = {"horizontal": "row", "absolute": "stack"}.get(old.get("layout"), "column")
        if node["layout"] != "stack":
            if old.get("gap") is not None:
                node["gap"] = self.length(old["gap"], "gap")
            if old.get("align") in ("start", "center", "end"):
                node["align"] = old["align"]
            if old.get("justify") in ("start", "center", "end", "between"):
                node["justify"] = old["justify"]
        if isinstance(old.get("padding"), list) and len(old["padding"]) == 4:
            top, right, bottom, left = old["padding"]
            node["padding"] = [left, top, right, bottom]
        elif old.get("padding") is not None:
            node["padding"] = self.length(old["padding"], "padding")
        if _number(old.get("blur"), 0) > 0:
            node["blur"] = old["blur"]
        node |= self.painted(old, old.get("fill"))
        node["children"] = [child for child in (self.node(child, node) for child in old.get("children") or []) if child]
        if not node["children"]:
            for field in ("children", "layout", "gap", "align", "justify"):
                node.pop(field, None)
            node |= {side: 0 for side in ("width", "height") if node[side] == "hug"}
        return {name: value for name, value in node.items() if value is not None}

    def shape(self, old, node):
        node |= {side: 0 for side in ("width", "height") if node[side] == "hug"}
        node |= self.painted({**old, "radius": 999 if old["type"] == "ellipse" else old.get("radius", 4)}, old.get("fill"))
        return node

    def text(self, old, node):
        node |= {"type": "text", "width": "fill" if node.get("width") == "fill" and old.get("flex") else node["width"] if _number(old.get("width"), None) else "hug",
                 "height": node["height"] if _number(old.get("height"), None) else "hug", "text": str(old.get("text") or ""),
                 "style": self.style(_number(old.get("fontSize"), 12), old.get("fontWeight"), bool(old.get("mono"))),
                 "color": self.color(old.get("color"), "color") or "#ECF1F8"}
        return node

    def vector(self, old, node):
        side = _tidy(_number(old.get("size"), 20))
        node |= {"type": "vector", "width": side, "height": side, "ink": self.color(old.get("fill"), "fill") or "#E8DFC8"}
        node.pop("share", None)
        if old.get("d"):
            return node | {"view": ICON_BOX, "paths": [{"d": old["d"]}]}
        if old.get("icon") not in icons():
            self.lost[f"icon {old.get('icon')}"] += 1
            return None
        return node | {"icon": old["icon"]}

    def label(self, name, text, size, weight, color, mono=False):
        return {"id": self.fresh(name), "type": "text", "width": "hug", "height": "hug", "text": str(text), "style": self.style(size, weight, mono), "color": color}

    def named(self, name, otherwise):
        return f"${name}" if name in self.colors else otherwise

    def progress(self, old, node):
        value, most = _number(old.get("value"), 75), max(1, _number(old.get("max"), 100))
        thick = _tidy(_number(old.get("height"), 10))
        bar = {"id": self.fresh(node["id"] + "-bar"), "type": "control", "role": "progress", "width": "fill", "height": thick, "range": [0, most],
               "value": min(most, max(0, value)), "track": {"fill": self.color(old.get("trackFill"), "trackFill") or "#FFFFFF17", "radius": _tidy(thick / 2)},
               "bar": {"fill": self.color(old.get("fill"), "fill") or "#58C88A", "radius": _tidy(thick / 2)}}
        if node["width"] == "hug":
            node["width"] = 72
        words = [self.label(node["id"] + "-label", old["label"], 11, 600, self.named("textMuted", "#8B98AB"))] if old.get("label") else []
        if old.get("showText"):
            words.append(self.label(node["id"] + "-value", f"{round(value)}/{round(most)}", 11, 700, self.named("text", "#ECF1F8"), mono=True))
        node |= {"height": "hug", "layout": "column", "gap": 4, "children": [bar]}
        node.pop("share", None) if node["width"] != "fill" else None
        if words:
            node["children"].insert(0, {"id": self.fresh(node["id"] + "-words"), "type": "box", "layout": "row", "width": "fill", "height": "hug", "justify": "between", "children": words})
        return node

    def radial(self, old, node):
        side = _tidy(_number(old.get("size"), 280))
        inner, outer = _number(old.get("innerRadius"), side * 0.2), _number(old.get("outerRadius"), side * 0.46)
        slices = old.get("slices") or []
        n, middle, active = max(1, len(slices)), (inner + outer) / 2, _number(old.get("activeIndex"), 0)
        accent, muted, plain = self.named("accent", "#E8DFC8"), self.named("textMuted", "#8B98AB"), self.named("text", "#ECF1F8")
        surface, soft, line = self.named("surfaceAlt", "#1A2230"), self.named("accentSoft", "#E8DFC82E"), self.named("borderStrong", "#DAE4F257")
        node |= {"width": side, "height": side, "layout": "stack", "children": []}
        node.pop("share", None)
        room = min(outer - inner, 2 * middle * math.sin(math.pi / max(2, n)))
        hit = max(1, math.floor(room * 0.8))
        for i, one in enumerate(slices):
            turn = -math.pi / 2 + 2 * math.pi * i / n
            left, top = side / 2 + middle * math.cos(turn) - hit / 2, side / 2 + middle * math.sin(turn) - hit / 2
            name = self.fresh(f"{node['id']}-{i}")
            sector = _sector(side / 2, inner, outer, turn - math.pi / n + 0.02, turn + math.pi / n - 0.02)
            whole = {"type": "vector", "width": side, "height": side, "view": [side, side], "place": {"dx": _tidy(-left), "dy": _tidy(-top)}}
            words, inks = [], {f"{name}-fill": {"ink": soft}, f"{name}-line": {"ink": accent}}
            if one.get("icon") in icons():
                words.append({"id": f"{name}-icon", "type": "vector", "width": 20, "height": 20, "icon": one["icon"], "ink": plain})
            elif one.get("icon"):
                self.lost[f"icon {one['icon']}"] += 1
            for field, weight in (("label", 600), ("badge", 500)):
                if one.get(field):
                    words.append(self.label(f"{name}-{field}", one[field], 10, weight, muted))
            inks |= {word["id"]: {"ink": accent} for word in words}
            node["children"].append({
                "id": name, "type": "control", "role": "toggle", "name": str(one.get("label") or "")[:80], "group": node["id"], **({"on": True} if i == active else {}),
                "width": hit, "height": hit, "place": {"dx": _tidy(left), "dy": _tidy(top)}, "layout": "stack", "states": {"selected": {"parts": inks}},
                "children": [
                    {**whole, "id": f"{name}-fill", "paths": [{"d": sector}], "ink": surface},
                    {**whole, "id": f"{name}-line", "paths": [{"d": sector, "stroke": {"width": 1}}], "ink": line},
                    *([{"id": f"{name}-words", "type": "box", "width": "hug", "height": "hug", "layout": "column", "align": "center", "gap": 1,
                        "place": {"x": "center", "y": "center"}, "children": words}] if words else []),
                ]})
        centre = [self.label(f"{node['id']}-{field}", old[field], size, weight, color)
                  for field, size, weight, color in (("centerTitle", 14, 800, plain), ("centerSubtitle", 10, 600, accent)) if old.get(field)]
        round_ = _tidy(max(1, 2 * (inner - 4)))
        node["children"].append({"id": self.fresh(f"{node['id']}-centre"), "type": "box", "width": round_, "height": round_, "radius": _tidy(round_ / 2), "fill": surface,
                                 "stroke": {"color": line, "width": 1}, "place": {"x": "center", "y": "center"},
                                 **({"layout": "column", "align": "center", "justify": "center", "children": centre} if centre else {})})
        return node

    def slots(self, old, node):
        columns, rows = (int(max(1, _number(old.get(name), 1))) for name in ("columns", "rows"))
        side = _tidy(_number(old.get("slotSize"), 60))
        accent, muted = self.named("accent", "#E8DFC8"), self.named("textMuted", "#8B98AB")
        active = sum(1 for cell in old.get("cells") or [] if cell.get("active"))  # more than one were possible
        name = f"{node['id']}-slot"
        while any(part["id"] == name for part in self.components):
            name += "-2"
        outside, self.taken = self.taken, set()
        self.components.append({"id": name, "name": node.get("name", ""), "root": {
            "id": "slot", "type": "control", "role": "toggle", **({"group": node["id"]} if active < 2 else {}), "width": side, "height": side, "layout": "stack",
            "fill": self.named("surfaceAlt", "#1A2230"), "stroke": {"color": self.named("border", "#BACCE429"), "width": 1}, "radius": 5,
            "ink": self.named("text", "#ECF1F8"),
            "states": {"selected": {"fill": self.named("accentSoft", "#E8DFC829"), "stroke": {"color": accent, "width": 1.5}, "ink": accent, "parts": {"label": {"ink": accent}}}},
            "children": [
                {"id": "content", "type": "box", "width": "hug", "height": "hug", "layout": "column", "align": "center", "gap": 3, "place": {"x": "center", "y": "center"}, "children": [
                    {"id": "icon", "type": "vector", "width": 22, "height": 22, "icon": next(iter(icons())), "hidden": True},
                    {**self.label("label", "", 10.5, 600, muted), "hidden": True}]},
                {**self.label("quantity", "", 10.5, 700, accent, mono=True), "hidden": True, "place": {"x": "end", "dx": -4, "dy": 3}},
            ]}})
        self.taken = outside
        cells = {cell.get("index"): cell for cell in old.get("cells") or []}
        self.lost["cells"] += sum(1 for index in cells if index not in range(columns * rows))
        self.lost = +self.lost
        node |= {"type": "repeat", "component": name, "width": "hug", "height": "hug", "layout": "grid", "columns": columns,
                 "gap": self.length(old.get("gap", 6), "gap"), "items": [self.cell(cells.get(i) or {}) for i in range(columns * rows)]}
        node.pop("share", None)
        return node

    def cell(self, cell) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if cell.get("icon") in icons():
            out["icon"] = {"icon": cell["icon"], "hidden": None}
        elif cell.get("icon"):
            self.lost[f"icon {cell['icon']}"] += 1
        if cell.get("label"):
            out["label"] = {"text": str(cell["label"]), "hidden": None}
        if cell.get("qty") is not None:
            out["quantity"] = {"text": f"×{cell['qty']}", "hidden": None}
        slot: dict[str, Any] = {"on": True} if cell.get("active") else {}
        if cell.get("rarity") in RARITIES:
            slot["stroke"] = {"color": RARITIES[cell["rarity"]], "width": 1}
        return out | ({"slot": slot} if slot else {})


def _sector(centre, inner, outer, start, end) -> str:
    def at(radius, angle):
        return f"{centre + radius * math.cos(angle):.2f} {centre + radius * math.sin(angle):.2f}"

    large = int(end - start > math.pi)
    return f"M {at(outer, start)} A {outer:g} {outer:g} 0 {large} 1 {at(outer, end)} L {at(inner, end)} A {inner:g} {inner:g} 0 {large} 0 {at(inner, start)} Z"
