"""The format of an interface document: its tables, the check, and the text that explains it to the model that designs."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..const import const
from ..formats import (SpecError, check, check_fields, choice, fail, fields_in_words, flag, group, integer, keys_of, limits, noting, number, plain, real,
                       ref, rows, vector)
from ..i18n import tr
from .tree import children_of, cycle, expand, walk

VERSION = 2
DATA = Path(__file__).with_name("data")
# The browser that draws the interface goes no further, larger numbers look the same (measured with Chromium).
BLURRED = 532  # px of standard deviation behind a box
SOFTENED = 256  # px of a shadow
COLOR = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
CODE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
KEY = re.compile(r"[A-Za-z0-9_.-]{1,120}")
LOCALE = re.compile(r"[a-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}")
FILE = re.compile(r"[0-9a-f]{16}\.(png|jpg|webp|ttf|otf)")
PATH = re.compile(r"\s*[Mm][MmLlHhVvCcSsQqTtAaZz0-9eE+\-.,\s]*")
PICTURES, FACES = (".png", ".jpg", ".webp"), (".ttf", ".otf")
TABLES = ("colors", "numbers", "fonts", "textStyles", "texts")
LAYOUTS = ("row", "column", "grid", "stack")
ENDS = ("start", "center", "end")


@lru_cache(maxsize=1)
def icons() -> dict[str, dict[str, Any]]:
    """The vector set that ships with the app: id to {view, paths}."""
    return json.loads((DATA / "icons.json").read_text(encoding="utf-8"))


# -------------------------------------------------------------------------------------------------------------- kinds of its own
def tone(help, **k):
    return ref("tone", 'color', help, **k)


def paint(help, **k):
    return ref("paint", "color or gradient", help, **k)


def longest() -> int:
    """px along the side of a screen, whose picture is one texture."""
    return const("format.texture_side")


def amount(lo, help, unit="px", **k):
    return ref("amount", f'number {limits(dict(min=lo, max=None, unit=unit))} or "$name"', help, min=lo, max=None, unit=unit, **k)


def size(help, **k):
    return ref("size", 'number or "$name" in px | "fill" | "hug"', help, min=0, max=None, unit="px", **k)


def sides(help, **k):
    return ref("sides", "amount | [left, top, right, bottom]", help, min=0, max=None, unit="px", **k)


def corners(help, **k):
    return ref("corners", "amount | [top left, top right, bottom right, bottom left]", help, min=0, max=None, unit="px", **k)


def string(help, **k):
    """`long`: may run over several lines, so a form gives it room."""
    return ref("string", "text, may be empty", help, **k)


def table(said, of, help, names=ID, **k):
    return ref("table", said, help, of=of, names=names, **k)


# -------------------------------------------------------------------------------------------------------------- tables
GRADIENT = dict(
    type=choice(("linear", "radial"), "radial runs from the middle to the edge"),
    angle=number(None, None, "only linear: 0 runs to the right, 90 down", "deg", optional=True),
    stops=ref("stops", "list of 2 or more [position 0..1, color]", "positions rise; two at one position are an edge"),
)
STROKE = dict(color=tone(""), width=sides("one width, or one for every side; 0 for a side without a line"))
SHADOW = dict(x=number(None, None, "to the right", "px"), y=number(None, None, "down", "px"), blur=number(0, SOFTENED, "0 has a hard edge; its softness reaches so far to either side of the edge. The browser that draws the interface goes no further", "px"),
              spread=number(None, None, "larger than the box by this much", "px", optional=True), color=tone(""))
PLACE = dict(
    x=choice(ENDS, "side of the parent it keeps to, start when left out", optional=True),
    y=choice(ENDS, "the same from top to bottom", optional=True),
    dx=amount(None, "moved from there to the right; negative to the left", optional=True),
    dy=amount(None, "moved from there down", optional=True),
)
COMMON = dict(
    id=ref("id", "letters, digits, _ or -", "unique in its artboard or component"),
    name=string("what people call it in the list of layers", optional=True),
    code=ref("code", "identifier", "name under which the game's code finds it", optional=True),
    width=size("fill takes the free space of the parent, hug is as large as the content"),
    height=size("the same from top to bottom"),
    share=number(0.001, None, "how much of the free space of a row or column it takes beside others that fill, 1 when left out. Only the proportion between them counts; with 0 nothing would be there to divide", optional=True),
    min=ref("limits", "[width, height] in px, null for no limit", "never smaller", optional=True),
    max=ref("limits", "[width, height] in px, null for no limit", "never larger", optional=True),
    place=group(PLACE, "for children of a stack, which lie at the top left without it, and, with x and y alone, for a child of a grid that lies differently in its cell than the others", optional=True),
    opacity=number(0, 1, "", optional=True),
    hidden=flag("is there for the game's code, but not shown and takes no space", optional=True),
    turn=number(None, None, "turned around its middle, clockwise. Takes no other space", "deg", optional=True),
)
ARRANGE = dict(
    layout=choice(LAYOUTS, "how the children lie; needed when there are any. stack puts them over each other, later ones on top", optional=True),
    gap=ref("gaps", "amount | [between columns, between rows]", "between the children; the pair for a grid or a row that wraps", min=0, max=None, unit="px",
            optional=True),
    padding=sides("free space inside the edge", optional=True),
    justify=choice((*ENDS, "between"), "where the children go along the row or column; between spreads them to both ends. In a grid: from left to right in their cell",
                   optional=True),
    align=choice(ENDS, "where children lie across the row or column; one that fills lies at the start, also when its `max` stops it. In a grid: from top to bottom in their cell", optional=True),
    wrap=flag("only row: children that do not fit go on in the next line", optional=True),
    columns=integer(1, None, "only grid. A column is as wide as its widest child; columns with a child that fills share the free space. The same goes for lines", optional=True),
    scroll=choice(("x", "y"), "the content may be longer than the box in this direction and is scrolled", optional=True),
    ink=tone("color of the texts and vectors inside that name none", optional=True),
)
PAINT = dict(
    fill=paint("", optional=True),
    stroke=group(STROKE, "a line inside the edge. It takes no space: padding counts from the edge", optional=True),
    radius=corners("rounds the corners; half of the shorter side or more makes them round all the way", optional=True),
    shadow=group(SHADOW, "", optional=True),
    blur=number(0, BLURRED, "blurs what lies behind the box, for a fill that lets it through. The standard deviation; the browser that draws the interface goes no further", "px", optional=True),
    clip=flag("cuts off what reaches past the edge", optional=True),
)
CHILDREN = dict(children=ref("children", "list of nodes", "", optional=True))
PART = dict(fill=paint(""), stroke=group(STROKE, "", optional=True), radius=corners("", optional=True))
TRACK = group(dict(size=amount(0, "how thick; the whole inside of the control when left out", optional=True), **PART),
              "the way the bar runs in. The control itself may be larger: a press anywhere in it counts", optional=True)
TOWARD = choice(("right", "left", "up", "down"), "direction in which the value grows, right when left out", optional=True)
RANGE = vector(None, None, 2, "[value at the beginning, value at the end]", rising=True)
VALUE = number(None, None, "the one shown here")
WORDS = string("as in the language the document is written in; \\n begins a new line", long=True)
TEXT_KEY = ref("key", "name in `texts`", "left out the text is the same in every language", optional=True)
STYLE = ref("style", "name in `textStyles`", "")

TYPES = dict(
    box=dict(**ARRANGE, **PAINT, **CHILDREN),
    text=dict(
        text=WORDS, key=TEXT_KEY, style=STYLE,
        color=tone("the ink around it when left out", optional=True),
        align=choice(ENDS, "", optional=True),
        wrap=flag("breaks lines at its width, which has to be a number or fill, or limited by `max`", optional=True),
        lines=integer(1, None, "with wrap: at most so many", optional=True),
        overflow=choice(("clip", "ellipsis", "shrink"), "what happens to text that does not fit; shrink makes the letters smaller, down to half. Left out it runs on past the edge",
                        optional=True),
        outline=group(dict(color=tone(""), width=number(0, None, "", "px")), "a line around the letters", optional=True),
        shadow=group(dict(x=number(None, None, "to the right", "px"), y=number(None, None, "down", "px"), color=tone("")), "", optional=True),
    ),
    image=dict(
        asset=ref("picture", "id of a picture of the document", "never invent one: leave it out while there is no picture", optional=True),
        shows=string("what is to be seen on it. Needed while there is no picture", optional=True),
        fit=choice(("cover", "contain", "stretch", "slice"), "slice keeps the edges of the picture as they are and stretches what lies between, for frames"),
        slice=sides("only slice: how much of the picture belongs to each edge, in pixels of the picture", optional=True),
        tint=tone("multiplied with the picture", optional=True),
    ),
    vector=dict(
        icon=ref("icon", "id of the icon set", "instead of view and paths", optional=True),
        view=vector(0.001, None, 2, "[width, height] of the space the paths are drawn in. It is fitted into the node as a whole", optional=True),
        paths=rows(dict(
            d=ref("path", "path data as in SVG", ""),
            fill=tone("a path with neither fill nor stroke is filled with the ink", optional=True),
            stroke=group(dict(color=tone("the ink when left out", optional=True), width=number(0, None, "in units of the view"),
                              cap=choice(("butt", "round", "square"), "", optional=True), join=choice(("miter", "round", "bevel"), "", optional=True)),
                         "drawn along the middle of the path", optional=True),
            evenodd=flag("what lies inside twice is a hole", optional=True),
        ), None, "later ones on top", optional=True),
        ink=tone("color of paths that name none; the ink around it when left out", optional=True),
    ),
    control=dict(**ARRANGE, **PAINT, **CHILDREN),
    use=dict(
        component=ref("component", "id of a component", "the root of the component stands here, with the id of this node. Width, height and the like given here go before its own"),
        set=ref("set", "{id of a node of the component: {field: value}}", "what is different here. A field given is replaced as a whole; null takes an optional one away", optional=True),
    ),
    repeat=dict(
        component=ref("component", "id of a component", "stands here once for every item"),
        items=ref("items", "list of 1 or more {id of a node of the component: {field: value}}", "what is different in each, written like `set`; {} for none. The `place` of its root is set here in a stack"),
        **ARRANGE, **PAINT,
    ),
)
OPTIONAL_SIZE = ("use",)  # their component has one

PATCH = dict(fill=PAINT["fill"], stroke=PAINT["stroke"], ink=tone("of a box: of what is inside; of a text or vector: its color", optional=True),
             opacity=COMMON["opacity"], scale=number(0.001, None, "around the middle. At 0 an engine could no longer tell where it was pressed", "times", optional=True),
             move=vector(None, None, 2, "[to the right, down]", "px", optional=True))
STATE = dict(**PATCH, shadow=PAINT["shadow"],
             parts=ref("parts", "{id of a node inside: {fill, stroke, ink, opacity, scale, move}}", "what changes on things inside the control, e.g. opacity to show one only then; fill and stroke only on a box",
                       optional=True))
CONTROL = dict(
    role=choice(("button", "toggle", "slider", "progress", "input"), "what it does; progress only shows a value"),
    disabled=flag("can be seen, but not used now", optional=True),
    states=ref("states", "{state: change of a state}", "how it looks while it is so. Several at once apply in this order: selected, hover, focused, pressed, disabled", optional=True),
    change=group(dict(ms=number(0, None, "", "ms"), ease=choice(("linear", "in", "out", "smooth"), "")), "how long it takes to get from one state to another", optional=True),
    focus=group({way: ref("target", "id of a control", "", optional=True) for way in ("next", "up", "down", "left", "right")},
                "where keyboard and pad go from here. Left out: next is the next one in the order of the tree, the others the nearest in that direction", optional=True),
)
ROLES = dict(
    button={},
    toggle=dict(on=flag("off when left out", optional=True), group=ref("id", "name", "of the toggles with one group only one is on. Every instance of a component has the groups inside of it for itself. The group of the root of a component, "
                                        "and one written in `set` or `items`, is of the place where the instance stands: so instances side by side are one group", optional=True)),
    slider=dict(range=RANGE, value=VALUE, step=number(0, None, "0 or left out: any value", optional=True), toward=TOWARD, track=TRACK,
                bar=group(PART, "the part of the track up to the value", optional=True),
                thumb=group(dict(width=amount(1, ""), height=amount(1, ""), **PART, shadow=PAINT["shadow"]), "what is dragged. It stays inside the control")),
    progress=dict(range=RANGE, value=VALUE, toward=TOWARD, track=TRACK, bar=group(PART, "the part of the track up to the value")),
    input=dict(style=STYLE, placeholder=string("shown while it is empty", optional=True, long=True), key=TEXT_KEY,
               placeholderColor=tone("the ink when left out", optional=True), most=integer(1, None, "characters a person may type", optional=True)),
)
STATES = dict(
    button=("hover", "focused", "pressed", "disabled"),
    toggle=("selected", "hover", "focused", "pressed", "disabled"),
    slider=("hover", "focused", "pressed", "disabled"),
    progress=(),
    input=("hover", "focused", "disabled"),
)
# Roles whose inside is drawn by the role itself.
CLOSED = {"slider": ("layout", "gap", "justify", "align", "wrap", "columns", "scroll", "children"),
          "input": ("layout", "gap", "justify", "align", "wrap", "columns", "scroll", "children")}

TEXT_STYLE = dict(
    font=ref("font", "name in `fonts`", "the default font when left out: it has Latin letters in the weights 400, 500 and 600", optional=True),
    size=number(1, None, "", "px"),
    weight=integer(100, 900, "a font of the document has the weight of its file"),
    lineHeight=number(0, None, "times the size, 1.25 when left out", optional=True),
    spacing=number(None, None, "between letters", "px", optional=True),
    upper=flag("capital letters", optional=True),
)
ARTBOARD = dict(
    id=COMMON["id"], name=string(""),
    x=number(None, None, "place on the canvas, not in the game", "px"), y=number(None, None, "", "px"),
    width=number(1, longest, "its picture is one texture, and graphics cards take none with a longer side", "px"), height=number(1, longest, "", "px"),
    also=ref("sizes", "list of 1 or more [width, height]", "other shapes of the screen on which it has to work as well, in the same px. A game scales the whole to the real screen, so a larger or smaller screen of the same proportions is no other one", optional=True),
    safe=vector(0, None, 4, "[left, top, right, bottom]: edges a screen may hide. Nothing is moved, controls and texts there are reported", "px", optional=True),
    target=number(1, None, "shortest side a control may have on this screen, in its own px: smaller ones are reported as too small to hit", "px", optional=True),
    focus=ref("target", "id of a control", "has the focus when the screen opens; the first one in the tree when left out", optional=True),
    backdrop=ref("backdrop", 'color | gradient | {type: "picture", asset}', "what lies behind the interface in pictures of it. It is not part of the interface", optional=True),
    root=ref("root", "a box", "the box that holds the screen, its width and height are fill"),
)
COMPONENT = dict(id=COMMON["id"], name=string(""), root=ref("root", "a node", "any type, with a width and height of its own and without `place` and `share`"))
DOCUMENT = dict(
    version=ref("version", str(VERSION), ""),
    name=string("of the project"),
    gameTag=string("name of the game", optional=True),
    colors=table('{name: "#RRGGBB" or "#RRGGBBAA"}', ref("hex", "", ""), 'used as "$name"', optional=True),
    numbers=table("{name: number}", number(None, None, ""), 'spacing, radii, sizes; used as "$name"', optional=True),
    fonts=table("{name: {file}}", group(dict(file=ref("face", "id of a font file of the document", "")), ""), "only files a person added: never invent one", optional=True),
    textStyles=table("{name: text style}", group(TEXT_STYLE, ""), "", optional=True),
    texts=table("{language: {key: text}}", table("", WORDS, "", names=KEY), "translations of the texts that have a key; language as in de or pt-BR", names=LOCALE, optional=True),
    components=ref("components", "list of components", "parts used more than once", optional=True),
    artboards=ref("artboards", "list of artboards", "one for each screen"),
)
KEPT = ("projectId", "revision", "updatedAt")  # kept by the store
BROKEN = object()  # a parent whose own fields are wrong


def fields_of(node: dict[str, Any]) -> dict[str, dict]:
    """The fields a node can have by its type and role."""
    fields = {**COMMON, **TYPES[node["type"]]}
    if node["type"] in OPTIONAL_SIZE:
        fields |= {side: {**COMMON[side], "optional": True} for side in ("width", "height")}
    if node["type"] == "control":
        role = node.get("role")
        fields |= CONTROL | ROLES.get(role, {})
        fields = {name: spec for name, spec in fields.items() if name not in CLOSED.get(role, ())}
    return fields


# -------------------------------------------------------------------------------------------------------------- check
def _named(value, table, path, ctx, what):
    if value[1:] not in ctx["doc"].get(table, {}):
        fail(path, f"没有{what} {value}；已有 {', '.join('$' + name for name in ctx['doc'].get(table, {})) or '无'}")


def _known(value, names, path, what):
    if not isinstance(value, str) or value not in names:
        fail(path, f"没有{what} {value}；已有 {', '.join(names) or '无'}")


def _tone(value, spec, path, ctx):
    if isinstance(value, str) and value.startswith("$"):
        _named(value, "colors", path, ctx, "颜色")
    else:
        _hex(value, spec, path, ctx, " 或 $名称")


def _hex(value, spec, path, ctx, more=""):
    if not isinstance(value, str) or not COLOR.fullmatch(value):
        fail(path, f"颜色写成 #RRGGBB 或 #RRGGBBAA{more}")


def _paint(value, spec, path, ctx):
    if not isinstance(value, dict):
        return _tone(value, spec, path, ctx)
    check_fields(value, GRADIENT, path, ctx)
    if value.get("type") == "linear" and "angle" not in value:
        fail(path, "缺少字段 angle")
    if value.get("type") == "radial" and "angle" in value:
        fail(f"{path}.angle", "只有 linear 有方向")


def _stops(value, spec, path, ctx):
    if not isinstance(value, list) or len(value) < 2:
        fail(path, "需要至少 2 个 [位置, 颜色]")
    last = -1.0
    for i, stop in enumerate(value):
        if not isinstance(stop, list) or len(stop) != 2:
            fail(f"{path}[{i}]", "写成 [位置, 颜色]")
        at = real(stop[0], 0, 1, f"{path}[{i}][0]")
        if at < last:
            fail(f"{path}[{i}][0]", tr("位置必须递增"))
        last = at
        _tone(stop[1], spec, f"{path}[{i}][1]", ctx)


def _backdrop(value, spec, path, ctx):
    if isinstance(value, dict) and value.get("type") == "picture":
        check_fields({k: v for k, v in value.items() if k != "type"}, {"asset": ref("picture", "", "")}, path, ctx)
    else:
        _paint(value, spec, path, ctx)


def _amount(value, spec, path, ctx):
    if isinstance(value, str) and value.startswith("$"):
        _named(value, "numbers", path, ctx, "数值")
        value = ctx["doc"]["numbers"][value[1:]]
    elif isinstance(value, str):
        fail(path, "需要数字或 $名称")
    real(value, spec["min"], spec["max"], path)


def _size(value, spec, path, ctx):
    if value in ("fill", "hug"):
        return
    if isinstance(value, str) and not value.startswith("$"):
        fail(path, "需要数字、$名称、fill 或 hug")
    _amount(value, spec, path, ctx)


def _several(count, words):
    def one(value, spec, path, ctx):
        if not isinstance(value, list):
            return _amount(value, spec, path, ctx)
        if len(value) != count:
            fail(path, f"需要一个数，或 {words}")
        for i, item in enumerate(value):
            _amount(item, spec, f"{path}[{i}]", ctx)
    return one


def _limits(value, spec, path, ctx):
    if not isinstance(value, list) or len(value) != 2 or value == [None, None]:
        fail(path, "写成 [宽, 高]，不限制的一边写 null")
    for i, item in enumerate(value):
        if item is not None:
            _amount(item, dict(min=0, max=None), f"{path}[{i}]", ctx)


def _sizes(value, spec, path, ctx):
    if not isinstance(value, list) or not value:
        fail(path, "需要至少一个 [宽, 高]")
    for i, item in enumerate(value):
        check(item, vector(1, longest, 2, ""), f"{path}[{i}]", ctx)


def _pattern(pattern, words):
    def one(value, spec, path, ctx):
        if not isinstance(value, str) or not pattern.fullmatch(value):
            fail(path, words())
    return one


def _file(ends, words):
    def one(value, spec, path, ctx):
        if not isinstance(value, str) or not FILE.fullmatch(value) or not value.endswith(ends):
            fail(path, words)
    return one


def _string(value, spec, path, ctx):
    if not isinstance(value, str):
        fail(path, "需要文字")
    if any("\ud800" <= letter <= "\udfff" for letter in value):
        fail(path, "里面有半个字符，可能是一个表情被截断了")


def _table(value, spec, path, ctx):
    if not isinstance(value, dict):
        fail(path, "需要对象")
    for name, item in value.items():
        with noting(ctx["found"]):
            if not spec["names"].fullmatch(name):
                fail(path, tr("名称不能用：{name}", name=name))
            check(item, spec["of"], f"{path}.{name}", ctx)


def _version(value, spec, path, ctx):
    if value != VERSION:
        fail(path, f"只能是 {VERSION}")


def _icon(value, spec, path, ctx):
    _known(value, icons(), path, "图标")


def _style(value, spec, path, ctx):
    _known(value, ctx["doc"].get("textStyles", {}), path, "文字样式")


def _font(value, spec, path, ctx):
    _known(value, ctx["doc"].get("fonts", {}), path, "字体")


def _text_key(value, spec, path, ctx):
    texts = ctx["doc"].get("texts", {})
    if not isinstance(value, str) or not KEY.fullmatch(value):
        fail(path, tr("只能用字母、数字、_ . -"))
    if not any(isinstance(table, dict) and value in table for table in texts.values()):
        fail(path, f"texts 里没有 {value}")


def _component(value, spec, path, ctx):
    _known(value, ctx["components"], path, "组件")


def _target(value, spec, path, ctx):
    ctx["targets"].append((path, value))


def _children(value, spec, path, ctx):
    if not isinstance(value, list):
        fail(path, "需要列表")


def _differences(changes, fields, path, ctx):
    """What a state changes on a node. A field with None is one it goes without."""
    if isinstance(changes, dict):
        changes = {name: value for name, value in changes.items() if value is not None or name not in fields}
    check_fields(changes, fields, path, ctx)


def _states(value, spec, path, ctx):
    allowed = STATES[ctx["node"]["role"]]
    keys_of(value, allowed, (), path)
    for state, look in value.items():
        with noting(ctx["found"]):
            _differences(look, STATE, f"{path}.{state}", ctx)


def _inside(node):
    """The nodes in a node that have an id, while it is not known yet whether they are in order."""
    for child in node["children"] if isinstance(node.get("children"), list) else ():
        if isinstance(child, dict):
            if isinstance(child.get("id"), str):
                yield child
            yield from _inside(child)


def _parts(value, spec, path, ctx):
    inside = {node["id"]: node for node in _inside(ctx["node"])}
    keys_of(value, inside, (), path)
    for part, look in value.items():
        with noting(ctx["found"]):
            _differences(look, PATCH, f"{path}.{part}", ctx)
            if inside[part].get("type") in ("text", "vector", "image") and set(look) & {"fill", "stroke"}:
                fail(f"{path}.{part}", "文字、图形和图片没有 fill 和 stroke，颜色写 ink")


def _set(value, spec, path, ctx):
    if not isinstance(value, dict):
        fail(path, "需要对象")
    if not _sound(ctx["node"]["component"], ctx):
        return
    inside = {node["id"]: node for node in walk(ctx["components"][ctx["node"]["component"]]["root"])}
    keys_of(value, inside, (), path)
    for name, changes in value.items():
        with noting(ctx["found"]):
            _patched(inside[name], changes, f"{path}.{name}", ctx, inside)


def _merged(node, changes):
    return {k: v for k, v in {**node, **changes}.items() if v is not None}


def _patched(node, changes, path, ctx, beside):
    """A node of a component as one instance has it. `beside`: the nodes of that component by id, to which links lead that are written for an instance inside of it."""
    if not isinstance(changes, dict):
        fail(path, "需要对象")
    fixed = sorted(set(changes) & {"id", "type", "role", "component", "children"})
    if fixed:
        fail(path, f"不能在这里改 {', '.join(fixed)}")
    fields = fields_of(node)
    keys_of(changes, fields, (), path)
    before, ctx["node"] = ctx["node"], node
    try:
        count = len(ctx["found"])
        for name, value in changes.items():
            if value is None and fields[name].get("optional"):
                continue  # this instance goes without it
            with noting(ctx["found"]):
                at = {**ctx, "targets": []} if name in ("set", "items") else ctx
                check(value, fields[name], f"{path}.{name}", at)
                if at is not ctx:
                    _aimed(at["targets"], beside, ctx)
    finally:
        ctx["node"] = before
    if len(ctx["found"]) == count:
        _whole(_merged(node, changes), path, ctx)


def _items(value, spec, path, ctx):
    if not isinstance(value, list) or not value:
        fail(path, "需要至少 1 项")
    for i, item in enumerate(value):
        with noting(ctx["found"]):
            _set(item, spec, f"{path}[{i}]", ctx)


REFS = dict(
    tone=_tone, hex=_hex, paint=_paint, stops=_stops, backdrop=_backdrop, amount=_amount, size=_size,
    sides=_several(4, "[左, 上, 右, 下]"), corners=_several(4, "[左上, 右上, 右下, 左下]"), gaps=_several(2, "[列间距, 行间距]"),
    limits=_limits, sizes=_sizes, string=_string, table=_table, version=_version,
    id=_pattern(ID, lambda: tr("只能用字母、数字、_ 和 -，最多 64 个")), code=_pattern(CODE, lambda: tr("需要代码里能用的名称：字母、数字、_，不以数字开头")),
    path=_pattern(PATH, lambda: tr("需要以 M 开头的 SVG 路径数据")),
    picture=_file(PICTURES, "需要文档里图片的编号"), face=_file(FACES, "需要文档里字体文件的编号"),
    icon=_icon, style=_style, font=_font, key=_text_key, component=_component, target=_target,
    children=_children, states=_states, parts=_parts, set=_set, items=_items,
)


def problems(document: Any) -> list[SpecError]:
    """Everything that is wrong with a document, each with its place."""
    found: list[SpecError] = []
    with noting(found):
        _document(document, found)
    return found


def _document(document, found):
    if not isinstance(document, dict):
        fail("document", "需要对象")
    rest = {name: value for name, value in document.items() if name not in KEPT}
    named = {name: rest[name] for name in TABLES if isinstance(rest.get(name), dict)}
    parts, boards = ([part for part in rest[kind] if isinstance(part, dict)] if isinstance(rest.get(kind), list) else [] for kind in ("components", "artboards"))
    known = {part["id"]: part for part in parts if isinstance(part.get("id"), str) and isinstance(part.get("root"), dict)}
    ctx = dict(null=False, found=found, doc=named, components=known, checked={}, looped=set(), targets=[], node=None,
               refs=REFS | dict(root=_root, components=_several_of("component"), artboards=_several_of("artboard")))
    keys_of(rest, DOCUMENT, [name for name, spec in DOCUMENT.items() if not spec.get("optional")], "document")
    for name, value in rest.items():
        with noting(found):
            check(value, DOCUMENT[name], name, ctx)
    for kind, rows, spec in (("components", parts, COMPONENT), ("artboards", boards, ARTBOARD)):
        ids: list = []
        for part in rows:
            path, name = f"{kind}.{part.get('id')}", part.get("id")
            if spec is COMPONENT and isinstance(name, str) and known.get(name) is part:
                _sound(name, ctx)
                found += ctx["checked"][name]
            else:
                found += _part(part, spec, path, ctx)
            if name in ids:
                found.append(SpecError(path, "编号重复"))
            ids.append(name)
    if found:
        return  # What follows puts components into each other and needs them whole.
    loop = cycle(known)
    if loop:
        fail("components", tr("组件互相包含：{parts}", parts=" → ".join(loop)))
    for board in document["artboards"]:
        with noting(found):
            _drawn(document, board, f"artboards.{board['id']}", found)


def _part(part, spec, path, ctx):
    """What is wrong with one artboard or component."""
    ctx = {**ctx, "found": [], "targets": [], "node": None}
    with noting(ctx["found"]):
        check_fields(part, spec, path, ctx)
        if isinstance(part.get("root"), dict):
            seen: dict[str, dict | None] = {}
            _node(part["root"], None, path, ctx, seen)
            if spec is ARTBOARD:
                _screen(part["root"], path)
            _aimed(ctx["targets"], seen, ctx)
    return ctx["found"]


def _sound(name, ctx):
    """Whether a component is in order by itself. Only then its instances can be measured against it; what is wrong with it is told once, in its own place."""
    if name not in ctx["checked"]:
        ctx["checked"][name] = None
        ctx["checked"][name] = _part(ctx["components"][name], COMPONENT, f"components.{name}", ctx)
    elif ctx["checked"][name] is None:
        ctx["looped"].add(name)  # it is inside of itself
    return ctx["checked"][name] == [] and name not in ctx["looped"]


def _root(value, spec, path, ctx):
    if not isinstance(value, dict):
        fail(path, "节点需要是对象")


def _several_of(what):
    def one(value, spec, path, ctx):
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            fail(path, f"需要 {what} 的列表")
        if what == "artboard" and not value:
            fail(path, tr("至少要有一个画板"))
    return one


def _screen(root, path):
    if root.get("type") != "box" or (root.get("width"), root.get("height")) != ("fill", "fill"):
        fail(f"{path}.{root.get('id')}", "画板的根节点是 box，宽和高都是 fill")


def _node(node, parent, where, ctx, seen):
    """`where`: artboard or component it belongs to. `parent`: None for the root, BROKEN when nothing can be said about it. `seen` collects
    the nodes by id, None for one that is broken."""
    if not isinstance(node, dict):
        fail(where, "节点需要是对象")
    path, as_parent = f"{where}.{node.get('id', '?')}", BROKEN
    with noting(ctx["found"]):
        if not isinstance(node.get("type"), str) or node["type"] not in TYPES:
            fail(f"{path}.type", f"只能是 {', '.join(TYPES)}")
        if node["type"] == "control":
            check(node.get("role"), CONTROL["role"], f"{path}.role", ctx)
        check(node.get("id"), COMMON["id"], f"{path}.id", ctx)
        if node["id"] in seen:
            fail(path, "编号重复")
        seen[node["id"]] = None
        count, ctx["node"] = len(ctx["found"]), node
        if node["type"] in ("use", "repeat"):
            _known(node.get("component"), ctx["components"], f"{path}.component", "组件")
        check_fields({k: v for k, v in node.items() if k != "type"}, fields_of(node), path, ctx)
        if len(ctx["found"]) == count:
            seen[node["id"]] = as_parent = node
            _whole(node, path, ctx)
            instance = node["type"] in ("use", "repeat")
            if instance and not _sound(node["component"], ctx):
                parent = BROKEN  # how it lies there depends on the component
            if parent is not BROKEN:
                _within(_sized(node, ctx), parent, path, ctx)
            if instance and _sound(node["component"], ctx):
                root = ctx["components"][node["component"]]["root"]
                around, places = (None, {"set": node.get("set", {})}) if node["type"] == "use" else (node, {f"items[{i}]": item for i, item in enumerate(node["items"])})
                if around:
                    _within(root, around, f"{path}.component", ctx)
                for place, changes in places.items():
                    with noting(ctx["found"]):
                        _within(_merged(root, changes.get(root["id"], {})), around, f"{path}.{place}.{root['id']}", ctx)
    for child in node["children"] if isinstance(node.get("children"), list) else ():
        with noting(ctx["found"]):
            _node(child, as_parent, where, ctx, seen)


def _sized(node, ctx):
    """An instance with the width and height it takes from its component."""
    if node["type"] != "use":
        return node
    root = ctx["components"][node["component"]]["root"]
    return {**{side: root.get(side) for side in ("width", "height")}, **node.get("set", {}).get(root.get("id"), {}), **node}


def _value(amount_, ctx):
    return ctx["doc"]["numbers"][amount_[1:]] if isinstance(amount_, str) else amount_


def _whole(node, path, ctx):
    """What the fields of one node say about each other."""
    kind, layout = node["type"], node.get("layout")
    if (node.get("children") or kind == "repeat") and not layout:
        fail(path, "有子节点时要写 layout")
    if (layout == "grid") != ("columns" in node):
        fail(path, "layout 为 grid 时要写 columns，其他布局不写")
    if node.get("wrap") and kind != "text" and layout != "row":
        fail(f"{path}.wrap", "只有 row 可以换行")
    if layout == "stack" and (extra := sorted({"gap", "justify", "align"} & set(node))):
        fail(path, f"stack 里每个子节点用自己的 place 定位，不写 {', '.join(extra)}")
    if layout == "grid" and node.get("justify") == "between":
        fail(f"{path}.justify", tr("grid 里只能是 start, center, end"))
    if isinstance(node.get("gap"), list) and layout != "grid" and not node.get("wrap"):
        fail(f"{path}.gap", tr("两个间距只用于 grid 和会换行的 row"))
    if kind not in OPTIONAL_SIZE:
        for side in ("width", "height"):
            if node[side] == "hug" and not _content(node, side):
                fail(f"{path}.{side}", tr("里面没有内容决定大小，写数字或 fill"))
    for i in range(2):
        low, high = (_value((node.get(limit) or [None, None])[i], ctx) for limit in ("min", "max"))
        if low is not None and high is not None and low > high:
            fail(f"{path}.min", tr("最小尺寸大于最大尺寸"))
    more = {"text": _text_whole, "image": _image_whole, "vector": _vector_whole, "control": _control_whole}.get(kind)
    if more:
        more(node, path)


def _content(node, side):
    if node["type"] in ("text", "image", "vector", "use", "repeat"):
        return True
    return bool(node.get("children")) or node.get("role") == "input" and side == "height"


def _text_whole(node, path):
    wrap = node.get("wrap")
    if wrap and node["width"] == "hug" and (node.get("max") or [None])[0] is None:
        fail(f"{path}.width", tr("会换行的文字要有宽度：数字、fill，或用 max 限制"))
    if "lines" in node and not wrap:
        fail(f"{path}.lines", "只有会换行的文字限制行数")
    if wrap and node.get("overflow") == "ellipsis" and "lines" not in node:
        fail(f"{path}.lines", tr("多行文字用省略号时要写最多几行"))


def _image_whole(node, path):
    if "asset" not in node and not (node.get("shows") or "").strip():
        fail(path, tr("要有 asset；还没有图片时用 shows 写明画面内容"))
    if (node["fit"] == "slice") != ("slice" in node):
        fail(path, tr("fit 为 slice 时要写 slice，其他方式不写"))


def _vector_whole(node, path):
    if ("icon" in node) == ("paths" in node) or ("view" in node) != ("paths" in node):
        fail(path, tr("写 icon，或者写 view 和 paths"))


def _control_whole(node, path):
    if "range" in node:
        low, high = node["range"]
        if low == high:
            fail(f"{path}.range", tr("起点和终点不能相同"))
        if not low <= node["value"] <= high:
            fail(f"{path}.value", tr("需要在 {low} 到 {high} 之间", low=f"{low:g}", high=f"{high:g}"))
    if "key" in node and "placeholder" not in node:
        fail(f"{path}.key", "没有 placeholder 时不写 key")


def _within(node, parent, path, ctx):
    """What a node says about its place in its parent."""
    layout = parent.get("layout") if parent else None
    if "place" in node and layout not in ("stack", "grid"):
        fail(f"{path}.place", "只有 stack 和 grid 的子节点有 place")
    if layout == "grid" and set(node.get("place") or ()) & {"dx", "dy"}:
        fail(f"{path}.place", "grid 里只能写 x 和 y")
    axis = {"row": 0, "column": 1}.get(layout)
    if "share" in node and (axis is None or node.get(("width", "height")[axis]) != "fill"):
        fail(f"{path}.share", "只有在 row 或 column 里沿着排列方向 fill 的节点有 share")
    if parent is None:
        return
    for i, side in enumerate(("width", "height")):
        if node.get(side) != "fill":
            continue
        if parent.get("scroll") == "xy"[i]:
            fail(f"{path}.{side}", tr("父节点在这个方向滚动，没有可以占满的空间"))
        if layout == "row" and i == 0 and parent.get("wrap"):
            fail(f"{path}.{side}", tr("会换行的 row 里不能 fill"))
        if axis == i and parent.get(side) == "hug" and _value((parent.get("min") or [None, None])[i], ctx) is None:
            fail(f"{path}.{side}", tr("父节点在这个方向按内容定大小（hug），没有可以占满的空间"))


def _aimed(targets, seen, ctx):
    """Focus goes to controls of the same screen, also to those inside of instances: instance/node, repeat/index/node."""
    for place, target in targets:
        with noting(ctx["found"]):
            if not isinstance(target, str) or not _is_control(target, seen, ctx):
                fail(place, f"没有控件 {target}；组件里的写成 实例编号/节点编号，重复项写成 编号/第几个（从 0 开始）/节点编号")


def _is_control(target, seen, ctx):
    """What leads into something broken is not refused as well: nobody can tell yet."""
    head, _, rest = target.partition("/")
    if head not in seen:
        return False
    node = seen[head]
    if node is None:
        return True
    if node["type"] == "repeat":
        index, _, rest = rest.partition("/")
        if not index.isdecimal() or int(index) >= len(node["items"]):
            return False
    if node["type"] in ("use", "repeat"):
        if not _sound(node["component"], ctx):
            return True
        root = ctx["components"][node["component"]]["root"]
        if not rest:
            return root["type"] == "control" and root["role"] != "progress" or root["type"] == "use" and _is_control(root["id"], {root["id"]: root}, ctx)
        return _is_control(rest, {inner["id"]: inner for inner in walk(root)}, ctx)
    return not rest and node["type"] == "control" and node["role"] != "progress"


def _drawn(document, board, path, found):
    """What only shows when the components are in their places."""
    codes, on = {}, {}

    def visit(node, ink, around):
        ink = node.get("ink", ink)
        with noting(found):
            if node["type"] == "text" and "color" not in node and ink is None or node["type"] == "vector" and ink is None and _wants_ink(node):
                fail(f"{path}.{node['id']}", tr("没有颜色：自己写，或在外层写 ink"))
            if node["type"] == "control" and node["role"] == "input" and ink is None:
                fail(f"{path}.{node['id']}", tr("输入的文字没有颜色：写 ink"))
            if node["type"] == "control" and around and node["role"] != "progress":
                fail(f"{path}.{node['id']}", tr("控件不能放在另一个控件 {around} 里", around=around))
            if node.get("code") in codes and "/" not in node["id"]:
                fail(f"{path}.{node['id']}.code", tr("{name} 已经用于 {node}", name=node["code"], node=codes[node["code"]]))
            if node.get("code"):
                codes.setdefault(node["code"], node["id"])
            if node.get("on") and "group" in node:
                if node["group"] in on:
                    fail(f"{path}.{node['id']}.on", tr("同组的 {node} 已经打开", node=on[node["group"]]))
                on[node["group"]] = node["id"]
        for child in children_of(node):
            visit(child, ink, node["id"] if node["type"] == "control" else around)

    visit(expand(document, board["root"]), None, "")


def _wants_ink(node):
    paths = icons()[node["icon"]]["paths"] if "icon" in node else node["paths"]
    return any("fill" not in path and "color" not in path.get("stroke", {"color": 0} if "fill" in path else {}) for path in paths)


# -------------------------------------------------------------------------------------------------------------- in words, and for the panels
CONTRACT = """An interface document is one JSON object. Lengths are px of the artboard. A field with ? may be left out; what that means stands beside it.
color: "#RRGGBB", "#RRGGBBAA" or "$name" from `colors`. gradient: {{
{gradient}
}}
stroke: {{
{stroke}
}}
shadow: {{
{shadow}
}}
amount: a number of px or "$name" from `numbers`. A name that is not in its table is an error.

document: {{
{document}
}}
text style: {{
{style}
}}
component: {{
{component}
}}
artboard: {{
{artboard}
}}

Every node has these fields:
{common}
and `type` with the fields of that type:
{types}
A control has the fields of a box and these:
{control}
and those of its role (slider and input draw their inside themselves and have no children or layout):
{roles}
States by role: {states}.
change of a state: {{  // only what differs; null takes away what the control has otherwise
{state}
}}
Controls do not lie inside each other, except a progress. What a control shows is in its children: a button is a control with a text in it.

Icon ids: {icons}.
An id is the one written there. In front of the ids of nodes inside an instance stands the instance: card/title, and in a repeat its number from 0: list/2/title.
The keys of `set`, `items` and `parts` are ids as the component has them. A focus target is written as seen from the artboard or component it stands in; in `set` and
`items` that is the place of the instance."""


def _told(fields, depth, without=()):
    """The structures that come up again and again are explained once and then called by their name."""
    names = {id(STROKE): "stroke", id(SHADOW): "shadow"}
    return fields_in_words({name: {**spec, "type": "", "said": names[id(spec["fields"])]} if id(spec.get("fields")) in names
                            else {**spec, "fields": {inner: {**part, "type": "", "said": names[id(part["fields"])]} if id(part.get("fields")) in names else part
                                                     for inner, part in spec["fields"].items()}} if "fields" in spec else spec
                            for name, spec in fields.items() if name not in without}, depth)


def contract() -> str:
    """The format in words, written from the tables above."""
    box, more = TYPES["box"], {"control": " the fields of a box and those below", "repeat": ""}
    types = "\n".join(f'  "{name}":{more.get(name, "")}' + ("" if name == "control" else "\n" + _told(fields, 2, box if name == "repeat" else ()))
                      + ("\n    and the fields of a box, without children" if name == "repeat" else "") for name, fields in TYPES.items())
    return CONTRACT.format(
        gradient=fields_in_words(GRADIENT, 1), stroke=fields_in_words(STROKE, 1), shadow=fields_in_words(SHADOW, 1),
        document=fields_in_words(DOCUMENT, 1), style=fields_in_words(TEXT_STYLE, 1),
        component=fields_in_words(COMPONENT, 1), artboard=fields_in_words(ARTBOARD, 1), common=fields_in_words(COMMON, 1), types=types,
        control=_told(CONTROL, 1), roles="\n".join(f'  "{role}":\n{_told(fields, 2)}' if fields else f'  "{role}"' for role, fields in ROLES.items()),
        states="; ".join(f"{role} {', '.join(names) or 'none'}" for role, names in STATES.items()), state=_told(STATE, 1), icons=", ".join(icons()))


def for_panels() -> dict[str, Any]:
    """The tables as the front end reads them (GET /ui/format)."""
    def nameless(spec):
        out = {}
        for key, value in spec.items():
            if key == "names":
                continue
            out[key] = nameless(value) if key == "of" else {name: nameless(inner) for name, inner in value.items()} if key == "fields" else value
        return out

    def fields(table):
        return {name: nameless(spec) for name, spec in table.items()}

    return plain(dict(
        version=VERSION, document=fields(DOCUMENT), textStyle=fields(TEXT_STYLE), artboard=fields(ARTBOARD), component=fields(COMPONENT), common=fields(COMMON),
        types={name: fields(TYPES[name] | (CONTROL if name == "control" else {})) for name in TYPES}, roles={role: fields(table) for role, table in ROLES.items()},
        closed=CLOSED, states=STATES, state=fields(STATE), part=fields(PATCH), gradient=fields(GRADIENT), icons=icons(),
    ))
