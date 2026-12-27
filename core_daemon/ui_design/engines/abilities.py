"""What a document can ask for that an engine may lack, and what an engine makes of it.

An engine has a table with every feature: NATIVE, PICTURE (it uses `pictures.Painter`), or a function that says in words what
happens instead. `notes` turns the last kind into sentences for the result and the README of a package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

from ...i18n import tr
from ..tree import children_of
from .describe import Design, Node, Style

NATIVE, PICTURE = "native", "picture"
Ability = str | Callable[[], str]


@dataclass(frozen=True)
class Spot:
    """A node where it stands, with everything its states do to it."""
    node: Node
    above: Spot | None
    patches: tuple[Node, ...]
    style: Style | None

    def every(self, field: str) -> list[Any]:
        """All values this field has at one time or another."""
        return [row[field] for row in (self.node, *self.patches) if row.get(field) is not None]

    def paints(self) -> list[Any]:
        return [part["fill"] for name in ("track", "bar", "thumb") if (part := self.node.get(name))] + self.every("fill")

    def around(self) -> Iterator[Spot]:
        spot = self.above
        while spot:
            yield spot
            spot = spot.above

    @property
    def box(self) -> bool:
        return self.node["type"] in ("box", "control")


def _broken(value: float) -> bool:
    return abs(value - round(value)) > 1e-6


def _uneven(rows) -> bool:
    return any(len(set(row)) > 1 for row in rows)


def _round_clip(spot: Spot) -> bool:
    return bool((spot.node.get("clip") or spot.node.get("scroll")) and any(spot.node.get("radius") or ()))


def _across(node: Node) -> str:
    """The side of a slider on which its value does not run."""
    return "width" if node.get("toward") in ("up", "down") else "height"


def _padded(spot: Spot) -> bool:
    return spot.node.get("role") in ("slider", "progress") and any(spot.node.get("padding") or ())


FEATURES: dict[str, Callable[[Spot], bool]] = {
    "gradient": lambda s: any(isinstance(paint, dict) for paint in s.paints()),
    "shadow": lambda s: s.box and bool(s.every("shadow")),
    "thumb-shadow": lambda s: "shadow" in s.node.get("thumb", {}),
    "blur": lambda s: s.node["type"] == "box" and bool(s.node.get("blur")),
    "blur-control": lambda s: s.node["type"] == "control" and bool(s.node.get("blur")),
    "uneven-radius": lambda s: _uneven(s.every("radius")),
    "uneven-stroke": lambda s: _uneven([stroke["width"] for stroke in s.every("stroke")]),
    "fine-stroke": lambda s: any(_broken(width) for stroke in s.every("stroke") for width in stroke["width"]),
    "clip": lambda s: bool(s.node.get("clip")) and not _round_clip(s),
    "round-clip": _round_clip,
    "round-clip-inside": lambda s: _round_clip(s) and any(map(_round_clip, s.around())),
    "scroll": lambda s: "scroll" in s.node,
    "wrap": lambda s: s.box and bool(s.node.get("wrap")),
    "wrap-between": lambda s: s.box and bool(s.node.get("wrap")) and s.node.get("justify") == "between",
    "turn": lambda s: bool(s.node.get("turn")),
    "scale-move": lambda s: bool(s.every("scale") or s.every("move")),
    "group-opacity": lambda s: any(0 < value < 1 for value in s.every("opacity")) and bool(children_of(s.node)) and bool(s.paints()),
    "change": lambda s: "change" in s.node and bool(s.node.get("states")),
    "text-outline": lambda s: bool((s.node.get("outline") or {}).get("width")),
    "text-shadow": lambda s: s.node["type"] == "text" and "shadow" in s.node,
    "text-shrink": lambda s: s.node.get("overflow") == "shrink",
    "text-ellipsis": lambda s: s.node.get("overflow") == "ellipsis",
    "text-lines": lambda s: "lines" in s.node,
    "text-between-px": lambda s: s.style is not None and (_broken(s.style.size) or _broken(s.style.spacing)),
    "text-language": lambda s: "key" in s.node,
    "image-slice": lambda s: s.node.get("fit") == "slice",
    "image-tint": lambda s: "tint" in s.node,
    "vector": lambda s: s.node["type"] == "vector",
    "toggle-group": lambda s: "group" in s.node,
    "slider-left": lambda s: s.node.get("role") == "slider" and s.node.get("toward") == "left",
    "slider-down": lambda s: s.node.get("role") == "slider" and s.node.get("toward") == "down",
    "slider-any-value": lambda s: s.node.get("role") == "slider" and not s.node.get("step"),
    "track-open": lambda s: s.node.get("role") == "slider" and "track" in s.node and "size" not in s.node["track"] and s.node[_across(s.node)] in ("fill", "hug"),
    "bar-inside": _padded,
    "bar-children": lambda s: s.node.get("role") == "progress" and bool(children_of(s.node)),
    "input-most": lambda s: "most" in s.node,
    "input-upper": lambda s: s.node.get("role") == "input" and s.style.upper,
    "focus-links": lambda s: bool(s.node.get("focus")),
}


def words() -> dict[str, str]:
    return {
        "gradient": tr("渐变"), "shadow": tr("阴影"), "thumb-shadow": tr("滑块把手的阴影"), "blur": tr("背景模糊"), "blur-control": tr("控件的背景模糊"),
        "uneven-radius": tr("四角不同的圆角"), "uneven-stroke": tr("四边不同的描边"), "fine-stroke": tr("不是整像素的描边"),
        "clip": tr("裁掉超出边缘的内容"), "round-clip": tr("按圆角裁切"), "round-clip-inside": tr("圆角裁切里再按圆角裁切"),
        "scroll": tr("滚动"), "wrap": tr("一行放不下时换行"), "wrap-between": tr("会换行的一行两端对齐"),
        "turn": tr("旋转"), "scale-move": tr("状态里的缩放和移动"), "group-opacity": tr("整组半透明"), "change": tr("状态之间的过渡"),
        "text-outline": tr("文字描边"), "text-shadow": tr("文字阴影"), "text-shrink": tr("文字放不下时缩小"), "text-ellipsis": tr("文字放不下时用省略号"),
        "text-lines": tr("文字最多几行"), "text-between-px": tr("不是整像素的字号或字距"), "text-language": tr("多种语言的文字"),
        "image-slice": tr("九宫格图片"), "image-tint": tr("图片着色"), "vector": tr("矢量图形"), "toggle-group": tr("一组里只开一个的开关"),
        "slider-left": tr("向左增长的滑块"), "slider-down": tr("向下增长的滑块"), "slider-any-value": tr("没有步长的滑块"), "track-open": tr("粗细随控件变化的滑轨"),
        "bar-inside": tr("滑块和进度条的内边距"),
        "bar-children": tr("进度条里的内容"), "input-most": tr("输入框的字数上限"), "input-upper": tr("输入框里显示为大写"), "focus-links": tr("指定的焦点走向"),
    }


def spots(design: Design) -> Iterator[Spot]:
    """Every node of every screen."""
    def visit(node, above, changes):
        if node["type"] == "control":
            changes = {}
            for look in (node.get("states") or {}).values():
                changes.setdefault(node["id"], []).append(look)
                for name, change in look.get("parts", {}).items():
                    changes.setdefault(name, []).append(change)
        spot = Spot(node, above, tuple(changes.get(node["id"], ())), design.styles.get(node.get("style")))
        yield spot
        for child in children_of(node):
            yield from visit(child, spot, changes)

    for screen in design.screens:
        yield from visit(screen.root, None, {})


def asked(design: Design) -> dict[str, list[str]]:
    """The features a design uses, each with the nodes that do."""
    found: dict[str, list[str]] = {}
    for spot in spots(design):
        for name, wanted in FEATURES.items():
            if wanted(spot):
                found.setdefault(name, []).append(spot.node["id"])
    return found


def notes(design: Design, abilities: Mapping[str, Ability]) -> list[str]:
    """What an engine shows differently, with the places."""
    said = words()
    return [tr("{feature}：{instead}（{nodes}）", feature=said[name], instead=abilities[name](), nodes=_listed(nodes))
            for name, nodes in asked(design).items() if callable(abilities[name])]


def _listed(names: list[str], most: int = 12) -> str:
    return ", ".join(names[:most]) + (f" … ({len(names)})" if len(names) > most else "")
