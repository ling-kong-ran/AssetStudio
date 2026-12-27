"""What is wrong with a finished screen, measured on every size and in every language it is made for.

A finding: {level, kind, artboardId, nodes, message, where}. `level` is "failed" for what a player cannot read, reach or
see, and "said" for what a person should know and decide. `where` lists the sizes and languages in which it was found.
"""

from __future__ import annotations

import io
from collections import deque
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from ..i18n import tr
from ..store import Problem, Store
from . import files, look
from .tree import children_of, expand, has_letters, words

READABLE, READABLE_LARGE = 4.5, 3.0  # contrast by WCAG 2.2, 1.4.3
LARGE, LARGE_BOLD, BOLD = 24, 18.66, 600
SLACK = 0.5  # px that rounding may take


class _Found:
    """Findings of one artboard. The same one in another size or language, or of another node, is told once."""

    def __init__(self, board):
        self.board, self.rows, self.here = board, {}, None
        self.laid: set[tuple[str, str]] = set()  # controls somebody laid over each other

    def add(self, level: str, kind: str, nodes: Sequence[str], message: str):
        row = self.rows.setdefault((kind, message), dict(level=level, kind=kind, artboardId=self.board["id"], nodes=[], message=message, where=[]))
        row["nodes"] += [node for node in nodes if node not in row["nodes"]]
        if self.here not in row["where"]:
            row["where"].append(self.here)


def findings(store: Store, document: dict[str, Any], artboard_ids: Sequence[str] | None = None, *,
             check_cancelled: Callable[[], None] = lambda: None) -> list[dict[str, Any]]:
    """Of the named artboards, or of all of them."""
    boards = {board["id"]: board for board in document["artboards"]}
    unknown = [name for name in artboard_ids or () if name not in boards]
    if unknown:
        raise Problem(404, tr("没有画板 {id}", id=", ".join(unknown)), code="UI_ARTBOARD")
    out = []
    with look.view(store, document, check_cancelled=check_cancelled) as view:
        for name in artboard_ids or boards:
            out += _board(store, document, boards[name], view)
    return sorted(out, key=lambda row: row["level"] != "failed")


def missing_pictures(store: Store, document: dict[str, Any], board: dict[str, Any]) -> list[str]:
    """In words: the pictures of an artboard that nobody made yet, and those whose file is gone."""
    found = _Found(board)
    _pictures(found, store, *_named(document, board))
    return [row["message"] for row in found.rows.values()]


def lacking(store: Store, document: dict[str, Any], board: dict[str, Any]) -> list[str]:
    """In words: what `look` draws an artboard without. A picture leaves its place empty, a font is another one."""
    found = _Found(board)
    _fonts(found, store, document)
    return [*missing_pictures(store, document, board), *(row["message"] for row in found.rows.values())]


def _named(document, board):
    """Nodes that are shown, by id, and what a person calls them."""
    nodes = {node["id"]: node for node in _shown(expand(document, board["root"]))}
    return nodes, {name: (node.get("name") or node.get("text") or name)[:40] for name, node in nodes.items()}


def _board(store, document, board, view) -> list[dict[str, Any]]:
    nodes, called = _named(document, board)
    found = _Found(board)
    sizes = [(board["width"], board["height"]), *(tuple(size) for size in board.get("also") or ())]
    keyed = any("key" in node for node in nodes.values())
    stacks = {child["id"]: name for name, node in nodes.items() if node.get("layout") == "stack" for child in children_of(node)}
    for size in dict.fromkeys(sizes):
        for locale in (None, *(document["texts"] if keyed else ())):
            found.here = {"size": list(size), "locale": locale}
            report = view.measure(board["id"], size=size, locale=locale)
            if not found.laid and size == sizes[0] and locale is None:
                found.laid = {(low, high) for low, high in (pair["ids"] for pair in report["controls"]) if low in stacks and stacks[low] == stacks.get(high)}
            _places(found, report, nodes, called, size, board)
            _held(found, report, nodes, called)
            _texts(found, report, nodes, called)
            _targets(found, report, nodes, called, board)
            _focus(found, report, nodes, called, board)
    found.here = {"size": list(sizes[0]), "locale": None}
    _pictures(found, store, nodes, called)
    _fonts(found, store, document)
    _words(found, store, document, nodes, called)
    _contrast(found, document, board, view, nodes, called)
    return list(found.rows.values())


def _shown(node, disabled=False):
    if node.get("hidden"):
        return
    disabled = disabled or bool(node.get("disabled"))
    node["off"] = disabled
    yield node
    for child in children_of(node):
        yield from _shown(child, disabled)


def _usable(node) -> bool:
    return node["type"] == "control" and node["role"] != "progress"


def _outside(rect, area) -> bool:
    return (rect[0] < area[0] - SLACK or rect[1] < area[1] - SLACK or rect[0] + rect[2] > area[2] + SLACK or rect[1] + rect[3] > area[3] + SLACK)


def _letters(line) -> list[float]:
    """Where the letters of a line are: its height has room above and below them, which nobody sees."""
    x, y, w, h = line
    return [x, y + h * 0.2, w, h * 0.75]


def _places(found, report, nodes, called, size, board):
    left, top, right, bottom = board.get("safe") or (0, 0, 0, 0)
    screen, safe = (0, 0, *size), (left, top, size[0] - right, size[1] - bottom)
    for row in report["nodes"]:
        node = nodes[row["id"]]
        if row.get("scrolled") or not (row["rect"][2] and row["rect"][3]):
            continue
        rects = [_letters(line) for line in row["lines"]] if node["type"] == "text" else [row["rect"]]
        matters = node["type"] == "text" or node["type"] == "control"
        if matters and any(_outside(rect, screen) for rect in rects):
            found.add("failed", "outside", [row["id"]], tr("{node} 超出画板", node=called[row["id"]]))
        elif matters and "safe" in board and any(_outside(rect, safe) for rect in rects):
            found.add("failed", "unsafe", [row["id"]], tr("{node} 超出安全区", node=called[row["id"]]))
        elif row["rect"][0] >= size[0] or row["rect"][1] >= size[1] or row["rect"][0] + row["rect"][2] <= 0 or row["rect"][1] + row["rect"][3] <= 0:
            found.add("failed", "outside", [row["id"]], tr("{node} 完全在画板外", node=called[row["id"]]))
    for pair in report["texts"]:
        found.add("failed", "overlapping-texts", pair["ids"], tr("两段文字叠在一起：{nodes}", nodes=" / ".join(called[name] for name in pair["ids"])))
    rects = {row["id"]: row["visible"] for row in report["nodes"]}
    for pair in report["controls"]:
        low, both = pair["ids"][0], " / ".join(called[name] for name in pair["ids"])
        # Children of one stack lie over each other because they were put there; on another size only it is an accident.
        if tuple(pair["ids"]) in found.laid and _room(rects[low], [one["rect"] for one in report["controls"] if one["ids"][0] == low], board.get("target", 1)):
            found.add("said", "laid-over", pair["ids"], tr("两个控件叠着放：{nodes}，下面的露出来的部分还点得到", nodes=both))
        else:
            found.add("failed", "overlapping-controls", pair["ids"], tr("两个控件叠在一起：{nodes}", nodes=both))


def _room(rect, over, side) -> bool:
    """Whether a square of `side` is left of a rectangle where nothing of `over` lies."""
    x, y, w, h = rect
    free, side = np.ones((round(h), round(w)), dtype=np.int32), max(1, round(side))
    for left, top, width, height in over:
        free[max(0, round(top - y)):max(0, round(top + height - y)), max(0, round(left - x)):max(0, round(left + width - x))] = 0
    sums = np.pad(free.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return min(free.shape) >= side and bool((sums[side:, side:] - sums[:-side, side:] - sums[side:, :-side] + sums[:-side, :-side] == side * side).any())


def _held(found, report, nodes, called):
    """What is larger than the place a row, column or grid has for it, and so reaches over what stands beside it."""
    rects = {row["id"]: row["rect"] for row in report["nodes"]}
    for name, node in nodes.items():
        if node.get("layout") not in ("row", "column", "grid") or node.get("clip") or name not in rects:
            continue
        x, y, w, h = rects[name]
        area = [-np.inf if node.get("scroll") == "x" else x, -np.inf if node.get("scroll") == "y" else y,
                np.inf if node.get("scroll") == "x" else x + w, np.inf if node.get("scroll") == "y" else y + h]
        for child in children_of(node):
            if child["id"] in rects and not child.get("turn") and _outside(rects[child["id"]], area):
                found.add("said", "too-large", [child["id"], name], tr("{node} 比它所在的 {box} 大，伸到了外面", node=called[child["id"]], box=called[name]))


def _texts(found, report, nodes, called):
    for row in report["nodes"]:
        if row.get("cut"):
            wanted = nodes[row["id"]].get("overflow") == "ellipsis"
            found.add("said" if wanted else "failed", "cut", [row["id"]],
                      tr("“{text}”放不下，用省略号截短了", text=row["text"][:40]) if wanted else tr("“{text}”被截断了", text=row["text"][:40]))
        if row.get("spills"):
            found.add("failed", "spills", [row["id"]], tr("“{text}”超出了它所在的框", text=row["text"][:40]))
        if row.get("torn"):
            found.add("said", "torn", [row["id"]], tr("“{text}”里有一个词比这一行宽，被拆开了", text=row["text"][:40]))
        if row.get("shrunk", 1) < 0.999:
            found.add("said", "shrunk", [row["id"]], tr("“{text}”缩小了才放得下", text=row["text"][:40]))


def _targets(found, report, nodes, called, board):
    usable = [row for row in report["nodes"] if _usable(nodes[row["id"]])]
    if usable and "target" not in board:
        found.add("said", "no-target", [], tr("画板没有填「控件最小边长」，控件够不够大没有检查"))
        return
    for row in usable:
        if min(row["rect"][2:]) < board["target"] - SLACK:
            found.add("failed", "small", [row["id"]], tr("{node} 太小：{w}×{h}，这块屏幕上至少要 {least}", node=called[row["id"]],
                                                         w=round(row["rect"][2]), h=round(row["rect"][3]), least=f"{board['target']:g}"))


def _focus(found, report, nodes, called, board):
    rects = {row["id"]: row["rect"] for row in report["nodes"] if _usable(nodes[row["id"]]) and not nodes[row["id"]]["off"] and row["rect"][2] and row["rect"][3]}
    order = [name for name in nodes if name in rects]
    if not order:
        return
    start = board.get("focus", order[0])
    if start not in rects:
        found.add("failed", "focus-start", [start], tr("开始时的焦点 {node} 现在不能使用", node=called.get(start, start)))
        start = order[0]
    reached, queue = {start}, deque([start])
    while queue:
        at = queue.popleft()
        aims = nodes[at].get("focus") or {}
        ways = {"next": order[(order.index(at) + 1) % len(order)], **{way: _nearest(rects, at, way) for way in ("up", "down", "left", "right")}, **aims}
        for target in ways.values():
            if target in rects and target not in reached:
                reached.add(target)
                queue.append(target)
    for name in order:
        if name not in reached:
            found.add("failed", "unreachable", [name], tr("用键盘或手柄到不了 {node}", node=called[name]))
    plain = [name for name in order if "focused" not in (nodes[name].get("states") or {})]
    if plain:
        found.add("said", "no-focus-look", plain, tr("{n} 个控件没有「获得焦点」的样子，用键盘或手柄时看不出焦点在哪里", n=len(plain)))


def _nearest(rects, at, way) -> str | None:
    """The control an engine goes to in a direction: ahead of this one, near, and rather straight ahead than aside."""
    axis, sign = {"left": (0, -1), "right": (0, 1), "up": (1, -1), "down": (1, 1)}[way]
    here = [rects[at][i] + rects[at][i + 2] / 2 for i in (0, 1)]
    best, least = None, None
    for name, rect in rects.items():
        ahead = (rect[axis] + rect[axis + 2] / 2 - here[axis]) * sign
        aside = abs(rect[1 - axis] + rect[3 - axis] / 2 - here[1 - axis])
        if name != at and ahead > SLACK and (least is None or ahead + 2 * aside < least):
            best, least = name, ahead + 2 * aside
    return best


def _pictures(found, store, nodes, called):
    back = found.board.get("backdrop")
    if isinstance(back, dict) and back["type"] == "picture" and files.find(store, back["asset"]) is None:
        found.add("failed", "picture-missing", [], tr("画板背景的图片 {id} 不在了", id=back["asset"]))
    for name, node in nodes.items():
        if node["type"] != "image":
            continue
        if "asset" not in node:
            found.add("said", "picture-open", [name], tr("还缺图片：{shows}", shows=node["shows"]))
        elif files.find(store, node["asset"]) is None:
            found.add("failed", "picture-missing", [name], tr("{node} 的图片 {id} 不在了", node=called[name], id=node["asset"]))


def _fonts(found, store, document):
    for font in {style.get("font") for style in document["textStyles"].values()} - {None}:
        if files.find(store, document["fonts"][font]["file"]) is None:
            found.add("failed", f"font-missing-{font}", [], tr("字体 {font} 的文件不在了", font=font))


def _words(found, store, document, nodes, called):
    """Texts without a translation, and characters a font does not have."""
    texts = document["texts"]
    fixed = {name: words(node) for name, node in nodes.items() if "key" not in node and has_letters(node)} if any(texts.values()) else {}
    if fixed:
        found.add("said", "no-key", list(fixed), tr("{n} 段文字没有「翻译用的键」，换语言时不会变：{texts}", n=len(fixed), texts=" / ".join(said[:20] for said in list(fixed.values())[:4])))
    for name, node in nodes.items():
        if "key" in node:
            for locale in (locale for locale, table in texts.items() if node["key"] not in table):
                found.add("failed", f"untranslated-{locale}", [name], tr("{locale} 没有 {key} 的翻译", locale=locale, key=node["key"]))
    lacking: dict[str, set[str]] = {}
    for node in nodes.values():
        if "style" not in node:
            continue
        style = document["textStyles"][node["style"]]
        place = files.find(store, document["fonts"][style["font"]]["file"]) if "font" in style else files.DEFAULT_FACES[400]
        said = "".join([words(node), *(table.get(node["key"], "") for table in texts.values() if "key" in node)])
        if place is not None:
            lacking.setdefault(style.get("font", ""), set()).update(letter for letter in said if not letter.isspace() and ord(letter) not in files.letters(place))
    for font, letters in lacking.items():
        if letters:
            some = "".join(sorted(letters))[:24]
            found.add("said", f"letters-{font}", [], tr("字体 {font} 没有这些字：{letters}。现在用电脑里的字体代替，添加一个有这些字的字体，游戏里才会一样", font=font, letters=some) if font
                      else tr("默认字体没有这些字：{letters}。现在用电脑里的字体代替，添加一个有这些字的字体，游戏里才会一样", letters=some))


# -------------------------------------------------------------------------------------------------------------- contrast
def _contrast(found, document, board, view, nodes, called):
    """From the pixels: the picture with its letters against the one without them. At rest, and with every control focused."""
    _legible(found, document, board, view, nodes, {}, lambda **k: tr("“{text}”和背景的对比度是 {ratio}，WCAG 2.2 AA 对这个字号的要求是 {least}", **k))
    focused = [name for name, node in nodes.items() if _usable(node) and not node["off"] and "focused" in (node.get("states") or {})]
    if focused:
        _legible(found, document, board, view, nodes, {name: ["focused"] for name in focused}, lambda **k: tr("拿到焦点时，“{text}”和背景的对比度是 {ratio}，WCAG 2.2 AA 对这个字号的要求是 {least}", **k))


def _legible(found, document, board, view, nodes, states, said):
    told = {name for row in found.rows.values() if row["kind"] == "contrast" for name in row["nodes"]}
    placed = [row for row in view.measure(board["id"], states=states, flat=False)["nodes"] if row.get("lines") and not nodes[row["id"]]["off"] and row["id"] not in told]
    if not placed:
        return
    drawn, bare = (np.asarray(Image.open(io.BytesIO(view.draw(board["id"], states=states, letters=letters))).convert("RGBA"), dtype=np.float32) for letters in (True, False))
    for row in placed:
        ratio = _ratio(drawn, bare, row["lines"], row["visible"])
        style = document["textStyles"][nodes[row["id"]]["style"]]
        large = style["size"] >= LARGE or style["size"] >= LARGE_BOLD and style["weight"] >= BOLD
        least = READABLE_LARGE if large else READABLE
        if ratio is not None and ratio < least:
            found.add("said", "contrast", [row["id"]], said(text=row["text"][:40], ratio=f"{ratio:.1f}", least=f"{least:g}"))


def _ratio(drawn, bare, lines, visible) -> float | None:
    """Contrast where the letters are strongest; None where nothing solid lies behind them or no letter is seen."""
    letters, behind = [], []
    if visible is None:
        return None
    left, top, right, bottom = max(0, visible[0]), max(0, visible[1]), visible[0] + visible[2], visible[1] + visible[3]
    for x, y, w, h in lines:
        area = np.s_[int(max(top, y)):max(0, int(np.ceil(min(bottom, y + h)))), int(max(left, x)):max(0, int(np.ceil(min(right, x + w))))]
        solid = bare[area][..., 3] > 250
        letters.append(drawn[area][solid][:, :3])
        behind.append(bare[area][solid][:, :3])
    letters, behind = np.concatenate(letters), np.concatenate(behind)
    if not len(letters):
        return None
    change = np.abs(letters - behind).max(axis=1)
    if change.max() < 2:
        return 1.0
    strong = change >= 0.95 * change.max()  # edges of the letters are mixed with what lies behind
    a, b = _light(letters[strong]), _light(behind[strong])
    return float(np.median((np.maximum(a, b) + 0.05) / (np.minimum(a, b) + 0.05)))


def _light(colors):
    part = colors / 255
    part = np.where(part <= 0.04045, part / 12.92, ((part + 0.055) / 1.055) ** 2.4)
    return part @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
