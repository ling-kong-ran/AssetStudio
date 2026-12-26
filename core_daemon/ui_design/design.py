"""One screen of a layout as an artboard, and changes to artboards that are there. One path for new screens, for a look at
what was drawn, and for what a person asks to change."""

from __future__ import annotations

import json
from typing import Any, Iterable

from .. import designing, input_checks
from ..formats import SpecError
from ..i18n import tr
from ..store import Problem
from . import files, operations, schema, scope
from .layout import USABLE, elements
from .look import named_files
from .scope import Scope
from .tree import children_of, expand, has_letters, walk, words as words_on

GUIDE = "assetstudio-ui/design"  # the skill the drawing step declares (workflow/graphs/ui.py)
KEEP = designing.KEEP
NEW = ("components", "colors", "numbers", "textStyles", "texts")
# What the model is asked for when it looks at what it drew, and at a change a person had asked for.
LOOK = ("Look at the pictures of the current state as a player who sees this screen for the first time, and beside the screens of a game you admire. Compare them with "
        "`screen` and `look`: what is seen first, what belongs together, what is hard to read, what looks unfinished, empty or put down by chance. Put right what falls short or is "
        "measured as wrong, the largest fault first, and leave the rest as it is.")
LOOK_AT_CHANGE = ("What `asked` says was carried out on this screen, and the pictures show the state after it. Is all of it done? Does it fit the rest of the screen, at every size and with "
                  "the focus on it? Has it broken something? Put that right, and leave everything else as it is.")


# -------------------------------------------------------------------------------------------------------------- is everything there
def _seen(node: dict[str, Any]) -> Iterable[dict[str, Any]]:
    if not node.get("hidden"):
        yield node
        for child in children_of(node):
            yield from _seen(child)


def _controls(node) -> list[dict[str, Any]]:
    return [one for one in _seen(node) if one["type"] == "control" and one["role"] != "progress"]


def _words(node) -> str:
    return "".join("".join(words_on(one) for one in _seen(node)).split()).casefold()


def _unsaid(words: str, node) -> list[str]:
    """Words that are not on a node. Where they are broken, and whether capitals are used, the drawing decides."""
    there = _words(node)
    return [word for word in words.split() if word.casefold() not in there]


def missing(document: dict[str, Any], screen: dict[str, Any], *, without: Iterable[str] = (), words: bool = True) -> list[SpecError]:
    """What a layout asks for and the artboard does not have. An element is carried out by the node with its id, inside of which everything of it
    lies. `without`: elements a person had taken away; `words` false: a person had texts changed, so only the things are looked for."""
    board = next(board for board in document["artboards"] if board["id"] == screen["id"])
    root = expand(document, board["root"])
    shown = {node["id"]: node for node in _seen(root)}
    found: list[SpecError] = []
    for element in elements(screen):
        name = element["id"]
        if name in without:
            continue
        node = shown.get(name)
        if node is None:
            found.append(SpecError(f"screen.{name}", f"没有画出来：需要一个编号为 {name}、看得见的节点"))
            continue
        found += [SpecError(f"screen.{name}", said) for said in _unlike(element, node, words)]
    if "focus" in screen and screen["focus"] not in without:
        inside = {node["id"] for node in _controls(shown[screen["focus"]])} if screen["focus"] in shown else set()
        if board.get("focus") not in inside:
            found.append(SpecError("focus", f"需要 {screen['focus']} 里的一个控件：{', '.join(sorted(inside)[:8]) or '无'}"))
    return found


def _unlike(element, node, words) -> list[str]:
    """How a node differs from the element it is drawn for."""
    role, entries, inside = element.get("each", element["role"]), element.get("entries"), list(_seen(node))
    count, said = len(entries or [""]), []
    if part := element.get("part"):
        made = sum(one.get("from") == part for one in inside if one is not node or entries is None)
        if made != count:
            said.append(f"需要 {count} 个组件 {part} 的实例，现在是 {made} 个")
    if role in (*USABLE, "progress"):
        kinds = [one["role"] for one in inside if one["type"] == "control"]
        if kinds.count(role) != count or set(kinds) - {role, "progress"}:
            said.append(f"里面需要正好 {count} 个 role 为 {role} 的控件，现在是 {', '.join(kinds) or '无'}")
    elif role == "picture" and (there := sum(one["type"] == "image" for one in inside)) < count:
        said.append(f"需要 {count} 张图片（image），现在是 {there} 张")
    if words and (lost := list(dict.fromkeys(_unsaid(" ".join([element.get("says", ""), *(entries or ())]), node)))):
        said.append(f"没有这些字：{' '.join(lost[:12])}")
    return said


def _unasked(document, screen) -> list[SpecError]:
    """Controls that no element of the layout stands for: nobody said what they do."""
    root, asked = expand(document, document["artboards"][0]["root"]), {element["id"] for element in elements(screen)}

    def look(node):
        if node["id"] in asked:
            return
        if node["type"] == "control" and node["role"] != "progress":
            yield SpecError(f"screen.{node['id']}", "版面里没有这个控件：去掉它，或把它放进它所属元素的节点里")
        for child in children_of(node):
            yield from look(child)

    return list(look(root))


def _untranslated(document, languages) -> list[SpecError]:
    """Words of the artboard that would stay as they are in one of the languages the screens are asked for in."""
    found, root = [], expand(document, document["artboards"][0]["root"])
    for node in _seen(root) if languages else ():
        if not has_letters(node):
            continue
        said = words_on(node)[:40]
        if "key" not in node:
            found.append(SpecError(f"screen.{node['id']}.key", f"“{said}”没有 key，换了语言也不会变"))
            continue
        found += [SpecError(f"new.texts.{locale}.{node['key']}", f"没有“{said}”的翻译") for locale in languages if node["key"] not in document["texts"].get(locale, {})]
    return found


# -------------------------------------------------------------------------------------------------------------- the request
_PICTURES = {
    "REFERENCE": "Pictures marked REFERENCE were sent along: they show what is meant. A file among `files` that came with them is used where the request wants that very picture in the interface.",
    "CURRENT": "Pictures marked CURRENT are the present state of the screen: as it opens, with every control focused, at its other sizes and in its languages.",
    "SCREEN": "Pictures marked SCREEN are other screens of the same interface. This one belongs beside them: the same surfaces, distances and weight, not the same arrangement.",
}


def _instruction(guidance, opening, answer, labels, job):
    return "\n".join([
        f"{opening} {designing.RULES}",
        designing.LOOK if labels else "",
        guidance,
        "# Format",
        schema.contract(),
        *(said for mark, said in _PICTURES.items() if any(label.startswith(mark) for label in labels)),
        *answer,
        *designing.task(job),
    ])


def _files_there(store, before, after) -> list[SpecError]:
    """Files are never invented: whatever is named and was not named before has to be there."""
    known = named_files(before) if before else set()
    return [SpecError(name, "没有这个图片或字体：图片先不写 asset，用 shows 写明画面内容") for name in sorted(named_files(after) - known) if files.find(store, name) is None]


NEW_ANSWER = """# Answer
{"root": the box that holds the screen, "focus"?: id of a control, "backdrop"?: as of an artboard, "new"?: {"components"?, "colors"?, "numbers"?, "textStyles"?, "texts"?}}
- The app makes the artboard around `root` from `screen`: id, name, sizes, safe and target are taken from there.
- `document` is there already: use its colors, numbers, text styles and components by their names. `new` holds what you add, in the form of a document; a name that is there cannot be used again.
- Every element of `screen` is one node of the artboard with the id of the element, a control, a text, an instance or a box, and all of the element lies inside of it: its words exactly as `says`
  and `entries` have them, one control of its role, for a list one for each entry. There are no controls besides these.
- `focus` is the control inside of the element that `screen` names there.
- `parts` are what the screens share. One that `document` has is used as it is, by `use` or `repeat`. Every other one you make: a component in `new` with the id of the part, fit for the
  other screens as well. An element that names a part is made from this component."""


def _drawn(store, raw, base, screen, parts, languages=()):
    """The document of a new screen, and what is wrong with it."""
    if not isinstance(raw, dict) or not {"root"} <= set(raw) <= {"root", "focus", "backdrop", "new"}:
        return None, [SpecError("answer", "需要 root，另外可以有 focus, backdrop, new")]
    new = raw.get("new", {})
    if not isinstance(new, dict) or set(new) - set(NEW):
        return None, [SpecError("new", f"可以有 {', '.join(NEW)}")]
    if not isinstance(new.get("components", []), list) or not all(isinstance(new.get(name, {}), dict) for name in NEW[1:]):
        return None, [SpecError("new", "components 是列表，其他是对象")]
    there = scope.names(base)
    wrong = [SpecError(f"new.{name}.{key}", "已经有这个名称了：直接用，或换一个名称") for name in NEW[1:-1] for key in new.get(name, {}) if key in there[name]]
    wrong += [SpecError(f"new.texts.{locale}.{key}", "已经有这个名称了：直接用，或换一个名称") for locale, table in new.get("texts", {}).items() if isinstance(table, dict)
              for key in table if key in base["texts"].get(locale, {})]
    wrong += [SpecError(f"new.components.{part['id']}", "已经有这个组件了：直接用，或换一个编号") for part in new.get("components", []) if isinstance(part, dict) and part.get("id") in there["components"]]
    frame = {name: screen[name] for name in ("id", *scope.FRAME) if name in screen}
    board = {**frame, "x": 0, "y": 0, **{name: raw[name] for name in ("focus", "backdrop") if name in raw}, "root": raw["root"]}
    document = {**base, **{name: {**base[name], **new.get(name, {})} for name in NEW[1:-1]}, "texts": _both(base["texts"], new.get("texts", {})),
                "components": [*base["components"], *new.get("components", [])], "artboards": [board]}
    wrong += schema.problems(document)
    if wrong:
        return None, wrong
    made = {part["id"] for part in document["components"]}
    wrong = [SpecError(f"new.components.{part['id']}", f"还没有组件 {part['id']}（{part['name']}）") for part in parts if part["id"] not in made]
    return document, [*wrong, *missing(document, screen), *_unasked(document, screen), *_untranslated(document, languages), *_files_there(store, base, document)]


def _both(texts, new):
    """The words of two documents by language. A table that is none stays for the format to refuse."""
    return {**texts, **{locale: {**texts.get(locale, {}), **table} if isinstance(table, dict) else table for locale, table in new.items()}}


def draw(store, request: str, screen: dict[str, Any], look: str, *, document: dict[str, Any], parts=(), others=(), languages=(), files_=None, change: str = "",
         earlier: designing.Picture | None = None, pictures=(), invoke=None, on_call=None) -> dict[str, Any]:
    """A new screen. `document`: tables and components it draws with, without artboards. `parts`: rows of the layout this screen is made from; the ones the
    document lacks are made along with it. `others`: the other screens of the layout, as rows with id, name and purpose. `change`: what a person said,
    who had seen `earlier`, the screen as it was drawn from the layout before this one."""
    guidance, trace = designing.chapter(GUIDE, store)
    pictures = [*pictures, *([earlier] if earlier else [])]
    labels = [picture.label for picture in pictures]
    job = {"request": request, "look": look, "screen": screen, "parts": list(parts), "otherScreens": list(others), "languages": list(languages), "document": _known(document),
           "files": files_, "pictures": labels, "projectBrief": designing.brief(store), "change": change}
    said = (f"`change` is what a person said about the screens as they were drawn before the layout was changed. The picture {earlier.label} shows this one. Its nodes are gone, "
            "so draw all of it again; where neither `change` nor the layout asks for something else it looks as it did.") if earlier else \
        "`change` is what a person said about the screens drawn before. This one is new." if change else ""
    answer = [NEW_ANSWER, said,
              "Every text with letters in it gets a `key`, also a name that stays the same, and `new.texts` has it in each of `languages`." if languages else ""]
    question = _instruction(guidance, "Draw one interface screen of a game from its layout.", answer, labels, job)
    result, calls = designing.ask(store, question, lambda raw: _drawn(store, raw, document, screen, parts, languages), study=designing.sheet(pictures), invoke=invoke, on_call=on_call)
    return {**designing.told(store, trace, calls), "document": result}


CHANGE_ANSWER = """# Answer
{"operations": list of 1 or more operations%s}
All of them are carried out in this order, or none. Everything they do not name stays exactly as it is, so write only what the change needs.
# Operations
%s"""


def _changed(store, raw, before, origin, limits, screen, without, looking, words):
    """The changed document with the operations and what they took along, and what is wrong with them."""
    if looking and raw == KEEP:
        return KEEP, []
    allowed = {"operations"} | ({"without"} if screen and not looking else set())
    if not isinstance(raw, dict) or not {"operations"} <= set(raw) <= allowed:
        return None, [SpecError("answer", f"需要 {', '.join(sorted(allowed))}")]
    gone = raw.get("without", [])
    if screen and (not isinstance(gone, list) or not set(map(str, gone)) <= {element["id"] for element in elements(screen)}):
        return None, [SpecError("without", "只能写 screen 里元素的编号")]
    try:
        document, _, notes = operations.apply(before, raw["operations"])
    except operations.Rejected as exc:
        return None, exc.problems
    wrong = [*scope.problems(origin, document, origin["artboards"][0]["id"], limits), *_files_there(store, before, document)]
    if screen:
        wrong += missing(document, screen, without=[*without, *gone], words=words and looking)
    if screen and looking:
        there = {problem.path for problem in _unasked(before, screen)}
        wrong += [problem for problem in _unasked(document, screen) if problem.path not in there]
    return {"document": document, "operations": raw["operations"], "notes": notes, "without": [*without, *gone]}, wrong


def alter(store, request: str, document: dict[str, Any], change: str, *, limits: Scope, origin: dict[str, Any] | None = None, looking: bool = False, screen: dict | None = None,
          look: str = "", without=(), words: bool = True, others=(), files_=None, found=(), pictures=(), invoke=None, on_call=None) -> dict[str, Any]:
    """A change of the one artboard of `document`. `looking`: `change` was carried out already, or "" for a screen as it was first drawn; the model looks at the
    result and may keep it, there is no document in the answer then. `limits` are measured against `origin`, the state a person knows, or against `document`.
    `screen`: its layout, when it was drawn from one, with `without`, the elements taken away since, and `words`, whether its texts still hold."""
    if not looking and not change.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    said, origin = input_checks.validate_prompt(change) if change.strip() else "", origin or document
    board = document["artboards"][0]
    guidance, trace = designing.chapter(GUIDE, store)
    labels = [picture.label for picture in pictures]
    fixed = {table: names for table, names in limits.fixed.items() if names}
    known = {node["id"] for node in walk(origin["artboards"][0]["root"])}
    own = [*limits.nodes, *(node["id"] for node in walk(board["root"]) if node["id"] not in known)] if limits.nodes else []
    job = {"request": request, "change": (LOOK_AT_CHANGE if said else LOOK) if looking else said, "asked": said if looking else "", "look": look, "screen": screen, "takenAway": list(without), "otherScreens": list(others), "currentDocument": document,
           "onlyThese": own, "usedElsewhere": fixed, "files": files_, "measuredProblems": list(found), "pictures": labels, "projectBrief": designing.brief(store)}
    answer = [
        CHANGE_ANSWER % (', "without"?: ids of elements of `screen` that `change` takes away' if screen and not looking else "", operations.in_words()),
        "Operations name the artboard " + json.dumps(board["id"]) + ". No other artboard is added.",
        "`usedElsewhere` has the entries and components that also show in other places: they stay as they are. To have one differently here, add another with a new name and use that." if fixed else "",
        "A person chose the nodes in `onlyThese`: only these, what lies in them, and new nodes in the same box may change. When their appearance comes from a component, it is changed for them alone." if limits.nodes else "",
        "Name and sizes of the artboard stay as they are." if limits.frame else "",
        "Every element of `screen` keeps a node with its id, and no controls are added." if screen and looking else "",
        "Every element of `screen` keeps a node with its id, except those in `takenAway` and in `without`." if screen and not looking else "",
        f"When nothing has to be changed answer {json.dumps(KEEP)}." if looking else "",
    ]
    question = _instruction(guidance, "Change one interface screen of a game.", answer, labels, job)
    result, calls = designing.ask(store, question, lambda raw: _changed(store, raw, document, origin, limits, screen, without, looking, words),
                                  study=designing.sheet(list(pictures), lead=True), invoke=invoke, on_call=on_call)
    out = {**designing.told(store, trace, calls), "kept": result is KEEP}
    return out if result is KEEP else {**out, **result, "notices": [*out["notices"], *result["notes"]]}


def _known(document) -> dict[str, Any]:
    """What a document without artboards has, as far as it has any."""
    return {name: document[name] for name in ("colors", "numbers", "fonts", "textStyles", "texts", "components") if document[name]}
