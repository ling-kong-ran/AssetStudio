"""What the screens of one piece of work hold and where they lead, before anything is drawn: the format of a layout, its
check, and the request to the model that writes it."""

from __future__ import annotations

import json
from typing import Any

from .. import designing, input_checks
from ..formats import SpecError, check, check_fields, choice, fail, fields_in_words, group, noting, ref, rows, text
from ..i18n import current_locale, tr
from ..store import Problem
from . import schema

GUIDE = "assetstudio-ui/layout"  # the skill the layout step declares (workflow/graphs/ui.py)
FIELDS = {"title", "layout"}
LOOKS = ("colors", "numbers", "textStyles")
USABLE = ("button", "toggle", "slider", "input")
ROLES = ("text", "picture", "figure", *USABLE, "progress", "list")

ELEMENT = dict(
    id=schema.COMMON["id"] | {"help": "unique on its screen. The node that is drawn for it gets this id"},
    role=choice(ROLES, "figure is drawn from shapes: an icon, a map, a gauge. progress only shows a value. list is several things of one kind, one for each entry"),
    says=text(None, "the words on it, exactly as they are to be read", optional=True),
    shows=text(None, "what is to be seen besides words: what a picture or figure shows, the range and value of a slider or progress, that it cannot be used now",
               optional=True),
    each=choice(tuple(role for role in ROLES if role != "list"), "only list: what one entry is", optional=True),
    entries=ref("entries", "list of 1 or more texts", 'only list: what each entry says, in their order, "" for one without words', optional=True),
    part=ref("part", "id of a part", "it is made from this part; of a list, every entry", optional=True),
    opens=ref("screen", "id of a screen", "where a button or the entries of a list lead", optional=True),
    does=text(None, "what happens when it is used and opens no screen", optional=True),
)
REGION = dict(
    name=text(None, "what people call it"),
    place=text(None, "where it lies and what it takes of the screen, at every size in `also`: the edges it keeps to, its share of the width or height, or a size in px"),
    elements=rows(ELEMENT, None, "in the order they are read. A region without any is a place that stays free", least=0, once="id"),
)
SCREEN = dict(
    id=schema.COMMON["id"] | {"help": "unique among all screens"},
    name=text(None, "what people call it"),
    purpose=text(None, "what a person finds out or does here. The person who confirms the layout reads it, and everybody who draws one of the screens"),
    width=schema.ARTBOARD["width"], height=schema.ARTBOARD["height"], also=schema.ARTBOARD["also"], safe=schema.ARTBOARD["safe"],
    target={**schema.ARTBOARD["target"], "optional": False},
    focus=ref("element", "id of an element", "what a person can use at once when the screen opens. Left out on a screen on which nothing can be used", optional=True),
    behind=text(None, "what lies behind the interface: the running game and what it looks like, another screen, or nothing"),
    regions=rows(REGION, None, "in the order they are read"),
)
PART = dict(
    id=schema.COMMON["id"] | {"help": "that of a component of the project means this component as it is"},
    name=text(None, ""),
    shows=text(None, "what is in it and what differs from use to use"),
)
LOOK = dict(
    idea=text(None, "what the interface looks like: its surfaces, edges, shapes and lines. The screens are drawn one by one, and this text and the tables are what they have in common, so what is not said here differs from screen to screen"),
    colors=schema.DOCUMENT["colors"], numbers=schema.DOCUMENT["numbers"],
    textStyles=schema.table("{name: text style}", group(schema.TEXT_STYLE, ""), "as below", optional=True),
)
LAYOUT = dict(
    look=group(LOOK, "what all screens share"),
    languages=ref("languages", "list of 1 or more languages such as de or pt-BR", "translations the screens need besides the language the layout is written in; only when they are asked for", optional=True),
    parts=rows(PART, None, "what stands on more than one screen, or more than once on one, and is to be the same everywhere", optional=True, once="id"),
    screens=rows(SCREEN, None, "", once="id"),
)
NEEDS = {"text": ("says",), "picture": ("shows",), "figure": ("shows",), "slider": ("shows",), "progress": ("shows",), "list": ("each", "entries")}


# -------------------------------------------------------------------------------------------------------------- check
def _entries(value, spec, path, ctx):
    if not isinstance(value, list) or not value or not all(isinstance(one, str) for one in value):
        fail(path, "需要至少 1 段文字")


def _languages(value, spec, path, ctx):
    if not isinstance(value, list) or not value or not all(isinstance(one, str) and schema.LOCALE.fullmatch(one) for one in value):
        fail(path, "需要至少 1 种语言，例如 de 或 pt-BR")


def _later(value, spec, path, ctx):
    """Names of other places in the layout: checked when all of them are known."""
    if not isinstance(value, str):
        fail(path, "需要编号")
    ctx["names"].append((spec["type"], value, path))


def problems(layout: Any, project: dict[str, Any], only: dict[str, Any] | None = None) -> list[SpecError]:
    """Everything that is wrong with a layout. `project`: tables, components, artboards and languages that are there already. `only`:
    the one artboard that is to be filled, with the size it has."""
    found: list[SpecError] = []
    names: list[tuple[str, Any, str]] = []
    ctx = dict(null=False, found=found, names=names, doc=project, components={}, targets=[], node=None,
               refs=schema.REFS | dict(entries=_entries, languages=_languages, part=_later, screen=_later, element=_later))
    with noting(found):
        check_fields(layout, LAYOUT, "layout", ctx)
    if not found:
        _together(layout, project, only, names, found)
    return found


def _together(layout, project, only, names, found):
    def wrong(path, said):
        found.append(SpecError(path, said))

    for table in LOOKS:
        for name, value in layout["look"].get(table, {}).items():
            if project.get(table, {}).get(name, value) != value:
                wrong(f"layout.look.{table}.{name}", "工程里已经有这个名称，值不一样：用原来的值，或换一个名称")
    if not (layout["look"].get("textStyles") or project.get("textStyles")):
        wrong("layout.look.textStyles", "至少要有一种文字样式")
    if lacking := sorted(set(project.get("languages", ())) - set(layout.get("languages", ()))):
        wrong("layout.languages", f"工程里的文字有这些语言，新画板也要有：{', '.join(lacking)}")
    known = {"part": {row["id"] for row in (*layout.get("parts", ()), *project.get("components", ()))},
             "screen": {row["id"] for row in (*layout["screens"], *project.get("artboards", ()))}}
    for kind, value, path in names:
        if kind in known and value not in known[kind]:
            wrong(path, f"没有 {value}；可用 {', '.join(sorted(known[kind])) or '无'}")
    taken = {row["id"] for row in project.get("artboards", ()) if only is None or row["id"] != only["id"]}
    for i, screen in enumerate(layout["screens"]):
        if screen["id"] in taken:
            wrong(f"layout.screens[{i}].id", f"工程里已经有画板 {screen['id']}：换一个编号")
    if only is not None:
        frame = {name: value for name, value in only.items() if name in ("id", "width", "height")}
        if len(layout["screens"]) != 1 or any(layout["screens"][0][name] != value for name, value in frame.items()):
            wrong("layout.screens", f"只能有一个画板：{json.dumps(frame, ensure_ascii=False)}")
    for i, screen in enumerate(layout["screens"]):
        _screen(screen, f"layout.screens[{i}]", wrong)


def _screen(screen, path, wrong):
    seen: dict[str, dict] = {}
    for r, region in enumerate(screen["regions"]):
        for e, element in enumerate(region["elements"]):
            here = f"{path}.regions[{r}].elements[{e}]"
            role, one = element["role"], element.get("each", element["role"])
            if element["id"] in seen:
                wrong(f"{here}.id", f"{element['id']} 重复")
            seen[element["id"]] = element
            for need in NEEDS.get(role, ()):
                if need not in element:
                    wrong(here, f"{role} 要写 {need}")
            if role != "list" and {"each", "entries"} & set(element):
                wrong(here, "each 和 entries 只用于 list")
            if one == "button" and ("opens" in element) == ("does" in element):
                wrong(here, "button 要写 opens（打开哪个画板）或 does（会发生什么）其中一个")
            if "opens" in element and one != "button":
                wrong(f"{here}.opens", "只有 button 能打开画板")
            if role in ("button", "toggle") and not {"says", "shows"} & set(element):
                wrong(here, f"{role} 要写 says 或 shows")
    if not seen:
        wrong(f"{path}.regions", "画板上至少要有一个元素")
    if "focus" in screen and not usable(seen.get(screen["focus"], {})):
        wrong(f"{path}.focus", f"没有能操作的元素 {screen['focus']}")


def usable(element: dict[str, Any]) -> bool:
    return element.get("each", element.get("role")) in USABLE


def elements(screen: dict[str, Any]) -> list[dict[str, Any]]:
    return [element for region in screen["regions"] for element in region["elements"]]


def parts_of(screen: dict[str, Any]) -> list[str]:
    """Ids of the parts a screen is made from, each once."""
    return list(dict.fromkeys(element["part"] for element in elements(screen) if "part" in element))


def contract() -> str:
    return "\n".join([
        "A layout is one JSON object. Lengths are px of the screen. A field with ? may be left out; what that means stands beside it.",
        "layout: {", fields_in_words(LAYOUT, 1), "}",
        "text style: {", fields_in_words(schema.TEXT_STYLE, 1), "}",
        "text needs `says`; picture, figure, slider and progress need `shows`; button and toggle one of both; list needs `each` and `entries`. "
        "A button, also as the entry of a list, says `opens` or `does`."])


# -------------------------------------------------------------------------------------------------------------- the request
def _instruction(guidance, prompt, *, previous, change, labels, project, only, files, brief):
    job = {"request": prompt, "pictures": labels, "projectBrief": brief, "change": change, "currentLayout": previous, "project": project, "artboard": only, "files": files}
    title = "the language of the request" if prompt else current_locale()
    return "\n".join([
        f"Decide what the interface screens of a game hold. {designing.RULES}",
        designing.look(labels),
        guidance,
        "# Format",
        contract(),
        "# Answer",
        f'{{"title": short name for this work, "layout": the layout}}',
        f"A person reads and confirms this before it is drawn: write `title`, the names, `purpose` and `idea` in {title}.",
        "`project` is the interface document the screens go into: what it has already, and its artboards, some of which are among the pictures as PROJECT. `languages` are the translations its texts have; the new screens get the same. Colors, "
        "numbers, text styles and components can be used by the names they have there; a name that is there keeps its value, and whatever differs gets a name of its own." if project else "",
        "`artboard` is empty and waits for this work: the layout has this one screen, with the same id, width and height." if only else "",
        "`files` are pictures that can stand in the interface: those of the project, and those that were sent along, which are also among the pictures." if files else "",
        "`change` is what a person says about `currentLayout`. Pictures marked CURRENT, if there are any, show its screens as they are drawn and as the person sees them. Give the whole layout again. A screen that comes back the same is not drawn "
        "again, so copy what does not change exactly." if change else "",
        "" if prompt else "There is no request in words: lay out the interface that the pictures marked REFERENCE show.",
        *designing.task(job),
    ])


def _answer(raw, project, only):
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        return None, [SpecError("answer", f"需要且只能有 {', '.join(sorted(FIELDS))}")]
    wrong: list[SpecError] = []
    with noting(wrong):
        check(raw["title"], text(None, ""), "title", {"null": False})
    return raw, [*wrong, *problems(raw["layout"], project, only)]


def plan(store, prompt: str, *, previous: dict | None = None, change: str = "", project: dict[str, Any] | None = None, only: dict[str, Any] | None = None,
         files: dict[str, Any] | None = None, pictures=(), invoke=None, on_call=None) -> dict[str, Any]:
    """`project`: {colors, numbers, textStyles, fonts, languages, components, artboards} of the document the screens go into, the last two as
    rows with id and name. `only`: the empty artboard to fill. `files`: pictures that can be used, id to what is known of them."""
    prompt = input_checks.validate_prompt(prompt) if prompt or not pictures else ""
    if previous is not None and not change.strip():
        raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
    guidance, trace = designing.chapter(GUIDE, store)
    seen = designing.shown(pictures)
    question = _instruction(guidance, prompt, previous=previous, change=change, labels=seen.labels, project=project, only=only, files=files,
                            brief=designing.brief(store))
    result, calls = designing.ask(store, question, lambda raw: _answer(raw, project or {}, only), files=seen.files, invoke=invoke, on_call=on_call)
    return {**designing.told(store, trace, calls), "name": input_checks.sanitize_name(result["title"], "Interface"), "layout": result["layout"]}
