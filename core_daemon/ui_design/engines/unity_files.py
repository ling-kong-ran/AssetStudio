"""UXML and USS of Unity as text. The makers in unity_nodes.py put `Element`s into each other. An instance of a component is
written as a template with only what is different in it: attributes as overrides, styles as rules below its own class."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator, Mapping
from xml.sax.saxutils import quoteattr

EDGES = ("top", "right", "bottom", "left")
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")
PSEUDO = {"selected": ":checked", "hover": ":hover", "focused": ":focus", "pressed": ":active", "disabled": ":disabled"}
Style = dict[str, str]


@dataclass(eq=False)
class Element:
    type: str
    part: str  # its class is that of the file with this behind it
    name: str = ""
    attrs: Style = field(default_factory=dict)
    shared: tuple[str, ...] = ()  # classes from other style sheets
    marks: tuple[str, ...] = ()  # classes that tell a StudioGrid or StudioStack around it about its place
    place: Style = field(default_factory=dict)  # USS about its place in its parent
    limits: Style = field(default_factory=dict)  # USS that the container of an instance needs besides, where it fills
    fit: Style = field(default_factory=dict)  # USS with which the instance fills that container
    shift: tuple[float, float] = (0, 0)  # how far it is moved from its place
    style: dict[str, Style] = field(default_factory=dict)  # by selectors of what Unity makes inside of it, "" for itself
    looks: list[tuple[str, list[tuple[Element, str, Style]]]] = field(default_factory=list)  # of a control: (state, what changes), in order
    children: list[Element] = field(default_factory=list)
    id: str | None = None  # of the node of the document it stands for
    of: str | None = None  # component it is an instance of

    def put(self, style: Style, inner: str = "") -> None:
        self.style.setdefault(inner, {}).update(style)

    def walk(self) -> Iterator[Element]:
        yield self
        for child in self.children:
            yield from child.walk()


class Moved(str):
    """A `translate` from where the element is, wherever that may be."""

    def __new__(cls, x: float, y: float):
        self = super().__new__(cls, f"{px(x)} {px(y)}")
        self.way = (x, y)
        return self


def number(value: float) -> str:
    return "0" if abs(value) < 5e-7 else f"{value:.6g}"


def px(value: float) -> str:
    text = number(value)
    return text if text == "0" else text + "px"


def color(value: str) -> str:
    if value[7:] == "FF":
        return value[:7]
    red, green, blue, alpha = (int(value[i:i + 2], 16) for i in (1, 3, 5, 7))
    return f"rgba({red}, {green}, {blue}, {alpha / 255:.4g})"


def edges(pattern: str, values) -> Style:
    """`values`: left, top, right, bottom, as the document has them."""
    left, top, right, bottom = map(px, values)
    return {pattern.replace("*", edge): value for edge, value in zip(EDGES, (top, right, bottom, left))}


# What the classes of Studio.uss say, where that is not what Unity takes by itself.
_BY_CLASS = {"flex-shrink": "0", "white-space": "pre", "-unity-text-align": "upper-left"}
_ATTRS = {"text": "", "text-key": "", "upper": "false", "max-lines": "0", "shrink": "false", "value": "false", "group": "", "enabled": "true", "step": "0", "inverted": "false",
          "placeholder-text": "", "max-length": "-1", "column-gap": "0", "row-gap": "0", "justify": "Start", "align": "Start"}


# -------------------------------------------------------------------------------------------------------------- USS
_SHORT = {**{one: [f"{one}-{edge}" for edge in EDGES] for one in ("padding", "margin")}, **{f"border-{one}": [f"border-{edge}-{one}" for edge in EDGES] for one in ("width", "color")},
          "border-radius": [f"border-{corner}-radius" for corner in CORNERS]}
_SHORT_OF = {name: short for short, names in _SHORT.items() for name in names}


def _shortened(style: Style) -> Style:
    """Four sides that are all said become one property."""
    out: Style = {}
    for name, value in style.items():
        names = _SHORT.get(_SHORT_OF.get(name))
        if not names or not all(one in style for one in names):
            out[name] = value
            continue
        values = [style[one] for one in names]
        same = len(set(values)) == 1
        out |= {_SHORT_OF[name]: " ".join(values[:1] if same else values)} if same or "color" not in name else {name: value}
    return out


def sheet(rules: Mapping[str, Style]) -> str:
    return "\n".join(selector + " {\n" + "".join(f"    {name}: {value};\n" for name, value in _shortened(style).items()) + "}\n" for selector, style in rules.items())


# -------------------------------------------------------------------------------------------------------------- UXML
@dataclass
class Component:
    """One that has been written."""
    path: str
    root: Element
    leads: dict[Element, list[str]]  # the classes that lead to an element from above the instance
    templates: set[Element]  # instances in it, and itself


class Writer:
    """Writes one screen or component into `lines` and `rules`. `known`: the components before it, by id. `common`: the rules
    of the classes in `Element.shared` that may be other ones in an instance."""

    def __init__(self, block: str, root: Element, known: Mapping[str, Component], common: Mapping[str, Style], *, component: bool):
        self.block, self.known, self.common = block, known, common
        self.rules: dict[str, Style] = {}  # by selector
        self.leads: dict[Element, list[str]] = {}
        self.templates: set[Element] = {root} if component else set()
        self.used: dict[str, Component] = {}
        self.apart: list[Element] = []  # instances too different from their component to be a template
        self._classes: dict[str, str] = {}  # and the names they would have had
        self.lines = self._element(root, 1, itself=component)
        self._share_classes()

    def _element(self, element: Element, depth: int, itself: bool = False) -> list[str]:
        if element.of and not itself:
            if lines := self._instance(element, depth):
                return lines
            self.apart.append(element)
        name = self._class(element)
        self.leads[element] = [name]
        for inner, style in self._styles(element, self.templates).items():
            self._rule("." + name + inner, style)
        inside = [line for child in element.children for line in self._element(child, depth + 1)]
        for state, inner, target, style in _looks(element):
            self._rule(self._state(element, state, target) + inner, _said(target, style, self.templates))
        return _tag(element.type, {"name": element.name, "class": " ".join((*element.shared, *(() if itself else element.marks), f"\0{name}\0")), **element.attrs}, inside, depth)

    def _rule(self, selector: str, style: Style) -> None:
        if style:
            self.rules.setdefault(selector, {}).update(style)

    def _class(self, element: Element) -> str:
        wanted = "__".join(filter(None, (self.block, _COUNT.sub("", element.part) or element.part)))
        name = _unused(wanted, self._classes)
        self._classes[name] = wanted
        return name

    def _share_classes(self) -> None:
        """Elements of the same part about which the same is said get the same class."""
        said: dict[str, list[tuple]] = {name: [] for name in self._classes}
        for selector, style in self.rules.items():
            for name in said.keys() & set(_CLASS.findall(selector)):
                said[name].append((_CLASS.sub(lambda one: ".*" if one[1] == name else "." + self._classes.get(one[1], one[1]), selector), *style.items()))
        shared: dict[tuple, str] = {}
        for name, wanted in self._classes.items():
            shared.setdefault((wanted, *said[name]), _unused(wanted, shared.values()))
        new = {name: shared[wanted, *said[name]] for name, wanted in self._classes.items()}
        self.rules = {_CLASS.sub(lambda one: "." + new.get(one[1], one[1]), selector): style for selector, style in self.rules.items()}
        self.leads = {element: [new.get(name, name) for name in names] for element, names in self.leads.items()}
        self.lines = [re.sub("\0(.*?)\0", lambda one: new[one[1]], line) for line in self.lines]

    @staticmethod
    def _styles(element: Element, templates: set[Element]) -> dict[str, Style]:
        """What is said about an element itself. The place of an instance is said about the container that Unity puts around it."""
        around = element.fit if element in templates else _placed(element)
        return {"": {**around, **element.style.get("", {})}, **{inner: style for inner, style in element.style.items() if inner}}

    def _state(self, control: Element, state: str, target: Element) -> str:
        above, below = self.leads[control], self.leads[target]
        inside = below[len(above) - 1:] if target is not control else []
        return " ".join([*("." + one for one in above[:-1]), f".{above[-1]}{PSEUDO[state]}", *("." + one for one in inside)])

    # -------------------------------------------------------------------------------------------------- instances
    def _instance(self, element: Element, depth: int) -> list[str] | None:
        """None when it is different in more than a template lets it be."""
        part = self.known[element.of]
        if not _alike(element, part.root):
            return None
        twins = dict(zip(element.walk(), part.root.walk()))
        attrs = _overrides(twins)
        mine = {one for one, twin in twins.items() if twin in part.templates}
        rest = [(twin, inner, style) for one, twin in twins.items() for inner, style in self._different(one, twin, mine, part) if style]
        looks = _different_looks(twins, rest, mine, part.templates)
        if attrs is None or looks is None:
            return None
        outer = self._class(element)
        self._rule("." + outer, {**_placed(element), **element.limits})
        self.leads |= {one: [outer, *part.leads[twin]] for one, twin in twins.items()}
        self.templates |= mine
        self.used[element.of] = part
        for twin, inner, style in rest:
            around = inner is None
            self._rule(" ".join("." + one for one in [outer, *part.leads[twin]][:-1 if around else None]) + (inner or ""), style)
        for control, state, inner, target, style in looks:
            self._rule(self._state(control, state, target) + inner, style)
        inside = ["    " * (depth + 1) + f"<AttributeOverrides element-name={quoteattr(name)}{_words(changes)} />" for name, changes in attrs.items()]
        return _tag("ui:Instance", {"template": element.of, "name": element.name, "class": " ".join((*element.marks, f"\0{outer}\0"))}, inside, depth)

    def _different(self, one: Element, twin: Element, templates: set[Element], part: Component) -> Iterator[tuple[str | None, Style]]:
        """Styles that are not those of the component, by selectors of inner parts; None for the container of an instance in it."""
        before, after = self._styles(twin, part.templates), self._styles(one, templates)
        if one.shared != twin.shared:  # its classes cannot be changed, so what they say stands in its own rule
            before[""], after[""] = ({**{name: value for shared in some.shared for name, value in self.common.get(shared, {}).items()}, **styles[""]}
                                     for some, styles in ((twin, before), (one, after)))
        if twin in part.templates and twin is not part.root:
            yield None, _changed({**_placed(twin), **twin.limits}, {**_placed(one), **one.limits})
        for inner in dict.fromkeys((*before, *after)):
            yield inner, _changed(before.get(inner, {}), after.get(inner, {}))


_CLASS = re.compile(r"\.([^\W\d][\w-]*)")
_COUNT = re.compile(r"[-_]?\d+(?=[-_]|$)")  # a class is for all that look the same, not for the third


def _unused(wanted: str, taken) -> str:
    return next(one for one in (wanted, *(f"{wanted}-{i}" for i in range(2, len(taken) + 3))) if one not in taken)


def _placed(element: Element) -> Style:
    return {**element.place, **({"translate": Moved(*element.shift)} if any(element.shift) else {})}


def _said(element: Element, style: Style, templates: set[Element]) -> Style:
    """With the way that an element has been moved to its place already."""
    if element in templates or not isinstance(way := style.get("translate"), Moved):
        return style
    return {**style, "translate": Moved(way.way[0] + element.shift[0], way.way[1] + element.shift[1])}


def _changed(before: Style, after: Style) -> Style:
    return {name: after.get(name, _BY_CLASS.get(name, "initial")) for name in dict.fromkeys((*after, *before)) if after.get(name) != before.get(name)}


def _alike(one: Element, other: Element, inside: bool = False) -> bool:
    """Whether they are made of the same elements. The name of an instance is that of its container."""
    return (one.type == other.type and len(one.children) == len(other.children) and (not inside or (one.name, one.of, one.marks) == (other.name, other.of, other.marks))
            and all(_alike(a, b, True) for a, b in zip(one.children, other.children)))


def _overrides(twins: Mapping[Element, Element]) -> dict[str, Style] | None:
    """Attributes that are different, by the name of the element. Unity gives them to every element of that name."""
    out: dict[str, Style] = {}
    for one, twin in twins.items():
        changes = {key for key in {**one.attrs, **twin.attrs} if _attr(one, key) != _attr(twin, key)}
        if any(_attr(one, key) is None for key in changes) or changes and not twin.name:
            return None
        for key in one.attrs | twin.attrs:
            if key in changes:
                out.setdefault(twin.name, {})[key] = _attr(one, key)
    clash = any(_attr(one, key) != value for one, twin in twins.items() for key, value in out.get(twin.name, {}).items())
    return None if clash else out


def _attr(element: Element, key: str) -> str | None:
    return element.attrs.get(key, _ATTRS.get(key))


def _looks(control: Element) -> Iterator[tuple[str, str, Element, Style]]:
    for state, changes in control.looks:
        for target, inner, style in changes:
            yield state, inner, target, style


def _different_looks(twins, rest, templates, their_templates) -> list[tuple[Element, str, str, Element, Style]] | None:
    """The rules of the states for every property that is different in the instance, in some state or in none. All states of
    such a property are said again, because what is said for the instance goes before the component. None when a state of the
    component changes something that it leaves alone in the instance: there is no word for that."""
    changed = {(twin, inner, name) for twin, inner, style in rest if inner is not None for name in style}
    out = []
    for control, twin in twins.items():
        def rows(of, some, key):
            found: dict[tuple, list[tuple[str, str]]] = {}
            for state, inner, target, style in _looks(of):
                for name, value in _said(target, style, some).items():
                    found.setdefault((key(target), inner, name), []).append((state, value))
            return found

        mine, theirs = rows(control, templates, twins.get), rows(twin, their_templates, lambda one: one)
        if any({state for state, _ in said} - {state for state, _ in mine.get(slot, ())} for slot, said in theirs.items()):
            return None
        again = {slot for slot, said in mine.items() if said != theirs.get(slot) or slot in changed}
        for state, inner, target, style in _looks(control):
            if kept := {name: value for name, value in _said(target, style, templates).items() if (twins[target], inner, name) in again}:
                out.append((control, state, inner, target, kept))
    return out


def document(writer: Writer, sheets: list[str], reach) -> str:
    """The UXML of what was written. `reach` tells how to write the path of a component."""
    head = [f"    <ui:Template name={quoteattr(name)} src={quoteattr(reach(part.path))} />" for name, part in writer.used.items()]
    head += [f"    <Style src={quoteattr(one)} />" for one in sheets]
    return "\n".join(['<ui:UXML xmlns:ui="UnityEngine.UIElements" xmlns:studio="AssetStudio.Ui">', *head, *writer.lines, "</ui:UXML>", ""])


def _tag(kind: str, attrs: Style, inside: list[str], depth: int) -> list[str]:
    room, words = "    " * depth, _words({key: value for key, value in attrs.items() if value or key not in ("name", "class")})
    return [f"{room}<{kind}{words}>", *inside, f"{room}</{kind}>"] if inside else [f"{room}<{kind}{words} />"]


def _words(attrs: Style) -> str:
    return "".join(f" {key}={quoteattr(value, {chr(10): '&#10;', chr(9): '&#9;'})}" for key, value in attrs.items())
