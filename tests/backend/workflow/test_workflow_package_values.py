"""Types and values of a workflow package: what the reader says beforehand and what a run finds have to be the same."""

from __future__ import annotations

import itertools
import json
import random

import pytest

import workflow_package_fixture as fx
from core_daemon.workflow.package import types as t, values as v

F = lambda path: {"from": path}


def read_type(raw, named=None):
    faults = t.Faults()
    types = t.Types(faults)
    types.name(named or {}, "types")
    found = types.read(raw, "x")
    faults.stop()
    return found


# ---------------------------------------------------------------- types

SHAPES = [
    {"type": "string"}, {"type": "string", "minLength": 1}, {"type": "string", "enum": ["a", "b"]}, {"type": "string", "enum": ["a", "b", "c"]},
    {"type": ["string", "null"]}, {"type": "string", "format": "color"}, {"type": "string", "format": "picture"}, {"type": "string", "format": "file"},
    {"type": ["string", "null"], "format": "picture"}, {"type": "string", "format": "model-asset"}, {"type": "integer"}, {"type": "integer", "minimum": 0, "maximum": 3},
    {"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 3}, {"type": "array", "items": {"type": "string"}, "minItems": 1},
    {"type": "integer", "enum": [1, 2]}, {"type": "number"}, {"type": "number", "minimum": 0}, {"type": "boolean"},
    {"type": "array", "items": {"type": "string"}}, {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
    {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 3}}, {"type": "object", "properties": {"a": {"type": "string"}}},
    {"type": "object", "properties": {"a": {"type": "string", "enum": ["a"]}}}, {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "number"}}},
    {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "picture": {"type": "string", "format": "picture"}}}, "unique": "id"},
    {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "picture": {"type": "string", "format": "picture"}}}},
]
VALUES = [
    None, "", "a", "b", "c", "long enough", "#102030", 0, 1, 2, 3, 4, -1, 0.5, 1.0, True, False, [], ["a"], ["a", "b"], ["a", "b", "c"], [1], [1, 9], {}, {"a": "a"}, {"a": "b"},
    {"a": "a", "b": 1}, {"a": "a", "b": 0.5}, {"type": "picture", "path": "/x"}, {"type": "file", "path": "/x"}, {"type": "sound", "path": "/x"}, {"type": "picture"},
    [{"id": "a", "picture": {"type": "picture", "path": "/x"}}], [{"id": "a", "picture": {"type": "picture", "path": "/x"}}] * 2, float("nan"),
]


def test_what_fits_beforehand_is_of_the_type_later():
    """Of every type for every other one. Only the length of a text is left to the run."""
    of = {json.dumps(shape): [value for value in VALUES if t.mismatch(value, read_type(shape)) is None] for shape in SHAPES}
    wrong, fitting, joined = [], 0, 0
    for have, want in itertools.product(SHAPES, SHAPES):
        kind, wanted = read_type(have), read_type(want)
        later = []
        if t.misfit(kind, wanted) is None:
            later.append(wanted.but(least=None) if wanted.kind == "string" else wanted)
            fitting += 1
        if (both := t.merged([kind, wanted])) is not None:
            later.append(both)
            joined += 1
        wrong += [(have, want, value) for one in later for value in of[json.dumps(have)] if t.mismatch(value, one)]
    assert wrong == [] and fitting > len(SHAPES) and joined > len(SHAPES)


def test_a_type_is_read_and_written_the_same():
    for raw in SHAPES:
        assert t.written(read_type(raw)) == raw
        assert t.written(read_type({"type": "one"}, {"one": raw})) == raw


def test_json_schema_for_a_model_says_what_is_required():
    found = t.schema(read_type({"type": "array", "unique": "id", "maxItems": 3, "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "ink": {"type": ["string", "null"], "format": "color"}, "size": {"type": ["string", "null"], "enum": ["s", "l"]}}}}))
    assert found == {"type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["id", "ink", "size"], "additionalProperties": False, "properties": {
            "id": {"type": "string"}, "ink": {"type": ["string", "null"], "pattern": "^#[0-9a-fA-F]{6}$"}, "size": {"type": ["string", "null"], "enum": ["s", "l", None]}}}}


def test_how_many_values_a_type_has():
    for raw, count in (
            ({"type": "boolean"}, 2), ({"type": ["boolean", "null"]}, 3), ({"type": "string", "enum": ["a", "b", "c"]}, 3), ({"type": "integer", "minimum": 1, "maximum": 6}, 6),
            ({"type": "string"}, 10_000), ({"type": "number", "minimum": 0, "maximum": 1}, 10_000), ({"type": "integer", "minimum": 1}, 10_000),
            ({"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "string", "enum": ["a", "b", "c"]}}, 12),
            ({"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "string", "enum": ["a", "b", "c"]}}}, 6),
            ({"type": "array", "items": {"type": "object", "properties": {}}, "maxItems": 4}, 5)):
        assert t.ways(read_type(raw), 10_000) == count, raw


# ---------------------------------------------------------------- values

WORDS = {
    "input": ({"type": "object", "properties": {
        "name": {"type": "string"}, "kind": {"type": "string", "enum": ["a", "b"]}, "count": {"type": "integer", "minimum": 0, "maximum": 3}, "wide": {"type": "boolean"},
        "more": {"type": ["object", "null"], "properties": {"note": {"type": "string"}, "picture": {"type": "string", "format": "picture"}}},
        "left": {"type": "array", "unique": "key", "maxItems": 3, "items": {"type": "object", "properties": {"key": {"type": "string"}, "note": {"type": "string"}}}},
        "right": {"type": "array", "unique": "key", "maxItems": 3, "items": {"type": "object", "properties": {"key": {"type": "string"}, "note": {"type": "string"}}}}}}),
}
FORMS = [
    F("input.name"), F("input.more.note"), F("input.left.*.key"), F("input.more"), ["x", F("input.name")], {"a": F("input.count"), "b": [1, 2]},
    {"cases": [{"when": {"value": F("input.more"), "given": True}, "use": F("input.more.note")}, {"use": "none"}]},
    {"cases": [{"when": {"value": F("input.count"), "atLeast": 2}, "use": F("input.count")}, {"when": {"value": F("input.wide"), "is": True}, "use": 7}, {"use": 0.5}]},
    {"cases": [{"when": {"any": [{"value": F("input.kind"), "in": ["a"]}, {"not": {"value": F("input.left"), "given": True}}]}, "use": []}, {"use": F("input.left")}]},
    {"cases": [{"when": {"all": [{"value": F("input.more"), "given": True}, {"value": F("input.more.note"), "given": True}]}, "use": [F("input.more.picture")]}, {"use": []}]},
    {"join": [F("input.left"), F("input.right")], "by": "key"}, {"join": [F("input.left"), [{"key": "k9", "note": "own"}]], "by": "key"},
    {"join": [F("input.left"), F("input.right")], "by": None}, {"join": [["x"], F("input.left.*.key"), []], "by": None},
    {"fill": "prompts/a.md", "values": {"name": F("input.name"), "count": F("input.count"), "more": F("input.more.note")}},
]


def form(raw):
    faults = t.Faults()
    return v.Forms(faults).value(raw, "x"), faults


def known(faults=None, **more):
    kind = read_type(WORDS["input"])
    return v.Known({"input": lambda: kind}, frozenset(), faults, **more)


def draw(kind, dice):
    """A value of this type."""
    if kind.null and dice.random() < 0.4:
        return None
    if kind.enum:
        return dice.choice(kind.enum)
    if kind.kind == "object":
        return {name: draw(one, dice) for name, one in kind.properties.items()}
    if kind.kind == "array":
        found = [draw(kind.items, dice) for _ in range(dice.randint(0, 3))]
        return list({one["key"]: one for one in found}.values()) if kind.unique else found
    if kind.kind == "integer":
        return dice.randint(int(kind.least), int(kind.most))
    if kind.kind == "boolean":
        return dice.random() < 0.5
    return {"type": kind.format, "path": f"/p{dice.randint(1, 9)}"} if kind.format else dice.choice(["", "k1", "k2", "k3"])


def test_every_value_is_of_the_type_that_was_foreseen():
    dice, kind = random.Random(1), read_type(WORDS["input"])
    given = [v.Now({"input": draw(kind, dice)}, lambda path: "{{name}} {{count}} {{more}}", lambda texts: texts["en"]) for _ in range(300)]
    for raw in FORMS:
        node, faults = form(raw)
        foreseen = node.type(known(faults))
        faults.stop()
        assert [found for now in given if t.mismatch(found := node.value(now), foreseen)] == [], raw


CONDITIONS = [
    {"value": F("input.kind"), "is": "a"}, {"value": F("input.count"), "atMost": 1}, {"value": F("input.more"), "given": False}, {"value": F("input.name"), "given": True},
    {"not": {"any": [{"value": F("input.wide"), "is": True}, {"value": F("input.count"), "in": [0, 3]}]}},
    {"all": [{"value": F("input.left"), "given": True}, {"any": [{"value": F("input.kind"), "is": "b"}, {"value": F("input.count"), "atLeast": 2}]}]},
]


def test_what_a_condition_teaches_is_true():
    """For every input: what is known after the condition came out so fits the input, and asking again is certain."""
    dice, kind = random.Random(2), read_type(WORDS["input"])
    inputs = [draw(kind, dice) for _ in range(200)]
    for raw in CONDITIONS:
        condition, seen = v.Forms(t.Faults()).condition(raw, "x"), set()
        assert condition.decide(known()) is None, raw
        for given in inputs:
            truth = condition.holds(v.Now({"input": given}, str, str))
            seen.add(truth)
            inside = known().assuming(condition, truth)
            for path, one in inside.narrowed.items():
                assert t.mismatch(given[path.partition(".")[2]], one) is None, (raw, path, given)
            assert condition.decide(inside) in (truth, None), (raw, given)
        assert seen == {True, False}, raw


def test_given_makes_a_field_certain_in_its_case_and_to_its_right():
    def refused(when, use):
        node, faults = form({"cases": [{"when": when, "use": use}, {"use": "none"}]})
        v.fit(node, t.TEXT, known(faults))
        return [str(fault) for fault in faults.found]

    more = {"value": F("input.more"), "given": True}
    assert refused(more, F("input.more.note")) == []
    assert refused({"all": [more, {"value": F("input.more.note"), "is": "x"}]}, F("input.more.note")) == []
    assert refused({"value": F("input.wide"), "is": True}, F("input.more.note")) == [
        "x.cases[0].use: takes a text, this may be missing; ask with \"given\" first"]
    assert refused({"any": [more, {"value": F("input.wide"), "is": True}]}, F("input.more.note")) != []
    # The other way round it holds in the case after it.
    node, faults = form({"cases": [{"when": {"value": F("input.more"), "given": False}, "use": "none"}, {"use": F("input.more.note")}]})
    v.fit(node, t.TEXT, known(faults))
    assert not faults.found


def test_entries_that_are_told_apart_by_a_field_need_one_each():
    want = read_type({"type": "array", "unique": "key", "items": {"type": "object", "properties": {"key": {"type": "string"}}}})
    for keys, good in ((["a", "b"], True), (["a", "a"], False), (["a", F("input.name")], False)):
        node, faults = form([{"key": key} for key in keys])
        v.fit(node, want, known(faults))
        assert [str(fault) for fault in faults.found] == ([] if good else ["x: every entry needs a 'key' of its own, written here as a text"])


def test_a_text_is_filled_once():
    assert v.filled("{{a}} {{b}} {{c}} {{a}}", {"a": "{{b}}", "b": None, "c": {"x": [1, "ü"]}}) == '{{b}}  {"x": [1, "ü"]} {{b}}'


def test_joined_lists_keep_what_both_say():
    node, _ = form({"join": [F("input.left"), F("input.right")], "by": "key"})
    now = v.Now({"input": {"left": [{"key": "a", "note": "larger"}, {"key": "b", "note": ""}], "right": [{"key": "b", "note": "darker"}, {"key": "a", "note": "redder"}]}}, str, str)
    assert node.value(now) == [{"key": "a", "note": "larger\nredder"}, {"key": "b", "note": "darker"}]


def test_lists_without_a_key_stand_one_after_the_other():
    node, faults = form({"join": [["x"], F("input.left.*.key"), F("input.right.*.key")], "by": None})
    now = v.Now({"input": {"left": [{"key": "a"}, {"key": "b"}], "right": [{"key": "a"}]}}, str, str)
    assert node.value(now) == ["x", "a", "b", "a"]
    kind = node.type(known(faults))
    assert (kind.kind, kind.items.kind, kind.least, kind.most) == ("array", "string", 1, 7) and not faults.found
    for wrong, said in ((F("input.name"), "must be a list"), ([1], "of one type")):
        node, faults = form({"join": [["x"], wrong], "by": None})
        node.type(known(faults))
        assert said in str(faults.found)


def test_a_step_that_has_not_run_is_never_read_as_nothing():
    now = v.Now({"input": {}}, str, str)
    with pytest.raises(LookupError, match="'plan' has not run"):
        v.Reference("x", ("plan", "name")).value(now)
    assert v.Test(v.Reference("x", ("plan", "name")), "given", False).holds(now)


def test_words_a_kind_names_stay_apart_from_the_forms():
    """`file` is a field of what `save_asset` takes, and may be the name of a file for a script."""
    doc, files = fx.sample()
    settings = fx.step(doc, "frame")["settings"]
    settings["files"], settings["values"] = {"file": F("paint.picture")}, {"from": F("input.ink"), "cases": F("paint.warning")}
    package = fx.reader.read(fx.packed(doc, files), product=fx.PRODUCT)
    for graph, step, setting in (("page", "frame", "files"), ("main", "keep", "input")):
        node = package.graphs[graph].steps[step].written.nodes[setting]
        assert isinstance(node, v.Fields) and "file" in node.fields, step
    fx.step(doc, "look")["settings"]["auto"]["picked"] = {"file": "x", "fill": "y"}
    with pytest.raises(t.Refused, match="has a meaning of its own"):
        fx.reader.read(fx.packed(doc, files), product=fx.PRODUCT)
