"""Which of two versions is nearer, with a model whose answers are given."""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from core_daemon import designing
from core_daemon.vfx import judge

SHADES = {"REFERENCE": 60, 0: 120, 1: 180}  # of the pictures of the reference and of the two versions


def png(shade):
    data = io.BytesIO()
    Image.new("RGB", (80, 45), (shade,) * 3).save(data, "PNG")
    return data.getvalue()


def film(of, *, label="", seconds=(0.0, 0.5, 1.0)):
    return [designing.Picture(f"{label}at {at:g} s", png(SHADES[of]), "film") for at in seconds]


def shade_of(data):
    counts = Image.open(io.BytesIO(data)).convert("L").histogram()
    return max(SHADES.values(), key=counts.__getitem__)


class Model:
    """Answers with `says(first, second)`, which gets the versions that ONE and TWO are."""

    def __init__(self, says):
        self.says, self.questions, self.files, self.options = says, [], [], []
        self.both = threading.Barrier(2, timeout=10)  # broken unless the two questions are asked at the same time

    def ask(self, ctx, question, check, *, files, **options):
        self.both.wait()
        self.questions.append(question)
        self.files.append(files)
        self.options.append(options)
        labels = json.loads(question.rpartition("\n")[2])["pictures"]
        first = lambda label: label if isinstance(label, str) else label[0]
        shades = [next(shade_of(files[name]) for name, label in labels.items() if first(label).startswith(side)) for side in judge.NAMES]
        return SimpleNamespace(value=check(self.says(*({120: 0, 180: 1}[shade] for shade in shades))))


def says(nearer, **more):
    aspects = {name: {"seen": f"{name} seen", "nearer": nearer} for name in judge.ORDER}
    return {"compared": aspects, "nearer": nearer, "why": f"because {nearer}", **more}


@pytest.fixture
def ctx():
    """Keeps every answer, as a run does."""
    answers = {}

    def kept(key, action):
        if key not in answers:
            answers[key] = action()
        return answers[key]

    return SimpleNamespace(answers=answers, kept=kept)


def decided(monkeypatch, ctx, model, *, reference=True, request="", turned=False, versions=None):
    monkeypatch.setattr(judge, "ai", model)
    return judge.nearer(ctx, versions or [film(0), film(1)], reference=film("REFERENCE", label="REFERENCE ") if reference else [], request=request, turned=turned)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("best", [0, 1])
def test_the_version_that_both_orders_name_wins_whichever_is_shown_first(monkeypatch, ctx, best, turned):
    model = Model(lambda one, two: says("one" if one == best else "two", worse="the other is warmer"))
    out = decided(monkeypatch, ctx, model, turned=turned)
    assert out["nearer"] == best and out["answers"] == [best, best] and out["worse"] == "the other is warmer"
    # The words are those of the answer in the order that was asked for.
    assert out["why"] == ("because one" if best == int(turned) else "because two")
    assert out["compared"] == {name: {"nearer": best, "seen": f"{name} seen"} for name in judge.ORDER}


@pytest.mark.parametrize("answer, answers", [
    (lambda one, two: says("one"), [0, 1]), (lambda one, two: says("two"), [1, 0]),  # whoever is shown first, or last, wins
    (lambda one, two: says("same"), [None, None]), (lambda one, two: says("same") if one else says("one"), [0, None])])
def test_what_the_two_orders_do_not_agree_on_is_undecided(monkeypatch, ctx, answer, answers):
    out = decided(monkeypatch, ctx, Model(answer))
    assert out["nearer"] is None and out["answers"] == answers


def test_the_two_questions_are_the_same_with_the_versions_exchanged(monkeypatch, ctx):
    model = Model(lambda one, two: says("one" if one else "two"))
    decided(monkeypatch, ctx, model, request="a blue one")
    assert model.questions[0] == model.questions[1] and all(options == {"review": True} for options in model.options)
    task = json.loads(model.questions[0].rpartition("\n")[2])
    sides = {side: next(name for name, label in task["pictures"].items() if label[0].startswith(side)) for side in ("REFERENCE", "ONE", "TWO")}
    assert task["request"] == "a blue one" and task["pictures"][sides["ONE"]] == ["ONE at 0 s", "ONE at 0.5 s", "ONE at 1 s"]
    shown = sorted([shade_of(files[sides[side]]) for side in ("REFERENCE", "ONE", "TWO")] for files in model.files)
    assert shown == [[60, 120, 180], [60, 180, 120]]


def test_every_picture_is_as_large_as_it_was_given(monkeypatch, ctx):
    """One alone is not put among others, and not made smaller."""
    model = Model(lambda one, two: says("same"))
    decided(monkeypatch, ctx, model, versions=[film(0, seconds=(0.5,)), film(1, seconds=(0.5,))])
    single = [files[name] for files, question in zip(model.files, model.questions)
              for name, label in json.loads(question.rpartition("\n")[2])["pictures"].items() if isinstance(label, str)]
    assert sorted(single) == sorted([png(120), png(180)] * 2)


def test_without_a_reference_the_request_decides(monkeypatch, ctx):
    with_one, without = Model(lambda one, two: says("same")), Model(lambda one, two: says("same"))
    decided(monkeypatch, ctx, with_one, request="a blue one")
    decided(monkeypatch, ctx, without, request="a blue one", reference=False)
    assert "is nearer to the pictures marked REFERENCE" in with_one.questions[0] and "the request wins" in with_one.questions[0]
    assert "does better what the request asks for" in without.questions[0] and "REFERENCE" not in without.questions[0]


def test_a_question_that_gets_no_answer_is_an_error_and_the_other_answer_is_kept(monkeypatch, ctx):
    def one_fails(one, two):
        if one:
            raise RuntimeError("nobody answers")
        return says("one")

    with pytest.raises(RuntimeError, match="nobody answers"):
        decided(monkeypatch, ctx, Model(one_fails))
    assert len(ctx.answers) == 1
    again = Model(lambda one, two: says("two"))
    again.both = threading.Barrier(1)
    assert decided(monkeypatch, ctx, again)["nearer"] == 0 and len(again.questions) == 1


def test_of_two_versions_that_look_alike_both_questions_are_asked(monkeypatch, ctx):
    """An answer to the one does not stand in for the other, which may have failed."""
    asked = []

    def ask(_ctx, question, check, **_options):
        asked.append(question)
        if len(asked) == 1:
            raise RuntimeError("nobody answers")
        return SimpleNamespace(value=check(says("same")))

    alike = SimpleNamespace(ask=ask)
    with pytest.raises(RuntimeError):
        decided(monkeypatch, ctx, alike, versions=[film(0), film(0)])
    assert len(asked) == 2 and len(ctx.answers) == 1
    assert decided(monkeypatch, ctx, alike, versions=[film(0), film(0)])["nearer"] is None and len(asked) == 3


@pytest.mark.parametrize("wrong", [
    {**says("one"), "nearer": "ONE"}, {**says("one"), "nearer": None}, {key: value for key, value in says("one").items() if key != "why"},
    {**says("one"), "why": ""}, {**says("one"), "compared": {}}, {**says("one"), "score": 3}, "one", None])
def test_an_answer_that_is_not_what_was_asked_for_goes_back(wrong):
    with pytest.raises(ValueError):
        judge._checked(wrong)
    assert judge._checked(says("one"))["nearer"] == "one" and judge._checked(says("two", worse="its colour"))["worse"] == "its colour"


def test_what_counts_most_is_asked_first():
    assert list(judge.ORDER) == ["parts", "timing", "lightAndDark", "material", "colour", "surroundings"]
    question = judge._question("x", {"picture-1.png": "ONE at 0 s"}, True)
    assert sorted(judge.ORDER.values(), key=question.index) == list(judge.ORDER.values())
