"""The request all workshops send to the model that designs."""

from __future__ import annotations

import pytest

from _workflow_model3d_helpers import run_context
from core_daemon import designing, planner
from core_daemon.ai import reading
from core_daemon.formats import SpecError, check_fields, number, text
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates

GOOD = '{"name": "Tide", "size": 3}'
FIELDS = {"name": text(20, ""), "size": number(0, 10, ""), "note": text(20, "", optional=True)}


def _checked(raw):
    found: list[SpecError] = []
    check_fields(raw, FIELDS, "tide", {"null": False, "found": found})
    return raw, found


@pytest.mark.parametrize("answer", ['{"name": "Tide", "size": ', "I would rather not.", '{"name": "Tide \\ud83d", "size": 3}', '{"name": "Tide", "size": 1e999}'])
def test_an_answer_that_cannot_be_read_goes_back_to_the_model_with_what_it_said(answer):
    answers, asked = [answer, GOOD], []

    def model(question):
        question.encode("utf-8")  # as every channel does
        asked.append(question)
        return reading.read(answers.pop(0))

    assert designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model) == ({"name": "Tide", "size": 3}, 2)
    assert asked[1].startswith("Draw a tide.\n# Correction") and answer[:15] in asked[1]


def test_everything_that_is_wrong_is_told_at_once():
    assert [problem.path for problem in _checked({"name": "", "size": 11, "mood": "calm"})[1]] == ["tide", "tide.name", "tide.size"]


@pytest.fixture
def step(tmp_path, monkeypatch):
    """A step of a run, with the real record of what it already has."""
    monkeypatch.setattr(gates, "task_id", lambda: "one")
    with run_context(Store(tmp_path), receipts=True) as ctx:
        yield ctx


def test_a_step_that_goes_on_asks_only_for_the_answer_that_did_not_come(step):
    asked = []

    def model(question):
        asked.append(question)
        if len(asked) == 2:
            raise Problem(502, "the channel broke off")
        return {"name": "Tide", "size": 11 if len(asked) == 1 else 3}

    with pytest.raises(Problem, match="broke off"):
        designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model)
    assert designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model) == ({"name": "Tide", "size": 3}, 2)
    assert len(asked) == 3 and asked[1] == asked[2], "the first answer was kept, its correction asked for once more"
    assert designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model)[1] == 2 and len(asked) == 3


def test_a_step_tried_again_after_a_refused_design_asks_anew(step):
    answers = [{"name": "Tide", "size": 11}] * 3 + [{"name": "Tide", "size": 3}]
    asked = []

    def model(question):
        asked.append(question)
        return answers.pop(0)

    with pytest.raises(planner.PlannerValidationError):
        designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model)
    assert designing.ask(None, "Draw a tide.", _checked, study=None, invoke=model) == ({"name": "Tide", "size": 3}, 1)
    assert asked[3] == "Draw a tide."
