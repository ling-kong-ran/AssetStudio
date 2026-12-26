"""The request all workshops send to the model that designs."""

from __future__ import annotations

import io

import pytest
from PIL import Image

import ai_engines as engines
from _workflow_model3d_helpers import run_context
from ai_engines import runs, store  # noqa: F401
from ai_stand_ins import WAIT_S, in_turn, needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import const, designing, input_checks
from core_daemon.ai import reading
from core_daemon.i18n import use_locale
from core_daemon.formats import SpecError, check_fields, number, text
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates
from workflow_fixture import wait_for

GOOD = '{"name": "Tide", "size": 3}'
LOOK = designing.look(["picture-1.png"])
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

    assert designing.ask(None, "Draw a tide.", _checked, invoke=model) == ({"name": "Tide", "size": 3}, 2)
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
        designing.ask(None, "Draw a tide.", _checked, invoke=model)
    assert designing.ask(None, "Draw a tide.", _checked, invoke=model) == ({"name": "Tide", "size": 3}, 2)
    assert len(asked) == 3 and asked[1] == asked[2], "the first answer was kept, its correction asked for once more"
    assert designing.ask(None, "Draw a tide.", _checked, invoke=model)[1] == 2 and len(asked) == 3


def test_a_step_tried_again_after_a_refused_design_asks_anew(step):
    answers = [{"name": "Tide", "size": 11}] * 3 + [{"name": "Tide", "size": 3}]
    asked = []

    def model(question):
        asked.append(question)
        return answers.pop(0)

    with pytest.raises(input_checks.InputError):
        designing.ask(None, "Draw a tide.", _checked, invoke=model)
    assert designing.ask(None, "Draw a tide.", _checked, invoke=model) == ({"name": "Tide", "size": 3}, 1)
    assert asked[3] == "Draw a tide."


# ------------------------------------------------------------------------------------------------ with the request that is really sent


@pytest.fixture(params=["a channel", pytest.param("a program", marks=needs_programs)])
def model(request, store, place, programs):
    """Whoever designs: a dialogue channel, or the agent program without one."""
    if request.param == "a channel":
        engines.channel(store, "own", place.at("own"), protocol="anthropic")
    else:
        programs("claude")
        engines.programs_allowed(store, "claude")
    return lambda: place.of("chat", "program")


def test_only_the_loop_of_designing_sends_an_answer_back(store, place, model):
    """A bracket is missing: `ai.ask` would first ask about that place alone, and each of its questions would be asked three times."""
    place.text = '{"name": "Tide", "size": 3, "note": ["a"}'
    with pytest.raises(input_checks.InputError):
        designing.ask(store, "Draw a tide.", _checked)
    assert len(model()) == 1 + const.const("again.answer")
    assert all("Draw a tide." in call for call in model()) and ["# Correction" in call for call in model()] == [False, True, True]


def _texts(call):
    """All texts whoever designs has got: a channel gets the name of a picture as one of its own."""
    if call.kind == "program":
        return [call.stdin, *call.argv]
    content = call.body["messages"][0]["content"]
    return [content] if isinstance(content, str) else [part.get("text", "") for part in content]


def _question(call):
    return next(text for text in _texts(call) if "Draw a tide." in text)


def test_a_correction_ends_with_the_answer_it_is_about(store, place, model):
    """What the pictures are called and where they lie is said before, or it reads like a part of that answer."""
    place.answer = in_turn('{"name": "Tide", "size":', GOOD)
    assert designing.ask(store, f"{LOOK}\nDraw a tide.", _checked, files={"picture-1.png": png()})[1] == 2
    first, second = model()
    assert _question(first).endswith("Draw a tide.") and _question(second).endswith('Your last answer:\n{"name": "Tide", "size":')
    for call in (first, second):
        assert "picture-1.png" in _texts(call) or 0 <= _question(call).find("picture-1.png") < _question(call).index(LOOK)


def test_a_model_that_says_nothing_is_not_asked_for_a_correction(store, place, model):
    place.answer = lambda _call: ""
    with pytest.raises(Problem) as silent:
        designing.ask(store, "Draw a tide.", _checked)
    assert silent.value.code in ("AGENT_SILENT", "CHANNEL_UNUSABLE") and len(model()) == 1


def test_the_model_and_the_person_are_told_why_each_in_their_words(store, place, model):
    place.answer = lambda _call: "I would rather not."
    with use_locale("en"), pytest.raises(input_checks.InputError) as refused:
        designing.ask(store, "Draw a tide.", _checked)
    assert refused.value.user_message.endswith("The plan is not a valid JSON object: I would rather not.")
    assert "the answer is not a JSON object" in _question(model()[1])


@pytest.mark.parametrize("ended", ["length", "eos_token", None])
def test_a_whole_design_counts_however_the_answer_ended_and_half_of_one_goes_back(store, place, programs, ended):
    """Some services never say that a model was done."""
    says = lambda text: {"choices": [{"finish_reason": ended, "message": {"role": "assistant", "content": text}}]}  # noqa: E731
    engines.channel(store, "own", place.at("own", "/v1"))
    place.answer = lambda _call: says(GOOD)
    assert designing.ask(store, "Draw a tide.", _checked) == ({"name": "Tide", "size": 3}, 1)
    half = '{"name": "Tide", "si'
    place.answer = in_turn(says(half), GOOD)
    assert designing.ask(store, "Draw a tide.", _checked) == ({"name": "Tide", "size": 3}, 2)
    correction = place.of("chat")[-1].body["messages"][0]["content"]
    assert f"not finished ({ended or 'finish_reason: null'})" in correction and correction.endswith(half)
    place.calls.clear()
    place.answer = lambda _call: says(half)
    with pytest.raises(input_checks.InputError) as cut:
        designing.ask(store, "Draw a tide.", _checked)
    assert "没有答完" in cut.value.user_message and len(place.of("chat")) == 1 + const.const("again.answer")


def test_a_stopped_run_that_goes_on_asks_only_for_the_answer_that_did_not_come(runs, store, place, model):
    place.answer = in_turn('{"name": "Tide", "size": 11}', GOOD)
    held = place.hold("# Correction")
    run = runs.start(lambda _part: designing.ask(store, "Draw a tide.", _checked))
    (second,) = held.wait(1)
    runs.runtime.cancel(run)
    assert second.gone.wait(WAIT_S) and runs.status(run) == "cancelled"
    held.release()
    runs.runtime.recover(run)
    wait_for(lambda: runs.status(run) == "completed", WAIT_S)
    assert runs.results[run] == [({"name": "Tide", "size": 3}, 2)]
    assert ["# Correction" in call for call in model()] == [False, True, True], "the first answer was kept"


# ---------------------------------------------------------------- pictures
def _drawn(label, side=64, series=""):
    data = io.BytesIO()
    Image.new("RGB", (side, side), (200, 40, 40)).save(data, "PNG")
    return designing.Picture(label, data.getvalue(), series)


def test_every_picture_is_a_file_of_its_own_as_large_as_it_is():
    pictures = [_drawn(f"SCREEN {n}", 1600 + n) for n in range(12)]
    seen = designing.shown(pictures)
    assert list(seen.files.values()) == [picture.png for picture in pictures] and list(seen.labels.values()) == [picture.label for picture in pictures]
    assert list(seen.files) == list(seen.labels) == [f"picture-{n}.png" for n in range(1, 13)]


@pytest.mark.parametrize("count, sheets", [(1, [1]), (8, [8]), (9, [4, 5]), (16, [8, 8]), (17, [5, 6, 6])])
def test_the_moments_of_a_video_stand_together_and_stay_large_enough(count, sheets):
    seen = designing.shown([_drawn("REFERENCE 1"), *(_drawn(f"REFERENCE at {n} s", series="video 1") for n in range(count)), _drawn("CURRENT")])
    labels = [[shows] if isinstance(shows, str) else shows for shows in seen.labels.values()]
    assert [len(one) for one in labels] == [1, *sheets, 1] and [label for one in labels[1:-1] for label in one] == [f"REFERENCE at {n} s" for n in range(count)]
    for data, shows in zip(list(seen.files.values())[1:-1], labels[1:-1]):
        with Image.open(io.BytesIO(data)) as sheet:
            assert len(shows) == 1 or sheet.width / 3 >= 640


def test_the_moments_of_two_videos_are_told_apart(tmp_path):
    path = tmp_path / "one.png"
    path.write_bytes(_drawn("").png)
    rows = [{"path": str(path), "seconds": None}, *({"path": str(path), "seconds": n, "video": video} for video in (1, 2) for n in (0, 0.5))]
    assert [picture.label for picture in designing.references(rows)] == [
        "REFERENCE 1", "REFERENCE VIDEO 1 at 0 s", "REFERENCE VIDEO 1 at 0.5 s", "REFERENCE VIDEO 2 at 0 s", "REFERENCE VIDEO 2 at 0.5 s"]
    assert list(designing.shown(designing.references(rows)).labels.values())[1:] == [["REFERENCE VIDEO 1 at 0 s", "REFERENCE VIDEO 1 at 0.5 s"], ["REFERENCE VIDEO 2 at 0 s", "REFERENCE VIDEO 2 at 0.5 s"]]
    assert [picture.label for picture in designing.references(rows[:3])] == ["REFERENCE 1", "REFERENCE at 0 s", "REFERENCE at 0.5 s"]
