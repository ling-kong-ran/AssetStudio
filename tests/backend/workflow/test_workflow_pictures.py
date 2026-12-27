"""Who draws the pictures of a workflow step."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from _workflow_model3d_helpers import run_context
from core_daemon import ai
from core_daemon.ai import agent_pictures, channels, image_channels, programs
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, pictures


def png(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (shade, 0, 0)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def studio(monkeypatch, agent_draws):
    """`studio.channel`: the image channel of the settings; None leaves the pictures to the agent program, if there is
    one (`studio.agent`). `studio.fails`: what stops the next request. `studio.asked`: who was asked for a picture."""

    class Studio:
        channel, agent, fails = None, True, None

        def __init__(self):
            self.asked = []

        def draw(self, ctx, task="sign"):
            return ai.draw(ctx, "a sign", task=task)

    it = Studio()

    def asked(who):
        it.asked.append(who)
        if it.fails:
            failure, it.fails = it.fails, None
            raise failure

    def request(*_, **__):
        asked(it.channel)
        return image_channels.Drawn(png(200), "m")

    def session(ctx, by, prompt, references):
        asked("the agent")
        return png(100)

    def resolve(*_):
        if not it.agent:
            raise Problem(422, "nothing is installed", code="NO_AGENT_CLI")
        return "claude", "/unused"

    monkeypatch.setattr(channels, "get_active_image_config", lambda store, *_: it.channel and {
        "id": "mine", "name": it.channel, "protocol": "openai_image", "baseUrl": "", "apiKey": "", "model": "m"})
    monkeypatch.setattr(image_channels, "request", request)
    monkeypatch.setattr(agent_pictures, "picture", session)
    monkeypatch.setattr(programs, "resolve_cli", resolve)
    monkeypatch.setattr(gates, "ask_person", lambda question: pytest.fail("nobody is asked about a picture that is missing"))
    return it


@pytest.mark.parametrize("channel, failure", [
    (None, Problem(502, "session was stopped", code=agent_pictures.NOT_DRAWN)), (None, KeyboardInterrupt("cut off")),
    ("My images", Problem(502, "read timed out")), ("My images", KeyboardInterrupt("cut off"))], ids=repr)
def test_a_picture_without_an_answer_is_asked_for_again_by_the_next_try(studio, tmp_path, channel, failure):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.channel, studio.fails = channel, failure
        ctx.records.once_begin(ctx.run_id, "picture:sign:0")  # an older version of the app left such a mark behind
        with pytest.raises(type(failure), match=str(failure)):
            studio.draw(ctx)
        assert studio.draw(ctx).by.kind == ("channel" if channel else "program")
        assert studio.asked == [channel or "the agent"] * 2


def test_the_channel_that_is_set_up_now_draws_and_is_named(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.fails = Problem(502, "session was stopped", code=agent_pictures.NOT_DRAWN)
        with pytest.raises(Problem):
            studio.draw(ctx)
        studio.channel = "My images"
        drawn = studio.draw(ctx)
        assert drawn.by.kind == "channel" and drawn.details["provider"] == "My images"
        assert studio.asked == ["the agent", "My images"] and Image.open(drawn.path).getpixel((0, 0))[0] == 200
        # It is there now: whoever is set up later, or nobody, neither stops the step nor draws.
        for studio.channel, studio.agent in ((None, True), (None, False)):
            assert studio.draw(ctx) == drawn
        assert len(studio.asked) == 2


def test_nobody_to_draw_stops_the_step_before_anything_is_asked_for(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.agent = False
        assert pictures.drawer(ctx) is None
        with pytest.raises(Problem) as nobody:
            studio.draw(ctx)
        assert nobody.value.code == "IMAGE_GEN_NOT_CONFIGURED"
        assert not studio.asked
