"""Who draws the pictures of a workflow step (core_daemon/workflow/pictures.py, core_daemon/media.py)."""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from _workflow_model3d_helpers import run_context
from core_daemon import media
from core_daemon.ai import channels, image_channels
from core_daemon.ai import codex_picture as codex
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, pictures


def png(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (shade, 0, 0)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """`studio.channel`: the image channel of the settings; None leaves the pictures to `studio.cli`, where only Codex can
    draw. `studio.fails`: what stops the next request. `studio.asked`: who was asked for a picture."""

    class Studio:
        channel, cli, fails = None, "codex", None

        def __init__(self):
            self.asked = []

        def draw(self, ctx, task="sign"):
            return media.image(ctx, "a sign", (), task, channel=pictures.drawer(ctx, [task], Problem(422, "nobody draws")))

    it = Studio()

    def asked(who):
        it.asked.append(who)
        if it.fails:
            failure, it.fails = it.fails, None
            raise failure

    def generate(**_):
        asked(it.channel)
        return {"imageBase64": base64.b64encode(png(200)).decode()}

    def session(ctx, prompt, references):
        asked("codex")
        path = ctx.new_dir() / "codex.png"
        path.write_bytes(png(100))
        return path

    monkeypatch.setattr(channels, "get_active_image_config", lambda store: it.channel and {
        "id": "mine", "name": it.channel, "protocol": "openai_image", "baseUrl": "", "apiKey": "", "model": "m"})
    monkeypatch.setattr(image_channels, "generate_image_direct", generate)
    monkeypatch.setattr(codex, "picture", session)
    monkeypatch.setattr(media.agent_cli, "resolve_cli", lambda *a: (it.cli, "/unused"))
    monkeypatch.setattr(gates, "ask_person", lambda question: pytest.fail("nobody is asked about a picture that is missing"))
    return it


@pytest.mark.parametrize("channel, failure", [
    (None, Problem(503, "session was stopped", code="CODEX_VFX_IMAGE")), (None, KeyboardInterrupt("cut off")),
    ("My images", Problem(502, "read timed out")), ("My images", KeyboardInterrupt("cut off"))], ids=repr)
def test_a_picture_without_an_answer_is_asked_for_again_by_the_next_try(studio, tmp_path, channel, failure):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.channel, studio.fails = channel, failure
        with pytest.raises(type(failure), match=str(failure)):
            studio.draw(ctx)
        assert studio.draw(ctx)["channel"] == ("image_channel" if channel else "codex_image")
        assert studio.asked == [channel or "codex"] * 2


def test_the_channel_that_is_set_up_now_draws_and_is_named(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.fails = Problem(503, "session was stopped", code="CODEX_VFX_IMAGE")
        with pytest.raises(Problem):
            studio.draw(ctx)
        studio.channel = "My images"
        drawn = studio.draw(ctx)
        assert drawn["channel"] == "image_channel" and drawn["media"]["provider"] == "My images"
        assert studio.asked == ["codex", "My images"] and Image.open(drawn["path"]).getpixel((0, 0))[0] == 200
        # It is there now: whoever is set up later, or nobody, neither stops the step nor draws.
        for studio.channel, studio.cli in ((None, "codex"), (None, "other")):
            assert studio.draw(ctx) == drawn
        assert len(studio.asked) == 2


def test_nobody_to_draw_stops_the_step_before_anything_is_asked_for(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        studio.cli = "other"
        with pytest.raises(Problem, match="nobody draws"):
            studio.draw(ctx)
        assert not studio.asked
