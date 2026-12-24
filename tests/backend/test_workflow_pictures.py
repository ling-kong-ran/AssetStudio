"""Who draws the pictures of a workflow step, and what becomes of a request another channel still has
(core_daemon/workflow/pictures.py), with the real receipts of Codex and of the image channel."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
from PIL import Image

from _workflow_model3d_helpers import run_context
from core_daemon import ai_keys, media
from core_daemon.flow_media import codex
from core_daemon.store import Problem, Store
from core_daemon.workflow import gates, pictures

THREAD = "0199a213-81c0-7800-8aa1-bbab2a035a53"


def png(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (shade, 0, 0)).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """`studio.channel`: the image channel of the settings; None leaves the pictures to Codex. `studio.answer`: what the
    person says, or a function that does something first, `studio.asked`: what they were asked, `studio.paid`: who was asked
    for a picture."""

    class Studio:
        channel, cli, answer = None, "codex", "approve"
        asked: list = []
        paid: list = []

        def draw(self, ctx, task="sign"):
            drawer = pictures.settled(ctx, [task], Problem(422, "nobody"), lambda n: f"{n} pictures.")
            return media.image(ctx, "a sign", (), task, channel=drawer)

    it = Studio()
    it.asked, it.paid = [], []

    def person(question):
        it.asked.append(question)
        if it.answer == "abort":
            raise gates.Aborted()
        return {"action": it.answer() if callable(it.answer) else it.answer}

    def generate(**_):
        it.paid.append("channel")
        import base64
        return {"imageBase64": base64.b64encode(png(200)).decode()}

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(ai_keys, "get_active_image_config", lambda store: it.channel and {
        "id": "mine", "name": it.channel, "protocol": "openai_image", "baseUrl": "", "apiKey": "", "model": "m"})
    monkeypatch.setattr(ai_keys, "generate_image_direct", generate)
    monkeypatch.setattr(media.agent_cli, "resolve_cli", lambda *a: (it.cli, "/unused"))
    monkeypatch.setattr(media.agent_cli, "codex_command", lambda error: ["/unused/codex"])
    monkeypatch.setattr(gates, "ask_person", person)
    monkeypatch.setattr(gates, "task_id", lambda: f"t{len(it.asked)}")
    return it


def codex_was_asked(ctx, home: Path, picture: bytes | None):
    """A session of Codex that ended while the daemon was gone. Nobody took its picture yet."""
    journal = home.parent / "session.jsonl"
    journal.write_text("\n".join(json.dumps(event) for event in (
        {"type": "thread.started", "thread_id": THREAD},
        {"type": "item.completed", "item": {"id": "i", "type": "image_generation"}}, {"type": "turn.completed"})), encoding="utf-8")
    folder = home / "generated_images" / THREAD
    folder.mkdir(parents=True, exist_ok=True)
    if picture:
        (folder / "one.png").write_bytes(picture)
    ctx.records.once_done(ctx.run_id, codex.RECEIPT + "sign", {"start": time.time(), "journal": str(journal)})
    ctx.records.once_done(ctx.run_id, pictures._CHANNEL, "codex_image")


def test_a_picture_codex_still_has_is_not_paid_for_again_without_asking(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        codex_was_asked(ctx, tmp_path / "codex", png(100))
        studio.channel, studio.answer = "My images", "abort"
        with pytest.raises(gates.Aborted):
            studio.draw(ctx)
        assert "Codex" in studio.asked[0]["summary"] and "My images" in studio.asked[0]["summary"]
        assert studio.asked[0]["summary"].startswith("1 pictures.") and not studio.paid
        studio.channel = None  # switched back before the retry: nothing to ask, the picture that is there is taken
        drawn = studio.draw(ctx)
        assert drawn["channel"] == "codex_image" and not studio.paid and len(studio.asked) == 1
        assert Image.open(drawn["path"]).getpixel((0, 0))[0] == 100


def test_the_open_request_goes_on_once_the_person_has_switched_back(studio, tmp_path):
    def back():
        if len(studio.asked) == 2:  # the first time it was clicked before the channel was changed
            studio.channel = None
        return "retain"

    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        codex_was_asked(ctx, tmp_path / "codex", png(100))
        studio.channel, studio.answer = "My images", back
        drawn = studio.draw(ctx)
        assert drawn["channel"] == "codex_image" and not studio.paid and len(studio.asked) == 2
        assert Image.open(drawn["path"]).getpixel((0, 0))[0] == 100
        for question in studio.asked:
            assert [o["action"] for o in question["options"]] == ["approve", "retain", "abort"]
            assert "停止" not in question["summary"], "a stop gives the piece of a batch up"


def test_drawing_again_is_done_by_the_channel_that_is_set_up_now(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        codex_was_asked(ctx, tmp_path / "codex", png(100))
        studio.channel = "My images"
        drawn = studio.draw(ctx)
        assert drawn["channel"] == "image_channel" and studio.paid == ["channel"] and len(studio.asked) == 1
        # It is there now: whoever is set up later, or nobody, neither asks nor draws.
        for studio.channel, studio.cli in ((None, "codex"), (None, "other")):
            assert studio.draw(ctx) == drawn
        assert studio.paid == ["channel"] and len(studio.asked) == 1


def test_a_codex_session_without_a_picture_is_lost_and_not_waited_for(studio, tmp_path):
    with run_context(Store(tmp_path / "studio"), receipts=True) as ctx:
        codex_was_asked(ctx, tmp_path / "codex", None)
        studio.answer = "abort"
        with pytest.raises(gates.Aborted):
            studio.draw(ctx)
        assert "Codex" not in studio.asked[0]["summary"], "nothing can be collected there"
        assert [o["action"] for o in studio.asked[0]["options"]] == ["approve", "abort"]
