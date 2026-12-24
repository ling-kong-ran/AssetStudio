"""Draw a turnaround sheet from one concept with the user's configured image channel.

An agent with its own image tool draws the sheet itself and hands it over as sheet_path instead.
Nothing takes the place of the drawings: when nobody can draw them, the work stops here.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PIL import Image

from . import ai_keys, media
from .i18n import tr
from .store import Problem

# Refusals after which it is certain that no picture was made, besides those `media` marks itself.
_NOT_MADE = frozenset({"MEDIA_SOURCE", "IMAGE_GEN_NOT_CONFIGURED", "FLOW_INPUT", "FLOW_DISABLED", "FLOW_GENERATION_FAILED"})


def _usable(path, concept):
    """The sheet is an image, large enough to measure and not the input handed back."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image, Image.open(concept) as source:
            if image.size == source.size and image.tobytes() == source.tobytes():
                return False
            return min(image.size) >= 512
    except (OSError, ValueError, SyntaxError):
        return False


def _channel(store):
    try:
        return ai_keys.get_active_image_config(store)
    except Problem as exc:
        if exc.code != "MEDIA_SOURCE":
            raise
        return None  # the chosen channel is gone


def available(store) -> bool:
    """Whether AssetStudio itself can draw right now."""
    return _channel(store) is not None


def nobody() -> str:
    """What a person reads while nobody can draw the views: before a job starts, in its panel and in the error."""
    return tr("没有可用的生图渠道。如果 Agent 自己也不能画图，建模会停在画四视图这一步：请在「AI 渠道」配置生图渠道，或把画好的四视图交给 Agent，然后继续。")


def missing(store) -> str | None:
    """`nobody()` when neither a channel nor the selected agent draws, so a person can be told in advance."""
    try:
        return nobody() if media.image_route(store) == "default" else None
    except Problem as exc:
        return nobody() if exc.code == "MEDIA_SOURCE" else str(exc)


def require(store) -> dict:
    """The configured image channel. Nothing takes its place."""
    channel = _channel(store)
    if channel is None:
        raise Problem(422, nobody(), code="IMAGE_GEN_NOT_CONFIGURED")
    return channel


def unanswered(asked) -> str:
    return tr("画四视图的请求没有收到结果：{reason}。图可能已经画出并计费，重试会再画一次，并再次计费。",
              reason=asked.get("reason") or tr("任务已中断"))


def draw(store, concept, text, out, asked, record) -> str | None:
    """Have the configured channel draw the sheet to `out`. Returns what a person should know about it: that it came out
    smaller than asked for.

    `asked` is the request `record` kept last, or None. `record(asked, drawn)` keeps a request before it goes out and
    None once its outcome is known; `drawn` says that a picture came back. A request without a known outcome may have been
    paid for. Flow is asked for the same picture again and only looks for it, and one that is still to be downloaded is
    fetched. Any other channel would draw and charge again, so that is up to a person: `asked["reason"]` says that they
    were told, and the caller drops `asked` when they agree.
    """
    channel = require(store)
    flow = channel["protocol"] == "google_flow"

    def undecided(reason):
        kept = {**asked, "reason": reason[:300]}
        record(kept, False)
        return Problem(409, unanswered(kept), code="IMAGE_OUTCOME_UNKNOWN")

    searching = asked is not None
    if searching and not media.waiting(store, asked["task"]) and not (flow and asked["channel"] == channel["id"]):
        raise undecided(asked.get("reason") or tr("任务已中断"))
    if not searching:
        asked = {"channel": channel["id"], "task": uuid4().hex, "text": text}
    record(asked, False)
    try:
        drawn = media.configured_image(store, asked["text"], [Path(concept)], task=asked["task"])
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        code = getattr(exc, "code", None)
        if code == "PICTURE_WAITING":
            raise
        if getattr(exc, "media_not_submitted", False) or code in _NOT_MADE:
            record(None, False)
        elif not flow or code == "PICTURE_LOST":
            raise undecided(reason) from exc
        elif searching and code in ("FLOW_OUTCOME_UNKNOWN", "FLOW_RECEIPT_MISMATCH"):
            raise undecided(tr("Google Flow 里没有找到这张图")) from exc
        raise Problem(getattr(exc, "status", 502), tr("四视图没有画出来：{reason}", reason=reason[:300]),
                      code=code, extra=getattr(exc, "extra", None)) from exc
    Path(out).write_bytes(drawn["imageBytes"])
    record(None, True)
    if not _usable(out, concept):
        Path(out).unlink()
        raise Problem(502, tr("四视图没有画出来：{reason}", reason=tr("图像模型返回的图片不能用")))
    return drawn.get("warning")
