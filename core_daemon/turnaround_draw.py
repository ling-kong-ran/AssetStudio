"""Draw a turnaround sheet from one concept with the user's configured image channel.

An agent with its own image tool draws the sheet itself and hands it over as sheet_path instead.
Nothing takes the place of the drawings: when nobody can draw them, the work stops here.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from . import media
from .ai import channels
from .i18n import tr
from .store import Problem


def same_picture(a, b):
    with Image.open(a) as first, Image.open(b) as second:
        return first.size == second.size and first.convert("RGBA").tobytes() == second.convert("RGBA").tobytes()


def _usable(path, concept):
    """The sheet is an image, large enough to measure and not the input handed back."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return min(image.size) >= 512 and not same_picture(path, concept)
    except (OSError, ValueError, SyntaxError):
        return False


def _channel(store):
    try:
        return channels.get_active_image_config(store)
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


def require(store, text=nobody) -> dict:
    """The configured image channel. Nothing takes its place. `text` says what a person can do without one."""
    channel = _channel(store)
    if channel is None:
        raise Problem(422, text(), code="IMAGE_GEN_NOT_CONFIGURED")
    return channel


def _failed(reason) -> str:
    return tr("四视图没有画出来：{reason}", reason=reason)


def draw(store, concept, text, out, *, task) -> dict:
    """Have the configured channel draw the sheet to `out`, for `task` (see `media.configured_image`, whose answer it
    returns). A picture that cannot be used is an error too, but stays in `out`."""
    require(store)
    try:
        drawn = media.configured_image(store, text, [Path(concept)], task=task)
    except Exception as exc:
        raise media.not_drawn(exc, _failed) from exc
    Path(out).write_bytes(drawn["imageBytes"])
    if not _usable(out, concept):
        raise Problem(502, _failed(tr("图像模型返回的图片不能用")))
    return drawn
