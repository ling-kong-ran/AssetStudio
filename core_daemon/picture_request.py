"""One picture from the configured image channel for a job that a person follows: never paid for twice without them.

The job keeps the request until its outcome is known. A request without an answer may have been charged. Google Flow is asked
for the same picture again and only looks for it, and one that is made and only has to be downloaded is fetched. Any other
channel would draw and charge again, so that is up to a person: the job tells them why it is `undecided`, and drops the request when they agree.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from . import media, projects
from .i18n import tr
from .store import Problem


def standing(store, asked) -> str | None:
    """What became of a request that was kept: None when certainly nothing was made of it, "open" while its picture can be
    downloaded or Flow can be asked for it, else "lost"."""
    if media.waiting(store, asked["task"]):
        return "open"
    if asked["channel"] != "google_flow":
        return "lost"
    from .flow_media.provider import outcome

    with projects.use_project(asked["project"]):
        return outcome(store, "image", asked["task"])


def interrupted() -> str:
    return tr("任务已中断")


def undecided(store, asked) -> str | None:
    """Why it takes a person to go on after `asked`, the request a job kept, or None when it does not. A job that was cut off
    while it waited for the answer has no reason with the request."""
    if not asked:
        return None
    return asked.get("reason") or (interrupted() if standing(store, asked) == "lost" else None)


def draw(store, channel, text, refs, out, asked, record, *, project, failed, unanswered) -> dict:
    """Have `channel` draw `text` to the file `out`. Returns the answer of `media.configured_image`.

    `asked` is the request `record` kept last, or None. `record(asked, drawn)` keeps a request before it goes out and None
    once its outcome is known; `drawn` says that a picture came back. `project` is the one the job belongs to: Flow finds its
    pictures under the project they were asked for in. `failed(reason)` and `unanswered(reason)` word the two ends.
    """
    flow = channel["protocol"] == "google_flow"

    def undecided(reason):
        record({**asked, "reason": reason}, False)
        return Problem(409, unanswered(reason), code="IMAGE_OUTCOME_UNKNOWN")

    left = standing(store, asked) if asked else None
    if left == "lost" or left and not flow and not media.waiting(store, asked["task"]):
        raise undecided(asked.get("reason") or interrupted())
    if left is None:
        asked = {"channel": channel["id"], "project": project, "task": uuid4().hex, "text": text}
    record(asked, False)
    try:
        with projects.use_project(asked["project"]):
            drawn = media.configured_image(store, asked["text"], [Path(ref) for ref in refs], task=asked["task"])
    except Exception as exc:
        reason, code = str(exc) or type(exc).__name__, getattr(exc, "code", None)
        if code == "PICTURE_WAITING":
            raise  # it says that the next try fetches the picture
        if code == "PICTURE_LOST":
            left = "lost"
        elif flow:
            left = standing(store, asked)
            if left == "lost":
                reason = tr("Google Flow 里没有找到这张图") + (f" ({code})" if code else "")
        else:
            left = None if getattr(exc, "media_not_submitted", False) or code == "MEDIA_SOURCE" else "lost"
        if left == "lost":
            raise undecided(reason) from exc
        if left is None:
            record(None, False)
        raise Problem(getattr(exc, "status", 502), failed(reason), code=code, extra=getattr(exc, "extra", None)) from exc
    Path(out).write_bytes(drawn["imageBytes"])
    record(None, True)
    return drawn
