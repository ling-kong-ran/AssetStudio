"""What the steps of several workflows share about the pictures `core_daemon/ai` makes for them.

Nothing takes the place of a picture that could not be made: the step stops, and running it again asks for the ones that
are missing.
"""

from __future__ import annotations

from typing import Any

from ..ai import refuse, task_for, who  # noqa: F401  (`refuse` and `task_for` also for answers a step keeps)


def drawer(ctx: Any) -> Any:
    """Who is asked for a picture now, None when there is neither an image channel nor an agent program. Whether a program can draw is
    known once it was asked. A channel or a program that was chosen and cannot be used is the error that says why."""
    found = who(ctx)
    if found.draws is None and found.missing["draws"].code != "IMAGE_GEN_NOT_CONFIGURED":
        raise found.missing["draws"]
    return found.draws


def warn(ctx: Any, task: str, warning: str | None, **where: Any) -> None:
    """Has the page of a run mention that the picture `task` came out smaller than asked for. Whether it already does is read
    from the page itself: going back to a step takes its notes away, but the step uses the same picture again."""
    picture = {"picture": task}
    if warning and all(known.get("anchor") != picture for known in ctx.records.doubts(ctx.root_run_id)):
        ctx.doubt({"what": warning, "anchor": picture, **where})
