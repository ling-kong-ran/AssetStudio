"""Pictures and videos for the agent of a workshop, and for the callers that do not use `ai/pictures.py` themselves yet.

Provider credentials never enter a graph, agent prompt or MCP response.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from . import live_turns, mcp_scopes, projects
from .ai import channels, pictures
from .ai.work import Helper, Outside, who
from .i18n import tr
from .references import workshop_images
from .store import Problem


def image_route(store, *, allow_agent=True, cli=None):
    try:
        route = _route(who(Outside(store, program=cli)).need("draws"))
    except Problem as exc:
        if exc.code != "IMAGE_GEN_NOT_CONFIGURED":
            raise
        return "default"
    return "default" if route == "codex_image" and not allow_agent else route


def _route(by):
    return "codex_image" if by.kind == "program" else "google_flow" if by.id == "google_flow" else "image_channel"


def _work(store):
    """The run this is called from, or what stands in for it."""
    from .workflow import gates

    try:
        ctx = gates.context()
    except RuntimeError:
        return Outside(store)
    return ctx if ctx.store.root == store.root else Outside(store)


def _task(ctx, task):
    """What Google Flow finds a request by: within a run its words are enough."""
    return task or ("" if ctx.run_id else uuid4().hex)


def configured_image(store, prompt, refs=(), *, task=None):
    """One picture from the configured channel, for drawings, drafts and texture layers.

    It is made at the size the channel is set to. `warning` in the answer: the provider drew it smaller.
    `task` names what the picture is for: asked for it again, Google Flow first looks whether it has finished it by now.
    """
    ctx = _work(store)
    channel = _channel(store)
    made = pictures.from_channel(ctx, channel, prompt, [Path(path) for path in refs], _task(ctx, task))
    flow = channel["protocol"] == "google_flow"
    return {"source": "google_flow" if flow else "byok", "imageBytes": made.data, "model": made.by.model, "channelName": made.by.label,
            **({"media": made.details} if flow else {}), **({"warning": made.warning} if made.warning else {})}


def _channel(store):
    channel = channels.get_active_image_config(store)
    if not channel:
        raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
    return channel


def not_drawn(exc, said):
    """`exc`, which stopped a picture, as the error a person reads. `said` words it around the reason."""
    return Problem(getattr(exc, "status", 502), said(str(exc) or type(exc).__name__), code=getattr(exc, "code", None),
                   extra=getattr(exc, "extra", None))


def tell(ctx, task, warning, **where):
    """Has the page of a run mention that the picture `task` came out smaller than asked for. Whether it already does is read
    from the page itself: going back to a step takes its notes away, but the step uses the same picture again."""
    picture = {"picture": task}
    if warning and all(known.get("anchor") != picture for known in ctx.records.doubts(ctx.root_run_id)):
        ctx.doubt({"what": warning, "anchor": picture, **where})


def made(ctx, task):
    """The finished picture `task` as `image` gave it, whoever drew it; None when there is none."""
    found = pictures.kept(ctx, task)
    return _as_before(found) if found else None


def _as_before(picture):
    return {"path": str(picture.path), "channel": _route(picture.by), "warning": picture.warning, "media": picture.details}


def image(ctx, prompt, refs, task, *, channel=None):
    """The picture `task`: the finished one when a run goes on, else a new one from `channel`, by default whoever draws now.
    In the answer, `channel` is who drew it; `warning`: see `configured_image`."""
    if (finished := made(ctx, task)) is not None:
        return finished
    if channel == "codex_image":
        by = Helper("program", "codex", "Codex")
    elif channel:  # that one and nobody else, also when it is gone by now
        chosen = _channel(ctx.store)
        by = Helper("channel", chosen["id"], chosen["name"], chosen["model"])
    else:
        by = who(ctx).need("draws")
    return _as_before(pictures.drawn_by(ctx, by, prompt, [Path(path) for path in refs], task))


def video(store, prompt, *, seconds=6, task=None):
    ctx = _work(store)
    result = pictures.film(ctx, prompt, seconds=seconds, task=_task(ctx, task))
    return {"path": str(result.path), "media": result.details}


# ------------------------------------------------------------------------------------------------ the tool of the workshop agents

_GUARD = threading.Lock()
_ORDERS: dict[str, tuple[threading.Lock, int]] = {}  # the calls under way, with how many wait for each


@contextmanager
def _the_only_one(ctx, key):
    """The same call may come again while it is still under way. The second one waits, and other calls do not."""
    with _GUARD:
        lock, users = _ORDERS.get(key, (threading.Lock(), 0))
        _ORDERS[key] = lock, users + 1
    try:
        while not lock.acquire(timeout=0.2):
            ctx.check_cancelled()
        try:
            yield
        finally:
            lock.release()
    finally:
        with _GUARD:
            lock, users = _ORDERS.pop(key)
            if users > 1:
                _ORDERS[key] = lock, users - 1


def workshop(store, caller, kind, prompt, *, seconds=6, attachments=None):
    """Shared by all five local workshop agents. No provider override or arbitrary file reads."""
    scope = caller.get("scope")
    tid = caller.get("turnId")
    turn = live_turns.get(tid) if tid and not caller.get("isRemote") else None
    if not mcp_scopes.makes_media(scope) or not turn or turn["scope"] != scope or turn["status"] != "running":
        raise Problem(403, tr("不支持的工坊作用域：{scope}", scope=scope), code="MEDIA_LOCAL_TURN")
    prompt = prompt.strip()
    if kind not in {"image", "video"} or not prompt or len(prompt) > 12000:
        raise Problem(422, tr("请输入指令描述"), code="MEDIA_INPUT")
    if kind == "video" and (attachments or seconds not in (4, 6, 8)):
        raise Problem(422, tr("视频时长仅支持 4、6 或 8 秒"), code="MEDIA_INPUT")
    refs = [Path(p) for p in workshop_images(store, attachments)]
    ref_ids = [p.name for p in refs]
    identity = [projects.current_project(), tid, scope, kind, prompt, seconds if kind == "video" else None, ref_ids]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    ctx = Outside(store, stopped=lambda: (live_turns.get(tid) or {}).get("status") != "running",
                  say=lambda event: live_turns.append_event(tid, "status", event["text"]), program=turn.get("cli"))
    with _the_only_one(ctx, key):
        ctx.check_cancelled()
        # The same call again, such as after its answer was lost, gets the finished result.
        previous = ctx.records.once_get("media-" + key, "output")
        if previous:
            return previous["value"]
        call = {"kind": kind, "prompt": prompt, **({"seconds": seconds} if kind == "video" else {}),
                **({"attachments": attachments} if attachments else {})}
        live_turns.note_media_call(tid, call)
        if kind == "video":
            result = pictures.film(ctx, prompt, task=key, seconds=seconds)
            path, warning = result.path, None
        else:
            result = pictures.draw(ctx, prompt, task=key, references=refs)
            path, warning = _keep(store, key, result.path), result.warning
        if warning:
            ctx.log(warning)
        output = {"kind": kind, "path": str(path), "model": result.details.get("model"),
                  "provider": result.details.get("provider"), "credits": result.details.get("credits"),
                  **({"warning": warning} if warning else {})}
        ctx.records.once_done("media-" + key, "output", output)
        live_turns.note_media_call(tid, call, output["path"])
        return output


def _keep(store, key, picture):
    folder = store.root / "generated_media" / "agent" / key
    folder.mkdir(exist_ok=True, parents=True)
    return shutil.copyfile(picture, folder / "original.png")
