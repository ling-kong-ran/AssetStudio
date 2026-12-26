"""Pictures and videos for the agent of a workshop: the tool `studio_media`.

Provider credentials never enter a graph, agent prompt or MCP response.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

from . import agent_files, ai, live_turns, mcp_scopes, projects
from .i18n import tr
from .references import clean_image, is_video
from .store import Problem


_GUARD = threading.Lock()
_ORDERS: dict[str, tuple[threading.Lock, int]] = {}  # the calls under way, with how many wait for each


@contextmanager
def _the_only_one(ctx, key):
    """The same call may come again while it is still under way. The second one waits, because it gets what the first one makes instead
    of having it made twice; other calls do not wait."""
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
    """Shared by all five local workshop agents. No provider override. `attachments`: the pictures it is made after, which are
    uploaded files or what a tool or this session has made; no other file is read."""
    scope = caller.get("scope")
    tid = caller.get("turnId")
    turn = live_turns.get(tid) if tid and not caller.get("isRemote") else None
    if not mcp_scopes.makes_media(scope) or not turn or turn["scope"] != scope or turn["status"] != "running":
        raise Problem(403, tr("不支持的工坊作用域：{scope}", scope=scope), code="MEDIA_LOCAL_TURN")
    prompt = prompt.strip()
    if kind not in {"image", "video"} or not prompt or len(prompt) > 12000:
        raise Problem(422, tr("请输入指令描述"), code="MEDIA_INPUT")
    if kind == "video" and seconds not in (4, 6, 8):
        raise Problem(422, tr("视频时长仅支持 4、6 或 8 秒"), code="MEDIA_INPUT")
    refs = _references(store, attachments)
    ref_ids = [p.name for p in refs]
    identity = [projects.current_project(), tid, scope, kind, prompt, seconds if kind == "video" else None, ref_ids]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    ctx = ai.Outside(store, stopped=lambda: (live_turns.get(tid) or {}).get("status") != "running",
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
            result = ai.film(ctx, prompt, task=key, seconds=seconds, references=refs)
            path, warning = result.path, None
        else:
            result = ai.draw(ctx, prompt, task=key, references=refs)
            path, warning = _keep(store, key, result.path), result.warning
        if warning:
            ctx.log(warning)
        output = {"kind": kind, "path": str(path), "model": result.details.get("model"),
                  "provider": result.details.get("provider"), "credits": result.details.get("credits"),
                  **({"warning": warning} if warning else {})}
        ctx.records.once_done("media-" + key, "output", output)
        live_turns.note_media_call(tid, call, output["path"])
        return output


def _references(store, attachments) -> list[Path]:
    if attachments is not None and not (isinstance(attachments, list) and all(isinstance(row, dict) for row in attachments)):
        raise Problem(422, "attachments: a list of {path: a picture}", code="MEDIA_REFERENCE")
    files = [agent_files.confine(store, row.get("path"), "attachments[].path", assets=True, allow_cli_images=True) for row in attachments or ()]
    for path in files:
        if is_video(path):
            raise Problem(422, f"{path.name} is a video. Name the pictures of its moments that lie in your folder instead.", code="MEDIA_REFERENCE")
    return [clean_image(store, path) for path in files]


def _keep(store, key, picture):
    folder = store.root / "generated_media" / "agent" / key
    folder.mkdir(exist_ok=True, parents=True)
    return shutil.copyfile(picture, folder / "original.png")
