"""Shared image and video capabilities used by workflows and local workshop turns.

Provider credentials never enter a graph, agent prompt or MCP response.
"""
from __future__ import annotations

import base64
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import socket
import threading
from urllib.error import URLError

from . import agent_cli, ai_keys
from .i18n import tr
from .store import Problem

SCOPES = frozenset({"model_3d", "motion", "vfx", "ui", "scene"})


def image_route(store, *, allow_agent=True, cli=None):
    cfg = ai_keys.get_active_image_config(store)
    if cfg:
        return "google_flow" if cfg["protocol"] == "google_flow" else "image_channel"
    if allow_agent:
        try:
            selected = agent_cli.resolve_cli(store, cli)[0] if cli else agent_cli.resolve_cli(store)[0]
        except Problem as exc:
            if exc.code in ("NO_AGENT_CLI", "AGENT_CLI_UNRESTRICTED"):
                selected = None
            else:
                raise
        if selected == "codex":
            return "codex_image"
    return "default"


def _not_submitted(exc):
    """Whether the provider certainly made nothing: it refused the request, or no connection was opened.
    A timeout or a 5xx answer can follow a billed image, so those stay unresolved."""
    if isinstance(exc, Problem):
        return 400 <= exc.status < 500 and exc.status != 408
    if isinstance(exc, (ConnectionRefusedError, socket.gaierror)):
        return True
    if isinstance(exc, URLError):
        return isinstance(exc.reason, Exception) and _not_submitted(exc.reason)
    return ai_keys.httpx is not None and isinstance(exc, (ai_keys.httpx.ConnectError, ai_keys.httpx.ConnectTimeout))


def once(ctx, key, action):
    """`ctx.once` for a configured channel: a request that certainly made no image may be sent again."""
    def guarded():
        try:
            return action()
        except Exception as exc:
            if getattr(exc, "media_not_submitted", False) or getattr(exc, "code", None) == "MEDIA_SOURCE":
                ctx.records.once_clear(ctx.run_id, key)
            raise

    return ctx.once(key, guarded)


def configured_image(store, prompt, refs=(), *, size=None, task=None, expected=None):
    """One configured channel for drawings, drafts and texture layers.

    Only retry a rejected resolution on the same API. Flow owns its submission
    receipt, so even a validation error must not trigger another browser job.
    """
    cfg = ai_keys.get_active_image_config(store)
    if not cfg:
        raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
    flow = cfg["protocol"] == "google_flow"
    if expected and expected != ("google_flow" if flow else "image_channel"):
        raise Problem(409, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
    requested = size or preferred_image_size(cfg)

    def request(resolution):
        if refs or flow:
            options = {"task_id": task} if task else {}
            return ai_keys.generate_conditioned_image(store, prompt, list(refs), size=resolution, **options)
        result = ai_keys.generate_image_direct(
            protocol=cfg["protocol"], base_url=cfg["baseUrl"], api_key=cfg["apiKey"],
            model=cfg["model"], prompt=prompt, size=resolution)
        encoded = str(result.get("imageBase64") or "").split(",", 1)[-1]
        return {"source":"byok", "imageBytes":base64.b64decode(encoded),
                "model":result.get("model") or cfg.get("model") or "",
                "channelName":cfg.get("name") or cfg.get("id") or ""}

    try:
        try:
            return request(requested)
        except Problem as exc:
            if flow or requested == "1024x1024" or exc.status not in (400, 422):
                raise
            return request("1024x1024")
    except Exception as exc:
        # Only a failure of the request itself counts: a later local check may follow a billed image.
        exc.media_not_submitted = not flow and _not_submitted(exc)
        raise


def image(ctx, prompt, refs, task, *, channel=None, size=None):
    """Resolve once and keep the same request key on recovery."""
    from .flow_media.references import GENERATED, clean_image

    store = ctx.store
    channel = channel or image_route(store)
    if channel == "codex_image":
        from .flow_media.codex import picture
        path = picture(ctx, prompt, tuple(refs), task)
        return {"path": str(path), "media": {"model": "GPT Image", "provider": channel}}
    if channel not in {"google_flow", "image_channel"}:
        raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")

    def draw():
        result = configured_image(store, prompt, refs, size=size, task=task, expected=channel)
        target = ctx.new_dir() / "original.png"
        target.write_bytes(result["imageBytes"])
        sanitized = clean_image(store, target, **GENERATED)
        target.write_bytes(sanitized.read_bytes())
        return {"path": str(target), "media": result.get("media") or {
            "provider": result["channelName"], "model": result["model"]}}

    # Flow manages its own persistent receipt, including interrupted downloads.
    return draw() if channel == "google_flow" else once(ctx, "global-image:" + task, draw)


def asked(ctx, channel, task) -> bool:
    """Whether this channel was asked for the picture `task` and may have made it. A request that certainly made nothing
    does not count."""
    if channel == "google_flow":
        from .flow_media.provider import submitted
        return submitted(ctx, "image", task)
    if channel == "codex_image":
        from .flow_media.codex import submitted
        return submitted(ctx, task)
    return ctx.records.once_get(ctx.run_id, "global-image:" + task) is not None


def lost(ctx, channel, task) -> bool:
    """Whether this channel was asked for the picture `task`, no picture can come of that any more, and it may have been
    charged for. Only a person may have it drawn again (`forget`). Flow looks for its own unfinished pictures."""
    if channel == "codex_image":
        from .flow_media import codex
        return codex.lost(ctx, task)
    return (ctx.records.once_get(ctx.run_id, "global-image:" + task) or {}).get("state") == "started"


def forget(ctx, channel, task) -> None:
    if channel == "codex_image":
        from .flow_media import codex
        codex.forget(ctx, task)
    else:
        ctx.records.once_clear(ctx.run_id, "global-image:" + task)


def video(store, prompt, *, seconds=6, task=None):
    from .flow_media.provider import video as render
    result = render(store, prompt, seconds=seconds, task=task)
    return {"path": str(result.path), "media": result.details}


class _Turn:
    """Provide the existing workflow receipt interface to an in-app agent turn."""
    def __init__(self, store, turn_id, digest):
        from .workflow.records import Records
        self.store = store
        self.turn_id = turn_id
        self.records = Records(store)
        self.run_id = "media-" + digest
        self.path = store.root / "generated_media" / "agent" / digest

    def new_dir(self):
        self.path.mkdir(exist_ok=True, parents=True)
        return self.path

    def check_cancelled(self):
        if (agent_cli.get_live_turn(self.turn_id) or {}).get("status") != "running":
            raise Problem(409, tr("任务已取消"), code="MEDIA_STOPPED")

    def log(self, message):
        agent_cli.append_turn_event(self.turn_id, "status", message)

    def once(self, key, draw):
        state = self.records.once_begin(self.run_id, key)
        if state == "done":
            return self.records.once_get(self.run_id, key)["value"]
        if state != "new":
            raise Problem(409, tr("任务已中断"), code="MEDIA_PENDING")
        value = draw()
        self.records.once_done(self.run_id, key, value)
        return value


# Activity follows a single local tool call, independent of any graph context.
# All provider submission state still belongs to its original durable receipt.
active_turn: ContextVar[_Turn | None] = ContextVar("active_media_turn", default=None)
_locks = [threading.Lock() for _ in range(32)]


def workshop(store, caller, kind, prompt, *, seconds=6, attachments=None):
    """Shared by all five local workshop agents. No provider override or arbitrary file reads."""
    from .flow_media.references import workshop_images
    from . import projects
    scope = caller.get("scope")
    tid = caller.get("turnId")
    turn = agent_cli.get_live_turn(tid) if tid and not caller.get("isRemote") else None
    if scope not in SCOPES or not turn or turn["scope"] != scope or turn["status"] != "running":
        raise Problem(403, tr("不支持的工坊作用域：{scope}", scope=scope), code="MEDIA_LOCAL_TURN")
    if kind not in {"image", "video"} or not prompt.strip() or len(prompt) > 12000:
        raise Problem(422, tr("请输入指令描述"), code="MEDIA_INPUT")
    if kind == "video" and (attachments or seconds not in (4, 6, 8)):
        raise Problem(422, tr("视频时长仅支持 4、6 或 8 秒"), code="MEDIA_INPUT")
    refs = [Path(p) for p in workshop_images(store, attachments)]
    project = projects.current_project()
    ref_ids = [p.name for p in refs]
    identity = [project, tid, scope, kind, prompt.strip(), seconds if kind == "video" else None, ref_ids]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    slot = hashlib.sha256(json.dumps([project, tid, scope, kind]).encode()).hexdigest()
    attempt = int(turn.get("retryCount") or 0)
    # An interrupted CLI can paraphrase its tool arguments on restart. Serialize
    # the handoff per local turn, even if the new text hashes to another key.
    with _locks[int(slot[:2], 16) % len(_locks)]:
        ctx = _Turn(store, tid, key)
        ctx.check_cancelled()
        requested = ctx.run_id
        previous = ctx.records.once_get(requested, "output")
        if previous:
            return previous["value"]
        run = "media-turn-" + slot
        saved = (ctx.records.once_get(run, "request") or {}).get("value") or {}
        if saved and saved.get("key") != key and attempt > saved["attempt"] and saved.get("output"):
            if saved.get("refs") != ref_ids:
                raise Problem(409, tr("任务已中断"), code="MEDIA_REQUEST_CHANGED")
            return saved["output"]
        route = "google_flow" if kind == "video" else image_route(store, cli=turn.get("cli"))
        if saved.get("pending"):
            if (saved["refs"] != ref_ids or saved["route"] != route
                    or (saved["key"] != key and attempt <= saved["attempt"])):
                raise Problem(409, tr("任务已中断"), code="MEDIA_REQUEST_CHANGED")
            key, prompt, seconds = saved["key"], saved["prompt"], saved["seconds"]
            ctx = _Turn(store, tid, key)
        # Retain the exact request only until a result is recorded. No browser
        # credentials or arbitrary local paths are stored in this checkpoint.
        if route == "google_flow":
            ctx.records.once_done(run, "request", {
                "key": key, "attempt": attempt, "pending": True, "route": route,
                "prompt": prompt, "seconds": seconds, "refs": ref_ids,
            })
        token = active_turn.set(ctx)
        try:
            if kind == "video":
                result = video(store, prompt, seconds=seconds, task=key)
            else:
                result = image(ctx, prompt, refs, key, channel=route)
        finally:
            active_turn.reset(token)
        details = result["media"]
        output = {"kind": kind, "path": result["path"], "model": details.get("model"),
                  "provider": details.get("provider"), "credits": details.get("credits")}
        if route == "google_flow":
            ctx.records.once_done(run, "request", {"key": key, "attempt": attempt, "output": output, "refs": ref_ids})
            if requested != ctx.run_id:
                ctx.records.once_done(requested, "output", output)
        ctx.records.once_done(ctx.run_id, "output", output)
        return output


def preferred_image_size(cfg):
    """Largest sheet size a channel protocol is likely to honour without an unnecessary rejection."""
    if not isinstance(cfg, dict):
        return "1024x1024"
    proto = str(cfg.get("protocol") or "").strip().lower()
    base_url = str(cfg.get("baseUrl") or "").strip().lower()
    if proto in ("google_flow", "gemini_image", "gemini", "mcp_image"):
        return "2048x2048"
    if proto in ("openai_image", "openai") and "api.openai.com" not in base_url:
        return "2048x2048"
    return "1024x1024"
