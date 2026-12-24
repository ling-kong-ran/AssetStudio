"""Shared image and video capabilities used by workflows and local workshop turns.

Provider credentials never enter a graph, agent prompt or MCP response.
"""
from __future__ import annotations

import base64
from contextvars import ContextVar
import hashlib
import io
import json
from pathlib import Path
import threading

from PIL import Image

from . import agent_cli, live_turns, mcp_scopes
from .ai import agent_pictures, channels, image_channels
from .i18n import tr
from .store import Problem


def image_route(store, *, cli=None):
    """Who draws pictures now: the channel of the settings, else "agent", the program `cli` or the selected one, and
    "default" when no program can be started either. Whether a program is able to draw turns out when it is asked."""
    cfg = channels.get_active_image_config(store)
    if cfg:
        return "google_flow" if cfg["protocol"] == "google_flow" else "image_channel"
    return "agent" if _an_agent(store, cli) else "default"


def _an_agent(store, cli):
    try:
        return bool(agent_cli.resolve_cli(store, cli))
    except Problem as exc:
        if exc.code in ("NO_AGENT_CLI", "AGENT_CLI_UNRESTRICTED"):
            return False
        raise


def configured_image(store, prompt, refs=(), *, task=None, cli=None, ctx=None):
    """One picture, for drawings, drafts and texture layers: from the channel of the settings, and without one from the agent
    program `cli`, by default the selected one (see `ai/agent_pictures.py`). `ctx`: the run or turn it is for.

    A channel is asked once, at the size it is set to. `warning` in the answer: the provider drew it smaller.
    `task` names what the picture is for: asked for it again, Google Flow first looks whether it has finished it by now.
    """
    cfg = channels.get_active_image_config(store)
    if not cfg:
        if not _an_agent(store, cli):
            raise Problem(422, tr("不支持的贴图渠道"), code="MEDIA_SOURCE")
        return agent_pictures.picture(store, prompt, refs, cli=cli, ctx=ctx)
    flow = cfg["protocol"] == "google_flow"
    size = preferred_image_size(cfg)
    try:
        if refs or flow:
            result = image_channels.generate_conditioned_image(store, prompt, list(refs), size=size, task_id=task)
        else:
            drawn = image_channels.generate_image_direct(
                protocol=cfg["protocol"], base_url=cfg["baseUrl"], api_key=cfg["apiKey"],
                model=cfg["model"], prompt=prompt, size=size)
            encoded = str(drawn.get("imageBase64") or "").split(",", 1)[-1]
            result = {"source": "byok", "imageBytes": base64.b64decode(encoded),
                      "model": drawn.get("model") or cfg.get("model") or "",
                      "channelName": cfg.get("name") or cfg.get("id") or ""}
    except Exception as exc:
        if getattr(exc, "code", None) == "IMAGE_REFUSED":
            raise _about_size(exc, size) from exc
        if flow or isinstance(exc, Problem):  # Flow words its own errors, and stops here when a run is cancelled
            raise
        raise not_drawn(exc, lambda reason: tr("生图渠道出错（{reason}）", reason=reason)) from exc
    warning = _smaller(result["imageBytes"], size, flow)
    return {**result, "warning": warning} if warning else result


def not_drawn(exc, said):
    """`exc`, which stopped a picture, as the error a person reads. `said` words it around the reason."""
    return Problem(getattr(exc, "status", 502), said(str(exc) or type(exc).__name__), code=getattr(exc, "code", None),
                   extra=getattr(exc, "extra", None))


def _shown(size):
    return size.replace("x", " × ")


def _about_size(exc, size):
    """The provider's own error, with the size it was asked for and where to change that."""
    return Problem(exc.status, tr(
        "生图渠道没有画出 {size} 的图片。如果它画不了这个尺寸，请在「设置 → AI 模型与密钥」里给这个渠道选它支持的图片尺寸，再重试。渠道的答复：{reason}",
        size=_shown(size), reason=str(exc)), code=exc.code, extra=exc.extra)


def _smaller(data, size, flow):
    try:
        with Image.open(io.BytesIO(data)) as picture:
            width, height = picture.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None  # not a picture that can be read: whoever uses it says so
    # Another aspect ratio at the same resolution has fewer pixels, not less detail.
    if max(width, height) >= max(int(side) for side in size.split("x")):
        return None
    found = {"got": f"{width} × {height}", "size": _shown(size)}
    if flow:  # it has no setting for the size
        return tr("Google Flow 画出的图片是 {got}，比要求的 {size} 小，细节会少一些。可以在「设置 → AI 模型与密钥」里给它换一个图像模型。", **found)
    return tr("生图渠道画出的图片是 {got}，比要求的 {size} 小，细节会少一些。可以在「设置 → AI 模型与密钥」里给这个渠道换模型，或改它的图片尺寸。", **found)


def tell(ctx, task, warning, **where):
    """Has the page of a run mention that the picture `task` came out smaller than asked for. Whether it already does is read
    from the page itself: going back to a step takes its notes away, but the step uses the same picture again."""
    picture = {"picture": task}
    if warning and all(known.get("anchor") != picture for known in ctx.records.doubts(ctx.root_run_id)):
        ctx.doubt({"what": warning, "anchor": picture, **where})


def made(ctx, task):
    """The finished picture `task` as `image` gave it, whoever drew it; None when there is none."""
    found = ctx.records.once_get(ctx.run_id, "global-image:" + task) or {}
    return found["value"] if found.get("state") == "done" else None


def image(ctx, prompt, refs, task, *, cli=None):
    """The picture `task`: the finished one when a run goes on, else a new one from whoever draws now (`image_route`).
    In the answer, `channel` is who drew it; `warning`: see `configured_image`."""
    from .references import GENERATED, clean_image

    if (finished := made(ctx, task)) is not None:
        return finished
    store = ctx.store
    drawn = configured_image(store, prompt, refs, task=task, cli=cli, ctx=ctx)
    target = ctx.new_dir() / "original.png"
    target.write_bytes(drawn["imageBytes"])
    sanitized = clean_image(store, target, **GENERATED)
    target.write_bytes(sanitized.read_bytes())
    result = {"path": str(target), "channel": drawn["source"] if drawn["source"] in ("google_flow", "agent") else "image_channel",
              "warning": drawn.get("warning"),
              "media": drawn.get("media") or {"provider": drawn["channelName"], "model": drawn["model"]}}
    ctx.records.once_done(ctx.run_id, "global-image:" + task, result)
    return result


def video(store, prompt, *, seconds=6, task=None):
    from .flow_media.provider import video as render
    result = render(store, prompt, seconds=seconds, task=task)
    return {"path": str(result.path), "media": result.details}


class _Turn:
    """What `image` and Google Flow need of a run, for an in-app agent turn."""
    def __init__(self, store, turn_id, digest):
        from .workflow.records import Records
        self.store = store
        self.turn_id = turn_id
        self.records = Records(store)
        self.run_id = "media-" + digest
        self.path = store.root / "generated_media" / "agent" / digest
        self.cancel = live_turns.stop_event(turn_id)

    def new_dir(self):
        self.path.mkdir(exist_ok=True, parents=True)
        return self.path

    def check_cancelled(self):
        if (live_turns.get(self.turn_id) or {}).get("status") != "running":
            raise Problem(409, tr("任务已取消"), code="MEDIA_STOPPED")

    def log(self, message):
        live_turns.append_event(self.turn_id, "status", message)

    def spend(self, kind, amount):
        """A turn has no limit to keep to."""


# Activity follows a single local tool call, independent of any graph context.
active_turn: ContextVar[_Turn | None] = ContextVar("active_media_turn", default=None)
_locks = [threading.Lock() for _ in range(32)]


def workshop(store, caller, kind, prompt, *, seconds=6, attachments=None):
    """Shared by all five local workshop agents. No provider override or arbitrary file reads."""
    from .references import workshop_images
    from . import projects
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
    project = projects.current_project()
    ref_ids = [p.name for p in refs]
    identity = [project, tid, scope, kind, prompt, seconds if kind == "video" else None, ref_ids]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    # The same call again, such as after its answer was lost, gets the finished result.
    with _locks[int(key[:2], 16) % len(_locks)]:
        ctx = _Turn(store, tid, key)
        ctx.check_cancelled()
        previous = ctx.records.once_get(ctx.run_id, "output")
        if previous:
            return previous["value"]
        call = {"kind": kind, "prompt": prompt, **({"seconds": seconds} if kind == "video" else {}),
                **({"attachments": attachments} if attachments else {})}
        live_turns.note_media_call(tid, call)
        token = active_turn.set(ctx)
        try:
            if kind == "video":
                result = video(store, prompt, seconds=seconds, task=key)
            else:
                result = image(ctx, prompt, refs, key, cli=turn.get("cli"))
        finally:
            active_turn.reset(token)
        details = result["media"]
        if result.get("warning"):
            ctx.log(result["warning"])
        output = {"kind": kind, "path": result["path"], "model": details.get("model"),
                  "provider": details.get("provider"), "credits": details.get("credits"),
                  **({"warning": result["warning"]} if result.get("warning") else {})}
        ctx.records.once_done(ctx.run_id, "output", output)
        live_turns.note_media_call(tid, call, output["path"])
        return output


def preferred_image_size(cfg):
    """The size a channel draws at: what the person set, else the one the current models of every provider draw."""
    return cfg.get("imageSize") or "2048x2048"
