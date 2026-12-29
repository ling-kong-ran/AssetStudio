"""One isolated media question over ACP stdio. No client tools, permissions, history or access to the project."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .. import agent_files, run_program
from ..i18n import tr
from ..store import Passing, Problem
from . import chat, commands, net, programs, work


def _failed(detail: str) -> Problem:
    return Problem(502, tr("没有完成媒体评审：{detail}", detail=detail), code="MEDIA_REVIEW_FAILED")


def _request(number: int, method: str, **params: Any) -> bytes:
    return (json.dumps(dict(jsonrpc="2.0", id=number, method=method, params=params), ensure_ascii=False) + "\n").encode()


class _Question:
    """JSON-RPC over newline-delimited stdio. Check capabilities and session model before releasing bytes."""

    def __init__(self, folder: Path, model: str, text: str, files: Sequence[chat.File]):
        self.folder, self.model, self.text, self.files = folder, model, text, files
        self.parts: list[str] = []
        self.blocks: list[dict[str, Any]] = []
        self.session = ""
        self.expected = 1
        self.done = False
        self.tokens = 0

    def prompt(self) -> bytes:
        self.expected = 4
        return _request(4, "session/prompt", sessionId=self.session, prompt=self.blocks)

    def exchange(self, line: str) -> bytes | None:
        try:
            return self._next(json.loads(line))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise _failed(tr("评审通道返回了无效的消息。")) from exc

    def _next(self, message: dict[str, Any]) -> bytes | None:
        if "method" in message:
            if "id" in message:  # the client offers neither fs/terminal nor permission grants
                raise _failed(tr("评审请求了未授权的操作。"))
            if message["method"] == "session/update" and message["params"]["sessionId"] == self.session:
                update = message["params"]["update"]
                if update["sessionUpdate"] == "tool_call":
                    raise _failed(tr("评审请求了未授权的操作。"))
                if self.expected == 4 and update["sessionUpdate"] == "agent_message_chunk" and update["content"]["type"] == "text":
                    self.parts.append(update["content"]["text"])
            return b""
        if message["id"] != self.expected or self.done:
            raise _failed(tr("评审通道返回了无效的消息。"))
        if "error" in message:
            raise _failed(str(message["error"]["message"]))
        result = message["result"]
        if self.expected == 1:
            if result["protocolVersion"] != 1:
                raise _failed(tr("评审通道的协议版本不兼容。"))
            caps = result["agentCapabilities"].get("promptCapabilities", {})
            self.blocks.append({"type": "text", "text": self.text})
            for number, (name, kind, data) in enumerate(chat._encoded(self.files, media=True)):
                capability = {chat.WAV: "audio", chat.MP4: "embeddedContext"}.get(kind, "image")
                if caps.get(capability) is not True:
                    raise chat.unsupported(kind)
                if name:
                    self.blocks.append({"type": "text", "text": name})
                if capability == "embeddedContext":
                    self.blocks.append({"type": "resource", "resource": {
                        "uri": (self.folder / f"{number}.mp4").as_uri(), "mimeType": kind, "blob": data}})
                else:
                    self.blocks.append({"type": capability, "mimeType": kind, "data": data})
            self.expected = 2
            return _request(2, "session/new", cwd=str(self.folder), mcpServers=[])
        if self.expected == 2:
            self.session = result["sessionId"]
            models = result.get("models", {})
            active = models.get("currentModelId")
            if self.model and active != self.model:
                # An empty catalogue can occur while a provider reconnects. No prompt has been sent.
                if models.get("availableModels") == [] and not active:
                    raise Passing(503, tr("评审会话返回的模型列表为空，无法确认所选模型 {model}。", model=self.model),
                                  code="MEDIA_REVIEW_FAILED")
                if self.model not in {entry["modelId"] for entry in models.get("availableModels", [])}:
                    raise _failed(tr("当前会话无法确认所选模型 {model}。", model=self.model))
                self.expected = 3
                return _request(3, "session/set_model", sessionId=self.session, modelId=self.model)
            if active:
                self.model = active
            return self.prompt()
        if self.expected == 3:
            return self.prompt()
        if result["stopReason"] != "end_turn":
            raise _failed(str(result["stopReason"]))
        usage = result.get("usage")
        if usage and isinstance(usage.get("totalTokens"), int):
            self.tokens = usage["totalTokens"]
        self.done = True
        return None


def question(ctx: Any, helper: work.Helper, exe: str, text: str, files: Sequence[chat.File], seconds: float) -> tuple[chat.Words, str]:
    args = programs.PROGRAMS[helper.id].acp
    if not args:
        raise chat.unsupported(", ".join(sorted({chat.media_type(name, data, media=True) for name, data in files})))
    folder = agent_files.make_scratch_dir(ctx.store, "question_")
    try:
        request = _Question(folder.resolve(), helper.model, text, files)
        with work.ends_with_the_app(ctx):
            code, _, err, late = run_program.run(
                [exe, *args, *commands.effort_args(helper.id, work.node_options(ctx, helper.id).get("effort"))],
                cwd=folder, env=programs.build_isolated_env(cli_name=helper.id),
                stdin_bytes=_request(1, "initialize", protocolVersion=1, clientCapabilities={},
                                     clientInfo={"name": "AssetStudio", "version": "1"}),
                exchange=request.exchange, timeout=seconds, cancel_event=ctx.cancel)
        ctx.check_cancelled()
        if request.tokens:
            ctx.spend("tokens", request.tokens)
        if late:
            raise net.no_answer(TimeoutError(), helper.label, seconds)
        words = "".join(request.parts)
        if code or not request.done or not words.strip():
            raise _failed(run_program.text(err).strip() or tr("没有收到完整的评审答复。"))
        return chat.Words(words), request.model
    except OSError as exc:
        ctx.check_cancelled()
        raise _failed(str(exc)) from exc
    finally:
        agent_files.remove_work_dir(folder)
