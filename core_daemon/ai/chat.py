"""What a dialogue model is sent and what it says, in each protocol.

`question` asks it one thing, `converse` lets it call our functions. A turn that was not finished is an error in a conversation, where
half a call would be carried out; for a question whoever reads the answer decides (`reading.read`).

All pictures go along at once. A model that refuses that and takes a single one is handed them one after another: it writes down what it
sees, and may have any of them back while it answers (`_Album`).
"""
from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, NamedTuple, Sequence
from urllib.parse import urlsplit

from ..const import const
from ..i18n import tr
from ..store import Problem
from . import channels, net, reading, work
from .agent import Reply

# Tokens for an answer and for each turn of a conversation, where a provider wants to be told. Thinking counts too.
ROOM, TURN_ROOM = 24_000, 16_000
REACHED_S = 20.0  # until a provider is reached at all

REFUSED = "LLM_REQUEST_REFUSED"  # the service took the request for none it can answer

File = tuple[str, bytes]  # its name, "" when nobody speaks of it by name


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    text: str
    pictures: tuple[Path | bytes, ...] = ()


class Words(NamedTuple):
    """An answer. `cut_off`: why the model stopped, when the provider does not say that it was done; for a program always None."""

    text: str
    cut_off: str | None = None


@dataclass(frozen=True)
class Tool:
    """A function the model may call. `schema` describes the arguments; `run` gets them and gives what the model is told."""

    name: str
    description: str
    schema: dict[str, Any]
    run: Callable[[dict[str, Any]], dict[str, Any]]


def is_openai(base_url: str) -> bool:
    """OpenAI's own service, not one that only speaks its protocol."""
    host = urlsplit(base_url).hostname or ""
    return host == "api.openai.com" or host.endswith(".api.openai.com")


# ------------------------------------------------------------------------------------------------ files

_STARTS = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF8", "image/gif"))


IMAGES = frozenset({kind for _, kind in _STARTS} | {"image/webp"})
WAV, MP4 = "audio/wav", "video/mp4"


def media_type(name: str, data: bytes, *, media: bool = False) -> str:
    """What the content is, whatever the file is called."""
    if media and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        import soundfile

        try:
            info = soundfile.info(io.BytesIO(data))
            if info.frames > 0 and int.from_bytes(data[4:8], "little") + 8 <= len(data):
                return WAV
        except (ValueError, RuntimeError) as exc:
            raise Problem(422, tr("声音文件无法读取：{name}", name=name), code="ATTACHMENTS") from exc
        raise Problem(422, tr("声音文件无法读取：{name}", name=name), code="ATTACHMENTS")
    if media and data[4:8] == b"ftyp" and b"moov" in data and b"vide" in data and b"mdat" in data:
        return MP4
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    found = next((kind for start, kind in _STARTS if data.startswith(start)), None)
    if found is None:
        if media:
            raise Problem(422, tr("请提供图片、WAV 或 MP4 文件：{name}", name=name), code="ATTACHMENTS")
        raise Problem(422, tr("只能给模型看图片，{name} 不是图片", name=name), code="ATTACHMENTS")
    return found


def contents(files: Iterable[tuple[str, Path | bytes]]) -> list[File]:
    return [(name, given if isinstance(given, bytes) else Path(given).read_bytes()) for name, given in files]


# ------------------------------------------------------------------------------------------------ protocols


@dataclass(frozen=True)
class _Call:
    id: str
    name: str
    arguments: Any


@dataclass(frozen=True)
class _Said:
    """`end`: why the model stopped before it had said everything, None when nothing is missing; a call may be cut off too.
    `own`: its part of the conversation. It goes back unchanged, because providers check the reasoning in it."""

    end: str | None
    texts: list[str]
    calls: list[_Call]
    own: list[Any]


def _unfinished(value: Any, field: str, whole: Sequence[str]) -> str | None:
    """Any other end than one of `whole`, or none given, means that something is missing."""
    return None if value in whole else str(value or f"{field}: null")


class _Protocol:
    """`said` is a conversation as this protocol wants it."""

    path: str
    headers: dict[str, str]
    fixed: dict[str, Any]  # what every request of a conversation carries: a changed one makes a provider refuse its own reasoning
    listed: str  # the field that holds the conversation
    used: tuple[str, tuple[str, ...]] = ("usage", ("total_tokens",))  # where an answer says how many tokens it took

    def __init__(self, channel: Mapping[str, Any], system: str, tools: Sequence[Tool], room: int):
        raise NotImplementedError

    def user(self, text: str, files: Sequence[File]) -> list[Any]:
        raise NotImplementedError

    def read(self, body: Any) -> _Said:
        raise NotImplementedError

    def results(self, done: Sequence[tuple[_Call, dict[str, Any]]]) -> list[Any]:
        raise NotImplementedError


def _encoded(files: Sequence[File], *, media: bool = False) -> list[tuple[str, str, str]]:
    return [(name, media_type(name, data, media=media), base64.b64encode(data).decode("ascii")) for name, data in files]


def _as_text(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False)


class _Completions(_Protocol):
    """OpenAI's chat completions, which most other services and Ollama speak too."""

    path, listed = "/chat/completions", "messages"

    def __init__(self, channel, system, tools, room):
        self.headers = {"Authorization": f"Bearer {channel['apiKey']}"} if channel.get("apiKey") else {}
        # No `temperature` in any protocol, and no limit here: models that think refuse them.
        self.fixed = {"model": channel["model"]}
        if tools:
            self.fixed |= {"tool_choice": "auto", "tools": [{"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.schema}} for tool in tools]}
        self._system = [{"role": "system", "content": system}] if system else []

    def user(self, text, files):
        content: Any = text
        if files:
            content = [{"type": "text", "text": text}]
            for name, kind, data in _encoded(files):
                content += [*([{"type": "text", "text": name}] if name else []), {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}}]
        return [*self._system, {"role": "user", "content": content}]

    def read(self, body):
        choice = body["choices"][0]
        message = choice.get("message") or {}
        calls = [(call.get("id"), call.get("function") or {}) for call in message.get("tool_calls") or []]
        return _Said(_unfinished(choice.get("finish_reason"), "finish_reason", ("stop", "tool_calls", "eos")),  # SiliconFlow also writes `eos`
                     [str(message.get("content") or message.get("refusal") or "")],
                     [_Call(str(known or wanted.get("name")), str(wanted.get("name") or ""), wanted.get("arguments")) for known, wanted in calls], [message])

    def results(self, done):
        return [{"role": "tool", "tool_call_id": call.id, "content": _as_text(result)} for call, result in done]


class _Responses(_Protocol):
    """OpenAI itself, for a conversation: since GPT-5.4 its models think and call functions together only here."""

    path, listed = "/responses", "input"

    def __init__(self, channel, system, tools, room):
        self.headers = {"Authorization": f"Bearer {channel['apiKey']}"}
        self.fixed = {"model": channel["model"], "instructions": system,
                      "tools": [{"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.schema, "strict": False}
                                for tool in tools],
                      "store": False}  # the conversation stays here: every request carries all of it, the model's reasoning included

    def user(self, text, files, *, media=False):
        parts = [{"type": "input_text", "text": text}]
        for name, kind, data in _encoded(files, media=media):
            if media and name:
                parts.append({"type": "input_text", "text": name})
            url = f"data:{kind};base64,{data}"
            if kind == WAV:
                parts.append({"type": "input_audio", "audio_url": url})
            elif kind in IMAGES:
                parts.append({"type": "input_image", "image_url": url})
            else:
                raise unsupported(kind)
        return [{"role": "user", "content": parts}]

    def read(self, body):
        output = body.get("output") or []
        why = body.get("incomplete_details") or body.get("error") or {}
        return _Said(None if body.get("status") == "completed" else str(why.get("reason") or why.get("message") or f"status: {body.get('status')}"),
                     [str(part.get("text") or part.get("refusal") or "") for item in output if item.get("type") == "message"
                      for part in item.get("content") or []],
                     [_Call(item["call_id"], str(item.get("name") or ""), item.get("arguments"))
                      for item in output if item.get("type") == "function_call"], output)

    def results(self, done):
        return [{"type": "function_call_output", "call_id": call.id, "output": _as_text(result)} for call, result in done]


class _Anthropic(_Protocol):
    path, listed = "/v1/messages", "messages"
    used = "usage", ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")

    def __init__(self, channel, system, tools, room):
        self.headers = {"x-api-key": channel.get("apiKey") or "", "anthropic-version": "2023-06-01"}
        self.fixed = {"model": channel["model"], "max_tokens": room, **({"system": system} if system else {}),
                      **({"tools": [{"name": tool.name, "description": tool.description, "input_schema": tool.schema} for tool in tools]} if tools else {})}

    def user(self, text, files):
        content = []
        for name, kind, data in _encoded(files):
            content += [*([{"type": "text", "text": name}] if name else []),
                        {"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}}]
        return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]

    def read(self, body):
        blocks = body["content"]
        return _Said(_unfinished(body.get("stop_reason"), "stop_reason", ("end_turn", "tool_use")),
                     [str(block.get("text") or "") for block in blocks if block.get("type") == "text"],
                     [_Call(str(block.get("id")), str(block.get("name") or ""), block.get("input") or {}) for block in blocks if block.get("type") == "tool_use"],
                     [{"role": "assistant", "content": blocks}])

    def results(self, done):
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": _as_text(result)} for call, result in done]}]


class _Gemini(_Protocol):
    listed = "contents"
    used = "usageMetadata", ("totalTokenCount",)

    def __init__(self, channel, system, tools, room):
        self.path = f"/v1beta/models/{channel['model']}:generateContent"
        self.headers = {"x-goog-api-key": channel.get("apiKey") or ""}
        self._role = {"role": "user"} if tools else {}  # only a conversation has turns
        self.fixed = {**({"systemInstruction": {"parts": [{"text": system}]}} if system else {}),
                      **({"tools": [{"functionDeclarations": [{"name": tool.name, "description": tool.description, "parameters": tool.schema}
                                                              for tool in tools]}]} if tools else {})}

    def user(self, text, files, *, media=False):
        parts: list[dict[str, Any]] = [{"text": text}]
        for name, kind, data in _encoded(files, media=media):
            parts += [*([{"text": name}] if name else []), {"inline_data": {"mime_type": kind, "data": data}}]
        return [{**self._role, "parts": parts}]

    def read(self, body):
        first = body["candidates"][0]
        parts = (first.get("content") or {}).get("parts") or []
        wanted = [part["functionCall"] for part in parts if "functionCall" in part]
        return _Said(_unfinished(first.get("finishReason"), "finishReason", ("STOP",)), [part["text"] for part in parts if part.get("text")],
                     [_Call(call.get("id") or "", str(call.get("name") or ""), call.get("args") or {}) for call in wanted], [{"role": "model", "parts": parts}])

    def results(self, done):
        return [{"role": "user", "parts": [{"functionResponse": {**({"id": call.id} if call.id else {}), "name": call.name, "response": result}}
                                           for call, result in done]}]


def _protocol(channel: Mapping[str, Any], system: str = "", tools: Sequence[Tool] = (), *, room: int) -> _Protocol:
    name = channel["protocol"]
    if tools and name == "openai" and is_openai(channel["baseUrl"]):
        return _Responses(channel, system, tools, room)
    known = {"openai": _Completions, "ollama": _Completions, "anthropic": _Anthropic, "gemini": _Gemini}
    if name not in known:
        raise Problem(422, tr("不支持的模型协议：{protocol}", protocol=name), code="CHANNEL_UNUSABLE")
    return known[name](channel, system, tools, room)


# ------------------------------------------------------------------------------------------------ asking


def _answer(ctx: Any, channel: Mapping[str, Any], protocol: _Protocol, said: list[Any], *, timeout: float, connect: float | None = None) -> _Said:
    reply = net.send(ctx, "POST", channel["baseUrl"].rstrip("/") + protocol.path, key=channel.get("apiKey") or "", headers=protocol.headers,
                     body={**protocol.fixed, protocol.listed: said}, timeout=timeout, connect=connect)
    unusable = tr("LLM 接口返回 HTTP {code}：{body}", code=reply.status, body=reply.said)
    if reply.status in (400, 404, 413, 415, 422):  # the request itself was not taken, as by a model that sees no pictures
        raise Problem(503, unusable, code=REFUSED)
    if not reply.ok:
        raise reply.problem(503, unusable, "CHANNEL_UNUSABLE")
    _count(ctx, protocol, reply.body)
    try:
        return protocol.read(reply.body)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise Problem(503, unusable, code="CHANNEL_UNUSABLE") from exc


def _count(ctx: Any, protocol: _Protocol, body: Any) -> None:
    """Counts the request against the cap of the run it belongs to. A service that reports no numbers cannot be counted."""
    place, names = protocol.used
    used = body.get(place) if isinstance(body, dict) else None
    if isinstance(used, dict) and (tokens := sum(used[name] for name in names if isinstance(used.get(name), int))):
        ctx.spend("tokens", tokens)


def _nothing_said() -> Problem:
    return Problem(503, tr("LLM 返回结果为空"), code="CHANNEL_UNUSABLE")


def _cut_off(reason: str) -> Problem:
    return Problem(502, tr("模型没有答完（{reason}）。可以换个说法，或把要求拆成几步，再试一次。", reason=reason), code="ANSWER_CUT_OFF")


def unsupported(kind: str) -> Problem:
    return Problem(422, tr("当前通道没有可用的 {kind} 输入，未完成媒体评审。", kind=kind), code="MEDIA_UNSUPPORTED")


def channel_types(channel: Mapping[str, Any]) -> frozenset[str]:
    """Formats the protocol can send. The model or proxy can still refuse a request."""
    if channel["protocol"] == "gemini":
        return IMAGES | {WAV, MP4}
    if channel["protocol"] == "openai" and is_openai(channel["baseUrl"]):
        return IMAGES | {WAV}
    return IMAGES


def question(ctx: Any, channel: Mapping[str, Any], text: str, files: Sequence[File] = (), *, seconds: float, room: int = ROOM,
             notes: list[str] | None = None, media: bool = False) -> Words:
    """What the model says to it. A service that is overloaded or breaks off is asked again (`net.patiently`).

    `notes`: a list of the caller for further questions about the same `files`. It gets what the model wrote down when it could only be
    shown one picture at a time, so that it need not look at them all again."""
    if media:  # A video or recording must never be split up as an album of stills.
        return _asked(ctx, channel, text, files, seconds=seconds, room=room, media=True)
    album = _Album(ctx, channel, files, seconds, room, notes, ends=None if ctx.run_id else time.monotonic() + seconds)
    if not album.needed:
        try:
            return _asked(ctx, channel, text, files, seconds=seconds, room=room)
        except Problem as exc:
            if not album.instead_of(exc, text):
                raise
    return album.answer(text)


def _asked(ctx: Any, channel: Mapping[str, Any], text: str, files: Sequence[File], *, seconds: float, room: int, media: bool = False) -> Words:
    if media and channel["protocol"] == "openai" and is_openai(channel["baseUrl"]):
        protocol: _Protocol = _Responses(channel, "", (), room)
    else:
        protocol = _protocol(channel, room=room)
    if media and isinstance(protocol, (_Gemini, _Responses)):
        said = protocol.user(text, files, media=True)
    else:
        said = protocol.user(text, files)

    def ask(left: float) -> Words:
        answer = _answer(ctx, channel, protocol, said, timeout=left)
        words = "".join(answer.texts)
        if not words.strip():
            raise _cut_off(answer.end) if answer.end is not None else _nothing_said()
        return Words(words, answer.end)

    return net.patiently(ctx, channel["name"], seconds, ask)


_SINGLE: set[tuple[str, str]] = set()  # models that refused several pictures and took one of them, since the application was started


class _Album:
    """Pictures for a model that takes only one with a request. It is handed each, with the request it belongs to, and writes down what it
    sees. It answers from its notes, and may have any picture in front of it again."""

    def __init__(self, ctx: Any, channel: Mapping[str, Any], files: Sequence[File], seconds: float, room: int, notes: list[str] | None = None,
                 *, ends: float | None = None):
        """`seconds` are for each answer; `ends`: when all of them have to be there."""
        self._ctx, self._channel, self._files, self._room = ctx, channel, files, room
        self._notes = [] if notes is None else notes
        self._model, self._seconds, self._ends = (channel["baseUrl"], channel["model"]), seconds, ends
        self._names = [f"picture {number}" + (f" ({name})" if name else "") for number, (name, _) in enumerate(files, 1)]

    @property
    def needed(self) -> bool:
        return len(self._files) > 1 and self._model in _SINGLE

    def instead_of(self, refusal: Problem, text: str) -> bool:
        """Whether the model took one picture after it refused the request with all of them."""
        if refusal.code != REFUSED or len(self._files) < 2 or self.needed:
            return False
        try:
            self._look(text)
        except Problem as exc:
            if exc.code == REFUSED:  # not for the number of its pictures
                return False
            raise
        _SINGLE.add(self._model)
        return True

    def see(self, text: str) -> str:
        """The notes on all pictures, for the request `text`."""
        while len(self._notes) < len(self._files):
            self._look(text)
        told = "\n\n".join(f"Your notes on {name}:\n{note}" for name, note in zip(self._names, self._notes))
        return f"This request comes with {len(self._files)} pictures. You were shown them one at a time and wrote down what you saw.\n\n{told}"

    def answer(self, text: str) -> Words:
        text, shown = f"{text}\n\n{self.see(text)}", ()
        for _ in self._files:
            said = self._ask(f"{text}\n\n{_BACK}", shown)
            number = _wanted(said, len(self._files))
            if number is None:
                return said
            shown = (self._files[number - 1],)
            self._ctx.log(tr("模型要再看一次第 {n} 张图", n=number))
        return self._ask(text, shown)

    def tool(self) -> Tool:
        """For a conversation: a look at one of the pictures with a question that comes up in it."""
        def look(asked: dict[str, Any]) -> dict[str, Any]:
            number, what = asked.get("number"), asked.get("question")
            if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= len(self._files):
                return {"ok": False, "error": f"number has to be a whole number from 1 to {len(self._files)}"}
            if not isinstance(what, str) or not what.strip():
                return {"ok": False, "error": "question has to say what you want to know about the picture"}
            return {"ok": True, "seen": self._ask(f"This is {self._names[number - 1]}. {what}", (self._files[number - 1],)).text}

        return Tool("look_at_picture", "Look at one of the pictures of this request again, to see what your notes do not say.", {
            "type": "object", "properties": {"number": {"type": "integer", "description": "which picture, counted from 1"},
                                             "question": {"type": "string", "description": "what you want to know about it"}},
            "required": ["number", "question"]}, look)

    def _look(self, text: str) -> None:
        here = len(self._notes)
        if not here:
            self._ctx.log(tr("对话模型「{model}」一次只收一张图，改为把 {n} 张图逐张给它看。它不能把两张图放在一起比，只能靠自己的记录",
                             model=self._channel["model"], n=len(self._files)))
        before = "".join(f"\n\nYour notes on {name}:\n{note}" for name, note in zip(self._names, self._notes))
        self._notes.append(self._ask(
            f"The request below comes with {len(self._files)} pictures, and you can be shown only one at a time: {', '.join(self._names)}. "
            f"This is {self._names[here]}. Do not answer the request yet. Write down what this picture shows of all that the request is about, "
            "exactly enough to work from your notes when the picture is gone: what is where, how large, its shape, colours, light and "
            f"material, and what is different from the pictures before it.{before}\n\nThe request:\n{text}", (self._files[here],)).text)

    def _ask(self, text: str, files: Sequence[File]) -> Words:
        left = self._seconds if self._ends is None else self._ends - time.monotonic()
        if left <= 0:
            raise net.no_answer(TimeoutError(), "", self._seconds)
        return _asked(self._ctx, self._channel, text, files, seconds=left, room=self._room)


_BACK = 'To look at one of the pictures again before you answer, reply with nothing but {"look_at": its number}. Otherwise answer the request now.'


def _wanted(said: Words, most: int) -> int | None:
    """The number of the picture the model wants to see again; None when this is its answer."""
    try:
        data = reading.read(*said)
    except ValueError:
        return None
    number = data.get("look_at") if len(data) == 1 else None
    return number if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= most else None


def converse(ctx: Any, system: str, messages: Sequence[Message], tools: Sequence[Tool], *,
             channel=None, files: Sequence[File] | None = None, room=TURN_ROOM, images=None) -> Reply:
    """A conversation with the dialogue channel the person chose, in which the model calls our functions. For the assistant.

    The last of the `messages` is the one to answer; its pictures and those of `Message`s before it that still matter belong into it.
    A call that cannot be handed to a function is told to `ctx.tool`; what a function did, its `run` knows itself.
    """
    channel = channels.get_active_llm_config(ctx.store) if channel is None else channel
    if channel is None:
        raise Problem(503, tr("还没有设置对话渠道，请在「AI 渠道」里添加"), code="CHANNEL_UNUSABLE")
    *before, now = messages
    pictures = contents(("", one) for one in now.pictures) if files is None else files
    album = _Album(ctx, channel, pictures, const("wait.answer"), room)
    look = album.tool()
    known, used = {tool.name: tool for tool in (*tools, look)}, []

    def begin(text: str, pictures: Sequence[File], tools: Sequence[Tool]) -> tuple[_Protocol, list[Any]]:
        protocol = _protocol(channel, system, tools, room=room)
        return protocol, protocol.user(_after(before, text), pictures)

    def from_notes() -> tuple[_Protocol, list[Any]]:
        with net.limited("wait.answer"):
            return begin(f"{now.text}\n\n{album.see(now.text)}", (), (*tools, look))

    def turn() -> _Said:
        with net.limited("wait.answer") as seconds:
            return _answer(ctx, channel, protocol, said, timeout=seconds, connect=REACHED_S)

    protocol, said = from_notes() if album.needed else begin(now.text, pictures, tools)
    most = const("again.tools")
    for _ in range(most):
        try:
            answer = turn()
        except Problem as exc:
            with net.limited("wait.answer"):
                if used or not album.instead_of(exc, now.text):
                    raise
            protocol, said = from_notes()
            answer = turn()
        if answer.end is not None:
            raise _cut_off(answer.end)
        if not answer.calls:
            text = "\n".join(text for text in answer.texts if text).strip()
            if not text and not used:
                raise _nothing_said()
            return Reply(text, work.by_channel(channel), used)
        done = []
        for call in answer.calls:
            ctx.check_cancelled()  # also between two of them
            done.append((call, _called(ctx, known, call)))
        used += [{"tool": call.name, "ok": result.get("ok")} for call, result in done]
        said += [*answer.own, *protocol.results(done)]
        if images is not None and (drawn := images()):
            # Only trusted tool callbacks can post image bytes. A path in an arbitrary tool result
            # (or in the model's text) never provides authority to read another file.
            label = "Rendered tool output: " + ", ".join(name for name, _ in drawn)
            more = _Album(ctx, channel, drawn, const("wait.answer"), room)
            if more.needed():
                with net.limited("wait.answer"):
                    said += protocol.user(label + "\n" + more.see(label), ())
            else:
                said += protocol.user(label, drawn)
    return Reply(tr("这一轮调用工具的次数用完了（最多 {n} 次，可以在「设置 → 运行限制」里改），要求还没有做完。已经做好的部分会保留，发送「继续」可以接着做。", n=most),
                 work.by_channel(channel), used)


def _after(before: Sequence[Message], text: str) -> str:
    """The request, after what was said before it. Earlier answers are told, not sent as turns of the model: providers want such a
    turn back with the reasoning that belongs to it, and that is not kept."""
    names = {"user": "User", "assistant": "Assistant"}
    told = [f"{names[message.role]}: {message.text}" for message in before if message.text]
    return "\n".join(["Earlier in this conversation:", *told, "", "The user now says:", text]) if told else text


def _called(ctx: Any, tools: Mapping[str, Tool], call: _Call) -> dict[str, Any]:
    arguments, problem = call.arguments, None
    if isinstance(arguments, str):  # some protocols have the model write them as JSON
        try:
            arguments = json.loads(arguments)
        except ValueError as exc:
            problem = f"Invalid JSON arguments for tool {call.name}: {exc}"
    if call.name not in tools:
        problem = f"There is no tool {call.name}; there are: {', '.join(tools)}"
    elif problem is None and not isinstance(arguments, dict):
        problem = f"Tool {call.name} arguments must be a JSON object"
    if problem is None:
        return tools[call.name].run(arguments)
    ctx.tool(call.name, problem, False)
    return {"ok": False, "error": problem}
