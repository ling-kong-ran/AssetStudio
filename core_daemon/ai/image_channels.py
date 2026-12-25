"""Pictures from the channel the person set up: OpenAI's protocol, Gemini's, or the picture tool of an MCP server."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Sequence, TypeVar

import anyio
import httpx
from PIL import Image

from . import net
from ..const import const
from ..i18n import tr
from ..store import Problem

T = TypeVar("T")


@dataclass(frozen=True)
class Drawn:
    data: bytes = field(repr=False)
    model: str


def request(
    ctx: Any,
    protocol: str,
    address: str,
    key: str,
    model: str,
    prompt: str,
    *,
    size: str,
    references: Sequence[bytes] = (),
    clear: bool = False,
    tool_inputs: ToolInputs | None = None,
    seconds: float | None = None,
) -> Drawn:
    """One picture, asked for once and at `size`. `references` are PNG files. `clear`: nothing around what it shows. The tool of an MCP
    server has no field for that, there the prompt has to say it. `tool_inputs`: what the person said about the inputs of that tool.

    A provider that does not draw it answers with its own error, code IMAGE_REFUSED when the size may be the reason."""
    said = tool_inputs or ToolInputs()
    draw = {"openai_image": _openai, "gemini_image": _gemini, "mcp_image": lambda *given: _mcp(*given, said)}.get(protocol)
    if draw is None:
        raise Problem(422, tr("不支持的生图协议：{proto}（可选：{allowed}）", proto=protocol, allowed="openai_image, gemini_image, mcp_image"))
    address = address.strip().rstrip("/")
    if not address or (protocol != "mcp_image" and not key):
        raise Problem(422, tr("生图渠道缺少接口地址或 API Key"))
    if not model and protocol != "mcp_image":  # there it is the name of the tool, and the error lists those of the server
        raise Problem(422, tr("这个生图渠道没有填模型。请在「设置 → AI 模型与密钥」里给它填上模型，再重试。"))
    return draw(ctx, address, key, model, prompt, size, references, clear, const("wait.picture") if seconds is None else seconds)


def can_be_clear(protocol: str) -> bool:
    """Whether a picture without a ground can be asked for. Of the tool of an MCP server that is known once it was asked. Gemini, on its own
    and behind Google Flow, always draws a ground."""
    return protocol in ("openai_image", "mcp_image")


def _refused(reply: net.Reply, text: str) -> Problem:
    """No login, no credit and a rate limit have nothing to do with the size asked for; the other answers may."""
    return reply.problem(502 if reply.status >= 500 else reply.status, text,
                         "IMAGE_REFUSED" if reply.status in (400, 422) or reply.status >= 500 else None)


def _sides(size: str) -> tuple[int, int]:
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", size):
        raise Problem(422, tr("无效的图像尺寸格式：{size}（需为 宽x高，例如 1024x1024）", size=size))
    width, height = size.split("x")
    return int(width), int(height)


def _decoded(text: Any) -> bytes:
    try:
        return base64.b64decode(text)
    except (TypeError, ValueError) as exc:
        raise Problem(502, tr("图像模型返回的图片不能用")) from exc


def _openai(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], clear: bool, seconds: float) -> Drawn:
    headers = {"Authorization": f"Bearer {key}"}
    ground = {"background": "transparent"} if clear else {}
    if references:
        name = "image" if len(references) == 1 else "image[]"
        reply = net.send(ctx, "POST", address if address.endswith("/images/edits") else f"{address}/images/edits", key=key, headers=headers,
                         form={"model": model, "prompt": prompt, "size": size, "n": "1", **ground},
                         files=[(name, (f"ref_{i}.png", data, "image/png")) for i, data in enumerate(references)], timeout=seconds)
    else:
        # No `response_format`: OpenAI's current models refuse it. An answer with an address is read below.
        reply = net.send(ctx, "POST", address if address.endswith("/images/generations") else f"{address}/images/generations", key=key,
                         headers=headers, body={"model": model, "prompt": prompt, "n": 1, "size": size, **ground}, timeout=seconds)
    if not reply.ok:
        raise _refused(reply, tr("OpenAI 生图接口失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said))
    body = reply.body
    made = body.get("data") if isinstance(body, dict) else None
    if not isinstance(made, list) or not made:
        raise Problem(502, tr("OpenAI 生图接口未返回图像数据"))
    first = made[0] if isinstance(made[0], dict) else {}
    if first.get("b64_json"):
        return Drawn(_decoded(first["b64_json"]), model)
    if first.get("url"):
        return Drawn(net.fetch_picture(ctx, str(first["url"])), model)
    raise Problem(502, tr("OpenAI 生图响应缺少 b64_json 或 url"))


def _gemini(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], clear: bool, seconds: float) -> Drawn:
    if clear:
        raise ValueError("Gemini draws no picture without a ground")  # `can_be_clear` says so
    # It draws a square of about a thousand pixels unless it is told otherwise.
    width, height = _sides(size) if size else (0, 0)
    side, common = max(width, height), math.gcd(width, height)
    tier = "4K" if side >= 4096 else "2K" if side >= 2048 else None
    wanted = {**({"imageSize": tier} if tier else {}), **({"aspectRatio": f"{width // common}:{height // common}"} if width != height else {})}
    parts = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(data).decode("ascii")}} for data in references]
    reply = net.send(ctx, "POST", f"{address}/v1beta/models/{model}:generateContent", key=key, headers={"x-goog-api-key": key}, body={
        "contents": [{"parts": [*parts, {"text": prompt}]}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"], **({"imageConfig": wanted} if wanted else {})}},
        timeout=seconds)
    if not reply.ok:
        raise _refused(reply, tr("Gemini 生图接口失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said))
    body = reply.body
    for answer in (body.get("candidates") or () if isinstance(body, dict) else ()):
        for part in (answer.get("content") or {}).get("parts") or () if isinstance(answer, dict) else ():
            if not isinstance(part, dict) or part.get("thought"):
                continue  # a sketch the model made on its way to the picture
            inline = part.get("inlineData") or part.get("inline_data") or {}  # relays written in Python answer with the second
            if inline.get("data"):
                return Drawn(_decoded(inline["data"]), model)
    raise Problem(502, tr("Gemini 生图接口未返回图像内容"))


# ------------------------------------------------------------------------------------------------ the picture tool of an MCP server

GOODBYE_S = 5.0  # for a server to hear that its session is over, once the picture is here


async def _listed(session: Any) -> list[Reading]:
    return [read(tool) for tool in (await session.list_tools()).tools]


def tools(address: str, key: str) -> list[Reading]:
    """The tools of the server, and what their inputs take."""
    return _with_server(None, address, key, _listed, const("wait.picture"))


def _mcp(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], clear: bool, seconds: float,
         said: ToolInputs) -> Drawn:
    async def draws(session: Any) -> Any:
        return await session.call_tool(model, _arguments(_chosen(await _listed(session), model), said, prompt, size, files))

    with tempfile.TemporaryDirectory(prefix="as_mcp_img_", ignore_cleanup_errors=True) as folder:
        files = [Path(folder) / f"ref_{i}.png" for i in range(len(references))]
        for path, data in zip(files, references):
            path.write_bytes(data)
        try:
            answer = _with_server(ctx, address, key, draws, seconds)
        except Exception as exc:
            ctx.check_cancelled()  # it was stopped, and says so itself
            raise _failed(exc, key, seconds) from None
    made = _picture_in(answer, key)
    return Drawn(net.fetch_picture(ctx, made) if isinstance(made, str) else made, f"mcp:{model}")


def _failed(exc: Exception, key: str, seconds: float) -> Problem:
    """The error of a session with the server as the errors of `net.send` are worded."""
    if isinstance(exc, Problem):
        return exc
    if isinstance(exc, httpx.HTTPStatusError):
        reply = net.Reply(exc.response.status_code, exc.response.content, key)
        return _refused(reply, tr("生图 MCP 服务失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said))
    if isinstance(exc, (httpx.HTTPError, httpx.InvalidURL, TimeoutError)):
        return net.no_answer(exc, key, seconds)
    # It refuses in its protocol, or does not keep to it.
    return Problem(502, tr("生图渠道出错（{reason}）", reason=net.without_key(str(exc), key) or type(exc).__name__))


def _with_server(ctx: Any, address: str, key: str, work: Callable[[Any], Awaitable[T]], seconds: float) -> T:
    """What `work(session)` gives, in a session of its own with the server. Its errors come as they are."""
    if not re.match(r"https?://", address, re.I):
        raise Problem(422, tr("生图 MCP 地址须以 http:// 或 https:// 开头"))
    talk = lambda: asyncio.run(_talk(ctx, address, key, work, seconds))  # noqa: E731
    try:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return talk()
        with ThreadPoolExecutor(max_workers=1) as pool:  # a caller that is itself on a loop
            return pool.submit(talk).result()
    except BaseExceptionGroup as group:  # the client wraps whatever goes wrong in it, also our own errors
        reason: BaseException = group
        while isinstance(reason, BaseExceptionGroup):
            reason = reason.exceptions[0]
        raise reason from None


async def _talk(ctx: Any, address: str, key: str, work: Callable[[Any], Awaitable[T]], seconds: float) -> T:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    ended: list[BaseException] = []
    result: list[T] = []

    async def refusals(response: httpx.Response) -> None:
        if response.is_error:
            await response.aread()  # the words of the server, for the error

    with anyio.CancelScope() as everything:
        def end(why: BaseException) -> None:
            ended.append(why)
            everything.cancel()  # closes the connection, whatever is under way

        async def heard(message: Any) -> None:
            if isinstance(message, Exception):  # an answer that was cut short: the session itself would wait for it for ever
                end(message)

        async def look() -> None:
            while True:
                try:
                    ctx.check_cancelled()
                except Exception as exc:
                    return end(exc)
                await anyio.sleep(net.LOOKS_S)

        try:
            async with (
                httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=httpx.Timeout(seconds, connect=20.0),
                                  event_hooks={"response": [refusals]}) as client,
                streamable_http_client(address, http_client=client) as (reader, writer, _),
                ClientSession(reader, writer, message_handler=heard) as session,
                anyio.create_task_group() as looking,
            ):
                if ctx is not None:
                    looking.start_soon(look)
                with anyio.fail_after(seconds):  # `httpx` only limits how long the server may be silent
                    await session.initialize()
                    result.append(await work(session))
                looking.cancel_scope.cancel()
                everything.deadline = anyio.current_time() + GOODBYE_S
        except Exception:
            if not result:  # else only the goodbye has failed
                raise
    if not result:
        raise ended[0]
    return result[0]


def _unusable(text: str) -> Problem:
    """What the tool of the channel lacks, found before it is asked for anything."""
    return Problem(422, text, code="IMAGE_TOOL")


# ------------------------------------------------------------------------------------------------ which input of the tool takes what

FORMS = ("path", "base64")  # how a reference picture is handed over: the address of its file on this computer, or the file itself


@dataclass(frozen=True)
class ToolInputs:
    """Which inputs of the picture tool of a channel take what, by their names, as the person says it in the settings. None is what they
    have not said. `size`: one input for a text like 2048x1024, two for the width and the height, none for a tool that takes no size."""

    description: str | None = None
    size: tuple[str, ...] | None = None
    references: str | None = None
    form: str | None = None

    @classmethod
    def of(cls, saved: dict[str, Any]) -> ToolInputs:
        size = saved.get("size")
        return cls(saved.get("description"), None if size is None else tuple(size), saved.get("references"), saved.get("form"))

    def saved(self) -> dict[str, Any]:
        """As it stands with the channel and in the answers of the settings."""
        return {"description": self.description, "size": None if self.size is None else list(self.size), "references": self.references,
                "form": self.form}


@dataclass(frozen=True)
class Reading:
    """What the schema of a tool says about its inputs. Only their types decide what is `settled`, a name decides nothing, whatever it says:
    the only free text is what to draw; the only text with the form of a size is the size, and a tool with nothing that could be one takes
    none; the only list, when it is one of texts and required, are the pictures to draw after. The rest is what a person can choose from."""

    name: str
    inputs: tuple[str, ...]
    required: tuple[str, ...]
    settled: ToolInputs
    descriptions: tuple[str, ...]
    sizes: tuple[str, ...]
    numbers: tuple[str, ...]
    references: tuple[str, ...]
    several: tuple[str, ...]  # of `references`, those that take more than one
    forms: dict[str, str]  # of `references`, those whose schema says the form

    def shown(self) -> dict[str, Any]:
        """For the settings page."""
        return {"name": self.name, "settled": self.settled.saved(), "descriptions": list(self.descriptions), "sizes": list(self.sizes),
                "numbers": list(self.numbers), "references": list(self.references), "forms": dict(self.forms)}


def read(tool: Any) -> Reading:
    schema = tool.inputSchema
    fields = {name: _whole(about, schema) for name, about in (schema.get("properties") or {}).items()}
    required = tuple(name for name in schema.get("required") or () if name in fields)
    sized = [name for name in fields if _takes_size(fields[name])]
    texts = [name for name in fields if name not in sized and _takes_text(fields[name])]
    free = [name for name in texts if not _has_a_form(fields[name])]
    numbers = [name for name in fields if _types(fields[name]) & {"integer", "number"}]
    lists = [name for name in fields if "array" in _types(fields[name])]
    several = [name for name in lists if _takes_texts(fields[name])]

    described = _only(free)
    if described and _types(fields[described]) != {"string"}:
        described = None
    left = [name for name in free if name != described]
    size = tuple(sized) if len(sized) == 1 else () if not sized and not left and len(numbers) < 2 else None
    pictured = _only(lists)
    if pictured not in several or pictured not in required or _types(fields[pictured]) != {"array"}:
        pictured = None
    pictures = [name for name in fields if name != described and (name in texts or name in several)]
    return Reading(
        name=tool.name, inputs=tuple(fields), required=required, settled=ToolInputs(described, size, pictured),
        descriptions=tuple(texts), sizes=(*sized, *left), numbers=tuple(numbers), references=tuple(pictures), several=tuple(several),
        forms={name: form for name in pictures if (form := _form(fields[name]))})


def _planned(tool: Reading, said: ToolInputs, references: int) -> ToolInputs:
    """What goes where in a call with so many reference pictures: what the person said, and where they said nothing what the schema
    settles. What stays open, or does not fit the tool, is an error."""
    inputs = ", ".join(tool.inputs) or "-"
    # As the settings page calls them.
    description_field, size_field, references_field, form_field = tr("画面描述填到"), tr("尺寸填到"), tr("参考图填到"), tr("参考图的传法")

    def still_open(which: str) -> Problem:
        return _unusable(tr("生图 MCP 的工具「{name}」还没有选好「{field}」（它的输入项：{inputs}）。请在「设置 → AI 模型与密钥」里给这个渠道选好，或者把模型换成别的工具。",
                            name=tool.name, field=which, inputs=inputs))

    def fits(which: str, names: Sequence[str], choices: Sequence[str]) -> None:
        for name in names:
            if name not in choices:
                raise _unusable(tr("生图 MCP 的工具「{name}」没有能用作「{field}」的输入项「{input}」（它的输入项：{inputs}）。请在「设置 → AI 模型与密钥」里给这个渠道重新选择。",
                                   name=tool.name, field=which, input=name, inputs=inputs))

    description, size = said.description or tool.settled.description, tool.settled.size if said.size is None else said.size
    pictures = said.references or tool.settled.references
    form = said.form or tool.forms.get(pictures or "")
    if description is None:
        raise still_open(description_field)
    fits(description_field, [description], tool.descriptions)
    if size is None:
        raise still_open(size_field)
    fits(size_field, size, tool.numbers if len(size) == 2 else tool.sizes)
    if pictures:
        fits(references_field, [pictures], tool.references)
    if references:
        if not tool.references:
            raise _unusable(tr("生图 MCP 的工具「{name}」不收参考图，这张图要照着参考图画。请换一个收参考图的工具，或换一个生图渠道。", name=tool.name))
        if not pictures:
            raise still_open(references_field)
        if form is None:
            raise still_open(form_field)
        if references > 1 and pictures not in tool.several:
            raise _unusable(tr("生图 MCP 的工具「{name}」的输入项「{input}」一次只收一张参考图，这张图要照着好几张画。请换一个能收多张的工具，或换一个生图渠道。",
                               name=tool.name, input=pictures))
    used = [description, *size, *([pictures] if pictures else [])]
    if twice := next((name for name in used if used.count(name) > 1), None):
        raise _unusable(tr("生图 MCP 的工具「{name}」的输入项「{input}」被选了不止一次，它只能收一样东西。请在「设置 → AI 模型与密钥」里给这个渠道重新选择。",
                           name=tool.name, input=twice))
    given = used if references else [description, *size]
    if missing := [name for name in tool.required if name not in given]:
        raise _unusable(tr("生图 MCP 的工具「{name}」还要求填写 {fields}，这里没有可以填的内容。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成别的工具。",
                           name=tool.name, fields=", ".join(missing)))
    return ToolInputs(description, size, pictures, form)


def trial(tools: Sequence[Reading], model: str, said: ToolInputs) -> str:
    """Whether the channel can draw with this tool, as a picture would find out: its error, or what is in the way of one that is drawn
    after a reference picture, "" for nothing."""
    tool = _chosen(tools, model)
    _planned(tool, said, 0)
    try:
        _planned(tool, said, 1)
    except Problem as exc:
        return str(exc)
    return ""


def _chosen(tools: Sequence[Reading], model: str) -> Reading:
    if not tools:
        raise _unusable(tr("生图 MCP 服务未暴露任何可用工具"))
    for tool in tools:
        if tool.name == model:
            return tool
    raise _unusable(tr("生图 MCP 服务里没有叫「{name}」的工具。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成其中一个：{names}",
                       name=model, names=", ".join(tool.name for tool in tools)))


def _arguments(tool: Reading, said: ToolInputs, prompt: str, size: str, references: Sequence[Path]) -> dict[str, Any]:
    """What the tool is called with."""
    plan = _planned(tool, said, len(references))
    given: dict[str, Any] = {plan.description: prompt, **dict(zip(plan.size, _sides(size) if len(plan.size) == 2 else (size,)))}
    if references:
        pictures = [str(path) if plan.form == "path" else base64.b64encode(path.read_bytes()).decode("ascii") for path in references]
        given[plan.references] = pictures if plan.references in tool.several else pictures[0]
    return given


def _only(names: Sequence[str]) -> str | None:
    return names[0] if len(names) == 1 else None


def _whole(about: Any, schema: dict[str, Any], seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """A part of a schema with the parts it only refers to put in: a list of choices often stands under `$defs`."""
    if not isinstance(about, dict):
        return {}
    ref, parts = about.get("$ref"), [about]
    if isinstance(ref, str) and ref.startswith("#/") and ref not in seen:
        found: Any = schema
        for step in ref[2:].split("/"):
            found = found.get(step.replace("~1", "/").replace("~0", "~")) if isinstance(found, dict) else None
        parts.insert(0, _whole(found, schema, (*seen, ref)))
    parts[:0] = [_whole(part, schema, seen) for part in about.get("allOf") or ()]
    whole = {key: value for part in parts for key, value in part.items()}
    for word in ("anyOf", "oneOf"):
        if word in about:
            whole[word] = [_whole(form, schema, seen) for form in about[word]]
    if "items" in about:
        whole["items"] = _whole(about["items"], schema, seen)
    return whole


def _forms(about: dict[str, Any]) -> list[dict[str, Any]]:
    """What a field may hold, besides nothing: `str | None` in Python is two forms in the schema."""
    several = [form for word in ("anyOf", "oneOf") for form in about.get(word) or ()]
    return [form for form in several or [about] if form.get("type") != "null"]


def _types(about: dict[str, Any]) -> set[Any]:
    """With None for a form that has no type: it may hold anything."""
    return {kind for form in _forms(about) for kind in ([form.get("type")] if not isinstance(form.get("type"), list) else form["type"])} - {"null"}


def _takes_text(about: dict[str, Any]) -> bool:
    """Some text that is not one of a list."""
    return any(_types(form) & {"string", None} and not {"enum", "const"} & form.keys() for form in _forms(about))


def _has_a_form(about: dict[str, Any]) -> bool:
    """Not just any text: a file, an address, a number written out."""
    return any({"format", "pattern", "contentEncoding", "contentMediaType"} & form.keys() for form in (about, *_forms(about)))


def _takes_texts(about: dict[str, Any]) -> bool:
    return any("array" in _types(form) and _takes_text(form.get("items") or {}) for form in _forms(about))


def _takes_size(about: dict[str, Any]) -> bool:
    """A text whose default, choices, examples or pattern have the form 1024x1024."""
    if not _types(about) & {"string", None}:
        return False
    forms = (about, *_forms(about))
    shown = [value for form in forms for value in (form.get("default"), *(form.get("enum") or ()), *(form.get("examples") or ()))]
    return any(isinstance(value, str) and re.fullmatch(r"\d{2,5}x\d{2,5}", value) for value in shown) or any(
        _allows(form["pattern"], "1024x1024") and not any(_allows(form["pattern"], other) for other in ("1024", "1024y1024", "crate"))
        for form in forms if "pattern" in form)


def _allows(pattern: Any, text: str) -> bool:
    try:
        return re.search(pattern, text) is not None
    except (re.error, TypeError):  # written for another language: it decides nothing
        return False


def _form(about: dict[str, Any]) -> str | None:
    """In which form it takes a picture, when its schema says so: with JSON Schema's word for it, or those that Python servers write for a
    `Path`."""
    texts = [text for form in _forms(about) for text in (_forms(form.get("items") or {}) if "array" in _types(form) else [form])]
    said = {"base64" if text.get("contentEncoding") == "base64" else "path" if text.get("format") in ("path", "file-path") else None
            for text in texts}
    return said.pop() if len(said) == 1 else None


def _picture_in(answer: Any, key: str) -> bytes | str:
    """The picture a tool answered with, or the address it lies at. What a value is decides, not what its field is called."""
    blocks = answer.content or ()
    texts = [block.text for block in blocks if block.type == "text"]
    if answer.isError:
        raise Problem(502, tr("生图 MCP 工具返回错误：{detail}", detail=net.without_key("".join(texts), key) or "unknown"), code="IMAGE_REFUSED")
    values = [block.data for block in blocks if block.type == "image"]
    values += [block.resource.blob for block in blocks if block.type == "resource" and hasattr(block.resource, "blob")]
    values += [str(block.uri) for block in blocks if block.type == "resource_link"]
    values += _texts_in(answer.structuredContent)
    for text in texts:
        try:
            values += _texts_in(json.loads(text))
        except ValueError:
            values.append(text.strip())
    # The same picture may come more than once, also as a small preview of itself.
    pictures = [found for value in values if (found := _pixels(value))]
    if pictures:
        return max(pictures, key=lambda found: found[0])[1]
    addresses = list(dict.fromkeys(value for value in values if re.fullmatch(r"https?://\S+", value, re.I)))
    if len(addresses) > 1:
        addresses = [a for a in addresses if re.search(r"\.(png|jpe?g|webp)($|\?)", a, re.I)] or addresses
    if len(addresses) > 1:
        raise Problem(502, tr("生图 MCP 返回了多个地址，无法判断哪一个是画好的图片：{addresses}", addresses=" ".join(addresses)[:300]))
    if not addresses:
        raise Problem(502, tr("生图 MCP 响应中未找到有效图片数据"))
    return addresses[0]


def _texts_in(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value.strip()
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _texts_in(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _texts_in(inner)


def _pixels(text: str) -> tuple[int, bytes] | None:
    """The picture that a text holds or is the path of, with its size, or None when it is something else."""
    try:
        if text.startswith("data:"):
            data = base64.b64decode(text.partition(",")[2])
        elif os.path.isfile(text):  # False for what cannot be a path
            data = Path(text).read_bytes()
        else:
            data = base64.b64decode(text)
        with Image.open(io.BytesIO(data)) as shown:
            return shown.width * shown.height, data
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
