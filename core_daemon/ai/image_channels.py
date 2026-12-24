"""Pictures from the channel the person set up: OpenAI's protocol, Gemini's, or the picture tool of an MCP server."""
from __future__ import annotations

import asyncio
import base64
import io
import json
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
from ..i18n import tr
from ..store import Problem

T = TypeVar("T")
SECONDS = 300.0  # for one picture. OpenAI names up to two minutes for a complex one


@dataclass(frozen=True)
class Drawn:
    data: bytes = field(repr=False)
    model: str
    media_type: str = "image/png"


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
    seconds: float = SECONDS,
) -> Drawn:
    """One picture, asked for once and at `size`. `references` are PNG files. `ctx` is None for a caller that never stops.

    A provider that does not draw it answers with its own error, code IMAGE_REFUSED when the size may be the reason."""
    draw = {"openai_image": _openai, "gemini_image": _gemini, "mcp_image": _mcp}.get(protocol)
    if draw is None:
        raise Problem(422, tr("不支持的生图协议：{proto}（可选：{allowed}）", proto=protocol, allowed="openai_image, gemini_image, mcp_image"))
    address = address.strip().rstrip("/")
    if not address or (protocol != "mcp_image" and not key):
        raise Problem(422, tr("生图渠道缺少接口地址或 API Key"))
    if not model and protocol != "mcp_image":  # there it is the name of the tool, and the error lists those of the server
        raise Problem(422, tr("这个生图渠道没有填模型。请在「设置 → AI 模型与密钥」里给它填上模型，再重试。"))
    return draw(ctx, address, key, model, prompt, size, references, seconds)


def generate_image_direct(
    *,
    protocol: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    size: str,
    reference_images: list[str] | None = None,
) -> dict[str, Any]:
    """`request` for the gateway of the cloud, which has pictures as base64 text."""
    made = request(None, protocol, base_url, api_key.strip(), model.strip(), prompt, size=size,
                   references=[base64.b64decode(text.split(",", 1)[-1]) for text in reference_images or () if text])
    return {"imageBase64": f"data:{made.media_type};base64,{base64.b64encode(made.data).decode('ascii')}",
            "model": made.model, "protocol": protocol}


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


def _openai(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], seconds: float) -> Drawn:
    headers = {"Authorization": f"Bearer {key}"}
    if references:
        name = "image" if len(references) == 1 else "image[]"
        reply = net.send(ctx, "POST", address if address.endswith("/images/edits") else f"{address}/images/edits", key=key, headers=headers,
                         form={"model": model, "prompt": prompt, "size": size, "n": "1"},
                         files=[(name, (f"ref_{i}.png", data, "image/png")) for i, data in enumerate(references)], timeout=seconds)
    else:
        # No `response_format`: OpenAI's current models refuse it. An answer with an address is read below.
        reply = net.send(ctx, "POST", address if address.endswith("/images/generations") else f"{address}/images/generations", key=key,
                         headers=headers, body={"model": model, "prompt": prompt, "n": 1, "size": size}, timeout=seconds)
    if not reply.ok:
        raise _refused(reply, tr("OpenAI 生图接口失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said[:180]))
    body = reply.body
    made = body.get("data") if isinstance(body, dict) else None
    if not isinstance(made, list) or not made:
        raise Problem(502, tr("OpenAI 生图接口未返回图像数据"))
    first = made[0] if isinstance(made[0], dict) else {}
    if first.get("b64_json"):
        return Drawn(_decoded(first["b64_json"]), model)
    if first.get("url"):
        return Drawn(net.fetch_picture(str(first["url"]), ctx), model)
    raise Problem(502, tr("OpenAI 生图响应缺少 b64_json 或 url"))


def _gemini(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], seconds: float) -> Drawn:
    # It draws at about a thousand pixels unless it is told otherwise.
    side = max(_sides(size)) if size else 0
    tier = "4K" if side >= 4096 else "2K" if side >= 2048 else None
    parts = [{"inlineData": {"mimeType": "image/png", "data": base64.b64encode(data).decode("ascii")}} for data in references]
    reply = net.send(ctx, "POST", f"{address}/v1beta/models/{model}:generateContent", key=key, headers={"x-goog-api-key": key}, body={
        "contents": [{"parts": [*parts, {"text": prompt}]}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"], **({"imageConfig": {"imageSize": tier}} if tier else {})}},
        timeout=seconds)
    if not reply.ok:
        raise _refused(reply, tr("Gemini 生图接口失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said[:180]))
    body = reply.body
    for answer in (body.get("candidates") or () if isinstance(body, dict) else ()):
        for part in (answer.get("content") or {}).get("parts") or () if isinstance(answer, dict) else ():
            if not isinstance(part, dict) or part.get("thought"):
                continue  # a sketch the model made on its way to the picture
            inline = part.get("inlineData") or part.get("inline_data") or {}  # relays written in Python answer with the second
            if inline.get("data"):
                return Drawn(_decoded(inline["data"]), model, str(inline.get("mimeType") or inline.get("mime_type") or "image/png"))
    raise Problem(502, tr("Gemini 生图接口未返回图像内容"))


# ------------------------------------------------------------------------------------------------ the picture tool of an MCP server

GOODBYE_S = 5.0  # for a server to hear that its session is over, once the picture is here


def tool_names(address: str, key: str) -> list[str]:
    async def names(session: Any) -> list[str]:
        return [tool.name for tool in (await session.list_tools()).tools]

    return _with_server(None, address, key, names, SECONDS)


def _mcp(ctx: Any, address: str, key: str, model: str, prompt: str, size: str, references: Sequence[bytes], seconds: float) -> Drawn:
    async def draws(session: Any) -> Any:
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        if not tools:
            raise _unusable(tr("生图 MCP 服务未暴露任何可用工具"))
        if model not in tools:
            raise _unusable(tr("生图 MCP 服务里没有叫「{name}」的工具。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成其中一个：{names}",
                               name=model, names=", ".join(tools)))
        return await session.call_tool(model, _arguments(tools[model], prompt, size, files))

    with tempfile.TemporaryDirectory(prefix="as_mcp_img_", ignore_cleanup_errors=True) as folder:
        files = [Path(folder) / f"ref_{i}.png" for i in range(len(references))]
        for path, data in zip(files, references):
            path.write_bytes(data)
        try:
            answer = _with_server(ctx, address, key, draws, seconds)
        except Exception as exc:
            if ctx is not None:
                ctx.check_cancelled()  # it was stopped, and says so itself
            raise _failed(exc, key, seconds) from None
    made = _picture_in(answer, key)
    return Drawn(net.fetch_picture(made, ctx) if isinstance(made, str) else made, f"mcp:{model}")


def _failed(exc: Exception, key: str, seconds: float) -> Problem:
    """The error of a session with the server as the errors of `net.send` are worded."""
    said = net.without_key(str(exc), key) or type(exc).__name__
    if isinstance(exc, Problem):
        return exc
    if isinstance(exc, httpx.HTTPStatusError):
        reply = net.Reply(exc.response.status_code, exc.response.content, key)
        return _refused(reply, tr("生图 MCP 服务失败（HTTP {status}）：{detail}", status=reply.status, detail=reply.said[:180]))
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return Problem(503, tr("{seconds} 秒内没有收到接口的答复", seconds=round(seconds)), code="CHANNEL_UNUSABLE")
    if isinstance(exc, (httpx.HTTPError, httpx.InvalidURL)):
        broke_off = isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)) and not isinstance(exc, httpx.ConnectError)
        return (net.Passing if broke_off else Problem)(503, tr("无法连接接口：{exc}", exc=said), code="CHANNEL_UNUSABLE")
    return Problem(502, tr("生图渠道出错（{reason}）", reason=said))  # it refuses in its protocol, or does not keep to it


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


# What the schema of a tool leaves open goes by these names. They are a guess, which AGENTS.md forbids, and go once a channel has a
# field in which the person says what goes where.
_WORDS = ("prompt", "text", "description", "instruction")
_REFERENCES = ("reference_images", "image_paths", "reference_image", "image_path", "input_image", "referenceImages", "images", "image")


def _arguments(tool: Any, prompt: str, size: str, references: Sequence[Path]) -> dict[str, Any]:
    """What the tool is called with. Its schema decides where it can: a text whose default or choices look like 1024x1024 is the size,
    the one other text it requires is what to draw, the one list of texts it requires are the files to draw after."""
    schema = tool.inputSchema
    fields = {name: about if isinstance(about, dict) else {} for name, about in (schema.get("properties") or {}).items()}
    required = [name for name in schema.get("required") or () if name in fields]
    given: dict[str, Any] = {}

    sized = _only([name for name in fields if _takes_size(fields[name])]) or ("size" if "size" in fields else None)
    if sized:
        given[sized] = size
    elif "width" in fields and "height" in fields:
        given["width"], given["height"] = _sides(size)

    words = [name for name in fields if name not in given and _takes_words(fields[name])]
    told = (_only([name for name in required if name in words]) or _only(words) or next((name for name in _WORDS if name in fields), None))
    if told is None:
        raise _unusable(tr("无法判断生图 MCP 的工具「{name}」用哪一项接收画面描述（它的输入项：{fields}）。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成别的工具，或让这个工具只把接收描述的那一项标为必填。",
                           name=tool.name, fields=", ".join(fields) or "-"))
    given[told] = prompt

    if references:
        paths = [str(path) for path in references]
        name = _only([name for name in required if _takes_list(fields[name])]) or next((name for name in _REFERENCES if name in fields), None)
        if name is None:
            raise _unusable(tr("生图 MCP 的工具「{name}」不收参考图，这张图要照着参考图画。请换一个收参考图的工具，或换一个生图渠道。", name=tool.name))
        if name == "referenceImages":
            given[name] = [base64.b64encode(path.read_bytes()).decode("ascii") for path in references]
        else:
            given[name] = paths[0] if _types(fields[name]) == {"string"} else paths

    if missing := [name for name in required if name not in given]:
        raise _unusable(tr("生图 MCP 的工具「{name}」还要求填写 {fields}，这里没有可以填的内容。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成别的工具。",
                           name=tool.name, fields=", ".join(missing)))
    return given


def _only(names: Sequence[str]) -> str | None:
    return names[0] if len(names) == 1 else None


def _forms(about: dict[str, Any]) -> list[dict[str, Any]]:
    """What a field may hold, besides nothing: `str | None` in Python is two forms in the schema."""
    several = [form for word in ("anyOf", "oneOf") for form in about.get(word) or () if isinstance(form, dict)]
    return [form for form in several or [about] if form.get("type") != "null"]


def _types(about: dict[str, Any]) -> set[Any]:
    return {kind for form in _forms(about) for kind in ([form.get("type")] if not isinstance(form.get("type"), list) else form["type"])} - {"null"}


def _takes_words(about: dict[str, Any]) -> bool:
    """Any text. One that has to be of a list or in a certain form is something else: a style, a file, an address, a size."""
    set_form = {"enum", "const", "format", "pattern", "contentEncoding", "contentMediaType"}
    return _types(about) == {"string"} and not _takes_size(about) and not any(set_form & form.keys() for form in _forms(about))


def _takes_size(about: dict[str, Any]) -> bool:
    shown = [value for form in (about, *_forms(about)) for value in (form.get("default"), *(form.get("enum") or ()), *(form.get("examples") or ()))]
    return any(isinstance(value, str) and re.fullmatch(r"\d{2,5}x\d{2,5}", value) for value in shown)


def _takes_list(about: dict[str, Any]) -> bool:
    return _types(about) == {"array"} and all(_types(form.get("items") or {}) == {"string"} for form in _forms(about))


def _picture_in(answer: Any, key: str) -> bytes | str:
    """The picture a tool answered with, or the address it lies at. What a value is decides, not what its field is called."""
    blocks = answer.content or ()
    texts = [block.text for block in blocks if block.type == "text"]
    if answer.isError:
        raise Problem(502, tr("生图 MCP 工具返回错误：{detail}", detail=net.without_key("".join(texts), key)[:200] or "unknown"), code="IMAGE_REFUSED")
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
