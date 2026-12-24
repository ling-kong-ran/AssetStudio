"""The picture tool of an MCP server that the person set up as an image channel.

What is left of the old module for channels, which is `ai/channels.py` now. It guesses what the fields of a foreign tool
and of its answer mean from lists of names. AGENTS.md forbids that, so it does not move to `ai/image_channels.py` as it is.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:
    httpx = None

from .ai import image_channels, net
from .i18n import tr
from .store import Problem


def _run_coro_sync(coro):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _tool_problem(text: str) -> Problem:
    """What the tool of the channel lacks, found before it is asked for anything."""
    return Problem(422, text, code="IMAGE_TOOL")


async def _mcp_image_session_call(
    endpoint: str,
    api_key: str,
    action: str,
    *,
    tool_name: str = "",
    prompt: str = "",
    size: str = "",
    reference_b64s: list[str] | None = None,
):
    import tempfile
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    ep = str(endpoint or "").strip()
    if not re.match(r"^https?://", ep, re.I):
        raise Problem(422, tr("生图 MCP 地址须以 http:// 或 https:// 开头"))

    async def _interact(session: ClientSession):
        await session.initialize()
        listed = await session.list_tools()
        tools = list(getattr(listed, "tools", []) or [])
        names = [str(getattr(tool, "name", "") or "") for tool in tools if getattr(tool, "name", None)]
        if action == "list":
            return names
        if not names:
            raise _tool_problem(tr("生图 MCP 服务未暴露任何可用工具"))
        chosen = next((tool for tool in tools if getattr(tool, "name", "") == tool_name), None)
        if chosen is None:
            raise _tool_problem(tr("生图 MCP 服务里没有叫「{name}」的工具。请在「设置 → AI 模型与密钥」里把这个渠道的模型换成其中一个：{names}",
                                   name=tool_name, names=", ".join(names)))
        selected_name = str(chosen.name)
        schema = getattr(chosen, "inputSchema", None) or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        if not isinstance(props, dict):
            props = {}
        with tempfile.TemporaryDirectory(prefix="as_mcp_img_") as tmp:
            ref_paths: list[str] = []
            for idx, b64_item in enumerate(reference_b64s or ()):
                p = Path(tmp) / f"ref_{idx}.png"
                p.write_bytes(base64.b64decode(b64_item))
                ref_paths.append(str(p))

            call_args: dict[str, Any] = {}
            for key_name in ("prompt", "text", "description", "instruction"):
                if key_name in props:
                    call_args[key_name] = prompt
                    break
            else:
                call_args["prompt"] = prompt

            if "size" in props:
                call_args["size"] = size
            elif "width" in props and "height" in props and "x" in size:
                try:
                    w_s, h_s = size.lower().split("x", 1)
                    call_args["width"], call_args["height"] = int(w_s), int(h_s)
                except ValueError as exc:
                    raise Problem(422, tr("无效的图像尺寸格式：{size}（需为 宽x高，例如 1024x1024）", size=size)) from exc

            if ref_paths:
                if "reference_images" in props:
                    call_args["reference_images"] = ref_paths
                elif "image_paths" in props:
                    call_args["image_paths"] = ref_paths
                elif "reference_image" in props:
                    call_args["reference_image"] = ref_paths[0]
                elif "image_path" in props:
                    call_args["image_path"] = ref_paths[0]
                elif "input_image" in props:
                    call_args["input_image"] = ref_paths[0]
                elif "referenceImages" in props:
                    call_args["referenceImages"] = list(reference_b64s or ())
                elif "images" in props:
                    call_args["images"] = ref_paths
                elif "image" in props:
                    call_args["image"] = ref_paths[0]
                else:
                    raise _tool_problem(tr("生图 MCP 的工具「{name}」不收参考图，这张图要照着参考图画。请换一个收参考图的工具，或换一个生图渠道。", name=selected_name))

            reply = await session.call_tool(selected_name, call_args)
            return selected_name, _extract_mcp_image(reply)

    if httpx is None:
        raise Problem(500, tr("缺少 httpx，无法连接 HTTP MCP 服务"))
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(image_channels.IMAGE_TIMEOUT, connect=20.0)) as client:
            async with streamable_http_client(ep, http_client=client) as (reader, writer, _get_sid):
                async with ClientSession(reader, writer) as session:
                    return await _interact(session)
    except BaseExceptionGroup as group:  # the client wraps whatever goes wrong in it, also our own errors
        reason: BaseException = group
        while isinstance(reason, BaseExceptionGroup):
            reason = reason.exceptions[0]
        raise reason from group


def _extract_mcp_image(reply) -> dict[str, str]:
    """The picture as `imageBase64`, or the `address` it lies at."""
    if getattr(reply, "isError", False):
        msg = ""
        for blk in getattr(reply, "content", None) or ():
            if getattr(blk, "type", None) == "text":
                msg += str(getattr(blk, "text", ""))
        raise Problem(502, tr("生图 MCP 工具返回错误：{detail}", detail=msg[:200] or "unknown"), code="IMAGE_REFUSED")

    def _inline(b64: str) -> dict[str, str]:
        return {"imageBase64": f"data:image/png;base64,{b64}"}

    def _from_dict(obj: dict[str, Any]) -> dict[str, str] | None:
        for k in ("imageBase64", "image_base64", "b64_json", "image"):
            val = obj.get(k)
            if isinstance(val, str) and val.strip():
                s = val.strip()
                return _inline(s.split(",", 1)[1] if ("," in s and s.lower().startswith("data:")) else s)
        for k in ("path", "image_path", "file_path", "output_path", "imagePath", "filePath"):
            val = obj.get(k)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.is_file():
                    return _inline(base64.b64encode(p.read_bytes()).decode("ascii"))
        url = obj.get("url")
        if isinstance(url, str) and re.match(r"^https?://", url.strip(), re.I):
            return {"address": url.strip()}
        for nested in ("data", "result"):
            sub = obj.get(nested)
            if isinstance(sub, dict):
                found = _from_dict(sub)
                if found:
                    return found
        return None

    structured = getattr(reply, "structuredContent", None)
    if isinstance(structured, dict):
        found = _from_dict(structured)
        if found:
            return found

    for blk in getattr(reply, "content", None) or ():
        btype = getattr(blk, "type", None)
        if btype == "image" and getattr(blk, "data", None):
            return _inline(str(blk.data).strip())
        if btype == "text" and getattr(blk, "text", None):
            txt = str(blk.text).strip()
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    found = _from_dict(parsed)
                    if found:
                        return found
            except ValueError:
                p = Path(txt)
                if p.is_file():
                    return _inline(base64.b64encode(p.read_bytes()).decode("ascii"))
    raise Problem(502, tr("生图 MCP 响应中未找到有效图片数据"))


def _mcp_image_list_tools(endpoint: str, api_key: str = "") -> list[str]:
    return list(_run_coro_sync(_mcp_image_session_call(endpoint, api_key, "list")))


def _call_mcp_image_direct(
    endpoint: str,
    api_key: str,
    tool_name: str,
    prompt: str,
    *,
    size: str,
    reference_b64s: list[str] | None = None,
) -> dict[str, Any]:
    selected_name, drawn = _run_coro_sync(
        _mcp_image_session_call(
            endpoint,
            api_key,
            "call",
            tool_name=tool_name,
            prompt=prompt,
            size=size,
            reference_b64s=reference_b64s,
        )
    )
    if "address" in drawn:  # fetched outside of the session with the tool
        drawn = {"imageBase64": image_channels.picture_uri(net.fetch_picture(drawn["address"]))}
    return {
        **drawn,
        "model": f"mcp:{selected_name}",
        "protocol": "mcp_image",
    }


