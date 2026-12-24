"""Pictures from the channel the person set up: OpenAI's protocol, Gemini's, or the picture tool of an MCP server."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:
    httpx = None

from . import channels, net
from ..i18n import tr
from ..store import Problem, Store


# One picture. OpenAI names up to two minutes for a complex one.
IMAGE_TIMEOUT = 300.0


def _refused(status: int, text: str) -> Problem:
    """No login, no credit and a rate limit have nothing to do with the size asked for; the other answers may."""
    return Problem(502 if status >= 500 else status, text, code="IMAGE_REFUSED" if status in (400, 422) or status >= 500 else None)


def picture_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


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
    """Execute a direct image-generation (or reference-conditioned edit) call via `openai_image`, `gemini_image`, or `mcp_image`.

    The picture is asked for at `size` once. A provider that does not draw it answers with its own error, code
    IMAGE_REFUSED when the size may be the reason."""
    proto = str(protocol or "openai_image").strip().lower()
    url_base = str(base_url or "").strip().rstrip("/")
    key = str(api_key or "").strip()
    mdl = str(model or "").strip()
    if not url_base or (proto != "mcp_image" and not key):
        raise Problem(422, tr("生图渠道缺少接口地址或 API Key"))
    if not mdl and proto != "mcp_image":
        raise Problem(422, tr("这个生图渠道没有填模型。请在「设置 → AI 模型与密钥」里给它填上模型，再重试。"))

    ref_b64s: list[str] = []
    for raw_ref in reference_images or ():
        s = str(raw_ref or "").strip()
        if not s:
            continue
        if "," in s and s.lower().startswith("data:"):
            s = s.split(",", 1)[1].strip()
        ref_b64s.append(s)

    if proto == "mcp_image":
        from ..ai_keys import _call_mcp_image_direct

        return _call_mcp_image_direct(
            url_base,
            key,
            mdl,
            prompt,
            size=size,
            reference_b64s=ref_b64s,
        )

    if proto in ("openai_image", "openai"):
        if ref_b64s:
            if httpx is None:
                raise Problem(500, tr("缺少 httpx，无法执行参考图生图请求"))
            ep = url_base if url_base.endswith("/images/edits") else f"{url_base}/images/edits"
            files: list[tuple[str, tuple[str, bytes, str]]] = []
            field_name = "image" if len(ref_b64s) == 1 else "image[]"
            for idx, b64_item in enumerate(ref_b64s):
                files.append((field_name, (f"ref_{idx}.png", base64.b64decode(b64_item), "image/png")))
            with httpx.Client(timeout=IMAGE_TIMEOUT, follow_redirects=True) as client:
                resp = client.post(
                    ep,
                    headers={"Authorization": f"Bearer {key}"},
                    data={"model": mdl, "prompt": prompt, "size": size, "n": "1"},
                    files=files,
                )
            status = resp.status_code
            snippet = resp.text[:300]
            try:
                parsed = resp.json()
            except Exception:
                parsed = None
        else:
            ep = url_base if url_base.endswith("/images/generations") else f"{url_base}/images/generations"
            # No `response_format`: OpenAI's current models refuse it. An answer with an address is read below.
            status, parsed, snippet = net.post_json(
                ep,
                {"model": mdl, "prompt": prompt, "n": 1, "size": size},
                headers={"Authorization": f"Bearer {key}"},
                timeout=IMAGE_TIMEOUT,
            )
        if not (200 <= status < 300):
            raise _refused(status, tr("OpenAI 生图接口失败（HTTP {status}）：{detail}", status=status, detail=snippet[:180]))
        data_arr = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(data_arr, list) or not data_arr:
            raise Problem(502, tr("OpenAI 生图接口未返回图像数据"))
        item = data_arr[0] if isinstance(data_arr[0], dict) else {}
        b64 = item.get("b64_json")
        if not b64 and item.get("url"):
            return {"imageBase64": picture_uri(net.fetch_picture(str(item["url"]))), "model": mdl, "protocol": "openai_image"}
        if not b64:
            raise Problem(502, tr("OpenAI 生图响应缺少 b64_json 或 url"))
        return {"imageBase64": f"data:image/png;base64,{b64}", "model": mdl, "protocol": "openai_image"}

    if proto in ("gemini_image", "gemini"):
        ep = f"{url_base}/v1beta/models/{mdl}:generateContent"
        parts_req: list[dict[str, Any]] = [
            {"inlineData": {"mimeType": "image/png", "data": b64_item}}
            for b64_item in ref_b64s
        ]
        parts_req.append({"text": prompt})
        gen_cfg: dict[str, Any] = {"responseModalities": ["IMAGE", "TEXT"]}
        img_tier = None
        if isinstance(size, str) and size.strip():
            parts_sz = size.strip().lower().split("x", 1)
            try:
                if len(parts_sz) != 2:
                    raise ValueError("missing x")
                w_dim, h_dim = int(parts_sz[0]), int(parts_sz[1])
                if w_dim <= 0 or h_dim <= 0:
                    raise ValueError("non-positive")
                max_dim = max(w_dim, h_dim)
                if max_dim >= 4096:
                    img_tier = "4K"
                elif max_dim >= 2048:
                    img_tier = "2K"
            except ValueError as exc:
                raise Problem(422, tr("无效的图像尺寸格式：{size}（需为 宽x高，例如 1024x1024）", size=size)) from exc
        if img_tier:
            gen_cfg["imageConfig"] = {"imageSize": img_tier}
        req_body = {"contents": [{"parts": parts_req}], "generationConfig": gen_cfg}
        status, parsed, snippet = net.post_json(ep, req_body, headers={"x-goog-api-key": key}, timeout=IMAGE_TIMEOUT)
        if not (200 <= status < 300):
            raise _refused(status, tr("Gemini 生图接口失败（HTTP {status}）：{detail}", status=status, detail=snippet[:180]))
        b64 = None
        mime = "image/png"
        if isinstance(parsed, dict):
            for cand in parsed.get("candidates") or []:
                parts = ((cand.get("content") or {}).get("parts") or []) if isinstance(cand, dict) else []
                for pt in parts:
                    if not isinstance(pt, dict) or pt.get("thought"):
                        continue  # a sketch the model made on its way to the picture
                    inl = pt.get("inlineData") or pt.get("inline_data")
                    if isinstance(inl, dict) and inl.get("data"):
                        b64 = str(inl["data"])
                        mime = str(inl.get("mimeType") or inl.get("mime_type") or "image/png")
                        break
                if b64:
                    break
        if not b64:
            raise Problem(502, tr("Gemini 生图接口未返回图像内容"))
        return {"imageBase64": f"data:{mime};base64,{b64}", "model": mdl, "protocol": "gemini_image"}

    raise Problem(422, tr("不支持的生图协议：{proto}", proto=proto))


def generate_conditioned_image(
    store: Store,
    prompt: str,
    reference_paths: list[Path | str],
    *,
    size: str,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Server-owned reference-conditioned image generation via user-configured image API key or MCP extension."""
    import io
    from PIL import Image

    cfg = channels.get_active_image_config(store)
    if cfg and cfg.get("protocol")=="google_flow":
        from ..flow_media.provider import image
        art = image(store,prompt,size=size,task=task_id,references=reference_paths)
        return {"source":"google_flow","imageBytes":art.path.read_bytes(),"model":art.details["model"],
                "channelName":"Google Flow","media":art.details}
    if cfg is None or (cfg.get("protocol") != "mcp_image" and not cfg.get("apiKey")):
        raise Problem(
            422,
            tr("未配置生图渠道。请在「AI 渠道」→「图像与四视图生成」填写 API Key 或配置生图 MCP 扩展。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    ref_b64s: list[str] = []
    for raw_p in reference_paths:
        p = Path(raw_p)
        with Image.open(p) as im:
            buf = io.BytesIO()
            im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(buf, format="PNG")
            ref_b64s.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    res = generate_image_direct(
        protocol=cfg["protocol"],
        base_url=cfg["baseUrl"],
        api_key=cfg["apiKey"],
        model=cfg["model"],
        prompt=prompt,
        size=size,
        reference_images=ref_b64s,
    )
    data_uri = str(res.get("imageBase64") or "")
    b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    return {
        "source": "byok",
        "imageBytes": base64.b64decode(b64),
        "model": str(res.get("model") or cfg.get("model") or "image-model"),
        "channelName": str(cfg.get("name") or cfg.get("id") or "BYOK"),
    }
