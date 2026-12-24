"""Local provider configuration and Meshy's two-stage Text to 3D client."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from http.client import HTTPException as HTTPProtocolError
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib import error, request
from urllib.parse import urlsplit

try:
    import httpx
except ImportError:
    httpx = None

from . import damaged_files
from .i18n import tr
from .publish import editor_path
from .store import MAX_GLB_BYTES, Problem, Store, default_root, inspect_glb


MESHY_TEXT_TO_3D_URL = "https://api.meshy.ai/openapi/v2/text-to-3d"
MESHY_POLL_SECONDS = 4.0
MESHY_TIMEOUT_SECONDS = 20 * 60
_CHUNK = 64 * 1024
_KEY = re.compile(r"msy_[A-Za-z0-9._~+/-]{8,500}={0,2}")
_TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _config_file(store: Store | None) -> Path:
    return (store.root if store is not None else default_root()) / "providers.json"


def _config(store: Store | None) -> dict:
    try:
        value = json.loads(_config_file(store).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取供应商配置文件")) from exc
    if not isinstance(value, dict):
        raise Problem(500, tr("供应商配置文件格式无效"))
    return value


def _validated_key(value: str) -> str:
    if not isinstance(value, str) or not _KEY.fullmatch(value.strip()):
        raise Problem(422, tr("Meshy API Key 格式无效，请使用以 msy_ 开头的完整密钥"))
    return value.strip()


def _key(store: Store | None) -> str | None:
    env = os.getenv("MESHY_API_KEY", "").strip()
    if env:
        return _validated_key(env)
    entry = _config(store).get("meshy_api", {})
    if not isinstance(entry, dict):
        raise Problem(500, tr("Meshy 配置文件格式无效"))
    if "protectedKey" in entry:
        try:
            import win32crypt
            encrypted = base64.b64decode(entry["protectedKey"], validate=True)
            value = win32crypt.CryptUnprotectData(encrypted, None, None, None, 1)[1].decode("ascii")
        except Exception:
            raise Problem(500, tr("当前用户无法解密本机 Meshy 密钥，请重新配置")) from None
    else:
        value = entry.get("apiKey")
    return _validated_key(value) if value is not None else None


def _model(store: Store) -> str:
    """The model the settings choose for the channel."""
    from . import ai_keys
    return next(p["model"] for p in ai_keys.list_ai_providers(store)["providers"] if p["id"] == "meshy_api")


def list_providers(store: Store | None, *, blender_available: bool | None = None) -> list[dict]:
    _ = blender_available
    try:
        key = _key(store)
        detail = {}
    except Problem as exc:
        key = None
        detail = {"detail": str(exc)}
    return [
        {"id": "tripo_web", "name": "Tripo Studio 网页版", "mode": "webview_capture",
         "url": "https://studio.tripo3d.ai/", "ready": True, "automation": True, "cookiePersistence": True},
        {"id": "meshy_web", "name": "Meshy Studio 网页版", "mode": "webview_capture",
         "url": "https://app.meshy.ai/", "ready": True, "automation": True, "cookiePersistence": True},
        {"id": "meshy_api", "name": "Meshy Text to 3D API", "mode": "api", "ready": bool(key), "requiresKey": True,
         "configured": bool(key), "maskedKey": f"msy_****{key[-4:]}" if key else None, **detail},
    ]


def configure_provider(store: Store, provider_id: str, api_key: str | None) -> list[dict]:
    if provider_id != "meshy_api":
        raise Problem(422, tr("只有 Meshy API 支持配置密钥"))
    key = _validated_key(api_key) if api_key is not None else None
    target = _config_file(store)
    config = damaged_files.for_saving(store, _config_file(store), lambda: _config(store))
    if key is None:
        config.pop("meshy_api", None)
    elif os.name == "nt":
        # Windows chmod does not implement POSIX owner-only permissions. Bind the
        # stored secret to this Windows user via DPAPI even on shared directories.
        import win32crypt
        encrypted = win32crypt.CryptProtectData(key.encode("ascii"), None, None, None, None, 1)
        config["meshy_api"] = {"protectedKey": base64.b64encode(encrypted).decode("ascii")}
    else:
        config["meshy_api"] = {"apiKey": key}

    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".providers-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.chmod(name, 0o600)
            json.dump(config, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)
    return list_providers(store)


def _http_error_reason(status: int) -> str:
    if status == 400:
        return tr("任务参数无效")
    if status == 401:
        return tr("密钥无效")
    if status == 402:
        return tr("余额不足或套餐不支持 API")
    if status == 403:
        return tr("请求被拒绝")
    if status == 404:
        return tr("找不到远端任务或文件")
    if status == 429:
        return tr("请求频率超限")
    return tr("远端服务响应异常")


def _check_status(status: int) -> None:
    if not 200 <= status < 300:
        raise Problem(502, tr("Meshy HTTP {status}：{reason}", status=status, reason=_http_error_reason(status)))


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@contextmanager
def _response(url: str, *, key: str | None = None, payload: dict | None = None):
    method = "GET" if payload is None else "POST"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if httpx is not None:
        try:
            with httpx.stream(method, url, headers=headers, json=payload, timeout=30, follow_redirects=False) as resp:
                _check_status(resp.status_code)
                yield resp.iter_bytes()
        except httpx.HTTPError:
            raise Problem(502, tr("Meshy 网络请求失败或超时")) from None
    else:
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        req = request.Request(url, data=data, headers=headers, method=method)
        try:
            with request.build_opener(_NoRedirect).open(req, timeout=30) as resp:
                yield iter(lambda: resp.read1(_CHUNK), b"")
        except error.HTTPError as exc:
            exc.close()
            _check_status(exc.code)
        except (error.URLError, TimeoutError, ConnectionError, HTTPProtocolError):
            raise Problem(502, tr("Meshy 网络请求失败或超时")) from None


def _bounded_chunks(chunks, limit: int, deadline: float):
    size = 0
    for chunk in chunks:
        size += len(chunk)
        if size > limit:
            raise Problem(502, tr("Meshy 返回的数据超过大小限制"))
        if time.monotonic() >= deadline:
            raise Problem(504, tr("Meshy 任务超时"))
        yield chunk


def _api_json(url: str, key: str, deadline: float, payload: dict | None = None) -> dict:
    with _response(url, key=key, payload=payload) as chunks:
        raw = b"".join(_bounded_chunks(chunks, 1024 * 1024, deadline))
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError):
        raise Problem(502, tr("Meshy 返回了无效 JSON")) from None
    if not isinstance(result, dict):
        raise Problem(502, tr("Meshy 返回了无效的任务响应"))
    return result


def _run_task(key: str, payload: dict, deadline: float) -> tuple[str, dict]:
    created = _api_json(MESHY_TEXT_TO_3D_URL, key, deadline, payload)
    task_id = created.get("result")
    if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
        raise Problem(502, tr("Meshy 未返回有效任务 ID"))
    while time.monotonic() < deadline:
        task = _api_json(f"{MESHY_TEXT_TO_3D_URL}/{task_id}", key, deadline)
        if task.get("id", task_id) != task_id:
            raise Problem(502, tr("Meshy 返回了其他任务的数据"))
        status = task.get("status")
        if status == "SUCCEEDED":
            return task_id, task
        if status in ("FAILED", "CANCELED"):
            raise Problem(502, tr("Meshy 任务 {task_id} 已失败或取消（{status}）", task_id=task_id, status=status))
        if status not in ("PENDING", "IN_PROGRESS"):
            raise Problem(502, tr("Meshy 返回了未知任务状态"))
        time.sleep(min(MESHY_POLL_SECONDS, max(0, deadline - time.monotonic())))
    raise Problem(504, tr("等待 Meshy 任务 {task_id} 超时", task_id=task_id))


def _download_glb(task: dict, output: Path, deadline: float) -> None:
    urls = task.get("model_urls")
    url = urls.get("glb") if isinstance(urls, dict) else None
    if not isinstance(url, str):
        raise Problem(502, tr("Meshy 任务缺少 GLB 下载地址"))
    # Permit a plaintext asset URL only alongside a matching loopback test API.
    asset, api = urlsplit(url), urlsplit(MESHY_TEXT_TO_3D_URL)
    loopback = (asset.scheme == api.scheme == "http" and asset.netloc == api.netloc
                and api.hostname in ("127.0.0.1", "localhost", "::1"))
    if not asset.hostname or asset.username or asset.password or (asset.scheme != "https" and not loopback):
        raise Problem(502, tr("Meshy 返回了无效的 GLB 下载地址"))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=".meshy-", suffix=".glb")
    try:
        with os.fdopen(fd, "wb") as stream, _response(url) as chunks:
            for chunk in _bounded_chunks(chunks, MAX_GLB_BYTES, deadline):
                stream.write(chunk)
        inspect_glb(Path(name))
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)


def generate_meshy_glb(store: Store, prompt: str, art_style: str | None = None,
                       output_path: Path | None = None, *, refine: bool = False,
                       provenance: dict | None = None) -> Path:
    """Generate a verified GLB. Refine optionally submits a second paid texturing task."""
    key = _key(store)
    if key is None:
        raise Problem(422, tr("请先配置 Meshy API Key"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise Problem(422, tr("Meshy 提示词不能为空"))
    prompt = prompt.strip()
    clean_style: str | None = None
    if art_style is not None:
        if not isinstance(art_style, str):
            raise Problem(422, tr("Meshy 艺术风格必须为 1 至 80 个字符"))
        clean_style = art_style.strip()
        if clean_style and len(clean_style) > 80:
            raise Problem(422, tr("Meshy 艺术风格必须为 1 至 80 个字符"))
        if not clean_style:
            clean_style = None
    # Meshy deprecated art_style. The current API accepts visual direction in the prompt.
    styled = f"{prompt}\nArt style: {clean_style}." if clean_style else prompt
    if len(styled) > 800:
        raise Problem(422, tr("Meshy 提示词和风格描述合计最多 800 个字符"))
    deadline = time.monotonic() + MESHY_TIMEOUT_SECONDS
    preview = {"mode": "preview", "ai_model": _model(store), "prompt": styled, "target_formats": ["glb"]}
    preview_id, task = _run_task(key, preview, deadline)
    operation = {"kind": "model", "provider": "meshy_api", "prompt": prompt,
                 **({"artStyle": clean_style} if clean_style else {}),
                 "endpoint": MESHY_TEXT_TO_3D_URL, "refine": refine, "previewTaskId": preview_id}
    stages = [(preview_id, preview, task)]
    if refine:
        # Without `ai_model` Meshy textures with the model that belongs to the one of the preview.
        texture = {"mode": "refine", "preview_task_id": preview_id, "target_formats": ["glb"], "enable_pbr": True}
        refine_id, task = _run_task(key, texture, deadline)
        operation["refineTaskId"] = refine_id
        stages.append((refine_id, texture, task))
    output = Path(output_path) if output_path is not None else store.stage / f"meshy-{stages[-1][0]}.glb"
    _download_glb(task, output, deadline)
    if provenance is not None:
        fields = ("status", "type", "ai_model", "created_at", "started_at", "finished_at", "consumed_credits")
        operation["tasks"] = [{"id": task_id, "request": params, **{k: data[k] for k in fields if k in data}}
                              for task_id, params, data in stages]
        provenance.update(operation)
    return output
