"""Tripo3D OpenAPI v3 client: image -> textured PBR GLB.

Contract (developers.tripo3d.ai, read 2026-12-11):
  POST /files                         multipart field `file`      -> data.file_token
  POST /generation/image-to-model     {"input": token, "model"...} -> data.task_id
  GET  /tasks/{task_id}               data.status / progress / output.model_url / credits_consumed
  GET  /account/balance               data.balance (credits; 1 credit = $0.01)
Every response is the envelope {"code": 0, "data": {...}}; errors carry `code` and `message`.
Generated files are kept for 7 days, so the GLB is downloaded as soon as the task succeeds.

The key, base URL and model come from the app's AI channel settings (`tripo_api`, or TRIPO_API_KEY).
"""
from __future__ import annotations

import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

DEFAULT_BASE_URL = "https://openapi.tripo3d.ai/v3"
DEFAULT_MODEL = "v3.1-20260211"
PROVIDER_ID = "tripo_api"
TERMINAL_STATUSES = ("success", "failed", "cancelled", "banned", "expired")
MAX_GLB_BYTES = 300 * 1024 * 1024
# request-level codes that mean "not processed, try again later"
_RETRY_CODES = {1007, 2000, 1008}
_MESSAGES = {
    2: "Tripo API Key 缺失或未授权，请在 AI 渠道设置里检查",
    1002: "Tripo API Key 无效，请在 AI 渠道设置里检查",
    1007: "Tripo 请求过于频繁，请稍后重试",
    2000: "Tripo 并发任务已满，请稍后重试",
    1008: "Tripo 服务暂时不可用，请稍后重试",
    2008: "参考图没有通过 Tripo 的内容审核",
    2010: "Tripo 额度不足，请充值后重试",
    2015: "所选 Tripo 模型版本已下线，请在 AI 渠道设置里换成 v3 版本",
    2018: "模型过于复杂，Tripo 无法生成",
}


class TripoError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None, http_status: int | None = None):
        self.code = code
        self.http_status = http_status
        self.user_message = _MESSAGES.get(code or -1) or message
        super().__init__(self.user_message)


def _normalize_base_url(url: str | None) -> str:
    u = (url or "").strip().rstrip("/")
    # the v2 OpenAPI (api.tripo3d.ai/v2/openapi) was the app's old default and no longer serves these routes
    if not u or "api.tripo3d.ai/v2" in u:
        return DEFAULT_BASE_URL
    return u


def _normalize_model(model: str | None) -> str:
    m = (model or "").strip()
    # v1.x / v2.x were retired on 2026-12-01 (code 2015)
    if not m or m.startswith(("v1.", "v2.")):
        return DEFAULT_MODEL
    return m


def resolve_settings(store: Any) -> dict[str, Any]:
    """{"configured", "apiKey", "baseUrl", "model"} from the app's Tripo channel."""
    from .ai_keys import get_decrypted_key, list_ai_providers

    key = None
    entry: dict[str, Any] = {}
    try:
        key = get_decrypted_key(store, PROVIDER_ID)
        entry = next((p for p in list_ai_providers(store)["providers"] if p["id"] == PROVIDER_ID), {}) or {}
    except Exception:
        pass
    return {
        "configured": bool(key),
        "apiKey": key or None,
        "baseUrl": _normalize_base_url(entry.get("baseUrl")),
        "model": _normalize_model(entry.get("model")),
    }


def _encode_multipart(field: str, path: Path) -> tuple[bytes, str]:
    boundary = f"----assetstudio{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode("utf-8")
    return head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8"), f"multipart/form-data; boundary={boundary}"


class TripoClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL, *,
                 timeout_s: float = 60.0, sleep: Callable[[float], None] = time.sleep):
        if not api_key:
            raise TripoError("Tripo API Key 未配置", code=2)
        self.api_key = api_key
        self.base_url = _normalize_base_url(base_url)
        self.model = _normalize_model(model)
        self.timeout_s = timeout_s
        self._sleep = sleep

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, *, body: bytes | None = None, content_type: str | None = None,
                 retries: int = 5) -> dict[str, Any]:
        """One API call; retries only when Tripo says the request was not processed (429 / 503)."""
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        delay = 1.0
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8") or "{}")
                    status = resp.status
                    retry_after = None
            except urllib.error.HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    payload = json.loads(exc.read().decode("utf-8") or "{}")
                except Exception:
                    payload = {"code": None, "message": f"HTTP {exc.code}"}
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise TripoError(f"无法连接 Tripo（{self.base_url}）：{exc}") from exc
            code = payload.get("code")
            if status < 400 and code == 0:
                return payload.get("data") or {}
            retryable = status in (429, 503) or code in _RETRY_CODES
            if retryable and attempt < retries:
                try:
                    wait = float(retry_after) if retry_after is not None else delay
                except ValueError:
                    wait = delay
                self._sleep(max(0.0, min(wait, 30.0)))
                delay = min(delay * 2.0, 16.0)
                continue
            msg = str(payload.get("message") or f"HTTP {status}")
            raise TripoError(f"Tripo 返回错误 {code}：{msg}", code=code if isinstance(code, int) else None, http_status=status)
        raise TripoError("Tripo 请求多次重试仍失败")

    # ------------------------------------------------------------------ API
    def balance(self) -> dict[str, Any]:
        return self._request("GET", "/account/balance")

    def upload_image(self, path: str | Path) -> str:
        p = Path(path)
        body, ctype = _encode_multipart("file", p)
        data = self._request("POST", "/files", body=body, content_type=ctype)
        token = data.get("file_token")
        if not token:
            raise TripoError("Tripo 上传成功但没有返回 file_token")
        return str(token)

    def create_image_task(self, file_token: str, *, texture_quality: str = "standard", face_limit: int | None = None) -> str:
        spec: dict[str, Any] = {"input": file_token, "model": self.model, "texture": True, "pbr": True,
                                "texture_quality": texture_quality}
        if face_limit:
            spec["face_limit"] = int(face_limit)
        # A lost response may still have created (and billed) the task, so transport errors are not retried
        # here; 429 / 503 are, because Tripo rejected those requests before creating anything.
        data = self._request("POST", "/generation/image-to-model", body=json.dumps(spec).encode("utf-8"),
                             content_type="application/json")
        task_id = data.get("task_id")
        if not task_id:
            raise TripoError("Tripo 没有返回 task_id")
        return str(task_id)

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"/tasks/{task_id}")

    def wait_task(self, task_id: str, *, timeout_s: float = 900.0, poll_s: float = 4.0,
                  on_progress: Callable[[str, int], None] | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            t = self.get_task(task_id)
            status = str(t.get("status") or "unknown")
            if on_progress:
                on_progress(status, int(t.get("progress") or 0))
            if status == "success":
                if t.get("files_expired") or not (t.get("output") or {}).get("model_url"):
                    raise TripoError("Tripo 任务完成，但模型文件已过期或缺失")
                return t
            if status in TERMINAL_STATUSES:
                detail = t.get("error_message") or status
                raise TripoError(f"Tripo 生成失败（{status}）：{detail}", code=t.get("error_code"))
            if time.monotonic() > deadline:
                raise TripoError(f"Tripo 生成超过 {timeout_s:.0f} 秒仍未完成（任务 {task_id}，状态 {status}）")
            self._sleep(poll_s)

    def download(self, url: str, dest: str | Path) -> Path:
        out = Path(dest)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        size = 0
        try:
            # signed storage URL: no Authorization header
            with urllib.request.urlopen(urllib.request.Request(url), timeout=self.timeout_s) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_GLB_BYTES:
                        raise TripoError("Tripo 返回的模型超过 300 MB")
                    fh.write(chunk)
        except TripoError:
            tmp.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            raise TripoError(f"下载 Tripo 模型失败：{exc}") from exc
        tmp.replace(out)
        return out

    def image_to_glb(self, image_path: str | Path, out_glb: str | Path, *, texture_quality: str = "standard",
                     timeout_s: float = 900.0, on_progress: Callable[[str, int], None] | None = None) -> dict[str, Any]:
        """Upload -> generate -> wait -> download. Returns what the job record keeps."""
        t0 = time.monotonic()
        token = self.upload_image(image_path)
        task_id = self.create_image_task(token, texture_quality=texture_quality)
        if on_progress:
            on_progress("queued", 0)
        task = self.wait_task(task_id, timeout_s=timeout_s, on_progress=on_progress)
        out = task.get("output") or {}
        glb = self.download(out["model_url"], out_glb)
        return {
            "taskId": task_id,
            "model": self.model,
            "glbPath": str(glb),
            "renderedImageUrl": out.get("rendered_image_url"),
            "creditsConsumed": task.get("credits_consumed"),
            "seconds": round(time.monotonic() - t0, 1),
        }
