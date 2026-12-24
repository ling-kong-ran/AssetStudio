"""One HTTP request to a provider, and the picture a provider answers with an address for."""
from __future__ import annotations

import json
import re
import time
from typing import Any
from urllib import error as url_error, request as url_request

try:
    import httpx
except ImportError:
    httpx = None

from ..i18n import tr
from ..store import Problem


def get_json(url: str, headers: dict[str, str], timeout: float = 15.0) -> tuple[int, Any, str]:
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            try:
                body = resp.json()
            except ValueError:
                body = None
            return resp.status_code, body, resp.text[:400]
    req = url_request.Request(url, headers=headers, method="GET")
    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(text)
            except ValueError:
                body = None
            return resp.status, body, text[:400]
    except url_error.HTTPError as exc:
        text = exc.read(400).decode("utf-8", errors="replace")
        return exc.code, None, text


def post_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 90.0,
) -> tuple[int, Any, str]:
    req_headers = {"Content-Type": "application/json", **headers}
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.post(url, json=body, headers=req_headers)
            try:
                parsed = resp.json()
            except ValueError:
                parsed = None
            return resp.status_code, parsed, resp.text[:500]
    raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = url_request.Request(url, data=raw_bytes, headers=req_headers, method="POST")
    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            return resp.status, parsed, text[:500]
    except url_error.HTTPError as exc:
        text = exc.read(500).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        return exc.code, parsed, text


FETCH_PAUSES = (2.0, 6.0)  # before the second and the third try


def fetch_picture(address: str) -> bytes:
    """The picture a provider made and answered with an address. An address that is refused for good is not tried again."""
    if not re.match(r"^https?://", address, re.I):
        raise _not_fetched(address[:80])
    for pause in (*FETCH_PAUSES, None):
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                answer = client.get(address)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            reason = str(exc) or type(exc).__name__
        else:
            if 200 <= answer.status_code < 300:
                return answer.content
            reason = f"HTTP {answer.status_code}"
            if answer.status_code in (403, 404, 410):
                break
        if pause is not None:
            time.sleep(pause)
    raise _not_fetched(reason[:200])


def _not_fetched(reason: str) -> Problem:
    return Problem(502, tr("图像模型画好的图片没有下载下来（{reason}）。重试会重新画一张。", reason=reason))
