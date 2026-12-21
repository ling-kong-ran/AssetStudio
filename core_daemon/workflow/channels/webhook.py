"""Custom HTTP JSON webhook notification channel and HMAC-SHA256 callback signature verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from ... import store as store_mod
from ...i18n import tr
from ..types import ChannelMessage
from .base import ChannelError

DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_S: tuple[float, ...] = (0.5, 1.5)
DEFAULT_VERIFY_WINDOW_S = 300.0
_NUMERIC_TIMESTAMP_RE = re.compile(r"^\d+(?:\.\d+)?$")


def is_valid_http_url(url: str | None) -> bool:
    """Return True iff `url` is an http:// or https:// URL with a non-empty hostname."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned:
        return False
    try:
        parsed = urlsplit(cleaned)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)
    except ValueError:  # e.g. a broken IPv6 host
        return False


def validate_webhook_url(url: Any) -> str:
    """Validate and normalize a webhook URL for saving; empty string clears it, non-http(s) raises Problem 422."""
    if url is None:
        return ""
    if not isinstance(url, str):
        raise store_mod.Problem(422, tr("Webhook 地址必须以 http:// 或 https:// 开头"), code="INVALID_WEBHOOK_URL")
    cleaned = url.strip()
    if not cleaned:
        return ""
    if not is_valid_http_url(cleaned):
        raise store_mod.Problem(422, tr("Webhook 地址必须以 http:// 或 https:// 开头"), code="INVALID_WEBHOOK_URL")
    return cleaned


def sign(secret: str, timestamp: str | int, body: bytes | str) -> str:
    """Compute the `sha256=<hex>` HMAC signature over `f'{timestamp}.{body}'` exact UTF-8 bytes."""
    body_bytes = body.encode("utf-8") if isinstance(body, str) else bytes(body)
    ts_bytes = str(timestamp).encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), ts_bytes + b"." + body_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify(
    secret: str | None,
    timestamp: str | int | float | None,
    body: bytes | str | None,
    signature: str | None,
    now: float | Callable[[], float] | None = None,
    window_s: float = DEFAULT_VERIFY_WINDOW_S,
) -> bool:
    """Verify an incoming webhook callback signature and replay window without raising."""
    if not isinstance(secret, str) or not secret:
        return False
    if not isinstance(signature, str) or not signature.startswith("sha256="):
        return False
    if timestamp is None or isinstance(timestamp, bool):
        return False
    ts_str = str(timestamp).strip()
    if not _NUMERIC_TIMESTAMP_RE.fullmatch(ts_str):
        return False
    try:
        ts_val = float(ts_str)
    except (ValueError, TypeError):
        return False
    if not math.isfinite(ts_val):
        return False
    try:
        current = now() if callable(now) else (float(now) if now is not None else time.time())
        win = float(window_s)
    except (ValueError, TypeError):
        return False
    if not math.isfinite(current) or not math.isfinite(win) or win < 0:
        return False
    if abs(current - ts_val) > win:
        return False
    if isinstance(body, str):
        body_bytes = body.encode("utf-8")
    elif isinstance(body, (bytes, bytearray, memoryview)):
        body_bytes = bytes(body)
    else:
        return False
    expected = sign(secret, ts_str, body_bytes)
    # As bytes: compare_digest raises on text with non-ASCII characters.
    return hmac.compare_digest(signature.encode("utf-8", "surrogatepass"), expected.encode("ascii"))


def _is_path_key(key: str) -> bool:
    lower = key.lower()
    return lower in ("path", "paths") or lower.endswith("path") or lower.endswith("paths")


def _strip_local_paths(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            k: _strip_local_paths(v)
            for k, v in value.items()
            if not (isinstance(k, str) and _is_path_key(k))
        }
    if isinstance(value, list):
        return [_strip_local_paths(item) for item in value]
    return value


class WebhookChannel:
    """POSTs signed JSON events to a user-configured HTTP(S) webhook endpoint."""

    id: str = "webhook"

    def __init__(
        self,
        config: Callable[[], Mapping[str, Any]] | Mapping[str, Any] | None = None,
        *,
        url: str | None = None,
        secret: str | None = None,
        enabled: bool = True,
        include_paths: bool = False,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_s: Sequence[float] = DEFAULT_BACKOFF_S,
    ) -> None:
        self._config = config
        self._static_config: dict[str, Any] = {
            "enabled": bool(enabled),
            "url": (url or "").strip(),
            "secret": secret,
            "includePaths": bool(include_paths),
        }
        self._now = now
        self._sleep = sleep
        self._timeout_s = float(timeout_s)
        self._max_attempts = max(1, int(max_attempts))
        self._backoff_s = tuple(float(d) for d in backoff_s) or (0.0,)

    def _current_config(self) -> Mapping[str, Any]:
        if self._config is None:
            return self._static_config
        return self._config() if callable(self._config) else self._config

    def ready(self) -> bool:
        cfg = self._current_config()
        return bool(cfg.get("enabled")) and is_valid_http_url(cfg.get("url"))

    def send(self, message: ChannelMessage) -> str | None:
        cfg = self._current_config()
        url = str(cfg.get("url") or "").strip()
        if not is_valid_http_url(url):
            raise ChannelError("Webhook URL is missing or invalid", retryable=False)

        include_paths = bool(cfg.get("includePaths", cfg.get("include_paths", False)))
        payload = dict(message) if include_paths else _strip_local_paths(dict(message))
        body_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        event = str(message.get("event") or "interrupt")
        secret = cfg.get("secret")

        last_error = "Webhook request failed"
        with httpx.Client(timeout=self._timeout_s, follow_redirects=False) as client:
            for attempt in range(1, self._max_attempts + 1):
                ts_str = str(int(self._now()))
                headers: dict[str, str] = {
                    "Content-Type": "application/json; charset=utf-8",
                    "X-AssetStudio-Timestamp": ts_str,
                    "X-AssetStudio-Event": event,
                }
                if isinstance(secret, str) and secret:
                    headers["X-AssetStudio-Signature"] = sign(secret, ts_str, body_bytes)

                try:
                    response = client.post(url, content=body_bytes, headers=headers)
                except httpx.InvalidURL as exc:
                    raise ChannelError(f"Webhook URL is invalid: {exc}", retryable=False) from exc
                except (httpx.HTTPError, OSError) as exc:
                    last_error = f"Webhook network error: {type(exc).__name__}: {exc}"
                    if attempt < self._max_attempts:
                        delay = self._backoff_s[min(attempt - 1, len(self._backoff_s) - 1)]
                        self._sleep(delay)
                        continue
                    raise ChannelError(last_error, retryable=False) from exc

                status = response.status_code
                if 200 <= status < 300:
                    return response.headers.get("X-Request-Id") or response.headers.get("X-Message-Id") or None
                if 300 <= status < 400:
                    raise ChannelError(f"Webhook redirect refused: HTTP {status}", retryable=False)
                if 400 <= status < 500:
                    raise ChannelError(f"Webhook rejected: HTTP {status}", retryable=False)

                last_error = f"Webhook server error: HTTP {status}"
                if attempt < self._max_attempts:
                    delay = self._backoff_s[min(attempt - 1, len(self._backoff_s) - 1)]
                    self._sleep(delay)
                    continue
                break

        # The tries are used up here; the bus must not start another round.
        raise ChannelError(last_error, retryable=False)
