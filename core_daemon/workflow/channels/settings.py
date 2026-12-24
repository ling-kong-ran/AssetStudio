"""Persisted settings for desktop notifications and custom webhooks.

Webhook secrets are encrypted before writing to `workflow_settings` and are never returned
by `load_channels()` or `save_channels()` (only `secretMasked` is exposed).
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ... import local_secrets, store as store_mod
from ...i18n import tr
from .webhook import validate_webhook_url

logger = logging.getLogger(__name__)

_CHANNELS_KEY = "channels"
_KEY_FILE_NAME = ".workflow_channel.key"
DEFAULT_DESKTOP_ENABLED = True
DEFAULT_DELAY_SECONDS = 30
MAX_DELAY_SECONDS = 86400


def _fernet_for_root(root: Path, *, create: bool) -> Any:
    from cryptography.fernet import Fernet

    key_path = root / _KEY_FILE_NAME
    if key_path.is_file():
        return Fernet(key_path.read_bytes().strip())
    if not create:
        return None
    root.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=".channel-key-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            if os.name != "nt":
                os.chmod(tmp_name, 0o600)
            handle.write(key)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, key_path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)
    return Fernet(key)


def _protect_secret_entry(root: Path, secret: str) -> dict[str, str]:
    clean = secret.strip()
    protected = local_secrets.protect(clean)
    if protected.get("protectedKey"):
        return protected
    # Without the Windows data protection local_secrets keeps clear text; a webhook secret is never written like that.
    return {"fernetKey": _fernet_for_root(root, create=True).encrypt(clean.encode("utf-8")).decode("ascii")}


def _unprotect_secret_entry(root: Path, entry: Mapping[str, Any]) -> str | None:
    if entry.get("protectedKey"):
        return local_secrets.unprotect(dict(entry))
    if not entry.get("fernetKey"):
        return None
    from cryptography.fernet import InvalidToken

    try:
        fernet = _fernet_for_root(root, create=False)
        if fernet is None:
            raise store_mod.Problem(
                500,
                "Stored webhook secret cannot be decrypted: key file missing",
                code="CHANNEL_SECRET_UNREADABLE",
            )
        return fernet.decrypt(str(entry["fernetKey"]).encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError, OSError) as exc:
        raise store_mod.Problem(
            500,
            f"Stored webhook secret cannot be decrypted: {exc}",
            code="CHANNEL_SECRET_UNREADABLE",
        ) from exc


def _mask_secret(secret: str | None) -> str | None:
    if not secret:
        return None
    clean = secret.strip()
    if not clean:
        return None
    if len(clean) <= 2:
        return "****"
    return local_secrets.mask(clean)


def _read_stored(records: Any) -> dict[str, Any]:
    raw = records.get_setting(_CHANNELS_KEY)
    desktop_raw = raw.get("desktop") if isinstance(raw, Mapping) and isinstance(raw.get("desktop"), Mapping) else {}
    webhook_raw = raw.get("webhook") if isinstance(raw, Mapping) and isinstance(raw.get("webhook"), Mapping) else {}

    desktop_enabled = desktop_raw.get("enabled")
    if not isinstance(desktop_enabled, bool):
        desktop_enabled = DEFAULT_DESKTOP_ENABLED

    delay = desktop_raw.get("delaySeconds")
    if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(float(delay)) or delay < 0:
        delay = DEFAULT_DELAY_SECONDS

    webhook_enabled = webhook_raw.get("enabled")
    if not isinstance(webhook_enabled, bool):
        webhook_enabled = False

    url = webhook_raw.get("url")
    url_clean = url.strip() if isinstance(url, str) else ""

    include_paths = webhook_raw.get("includePaths")
    if not isinstance(include_paths, bool):
        include_paths = False

    secret_entry = webhook_raw.get("secretEntry")
    if not isinstance(secret_entry, Mapping):
        secret_entry = {}

    return {
        "desktop": {
            "enabled": desktop_enabled,
            "delaySeconds": int(delay) if isinstance(delay, int) or float(delay).is_integer() else float(delay),
        },
        "webhook": {
            "enabled": webhook_enabled,
            "url": url_clean,
            "includePaths": include_paths,
            "secretEntry": dict(secret_entry),
        },
    }


def _public_shape(records: Any, stored: Mapping[str, Any]) -> dict[str, Any]:
    secret: str | None = None
    secret_error: str | None = None
    try:
        secret = _unprotect_secret_entry(records.root, stored["webhook"].get("secretEntry"))
    except store_mod.Problem as exc:
        if exc.code != "CHANNEL_SECRET_UNREADABLE":
            raise
        secret_error = str(exc)
    return {
        "desktop": {
            "enabled": bool(stored["desktop"]["enabled"]),
            "delaySeconds": stored["desktop"]["delaySeconds"],
        },
        "webhook": {
            "enabled": bool(stored["webhook"]["enabled"]),
            "url": str(stored["webhook"]["url"]),
            "secretMasked": _mask_secret(secret),
            **({"secretUnreadable": True, "secretError": secret_error} if secret_error else {}),
            "includePaths": bool(stored["webhook"]["includePaths"]),
        },
    }


def load_channels(records: Any) -> dict[str, Any]:
    """Load public channel settings without exposing the raw webhook secret."""
    return _public_shape(records, _read_stored(records))


def desktop_config(records: Any) -> dict[str, Any]:
    """Return desktop channel runtime settings."""
    return dict(_read_stored(records)["desktop"])


def webhook_secret(records: Any) -> str | None:
    """Return the decrypted webhook secret for signing outbound requests or verifying callbacks."""
    stored = _read_stored(records)
    return _unprotect_secret_entry(records.root, stored["webhook"].get("secretEntry"))


def webhook_config(records: Any) -> dict[str, Any]:
    """Return runtime webhook configuration including the decrypted secret."""
    stored = _read_stored(records)
    wh = stored["webhook"]
    return {
        "enabled": bool(wh["enabled"]),
        "url": str(wh["url"]),
        "secret": _unprotect_secret_entry(records.root, wh.get("secretEntry")),
        "includePaths": bool(wh["includePaths"]),
    }


def _clean_delay(raw: Any) -> int | float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise store_mod.Problem(422, tr("通知延迟时间必须为非负数字"), code="INVALID_CHANNEL_SETTINGS")
    value = float(raw)
    if not math.isfinite(value) or value < 0 or value > MAX_DELAY_SECONDS:
        raise store_mod.Problem(422, tr("通知延迟时间必须为非负数字"), code="INVALID_CHANNEL_SETTINGS")
    return int(value) if isinstance(raw, int) or value.is_integer() else value


def save_channels(store: Any, records: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and persist desktop and webhook notification settings."""
    if not isinstance(body, Mapping):
        raise store_mod.Problem(422, tr("通知渠道设置必须为对象"), code="INVALID_CHANNEL_SETTINGS")

    current = _read_stored(records)
    desktop = dict(current["desktop"])
    webhook = {
        "enabled": current["webhook"]["enabled"],
        "url": current["webhook"]["url"],
        "includePaths": current["webhook"]["includePaths"],
        "secretEntry": dict(current["webhook"]["secretEntry"]),
    }

    if "desktop" in body and body["desktop"] is not None:
        raw_desktop = body["desktop"]
        if not isinstance(raw_desktop, Mapping):
            raise store_mod.Problem(422, tr("桌面通知设置无效"), code="INVALID_CHANNEL_SETTINGS")
        if "enabled" in raw_desktop and raw_desktop["enabled"] is not None:
            if not isinstance(raw_desktop["enabled"], bool):
                raise store_mod.Problem(422, tr("桌面通知开关必须为布尔值"), code="INVALID_CHANNEL_SETTINGS")
            desktop["enabled"] = raw_desktop["enabled"]
        if "delaySeconds" in raw_desktop and raw_desktop["delaySeconds"] is not None:
            desktop["delaySeconds"] = _clean_delay(raw_desktop["delaySeconds"])

    if "webhook" in body and body["webhook"] is not None:
        raw_webhook = body["webhook"]
        if not isinstance(raw_webhook, Mapping):
            raise store_mod.Problem(422, tr("Webhook 设置无效"), code="INVALID_CHANNEL_SETTINGS")
        if "enabled" in raw_webhook and raw_webhook["enabled"] is not None:
            if not isinstance(raw_webhook["enabled"], bool):
                raise store_mod.Problem(422, tr("Webhook 开关必须为布尔值"), code="INVALID_CHANNEL_SETTINGS")
            webhook["enabled"] = raw_webhook["enabled"]
        if "url" in raw_webhook:
            webhook["url"] = validate_webhook_url(raw_webhook["url"])
        if "includePaths" in raw_webhook and raw_webhook["includePaths"] is not None:
            if not isinstance(raw_webhook["includePaths"], bool):
                raise store_mod.Problem(422, tr("Webhook 路径开关必须为布尔值"), code="INVALID_CHANNEL_SETTINGS")
            webhook["includePaths"] = raw_webhook["includePaths"]
        if "secret" in raw_webhook and raw_webhook["secret"] is not None:
            raw_secret = raw_webhook["secret"]
            if not isinstance(raw_secret, str):
                raise store_mod.Problem(422, tr("Webhook 密钥必须为字符串"), code="INVALID_CHANNEL_SETTINGS")
            clean_secret = raw_secret.strip()
            if not clean_secret:
                webhook["secretEntry"] = {}
            else:
                webhook["secretEntry"] = _protect_secret_entry(records.root, clean_secret)

    to_store = {
        "desktop": desktop,
        "webhook": webhook,
    }
    records.put_setting(_CHANNELS_KEY, to_store)
    return _public_shape(records, to_store)
