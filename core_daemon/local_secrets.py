"""Keys the user typed in, as they are kept on this computer: encrypted for the Windows account, in clear text elsewhere."""

from __future__ import annotations

import base64
import os
from typing import Any

from .i18n import tr
from .store import Problem


def protect(secret: str) -> dict[str, str]:
    raw = secret.strip()
    if os.name == "nt":
        try:
            import win32crypt  # type: ignore

            enc = win32crypt.CryptProtectData(raw.encode("utf-8"), None, None, None, None, 1)
            return {"protectedKey": base64.b64encode(enc).decode("ascii")}
        except Exception as exc:
            raise Problem(500, tr("无法使用本机 DPAPI 加密保存 API Key：{exc}", exc=exc)) from exc
    return {"apiKey": raw}


def unprotect(entry: dict[str, Any]) -> str | None:
    if not isinstance(entry, dict):
        return None
    if entry.get("protectedKey"):
        try:
            import win32crypt  # type: ignore

            enc = base64.b64decode(entry["protectedKey"], validate=True)
            return win32crypt.CryptUnprotectData(enc, None, None, None, 1)[1].decode("utf-8").strip() or None
        except Exception as exc:
            raise Problem(500, tr("当前用户无法解密已保存的 API Key，请重新配置")) from exc
    val = entry.get("apiKey")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def mask(key: str | None) -> str | None:
    if not key:
        return None
    clean = key.strip()
    if len(clean) <= 8:
        return "****" + clean[-2:]
    prefix = clean[:4] if clean[:3].isalpha() else clean[:2]
    return f"{prefix}****{clean[-4:]}"
