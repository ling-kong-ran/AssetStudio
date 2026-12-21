"""Cloud mode switch. The cloud server itself is closed and lives outside this repository.

`ASSET_STUDIO_CLOUD_MODE=1` makes `create_app` mount the extension module named by `ASSET_STUDIO_CLOUD_EXTENSION`
(default `assetstudio_cloud`) instead of the local workspace routes. The module provides `mount(app, store)`.
"""
from __future__ import annotations

import importlib
import ipaddress
import os
import sys
from types import ModuleType


def is_cloud_mode() -> bool:
    val = str(os.environ.get("ASSET_STUDIO_CLOUD_MODE", "")).strip().lower()
    return val in ("1", "true", "yes", "on")


def _cloud_dev_flag() -> bool:
    val = str(os.environ.get("ASSET_STUDIO_CLOUD_DEV", "")).strip().lower()
    return val in ("1", "true", "yes", "on")


def is_cloud_dev_mode() -> bool:
    """Dev-only cloud helpers (loopback only, never in a frozen packaged build)."""
    return not getattr(sys, "frozen", False) and is_cloud_mode() and _cloud_dev_flag()


def is_loopback_host(host: str | None) -> bool:
    raw = str(host or "").strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if not raw:
        return False
    if raw.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(raw.split("%")[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        return addr.is_loopback
    except ValueError:
        return False


def require_cloud_dev_loopback(host: str | None) -> None:
    if not _cloud_dev_flag():
        return
    if not is_loopback_host(host):
        raise SystemExit(
            f"Refusing to start with ASSET_STUDIO_CLOUD_DEV=1 on non-loopback host {host!r}; "
            "bind to 127.0.0.1, ::1 or localhost."
        )


def load_extension() -> ModuleType:
    """The cloud server module; cloud mode without it refuses to start instead of serving a local workspace."""
    name = os.environ.get("ASSET_STUDIO_CLOUD_EXTENSION") or "assetstudio_cloud"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise SystemExit(f"ASSET_STUDIO_CLOUD_MODE=1 needs the cloud server module {name!r} on the Python path.") from exc
