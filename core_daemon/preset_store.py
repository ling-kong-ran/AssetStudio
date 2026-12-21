"""Local-only asset preset registry for AssetStudio Open Source (zero cloud DRM)."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
from typing import Any, Iterator

from .store import Problem

_BUNDLED: dict[str, dict[str, Any]] = {}


def configure(*args: Any, **kwargs: Any) -> None:
    return None


def attach(store: Any) -> None:
    return None


def register_bundled(entry_or_id: str | dict[str, Any], path: Path, meta: dict[str, Any] | None = None) -> None:
    if isinstance(entry_or_id, dict):
        aid = str(entry_or_id.get("assetId") or entry_or_id.get("id") or "")
        _BUNDLED[aid] = {**entry_or_id, "assetId": aid, "path": Path(path), **(meta or {})}
    else:
        _BUNDLED[str(entry_or_id)] = {"assetId": str(entry_or_id), "path": Path(path), **(meta or {})}


def signed_in() -> bool:
    return False


def licence() -> str:
    return "open-source"


def is_paid_tier(tier: str | None) -> bool:
    return False


def is_paid_preset(asset_id: str) -> bool:
    return False


def catalog(family: str | None = None) -> list[dict[str, Any]]:
    items = list(_BUNDLED.values())
    if family:
        prefix = f"{family}."
        items = [i for i in items if str(i.get("assetId", "")).startswith(prefix)]
    return items


def public_catalog(family: str | None = None) -> list[dict[str, Any]]:
    return catalog(family)


def invalidate_catalog() -> None:
    return None


def get(asset_id: str) -> dict[str, Any]:
    if asset_id in _BUNDLED:
        return dict(_BUNDLED[asset_id])
    raise Problem(404, f"Preset not found in local OSS catalog: {asset_id}", code="PRESET_NOT_FOUND")


def check(asset_id: str) -> dict[str, Any]:
    return get(asset_id)


def require_live_grant(asset_id: str) -> dict[str, Any]:
    return get(asset_id)


def open(asset_id: str) -> bytes:  # noqa: A001
    entry = get(asset_id)
    return Path(entry["path"]).read_bytes()


def open_preview(asset_id: str) -> bytes:
    return open(asset_id)


def open_derivative(data: bytes, **kwargs: Any) -> bytes:
    return data


def seal_derivative(data: bytes, **kwargs: Any) -> bytes:
    return data


def apply_decrypted_bytes_hook(data: bytes, **kwargs: Any) -> bytes:
    return data


@contextmanager
def temp_file(asset_id: str, suffix: str = ".glb") -> Iterator[Path]:
    raw = open(asset_id)
    with tempfile.TemporaryDirectory(prefix="as_oss_preset_") as tmp:
        p = Path(tmp) / f"preset{suffix}"
        p.write_bytes(raw)
        yield p


def thumbnail(asset_id: str) -> bytes | None:
    return None


def progress(asset_id: str) -> dict[str, Any]:
    return {"assetId": asset_id, "state": "idle", "progress": 0}


def status(asset_id: str | None = None) -> dict[str, Any]:
    return {"mode": "open_source", "signedIn": False, "bundled": len(_BUNDLED)}


def remembered(asset_id: str) -> bool:
    return asset_id in _BUNDLED


def start_download(asset_id: str) -> dict[str, Any]:
    raise Problem(404, f"Cloud preset downloads are not enabled in OSS mode: {asset_id}", code="PRESET_NOT_FOUND")


def unlock(asset_id: str) -> dict[str, Any]:
    return get(asset_id)
