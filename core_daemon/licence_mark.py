"""Non-commercial / commercial licence metadata for exported GLBs, engine packages, bundles and reports.

Non-commercial is stated as data, never enforced by obstruction: nothing is blocked, watermarked or degraded.
- GLB files carry `asset.extras.assetstudio.licence` = "non-commercial" | "commercial", plus
  `asset.extras.assetstudio.licenceUntil` = "perpetual" | "YYYY-MM-DD" when commercial.
- Engine packages and bundles carry `"licence"` (and `"licenceUntil"` when commercial) in their manifest.
- Delivery reports and READMEs carry one quiet licence line.
- Godot, Unity and Unreal import scripts print that notice once on import when `"non-commercial"`, never refusing.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

from .i18n import tr

LICENCE_COMMERCIAL = "commercial"
LICENCE_NON_COMMERCIAL = "non-commercial"
LICENCE_PERPETUAL = "perpetual"

NON_COMMERCIAL_IMPORT_NOTICE = (
    "AssetStudio: exported under a non-commercial licence "
    "(non-commercial use only; re-export with a Commercial plan for commercial use)."
)


def normalize_licence(value: str | None) -> str:
    return LICENCE_COMMERCIAL if str(value or "").strip().lower() == LICENCE_COMMERCIAL else LICENCE_NON_COMMERCIAL


def normalize_licence_until(licence: str, licence_until: str | None = None) -> str | None:
    if normalize_licence(licence) != LICENCE_COMMERCIAL:
        return None
    clean = str(licence_until or "").strip()
    if not clean:
        return None
    return LICENCE_PERPETUAL if clean.lower() == LICENCE_PERPETUAL else clean


def normalize_account_code(code: str | None) -> str | None:
    clean = str(code or "").strip()
    return clean[:64] if clean else None


def manifest_fields(
    licence: str,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> dict[str, str]:
    mark = normalize_licence(licence)
    until = normalize_licence_until(mark, licence_until)
    out = {"licence": mark}
    if until:
        out["licenceUntil"] = until
    acct = normalize_account_code(account_code)
    if acct:
        out["accountCode"] = acct
    return out


def report_line(licence: str, licence_until: str | None = None, *, perpetual_after_months: int = 12) -> str:
    mark = normalize_licence(licence)
    if mark == LICENCE_COMMERCIAL:
        until = normalize_licence_until(mark, licence_until)
        if until == LICENCE_PERPETUAL:
            return tr("授权：商业授权（永久）")
        if until:
            if perpetual_after_months > 0:
                return tr("授权：商业授权（有效期至 {date}，订满 {n} 个月后永久保留）", date=until, n=perpetual_after_months)
            return tr("授权：商业授权（有效期至 {date}）", date=until)
        return tr("授权：商业授权（commercial），可用于商业项目与发行。")
    return tr("授权：免费版非商业导出（non-commercial），仅限非商业使用；购买商业授权后重新导出可写入商业授权标记。")


def stamp_glb_bytes(
    data: bytes,
    licence: str,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> bytes:
    """Write `asset.extras.assetstudio.licence` (and `licenceUntil`, `accountCode` when present) into a glTF 2.0 GLB."""
    mark = normalize_licence(licence)
    until = normalize_licence_until(mark, licence_until)
    acct = normalize_account_code(account_code)
    if len(data) < 20 or data[:4] != b"glTF":
        return data
    version, total_len, chunk_len, chunk_type = struct.unpack("<III4s", data[4:20])
    if version != 2 or chunk_type != b"JSON" or 20 + chunk_len > len(data):
        return data
    try:
        doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid GLB JSON chunk while stamping licence: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("Invalid GLB JSON chunk: expected JSON object")

    asset = doc.get("asset")
    if not isinstance(asset, dict):
        asset = {"version": "2.0"}
        doc["asset"] = asset
    extras = asset.get("extras")
    if not isinstance(extras, dict):
        extras = {}
        asset["extras"] = extras
    ns = extras.get("assetstudio")
    if not isinstance(ns, dict):
        ns = {}
        extras["assetstudio"] = ns
    ns["licence"] = mark
    if until:
        ns["licenceUntil"] = until
    else:
        ns.pop("licenceUntil", None)
    if acct:
        ns["accountCode"] = acct
    else:
        ns.pop("accountCode", None)

    json_bytes = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(json_bytes)) % 4
    if pad:
        json_bytes += b" " * pad
    tail = data[20 + chunk_len : total_len] if total_len <= len(data) else data[20 + chunk_len :]
    new_total = 20 + len(json_bytes) + len(tail)
    header = struct.pack("<4sIII4s", b"glTF", 2, new_total, len(json_bytes), b"JSON")
    return header + json_bytes + tail


def write_atomic_bytes(path: Path, data: bytes) -> Path:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".glb-lic-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def stamp_glb_file(
    path: Path,
    licence: str,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> Path:
    """Atomically stamp `asset.extras.assetstudio.licence` (and `licenceUntil`, `accountCode`) into a GLB file."""
    raw = path.read_bytes()
    stamped = stamp_glb_bytes(raw, licence, licence_until, account_code=account_code)
    if stamped == raw:
        return path
    return write_atomic_bytes(path, stamped)


def stamp_gltf_file(
    path: Path,
    licence: str,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> Path:
    """Stamp `asset.extras.assetstudio.licence` (and `licenceUntil`, `accountCode`) into a JSON .gltf file."""
    mark = normalize_licence(licence)
    until = normalize_licence_until(mark, licence_until)
    acct = normalize_account_code(account_code)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Invalid glTF document in {path}: expected JSON object")
    asset = doc.setdefault("asset", {"version": "2.0"})
    if not isinstance(asset, dict):
        asset = {"version": "2.0"}
        doc["asset"] = asset
    extras = asset.get("extras")
    if not isinstance(extras, dict):
        extras = {}
        asset["extras"] = extras
    ns = extras.get("assetstudio")
    if not isinstance(ns, dict):
        ns = {}
        extras["assetstudio"] = ns
    ns["licence"] = mark
    if until:
        ns["licenceUntil"] = until
    else:
        ns.pop("licenceUntil", None)
    if acct:
        ns["accountCode"] = acct
    else:
        ns.pop("accountCode", None)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_glb_assetstudio(source: bytes | Path) -> dict[str, Any] | None:
    data = source.read_bytes() if isinstance(source, Path) else source
    if len(data) < 20 or data[:4] != b"glTF":
        return None
    version, _total, chunk_len, chunk_type = struct.unpack("<III4s", data[4:20])
    if version != 2 or chunk_type != b"JSON" or 20 + chunk_len > len(data):
        return None
    try:
        doc: Any = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid GLB JSON chunk while reading licence: {exc}") from exc
    if not isinstance(doc, dict):
        return None
    ns = ((doc.get("asset") or {}).get("extras") or {}).get("assetstudio")
    return ns if isinstance(ns, dict) else None


def read_glb_licence(source: bytes | Path) -> str | None:
    """Read `asset.extras.assetstudio.licence` from GLB bytes or a GLB file path."""
    ns = _read_glb_assetstudio(source)
    val = ns.get("licence") if ns else None
    return str(val) if isinstance(val, str) else None


def read_glb_licence_until(source: bytes | Path) -> str | None:
    """Read `asset.extras.assetstudio.licenceUntil` from GLB bytes or a GLB file path."""
    ns = _read_glb_assetstudio(source)
    val = ns.get("licenceUntil") if ns else None
    return str(val) if isinstance(val, str) else None


def read_glb_account_code(source: bytes | Path) -> str | None:
    """Read `asset.extras.assetstudio.accountCode` from GLB bytes or a GLB file path."""
    ns = _read_glb_assetstudio(source)
    val = ns.get("accountCode") if ns else None
    return str(val) if isinstance(val, str) else None
