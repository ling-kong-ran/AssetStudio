"""Licence metadata for exported GLBs, engine packages, bundles and reports.

What somebody exports may be used for good, in any project, commercially: `licence` "commercial", `licenceUntil`
"perpetual". What contains paid content says so too, for it could only be exported while the subscription was active, and
carries the code of the account that exported it in addition (`accountCode`). That code is what tells it apart from own
work, so an export of paid content without one is an error.
- GLB files carry these fields in `asset.extras.assetstudio`.
- Engine packages and bundles carry them in their manifest.
- Delivery reports and READMEs carry one licence line.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

from ..i18n import tr

LICENCE = "commercial"
LICENCE_UNTIL = "perpetual"
FIELDS = ("licence", "licenceUntil", "accountCode")


def manifest_fields(*, account_code: str | None = None) -> dict[str, str]:
    """The mark of an export: of own work without a code, of paid content with the code of the account."""
    fields = {"licence": LICENCE, "licenceUntil": LICENCE_UNTIL}
    if account_code is None:
        return fields
    if not isinstance(account_code, str) or not account_code.strip():
        raise ValueError(f"The account code of a paid export is empty: {account_code!r}")
    return {**fields, "accountCode": account_code}


def marked(record: dict[str, Any]) -> dict[str, Any]:
    """The mark a manifest or a delivery receipt carries, to compare with `manifest_fields`."""
    return {key: record[key] for key in FIELDS if record.get(key) is not None}


def report_line() -> str:
    return tr("授权：可用于商业项目，永久有效")


def _stamp(doc: Any, account_code: str | None) -> None:
    """Write the mark into a glTF document. A mark from an earlier export gives way."""
    fields = manifest_fields(account_code=account_code)
    if not isinstance(doc, dict):
        raise ValueError("Invalid glTF document: expected JSON object")
    place = doc
    for key, empty in (("asset", {"version": "2.0"}), ("extras", {}), ("assetstudio", {})):
        if not isinstance(place.get(key), dict):
            place[key] = empty
        place = place[key]
    for key in FIELDS:
        place.pop(key, None)
    place.update(fields)


def stamp_glb_bytes(data: bytes, *, account_code: str | None = None) -> bytes:
    """Write the mark into a glTF 2.0 GLB. Other bytes cannot carry one: own work then goes out as it is, paid content
    does not, for without the code of the account it would pass as own work."""
    version, total_len, chunk_len, chunk_type = struct.unpack("<III4s", data[4:20]) if len(data) >= 20 else (0, 0, 0, b"")
    if data[:4] != b"glTF" or version != 2 or chunk_type != b"JSON" or 20 + chunk_len > len(data):
        if account_code is not None:
            raise ValueError("Paid content can only be marked in a glTF 2.0 GLB")
        return data
    try:
        doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid GLB JSON chunk while stamping licence: {exc}") from exc
    _stamp(doc, account_code)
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


def stamp_glb_file(path: Path, *, account_code: str | None = None) -> Path:
    """Write the mark into a GLB file, atomically."""
    raw = path.read_bytes()
    stamped = stamp_glb_bytes(raw, account_code=account_code)
    if stamped == raw:
        return path
    return write_atomic_bytes(path, stamped)


def stamp_gltf_file(path: Path, *, account_code: str | None = None) -> Path:
    """Write the mark into a JSON .gltf file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    _stamp(doc, account_code)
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
