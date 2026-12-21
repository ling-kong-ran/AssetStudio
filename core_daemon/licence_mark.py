"""Open-source (Apache-2.0) export metadata helpers for AssetStudio OSS."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

LICENCE_OPEN_SOURCE = "open-source"
LICENCE_COMMERCIAL = "open-source"
LICENCE_NON_COMMERCIAL = "open-source"
LICENCE_PERPETUAL = "perpetual"
NON_COMMERCIAL_IMPORT_NOTICE = "AssetStudio Open Source (Apache-2.0)"


def normalize_licence(value: str | None) -> str:
    return LICENCE_OPEN_SOURCE


def normalize_licence_until(licence: str, licence_until: str | None = None) -> str | None:
    return None


def normalize_account_code(code: str | None) -> str | None:
    return None


def manifest_fields(
    licence: str = LICENCE_OPEN_SOURCE,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> dict[str, str]:
    return {"licence": LICENCE_OPEN_SOURCE}


def report_line(
    licence: str = LICENCE_OPEN_SOURCE,
    licence_until: str | None = None,
    *,
    perpetual_after_months: int = 0,
) -> str:
    return "Licence: AssetStudio Open Source (Apache-2.0)"


def write_atomic_bytes(path: Path, data: bytes) -> Path:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".glb-oss-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def stamp_glb_bytes(
    data: bytes,
    licence: str = LICENCE_OPEN_SOURCE,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> bytes:
    return data


def stamp_glb_file(
    path: Path,
    licence: str = LICENCE_OPEN_SOURCE,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> Path:
    return path


def stamp_gltf_file(
    path: Path,
    licence: str = LICENCE_OPEN_SOURCE,
    licence_until: str | None = None,
    *,
    account_code: str | None = None,
) -> Path:
    return path


def read_glb_licence(source: bytes | Path) -> str | None:
    return LICENCE_OPEN_SOURCE


def read_glb_licence_until(source: bytes | Path) -> str | None:
    return None


def read_glb_account_code(source: bytes | Path) -> str | None:
    return None
