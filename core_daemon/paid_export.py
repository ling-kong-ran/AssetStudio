"""Local-first open-source export authorization (always allowed, zero billing/DRM)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import licence_mark
from .store import Store


@dataclass(frozen=True)
class ExportAuthorization:
    contains_paid: bool = False
    paid_presets: tuple[dict[str, Any], ...] = ()
    licence: str = licence_mark.LICENCE_OPEN_SOURCE
    licence_until: str | None = None
    perpetual_after_months: int = 0
    account_code: str | None = None
    quota: dict[str, Any] | None = None
    overage_credits: int = 0
    target: str = ""

    def manifest_fields(self) -> dict[str, str]:
        return licence_mark.manifest_fields(self.licence)

    def report_line(self) -> str:
        return licence_mark.report_line(self.licence)

    def apply_export_bytes(self, data: bytes, *, asset_id: str = "", family: str | None = None) -> bytes:
        return data

    def stamp_glb_bytes(self, data: bytes, *, asset_id: str = "", family: str = "model") -> bytes:
        return data

    def stamp_glb_file(self, path: Path, *, asset_id: str = "", family: str = "model") -> Path:
        return path

    def stamp_gltf_file(self, path: Path) -> Path:
        return path


def collect_paid_presets(
    store: Store | None,
    *,
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    return []


def preflight_export(
    store: Store | None,
    *,
    target: str = "",
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "ok": True,
        "containsPaid": False,
        "paidPresets": [],
        "licence": licence_mark.LICENCE_OPEN_SOURCE,
        "overageCredits": 0,
    }


def authorize_export(
    store: Store | None,
    *,
    target: str = "",
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
    expected_credits: int | None = None,
) -> ExportAuthorization:
    return ExportAuthorization(target=target)
