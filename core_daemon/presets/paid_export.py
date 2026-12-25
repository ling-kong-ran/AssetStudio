"""Single export gate and metadata marks of paid assets.

This module belongs to the closed `core/` boundary alongside `preset_crypto`, `preset_store`, and `licence_mark`.
Every export path in the daemon (single asset download, engine publish, game asset build, delivery session,
scene bundle, motion engine package, native VFX engine package, batch export, and MCP export actions)
must pass through `authorize_export` before handing out bytes or writing an export package.

Assets without any paid preset origin pass through without network access. Anything that contains a paid preset or is
derived from one requires an online, active subscription and live authorization from the cloud. What was exported may be
used for good either way; what contains paid content carries the code of the account that exported it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import licence_mark, store as preset_store
from ..i18n import tr
from ..store import Problem, Store


@dataclass(frozen=True)
class ExportAuthorization:
    """Result of the single export gate for one export operation."""

    contains_paid: bool
    paid_presets: tuple[dict[str, Any], ...]
    #: The mark of the account in an export with paid content, None for own work.
    account_code: str | None = None
    target: str = ""

    def __post_init__(self) -> None:
        if self.contains_paid != bool(self.account_code):
            raise ValueError("An export carries an account code if and only if it contains paid content")

    def manifest_fields(self) -> dict[str, str]:
        return licence_mark.manifest_fields(account_code=self.account_code)

    def report_line(self) -> str:
        return licence_mark.report_line()

    def apply_export_bytes(
        self,
        data: bytes,
        *,
        asset_id: str = "",
        family: str | None = None,
    ) -> bytes:
        """Pass decrypted paid bytes through the core watermark hook before stamping/writing."""
        if not self.contains_paid or not data:
            return data
        origins = tuple(str(p.get("assetId") or "") for p in self.paid_presets if p.get("assetId"))
        return preset_store.apply_decrypted_bytes_hook(
            data,
            purpose="export",
            asset_id=asset_id or (origins[0] if origins else ""),
            origin_presets=origins,
            account_code=self.account_code,
            family=family,
            target=self.target or None,
        )

    def stamp_glb_bytes(self, data: bytes, *, asset_id: str = "", family: str = "model") -> bytes:
        payload = self.apply_export_bytes(data, asset_id=asset_id, family=family)
        return licence_mark.stamp_glb_bytes(payload, account_code=self.account_code)

    def stamp_glb_file(self, path: Path, *, asset_id: str = "", family: str = "model") -> Path:
        raw = path.read_bytes()
        stamped = self.stamp_glb_bytes(raw, asset_id=asset_id, family=family)
        if stamped != raw:
            licence_mark.write_atomic_bytes(path, stamped)
        return path

    def stamp_gltf_file(self, path: Path) -> Path:
        return licence_mark.stamp_gltf_file(path, account_code=self.account_code)


def collect_paid_presets(
    store: Store | None,
    *,
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Collect every paid cloud preset referenced by the given library assets, VFX items, or preset IDs.
    `vfx_items` are bake items (design in `graph`); scene items go through scenes.bake_item first."""
    from ..scenes import _item_paid_origin

    found: dict[str, dict[str, Any]] = {}

    def _add(pid: str, version_id: str | None = None) -> None:
        clean = str(pid or "").strip()
        if not clean:
            return
        cur = found.get(clean)
        if cur is None:
            found[clean] = {"assetId": clean, "versionId": version_id or None}
        elif version_id and not cur.get("versionId"):
            cur["versionId"] = version_id

    if store is not None:
        for raw_aid in asset_ids:
            aid = str(raw_aid or "").strip()
            if not aid:
                continue
            asset = store.asset(aid)
            origins = list(asset.get("originPresets") or [])
            versions = asset.get("originVersions") if isinstance(asset.get("originVersions"), dict) else {}
            for pid in origins:
                _add(pid, versions.get(pid))

    for item in vfx_items:
        if not isinstance(item, dict):
            continue
        raw_graph = item["graph"] if isinstance(item.get("graph"), dict) else None
        if (
            item.get("previewOnly")
            or item.get("previewWatermarked")
            or (raw_graph and (raw_graph.get("previewOnly") or raw_graph.get("previewWatermarked")))
        ):
            raise Problem(402, tr("请先解锁正式特效"), code="NOT_ENTITLED")
        origin = _item_paid_origin(item)
        if origin:
            prot = item.get("vfxProtected") if isinstance(item.get("vfxProtected"), dict) else {}
            vers = prot.get("originVersions") if isinstance(prot.get("originVersions"), dict) else {}
            _add(origin, vers.get(origin))

    for pid in preset_ids:
        clean = str(pid or "").strip()
        if clean and preset_store.is_paid_preset(clean):
            _add(clean, None)

    return [found[k] for k in sorted(found)]


def _authorize_export_cloud(paid_refs: list[dict[str, Any]], *, target: str) -> dict[str, Any]:
    from .. import skill_packages

    token = preset_store._token()
    if not token:
        raise preset_store._auth_required()
    client = preset_store._client()
    first_id = str(paid_refs[0]["assetId"])
    if client is None:
        preset_store._mark(False)
        raise preset_store._online_required(first_id)
    body: dict[str, Any] = {
        "assets": [{"assetId": r["assetId"], **({"versionId": r["versionId"]} if r.get("versionId") else {})} for r in paid_refs],
        "target": target,
        "clientVersion": skill_packages.app_version(),
    }
    try:
        resp = client.post(
            "/cloud/assets/export/authorize",
            json=body,
            headers=preset_store._headers(token),
        )
    except preset_store._offline_error():
        preset_store._mark(False)
        raise preset_store._online_required(first_id) from None
    preset_store._mark(True)
    if resp.status_code == 401:
        preset_store._signed_out()
        raise preset_store._auth_required()
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    if resp.status_code >= 400:
        detail = str(data.get("detail") or tr("云端暂时无法授权导出（HTTP {status}）", status=resp.status_code))
        code = str(data.get("code") or ("NOT_ENTITLED" if resp.status_code == 403 else "CLOUD_ERROR"))
        extra = {k: v for k, v in data.items() if k not in ("detail", "code")}
        if resp.status_code == 403:
            for r in paid_refs:
                preset_store._drop_mem_grant(str(r["assetId"]))
        raise Problem(resp.status_code, detail, code=code, extra=extra)
    return data


def authorize_export(
    store: Store | None,
    *,
    target: str,
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
) -> ExportAuthorization:
    """Single export gate for every export route in AssetStudio.

    - Non-paid exports: answered without contacting the cloud.
    - Paid exports: need the cloud, an active subscription and a live grant for every item, cost nothing, and are recorded on
      the cloud. Refused with AUTH_REQUIRED, ONLINE_REQUIRED, NOT_ENTITLED or LICENCE_EXPIRED.
    - What the export contains is what the cloud answers: an origin that is free by now makes no paid export.
    """
    clean_target = str(target or "export").strip()[:64] or "export"
    paid_refs = collect_paid_presets(store, asset_ids=asset_ids, vfx_items=vfx_items, preset_ids=preset_ids)
    if not paid_refs:
        return ExportAuthorization(
            contains_paid=False,
            paid_presets=(),
            target=clean_target,
        )

    # First ensure live grant / entitlement for every paid preset (also guarantees client has keys in memory if needed).
    for ref in paid_refs:
        pid = str(ref["assetId"])
        grant = preset_store.require_live_grant(pid, force=True, version_id=ref.get("versionId"))
        if not ref.get("versionId") and grant.get("versionId"):
            ref["versionId"] = str(grant["versionId"])

    cloud_res = _authorize_export_cloud(paid_refs, target=clean_target)
    paid = cloud_res.get("assets")
    if not isinstance(paid, list):
        raise Problem(502, tr("云端没有说明这次导出含有哪些付费内容，这次没有导出，请稍后再试"), code="CLOUD_ERROR")
    if not paid:
        return ExportAuthorization(contains_paid=False, paid_presets=(), target=clean_target)
    code = cloud_res.get("accountCode")
    if not isinstance(code, str) or not code.strip():
        # Without it the export would pass as own work.
        raise Problem(502, tr("云端没有返回导出付费内容要用的账号代码，这次没有导出，请稍后再试"), code="CLOUD_ERROR")
    return ExportAuthorization(
        contains_paid=True,
        paid_presets=tuple(paid),
        account_code=code,
        target=clean_target,
    )
