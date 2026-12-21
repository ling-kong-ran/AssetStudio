"""Single export gate, metadata mark coordination, and quota client for paid assets.

This module belongs to the closed `core/` boundary alongside `preset_crypto`, `preset_store`, and `licence_mark`.
Every export path in the daemon (single asset download, engine publish, game asset build, delivery session,
scene bundle, motion engine package, native VFX engine package, batch export, and MCP export actions)
must pass through `authorize_export` before handing out bytes or writing an export package.

Assets without any paid preset origin pass through without network access and keep the existing free/commercial
behaviour untouched. Anything that contains a paid preset or is derived from one requires an online, active
Commercial subscription and live authorization from the cloud.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import commercial, licence_mark, preset_store
from .i18n import tr
from .store import Problem, Store


@dataclass(frozen=True)
class ExportAuthorization:
    """Result of the single export gate for one export operation."""

    contains_paid: bool
    paid_presets: tuple[dict[str, Any], ...]
    licence: str
    licence_until: str | None
    perpetual_after_months: int
    account_code: str | None = None
    quota: dict[str, Any] | None = None
    overage_credits: int = 0
    target: str = ""

    def manifest_fields(self) -> dict[str, str]:
        return licence_mark.manifest_fields(
            self.licence,
            self.licence_until,
            account_code=self.account_code if self.contains_paid else None,
        )

    def report_line(self) -> str:
        return licence_mark.report_line(
            self.licence,
            self.licence_until,
            perpetual_after_months=0 if self.contains_paid else self.perpetual_after_months,
        )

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
        return licence_mark.stamp_glb_bytes(
            payload,
            self.licence,
            self.licence_until,
            account_code=self.account_code if self.contains_paid else None,
        )

    def stamp_glb_file(self, path: Path, *, asset_id: str = "", family: str = "model") -> Path:
        raw = path.read_bytes()
        stamped = self.stamp_glb_bytes(raw, asset_id=asset_id, family=family)
        if stamped != raw:
            licence_mark.write_atomic_bytes(path, stamped)
        return path

    def stamp_gltf_file(self, path: Path) -> Path:
        return licence_mark.stamp_gltf_file(
            path,
            self.licence,
            self.licence_until,
            account_code=self.account_code if self.contains_paid else None,
        )


def _vfx_item_paid_volumes(item: dict[str, Any]) -> list[str]:
    graph = item.get("graph") if isinstance(item.get("graph"), dict) else (
        item.get("vfx") if isinstance(item.get("vfx"), dict) else None
    )
    if not isinstance(graph, dict):
        return []
    layers = graph.get("layers")
    if not isinstance(layers, list) or not layers:
        return []
    from . import vfx_volume

    out: list[str] = []
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        if not vfx_volume.volume_layer(layer):
            continue
        vol = vfx_volume.kind(layer)
        if not vol or vol in vfx_volume.BASIC:
            continue
        aid = f"{vfx_volume.FAMILY}.{vol}"
        if preset_store.is_paid_preset(aid):
            out.append(aid)
    return out


def collect_paid_presets(
    store: Store | None,
    *,
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Collect every paid cloud preset referenced by the given library assets, VFX items, or preset IDs."""
    from .scenes import _item_paid_origin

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
        raw_graph = item.get("graph") if isinstance(item.get("graph"), dict) else (
            item.get("vfx") if isinstance(item.get("vfx"), dict) else None
        )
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
        for vol_aid in _vfx_item_paid_volumes(item):
            _add(vol_aid, None)

    for pid in preset_ids:
        clean = str(pid or "").strip()
        if clean and preset_store.is_paid_preset(clean):
            _add(clean, None)

    return [found[k] for k in sorted(found)]


def _authorize_export_cloud(
    store: Store | None,
    paid_refs: list[dict[str, Any]],
    *,
    target: str,
    expected_credits: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    from . import skill_packages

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
        "dryRun": bool(dry_run),
    }
    if expected_credits is not None:
        body["expectedCredits"] = int(expected_credits)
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
    if store is not None and not dry_run:
        cache_update: dict[str, Any] = {}
        if data.get("credits") is not None:
            cache_update["credits"] = int(data["credits"])
        if isinstance(data.get("quota"), dict):
            cache_update["paidExportQuota"] = data["quota"]
        if cache_update:
            commercial.cache_cloud_answer(store, cache_update)
    return data


def quota_status(store: Store | None) -> dict[str, Any] | None:
    """Fetch the current account's monthly paid export quota from the cloud (or cached commercial.json)."""
    token = preset_store._token()
    client = preset_store._client()
    offline_err: str | None = None
    if token and client is not None:
        try:
            resp = client.get("/cloud/assets/export/quota", headers=preset_store._headers(token))
        except preset_store._offline_error() as exc:
            preset_store.mark_offline()
            offline_err = str(exc) or type(exc).__name__
            resp = None
        if resp is not None:
            if resp.status_code == 200:
                quota = (resp.json() or {}).get("quota")
                if isinstance(quota, dict):
                    if store is not None:
                        commercial.cache_cloud_answer(store, {"paidExportQuota": quota})
                    return quota
            else:
                raise Problem(
                    502 if resp.status_code >= 500 else resp.status_code,
                    tr("获取付费导出配额失败（HTTP {status}）", status=resp.status_code),
                    code="CLOUD_ERROR",
                )
    if store is not None:
        raw = commercial._read_state(store).get("paidExportQuota")
        if isinstance(raw, dict):
            out = dict(raw)
            if offline_err:
                out["stale"] = True
                out["offlineError"] = offline_err
            return out
    if offline_err:
        raise Problem(503, tr("无法获取付费导出配额：{exc}", exc=offline_err), code="CLOUD_UNREACHABLE")
    return None


def authorize_export(
    store: Store | None,
    *,
    target: str,
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    preset_ids: Sequence[str] = (),
    expected_credits: int | None = None,
    dry_run: bool = False,
) -> ExportAuthorization:
    """Single export gate for every export route in AssetStudio.

    - Non-paid exports: returns local licence info immediately without contacting the cloud.
    - Paid exports: verifies online connectivity, active Commercial subscription, live cloud grant,
      monthly distinct-asset quota (charging overage credits with expected-price confirmation when
      over quota), and records the export on the cloud. Refuses with AUTH_REQUIRED, ONLINE_REQUIRED,
      NOT_ENTITLED, LICENCE_EXPIRED, PRICE_CONFIRMATION_REQUIRED, PRICE_CHANGED, or INSUFFICIENT_CREDITS.
    """
    clean_target = str(target or "export").strip()[:64] or "export"
    paid_refs = collect_paid_presets(store, asset_ids=asset_ids, vfx_items=vfx_items, preset_ids=preset_ids)
    lic = commercial.licence_info(store)
    if not paid_refs:
        return ExportAuthorization(
            contains_paid=False,
            paid_presets=(),
            licence=lic["licence"],
            licence_until=lic["licenceUntil"],
            perpetual_after_months=lic["perpetualAfterMonths"],
            target=clean_target,
        )

    # First ensure live grant / entitlement for every paid preset (also guarantees client has keys in memory if needed).
    for ref in paid_refs:
        pid = str(ref["assetId"])
        grant = preset_store.require_live_grant(pid, force=not dry_run, version_id=ref.get("versionId"))
        if not ref.get("versionId") and grant.get("versionId"):
            ref["versionId"] = str(grant["versionId"])

    cloud_res = _authorize_export_cloud(
        store,
        paid_refs,
        target=clean_target,
        expected_credits=expected_credits,
        dry_run=dry_run,
    )
    resolved = tuple(cloud_res.get("assets") or paid_refs)
    # Paid library content is licensed only while the Commercial subscription is active: never `perpetual`.
    raw_exp = cloud_res.get("planExpiresAt")
    if not raw_exp and store is not None:
        lic_state = commercial.licence_state(store)
        raw_exp = lic_state.get("planExpiresAt") or (lic_state.get("payload") or {}).get("notAfter")
    paid_until: str | None = (
        datetime.fromtimestamp(float(raw_exp), tz=timezone.utc).strftime("%Y-%m-%d")
        if raw_exp
        else (None if lic["licenceUntil"] == licence_mark.LICENCE_PERPETUAL else lic["licenceUntil"])
    )
    return ExportAuthorization(
        contains_paid=True,
        paid_presets=resolved,
        licence="commercial",
        licence_until=paid_until,
        perpetual_after_months=0,
        account_code=cloud_res.get("accountCode"),
        quota=cloud_res.get("quota") if isinstance(cloud_res.get("quota"), dict) else None,
        overage_credits=int(cloud_res.get("cost") or 0),
        target=clean_target,
    )


def preflight_export(
    store: Store,
    *,
    target: str = "export",
    asset_ids: Sequence[str] = (),
    vfx_items: Sequence[dict[str, Any]] = (),
    scene_id: str | None = None,
) -> dict[str, Any]:
    """Quiet pre-click check for export dialogs: reports whether an export contains paid assets and whether
    it will cost overage credits (returns cost=0 silently when inside quota or non-paid)."""
    all_assets = list(asset_ids)
    all_vfx = list(vfx_items)
    if scene_id:
        from . import scenes

        saved = scenes.get_scene(store, scene_id, reveal=True)
        sc = saved.get("scene") or {}
        for actor in sc.get("actors") or []:
            if isinstance(actor, dict) and actor.get("assetId"):
                all_assets.append(str(actor["assetId"]))
        for item in sc.get("items") or []:
            if isinstance(item, dict):
                all_vfx.append(item)
    auth = authorize_export(
        store,
        target=target,
        asset_ids=all_assets,
        vfx_items=all_vfx,
        dry_run=True,
    )
    return {
        "ok": True,
        "containsPaid": auth.contains_paid,
        "willCostCredits": bool(auth.contains_paid and auth.overage_credits > 0),
        "cost": int(auth.overage_credits),
        "quota": auth.quota,
    }
