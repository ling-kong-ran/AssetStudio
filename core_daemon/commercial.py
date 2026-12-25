"""Desktop-First Commercialization Shell: the licence cache, entitlements and catalogue metrics.

- Exports may be used commercially on every plan, for good. Only content from the paid cloud library is tied to a subscription.
- Without a subscription: every local feature, the user's own API keys and agent, MCP access, and free cloud presets when signed in.
- Paid cloud assets are only usable online while the subscription is active. Credits unlock single assets; an unlock is
  remembered on the account across renewal and counts only while the subscription is active.
- What a subscription or a credit pack costs and includes is the operator's: the cloud sends it, and this app holds no
  figure of its own. Without an answer of the cloud there are no plans and no packs to show.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from . import damaged_files
from .i18n import tr
from .store import Problem, Store, default_root


# What an account has without a subscription. The cloud lists it beside the plans its operator enters; it is here because
# its texts are translated with the texts of the app (scripts/i18n_content_harvest.py).
FREE_PLAN: dict[str, Any] = {
    "id": "free",
    "name": "免费版",
    "nameEn": "Free",
    "description": "全部本地功能，导出的作品可商用",
    "descriptionEn": "Every local feature, exports may be used commercially",
    "commercial": False,
    "billingCycle": "free",
    "enabled": True,
    "ctaLabel": "免费使用",
    "ctaLabelEn": "Use Free",
    "features": ["全部本地功能、自有 Agent 与 API Key", "登录后使用免费云端预设", "导出的作品可永久用于商业项目"],
    "featuresEn": ["Every local feature, your own agent & API keys", "Free cloud presets when signed in",
                   "Exports may be used in commercial projects, for good"],
    "sortOrder": 10,
}


def _state_file(store: Store | None) -> Path:
    root = store.root if store is not None else default_root()
    return root / "commercial.json"


CACHE_VERSION = 1
# Fields the old local simulation wrote; a file without the cache version is from before real accounts.
_SIMULATED_FIELDS = ("account", "plan", "licenseKey", "credits", "signupBonusGranted", "unlockedDrops", "unlockedVfx",
                     "ledger")


def _default_account() -> dict[str, Any]:
    return {"signedIn": False, "accountId": None, "userId": None, "username": "", "email": "", "emailVerified": False,
            "displayName": tr("本地创作者")}


def _default_state() -> dict[str, Any]:
    return {
        "cacheVersion": CACHE_VERSION,
        "account": _default_account(),
        "plan": "free",
        "licenseKey": None,
        "credits": 0,
        "unlockedDrops": [],
        "ledger": [],
        "licence": None,
    }


def _read_state(store: Store | None) -> dict[str, Any]:
    path = _state_file(store)
    if not path.is_file():
        return _default_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取本地商业授权状态文件：{exc}", exc=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("本地商业授权状态文件格式无效"))
    if data.get("cacheVersion") != CACHE_VERSION:
        data = {k: v for k, v in data.items() if k not in _SIMULATED_FIELDS}
    base = _default_state()
    base.update(data)
    base["account"] = {**_default_account(), **{k: v for k, v in (base.get("account") or {}).items() if k != "cloudToken"}}
    return base


def _write_state(store: Store, state: dict[str, Any]) -> None:
    target = _state_file(store)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {**state, "cacheVersion": CACHE_VERSION}
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".commercial-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def compute_entitlements(plan: str, *, credit_discount: float = 1.0) -> dict[str, Any]:
    """What a plan changes: commercial use licence, plan-tier presets, and the factor on credit prices the operator set
    for it (1.0: the listed price). No local feature is locked by plan."""
    is_commercial = bool(plan and str(plan).strip().lower() != "free")
    discount = max(0.1, min(1.0, float(credit_discount))) if is_commercial else 1.0
    return {
        "commercial": is_commercial,
        "planPresets": is_commercial,
        "creditDiscount": discount,
        "cloudDropDiscount": discount,
        "isPaid": is_commercial,
    }


# ---------------------------------------------------------------------------
# Cached cloud state. The cloud decides plan, credits and unlocks; this file only remembers its last answer.
# Entitlements are read from the signed licence, never from the plain fields, which anyone can edit.
# ---------------------------------------------------------------------------

_HIGH_WATER_STEP = 3600


def licence_state(store: Store) -> dict[str, Any]:
    """The stored licence checked offline: signature, device, notAfter, clock, commercial flag and paid months."""
    from . import cloud_client, licence_verify

    def _invalid(reason: str) -> dict[str, Any]:
        return {
            "valid": False,
            "reason": reason,
            "payload": None,
            "commercial": False,
            "commercialPaidMonths": 0,
            "commercialPerpetual": False,
            "planExpiresAt": None,
        }

    state = _read_state(store)
    doc = state.get("licence")
    if not doc or not cloud_client.session_token(store):
        return _invalid("none")
    floor = state.get("clockHighWater")
    try:
        payload = licence_verify.verify_licence(doc, cloud_client.pinned_keys(store), device_id=cloud_client.device_id(store),
                                                floor=float(floor) if floor else None)
    except licence_verify.LicenceError as exc:
        return _invalid(str(exc))
    now = time.time()
    if not floor or now - float(floor) > _HIGH_WATER_STEP:
        fresh = _read_state(store)
        fresh["clockHighWater"] = int(now)
        _write_state(store, fresh)
    if "commercial" in payload:
        is_commercial = bool(payload.get("commercial"))
    else:
        is_commercial = str(payload.get("plan") or "free").strip().lower() != "free"
    raw_exp = payload.get("planExpiresAt")
    plan_expires_at = int(raw_exp) if isinstance(raw_exp, (int, float)) and raw_exp > 0 else None
    if is_commercial and plan_expires_at is not None and now > float(plan_expires_at) + licence_verify.CLOCK_SKEW:
        return _invalid("expired")
    paid_months = max(0, int(payload.get("commercialPaidMonths") or 0))
    is_perpetual = bool(payload.get("commercialPerpetual"))
    return {
        "valid": True,
        "reason": None,
        "payload": payload,
        "commercial": is_commercial,
        "commercialPaidMonths": paid_months,
        "commercialPerpetual": is_perpetual,
        "planExpiresAt": plan_expires_at if is_commercial else None,
    }


#: Mark of an export without paid cloud content: it may be used commercially on every plan, for good.
OWN_WORK = {"licence": "commercial", "licenceUntil": "perpetual"}


def entitlement_view(store: Store) -> dict[str, Any]:
    """What this installation may do right now: signed in, plan, commercial flag, paid months, entitlements and unlocks."""
    from . import cloud_client

    signed_in = bool(cloud_client.session_token(store))
    lic = licence_state(store) if signed_in else {
        "valid": False,
        "reason": "none",
        "payload": None,
        "commercial": False,
        "commercialPaidMonths": 0,
        "commercialPerpetual": False,
        "planExpiresAt": None,
    }
    payload = lic["payload"] or {}
    plan = str(payload.get("plan") or "free") if lic["valid"] else "free"
    is_commercial = bool(lic["commercial"]) if lic["valid"] else False
    ent = payload.get("entitlements") if lic["valid"] and isinstance(payload.get("entitlements"), dict) else compute_entitlements(plan)
    merged_ent = {**compute_entitlements(plan), **ent, "commercial": is_commercial, "isPaid": is_commercial, "planPresets": is_commercial}
    unlocks = [str(u) for u in ((payload.get("assets") or {}).get("unlocks") or [])] if lic["valid"] else []
    return {
        "signedIn": signed_in,
        "licence": lic,
        "plan": plan,
        "commercial": is_commercial,
        "commercialPaidMonths": int(lic["commercialPaidMonths"]) if lic["valid"] else 0,
        "commercialPerpetual": bool(lic["commercialPerpetual"]) if lic["valid"] else False,
        "planExpiresAt": lic["planExpiresAt"] if lic["valid"] else None,
        "entitlements": merged_ent,
        "unlocks": unlocks,
        "unlockedDrops": list(unlocks),
    }


def effective_plan(store: Store) -> str:
    return entitlement_view(store)["plan"]


def paid_offered(store: Store) -> bool:
    """Whether what only a subscription opens has a place in the app: the operator opened subscriptions, or this account
    has one already."""
    return bool(_read_state(store).get("cloudSubscriptionOpen")) or bool(entitlement_view(store)["commercial"])


def _state_for_saving(store: Store) -> dict[str, Any]:
    return damaged_files.for_saving(store, _state_file(store), lambda: _read_state(store))


def cache_cloud_answer(store: Store, result: dict[str, Any]) -> None:
    state = _state_for_saving(store)
    account = result.get("account")
    if isinstance(account, dict):
        state["account"] = {
            "signedIn": True,
            "accountId": account.get("id"),
            "userId": account.get("id"),
            "username": str(account.get("username") or ""),
            "email": str(account.get("email") or ""),
            "emailVerified": bool(account.get("emailVerified")),
            "displayName": str(account.get("displayName") or account.get("username") or ""),
        }
        state["plan"] = str(account.get("plan") or "free")
        state["planExpiresAt"] = account.get("planExpiresAt")
        state["commercialPaidMonths"] = max(0, int(account.get("commercialPaidMonths") or 0))
        state["credits"] = int(account.get("credits") or 0)
        state["nextAllowanceAt"] = account.get("nextAllowanceAt")
        state["nextAllowanceCredits"] = account.get("nextAllowanceCredits")
    if result.get("credits") is not None:
        state["credits"] = int(result["credits"])
    if isinstance(result.get("ledger"), list):
        state["ledger"] = result["ledger"][:30]
    if isinstance(result.get("licence"), dict):
        state["licence"] = result["licence"]
    if "paidExportQuota" in result:
        state["paidExportQuota"] = result["paidExportQuota"] if isinstance(result["paidExportQuota"], dict) else None
    if result.get("deviceLimit"):
        state["deviceLimit"] = int(result["deviceLimit"])
    state["cloudSync"] = {"at": int(time.time()), "offline": False, "error": ""}
    _write_state(store, state)


def cache_cloud_plans(
    store: Store,
    plans: list[dict[str, Any]],
    channels: list[dict[str, Any]],
    credit_packs: list[dict[str, Any]],
    *,
    subscription_open: bool,
) -> None:
    state = _read_state(store)
    state["cloudSubscriptionOpen"] = subscription_open
    state["cloudPlans"] = [p for p in plans if isinstance(p, dict)][:20]
    state["cloudPaymentChannels"] = [c for c in channels if isinstance(c, dict)][:10]
    state["cloudCreditPacks"] = [p for p in credit_packs if isinstance(p, dict)][:20]
    _write_state(store, state)


def _cloud_offer(state: dict[str, Any]) -> dict[str, Any]:
    """What the cloud last said it offers. Nothing before its first answer."""
    return {
        "plans": list(state.get("cloudPlans") or []),
        "creditPacks": list(state.get("cloudCreditPacks") or []),
        "activePaymentChannels": list(state.get("cloudPaymentChannels") or []),
        "subscriptionOpen": bool(state.get("cloudSubscriptionOpen")),
    }


def mark_offline(store: Store, reason: str) -> None:
    state = _read_state(store)
    sync = dict(state.get("cloudSync") or {})
    sync.update(offline=True, error=str(reason)[:200], triedAt=int(time.time()))
    state["cloudSync"] = sync
    _write_state(store, state)


def clear_account_cache(store: Store) -> None:
    state = _state_for_saving(store)
    for key in ("unlockedDrops", "planExpiresAt", "commercialPaidMonths", "nextAllowanceAt", "nextAllowanceCredits", "paidExportQuota", "deviceLimit", "cloudSync"):
        state.pop(key, None)
    state.update({k: v for k, v in _default_state().items() if k in ("account", "plan", "credits", "ledger", "licence")})
    _write_state(store, state)


def get_commercial_status(store: Store) -> dict[str, Any]:
    from . import cloud_client

    # The account page needs this answer to offer the sign-in that writes the file again.
    state = _state_for_saving(store)
    view = entitlement_view(store)
    metrics = get_catalog_metrics(store)
    payload = view["licence"]["payload"] or {}
    sync = state.get("cloudSync") or {}
    account = dict(state["account"]) if view["signedIn"] else _default_account()
    account["signedIn"] = view["signedIn"]
    raw_next_at = state.get("nextAllowanceAt")
    next_allowance_at = int(raw_next_at) if (view["signedIn"] and view["commercial"] and isinstance(raw_next_at, (int, float)) and raw_next_at > 0) else None
    raw_next_credits = state.get("nextAllowanceCredits")
    next_allowance_credits = (
        int(raw_next_credits)
        if (next_allowance_at is not None and isinstance(raw_next_credits, (int, float)) and raw_next_credits > 0)
        else None
    )
    if view["signedIn"] and (
        not view["licence"]["valid"]
        or time.time() - float(payload.get("issuedAt") or 0) > 86400
        or (next_allowance_at is not None and time.time() >= float(next_allowance_at))
    ):
        cloud_client.refresh_in_background(store, 86400)
    raw_quota = state.get("paidExportQuota")
    paid_export_quota = (
        dict(raw_quota)
        if (view["signedIn"] and view["commercial"] and isinstance(raw_quota, dict))
        else None
    )
    return {
        "account": account,
        "plan": view["plan"],
        "commercial": bool(view["commercial"]),
        "commercialPaidMonths": int(view["commercialPaidMonths"]),
        "commercialPerpetual": bool(view["commercialPerpetual"]),
        "planExpiresAt": view["planExpiresAt"] if view["planExpiresAt"] is not None else (state.get("planExpiresAt") if view["plan"] != "free" else None),
        "nextAllowanceAt": next_allowance_at,
        "nextAllowanceCredits": next_allowance_credits,
        "paidExportQuota": paid_export_quota,
        "licenseKey": None,
        "credits": int(state.get("credits", 0)) if view["signedIn"] else 0,
        "unlockedDrops": view["unlockedDrops"],
        "entitlements": view["entitlements"],
        "metrics": metrics,
        "ledger": list(state.get("ledger") or [])[:20] if view["signedIn"] else [],
        "subscriptionOpen": metrics["subscriptionOpen"],
        "plans": metrics["plans"],
        "creditPacks": metrics["creditPacks"],
        "cloud": {
            "configured": bool(cloud_client.cloud_url()),
            "offline": bool(sync.get("offline")),
            "lastSyncAt": sync.get("at"),
            "deviceLimit": state.get("deviceLimit"),
            "licence": {
                "valid": view["licence"]["valid"],
                "commercial": bool(view["licence"]["commercial"]),
                "commercialPaidMonths": int(view["licence"]["commercialPaidMonths"]),
                "commercialPerpetual": bool(view["licence"]["commercialPerpetual"]),
                "planExpiresAt": view["licence"]["planExpiresAt"],
                "problem": view["licence"]["reason"] if view["signedIn"] and not view["licence"]["valid"] else None,
                "issuedAt": payload.get("issuedAt"),
                "notAfter": payload.get("notAfter"),
            },
        },
    }


class CatalogueSource:
    """What the cloud server attaches to its store (`store.catalogue_source`): the operator's prices and brand, and its
    published catalogue as (published per family, paid per family)."""

    def __init__(self, offer: Callable[[Store], tuple[dict[str, Any], dict[str, Any]]],
                 counts: Callable[[Store], tuple[dict[str, int], dict[str, int]]]):
        self.offer = offer
        self.counts = counts


def get_catalog_metrics(store: Store) -> dict[str, Any]:
    """Return dynamic catalog counts & download endpoints driven by backend libraries + admin/cloud catalog."""
    state = _read_state(store)
    admin_overrides = state.get("adminMetrics") if isinstance(state.get("adminMetrics"), dict) else {}

    # Live counts from the catalogue (cloud presets: drops are presets with a `drop` block)
    source: CatalogueSource | None = getattr(store, "catalogue_source", None)
    if source is not None:
        published, paid = source.counts(store)
        motion_presets, model_presets = [None] * published.get("motion", 0), [None] * published.get("model", 0)
        catalogue_vfx = published.get("vfx", 0), paid.get("vfx", 0)
    else:
        from .presets import library

        # What is offered: not what only this account still has because it was taken off sale.
        motion_presets, model_presets, vfx_rows = ([row for row in library.rows(family) if not row["delisted"]]
                                                   for family in ("motion", "model", "vfx"))
        catalogue_vfx = len(vfx_rows), sum(1 for r in vfx_rows if r["tier"] != "free")
    # Counts of the catalogue (cloud presets, drops included), overridable by the operator.
    base_vfx_free = catalogue_vfx[0] - catalogue_vfx[1]
    base_vfx_premium = catalogue_vfx[1]

    def _pick_int(key: str, default: int) -> int:
        val = admin_overrides.get(key)
        return val if isinstance(val, int) and val >= 0 else default

    vfx_free = _pick_int("vfxFree", base_vfx_free)
    vfx_premium = _pick_int("vfxPremium", base_vfx_premium)
    vfx_total = _pick_int("vfxTotal", vfx_free + vfx_premium)
    motion_total = _pick_int("motionTotal", len(motion_presets))
    model_total = _pick_int("modelTotal", len(model_presets))
    engine_count = _pick_int("engineCount", 4)

    downloads = {
        "windows": "/website/downloads/AssetStudio-Windows-Installer.txt",
        "macos": "/website/downloads/AssetStudio-macOS-Installer.txt",
        "linux": "/website/downloads/AssetStudio-Linux-Installer.txt",
    }
    override = admin_overrides.get("downloads")
    if isinstance(override, dict):
        for k in ("windows", "macos", "linux"):
            if isinstance(override.get(k), str) and override[k].strip():
                downloads[k] = override[k].strip()

    if source is not None:
        promo_pub, brand_pub = source.offer(store)
    else:
        promo_pub = _cloud_offer(state)
        brand_pub = {'productName': 'AssetStudio'}
    source = "admin_override" if admin_overrides else "live_catalog"
    return {
        "source": source,
        "vfxTotal": vfx_total,
        "vfxFree": vfx_free,
        "vfxPremium": vfx_premium,
        "motionTotal": motion_total,
        "modelTotal": model_total,
        "engineCount": engine_count,
        "downloads": downloads,
        "plans": promo_pub["plans"],
        "creditPacks": promo_pub["creditPacks"],
        "activePaymentChannels": promo_pub["activePaymentChannels"],
        "subscriptionOpen": promo_pub["subscriptionOpen"],
        "brand": brand_pub,
        "updatedAt": int(time.time()),
    }


def update_catalog_metrics(store: Store, patch: dict[str, Any]) -> dict[str, Any]:
    """Allow backend admin platform to update published catalog counts & installer URLs dynamically."""
    state = _read_state(store)
    cur = dict(state.get("adminMetrics") or {})
    for key in ("vfxTotal", "vfxFree", "vfxPremium", "motionTotal", "modelTotal", "engineCount"):
        if key in patch:
            val = patch[key]
            if val is None:
                cur.pop(key, None)
            elif isinstance(val, int) and val >= 0:
                cur[key] = val
            else:
                raise Problem(422, tr("{key} 必须为非负整数", key=key))
    if "downloads" in patch:
        dl = patch["downloads"]
        if dl is None:
            cur.pop("downloads", None)
        elif isinstance(dl, dict):
            merged = dict(cur.get("downloads") or {})
            for k in ("windows", "macos", "linux"):
                if k in dl and isinstance(dl[k], str) and dl[k].strip():
                    merged[k] = dl[k].strip()
            cur["downloads"] = merged
    state["adminMetrics"] = cur
    _write_state(store, state)
    return get_catalog_metrics(store)
