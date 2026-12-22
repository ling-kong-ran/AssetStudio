"""Desktop-First Commercialization Shell: the licence cache, entitlements and catalogue metrics.

Pricing model:
- Free (non-commercial use only): every local feature, BYOK API keys, own agent, MCP access,
  and free cloud presets when signed in.
- Commercial (monthly or yearly, one plan, no seats): right to use exported output commercially,
  monthly credit allowance, plan-tier presets, and a discount on credit prices. Paid cloud assets
  are only usable online while Commercial is active.
- Credits (for Commercial subscribers): unlock additional credit-priced paid cloud assets (remembered
  on the account across renewal, usable only while Commercial is active) and hosted services (/cloud/ai/*).
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import damaged_files
from .i18n import tr
from .store import Problem, Store, default_root


PRICING_PLANS: tuple[dict[str, Any], ...] = (
    {
        "id": "free",
        "name": "免费版",
        "nameEn": "Free",
        "badge": "非商业",
        "badgeEn": "Non-commercial",
        "description": "个人学习与非商业项目",
        "descriptionEn": "Learning, personal projects & non-commercial prototypes",
        "commercial": False,
        "priceUsd": 0.0,
        "priceYearlyUsd": None,
        "price": "$0",
        "priceGlobal": "$0",
        "priceYearly": None,
        "priceGlobalYearly": None,
        "billingCycle": "free",
        "billing": "永久免费",
        "monthlyCredits": 0,
        "creditsGranted": 0,
        "planPresets": False,
        "creditDiscount": 1.0,
        "perpetualAfterMonths": 0,
        "paidExportsPerMonth": 0,
        "paidExportOverageCredits": 0,
        "enabled": True,
        "featured": False,
        "ctaLabel": "免费使用",
        "ctaLabelEn": "Use Free",
        "features": [
            "全部本地功能、自有 Agent 与 API Key",
            "登录后使用免费云端预设（绑定邮箱送 50 点，开通商业授权后可用）",
            "导出作品仅限非商业使用",
        ],
        "featuresEn": [
            "Every local feature, your own agent & API keys",
            "Free cloud presets when signed in (50 bonus credits on email bind, usable with Commercial)",
            "Exports are for non-commercial use only",
        ],
        "highlights": [
            "全部本地功能、自有 Agent 与 API Key",
            "登录后使用免费云端预设（绑定邮箱送 50 点，开通商业授权后可用）",
            "导出作品仅限非商业使用",
        ],
        "sortOrder": 10,
    },
    {
        "id": "commercial",
        "name": "商业授权",
        "nameEn": "Commercial",
        "badge": "",
        "badgeEn": "",
        "description": "商业项目发布与持续创作",
        "descriptionEn": "Commercial use, monthly credits & plan presets",
        "commercial": True,
        "priceUsd": 7.9,
        "priceYearlyUsd": 69.0,
        "price": "$7.9 / 月",
        "priceGlobal": "$7.9 / mo",
        "priceYearly": "$69 / 年",
        "priceGlobalYearly": "$69 / yr",
        "billingCycle": "monthly",
        "billing": "按月 / 按年",
        "monthlyCredits": 150,
        "creditsGranted": 150,
        "planPresets": True,
        "creditDiscount": 0.8,
        "perpetualAfterMonths": 12,
        "paidExportsPerMonth": 20,
        "paidExportOverageCredits": 5,
        "enabled": True,
        "featured": True,
        "ctaLabel": "开通商业授权",
        "ctaLabelEn": "Get Commercial",
        "features": [
            "导出作品可用于商业项目与发行销售",
            "订满 12 个月后，已导出资产永久可商用",
            "每月 150 点数额度，点数消费享 8 折",
            "联网使用方案专属云端预设与点数解锁内容",
        ],
        "featuresEn": [
            "Commercial licence for everything you export and ship",
            "Exports stay commercially licensed permanently after 12 paid months",
            "150 monthly credits & 20% off credit prices",
            "Online access to plan-tier presets and credit-unlocked paid content",
        ],
        "highlights": [
            "导出作品可用于商业项目与发行销售",
            "订满 12 个月后，已导出资产永久可商用",
            "每月 150 点数额度，点数消费享 8 折",
            "联网使用方案专属云端预设与点数解锁内容",
        ],
        "sortOrder": 20,
    },
)

CREDIT_PACKS: tuple[dict[str, Any], ...] = (
    {"id": "pack_100", "credits": 100, "priceUsd": 1.9, "price": "$1.9", "priceGlobal": "$1.9", "tag": "轻量按需加购", "tagEn": "Light top-up", "enabled": True, "sortOrder": 10},
    {"id": "pack_350", "credits": 350, "priceUsd": 4.9, "price": "$4.9", "priceGlobal": "$4.9", "tag": "常用加购", "tagEn": "Standard top-up", "enabled": True, "sortOrder": 20},
    {"id": "pack_1000", "credits": 1000, "priceUsd": 11.9, "price": "$11.9", "priceGlobal": "$11.9", "tag": "大额加购", "tagEn": "Bulk top-up", "enabled": True, "sortOrder": 30},
)

HOSTED_PRICES: tuple[dict[str, Any], ...] = (
    {"capability": "dialogue", "name": "对话", "nameEn": "Dialogue", "credits": 1, "unit": "次", "unitEn": "call", "enabled": True, "sortOrder": 10},
    {"capability": "multimodal", "name": "多模态", "nameEn": "Multimodal", "credits": 2, "unit": "次", "unitEn": "call", "enabled": True, "sortOrder": 20},
    {"capability": "image", "name": "生图", "nameEn": "Image generation", "credits": 4, "unit": "张", "unitEn": "image", "enabled": True, "sortOrder": 30},
    {"capability": "model3d", "name": "3D 生成", "nameEn": "3D generation", "credits": 15, "unit": "次", "unitEn": "call", "enabled": True, "sortOrder": 40},
)

# Hosted capabilities this client can call through the cloud today. Its price list shows only these: a price for
# a service the client cannot reach would sell credits for nothing. The cloud keeps and serves the whole table.
CLIENT_HOSTED_CAPABILITIES: frozenset[str] = frozenset()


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


def compute_entitlements(plan: str, *, credit_discount: float | None = None) -> dict[str, Any]:
    """What a plan changes: commercial use licence, plan-tier presets, and credit price discount.
    No local feature is locked by plan."""
    is_commercial = bool(plan and str(plan).strip().lower() != "free")
    if credit_discount is not None:
        discount = max(0.1, min(1.0, float(credit_discount))) if is_commercial else 1.0
    else:
        discount = 0.8 if is_commercial else 1.0
    return {
        "commercial": is_commercial,
        "planPresets": is_commercial,
        "creditDiscount": discount,
        "cloudDropDiscount": discount,
        "canUseCredits": True,
        "byokUnlimited": True,
        "aiDrawerFree": True,
        "agentModelingFree": True,
        "isPaid": is_commercial,
    }


# ---------------------------------------------------------------------------
# Cached cloud state. The cloud decides plan, credits and unlocks; this file only remembers its last answer.
# Entitlements are read from the signed licence, never from the plain fields, which anyone can edit.
# ---------------------------------------------------------------------------

_HIGH_WATER_STEP = 3600


def commercial_perpetual_after_months(store: Store | None) -> int:
    """Months of paid Commercial subscription needed for permanent commercial rights (0 = never)."""
    if store is not None:
        state = _read_state(store)
        plans = state.get("cloudPlans") or []
        plan = next((p for p in plans if isinstance(p, dict) and p.get("id") == "commercial"), None)
        if plan is not None and "perpetualAfterMonths" in plan and plan["perpetualAfterMonths"] is not None:
            try:
                return max(0, int(plan["perpetualAfterMonths"]))
            except (TypeError, ValueError) as exc:
                raise Problem(500, tr("云端方案配置 perpetualAfterMonths 无效：{val}", val=plan["perpetualAfterMonths"])) from exc
    default_plan = next((p for p in PRICING_PLANS if p.get("id") == "commercial"), None)
    return max(0, int(default_plan.get("perpetualAfterMonths", 12))) if default_plan else 12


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


def licence_mark(store: Store | None) -> str:
    """Return 'commercial' when this installation holds a verified commercial licence, else 'non-commercial'."""
    if store is None:
        return "non-commercial"
    return "commercial" if licence_state(store)["commercial"] else "non-commercial"


def licence_info(store: Store | None) -> dict[str, Any]:
    """Export mark details: `licence`, `licenceUntil` ('perpetual' | 'YYYY-MM-DD' | None), and `perpetualAfterMonths`."""
    perpetual_after = commercial_perpetual_after_months(store)
    if store is None:
        return {"licence": "non-commercial", "licenceUntil": None, "perpetualAfterMonths": perpetual_after}
    lic = licence_state(store)
    if not lic["commercial"]:
        return {"licence": "non-commercial", "licenceUntil": None, "perpetualAfterMonths": perpetual_after}
    if lic["commercialPerpetual"]:
        until: str | None = "perpetual"
    else:
        ts = lic["planExpiresAt"] or (lic["payload"] or {}).get("notAfter")
        until = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d") if ts else None
    return {"licence": "commercial", "licenceUntil": until, "perpetualAfterMonths": perpetual_after}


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


def get_cloud_auth_token(store: Store | None) -> str:
    """The signed-in user's cloud session token (client -> /cloud/* calls)."""
    from . import cloud_client

    return cloud_client.session_token(store) if store is not None else ""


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
    credit_packs: list[dict[str, Any]] | None = None,
    hosted_prices: list[dict[str, Any]] | None = None,
) -> None:
    state = _read_state(store)
    state["cloudPlans"] = [p for p in plans if isinstance(p, dict)][:20]
    state["cloudPaymentChannels"] = [c for c in channels if isinstance(c, dict)][:10]
    if isinstance(credit_packs, list):
        state["cloudCreditPacks"] = [p for p in credit_packs if isinstance(p, dict)][:20]
    if isinstance(hosted_prices, list):
        state["cloudHostedPrices"] = [p for p in hosted_prices if isinstance(p, dict)][:20]
    _write_state(store, state)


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
    configured_plans = state.get("cloudPlans") or metrics.get("plans") or []
    dynamic_plans: list[dict[str, Any]] = list(configured_plans) if configured_plans else [dict(p) for p in PRICING_PLANS]
    configured_packs = state.get("cloudCreditPacks") or metrics.get("creditPacks") or []
    dynamic_packs: list[dict[str, Any]] = list(configured_packs) if configured_packs else [dict(p) for p in CREDIT_PACKS]
    configured_hosted = state.get("cloudHostedPrices") or metrics.get("hostedPrices") or []
    dynamic_hosted: list[dict[str, Any]] = list(configured_hosted) if configured_hosted else [dict(p) for p in HOSTED_PRICES]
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
        "plans": dynamic_plans,
        "creditPacks": dynamic_packs,
        "hostedPrices": [p for p in dynamic_hosted if p.get("capability") in CLIENT_HOSTED_CAPABILITIES],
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
    """What the cloud server attaches to its store (`store.catalogue_source`): the operator's prices and brand instead
    of the built-in plan data, and its published catalogue as (published per family, paid per family)."""

    def __init__(self, offer: Callable[[Store], tuple[dict[str, Any], dict[str, Any]]],
                 counts: Callable[[Store], tuple[dict[str, int], dict[str, int]]]):
        self.offer = offer
        self.counts = counts


def get_catalog_metrics(store: Store) -> dict[str, Any]:
    """Return dynamic catalog counts & download endpoints driven by backend libraries + admin/cloud catalog."""
    from . import model_library, motion_library

    state = _read_state(store)
    admin_overrides = state.get("adminMetrics") if isinstance(state.get("adminMetrics"), dict) else {}

    # Live counts from the catalogue (cloud presets: drops are presets with a `drop` block)
    source: CatalogueSource | None = getattr(store, "catalogue_source", None)
    if source is not None:
        published, paid = source.counts(store)
        motion_presets, model_presets = [None] * published.get("motion", 0), [None] * published.get("model", 0)
        catalogue_vfx = published.get("vfx", 0), paid.get("vfx", 0)
    else:
        from . import vfx_library

        motion_presets = motion_library.list_motion_presets()
        model_presets = model_library.list_model_presets()
        vfx_rows = vfx_library.presets()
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
        promo_pub = {
            'plans': PRICING_PLANS,
            'creditPacks': CREDIT_PACKS,
            'hostedPrices': HOSTED_PRICES,
            'activePaymentChannels': [],
        }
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
        "hostedPrices": promo_pub["hostedPrices"],
        "activePaymentChannels": promo_pub["activePaymentChannels"],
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
