"""Client store of server-delivered presets: catalogue cache, licence check, encrypted blob cache, in-memory decryption.

    catalog("model")          the cloud catalogue (logged in; cached copy when offline)
    get("motion.walk_cycle")  one catalogue entry
    open("motion.walk_cycle") the decrypted payload as bytes (downloads it first when needed)
    ensure(asset_id)          downloads and caches the encrypted blob and its device-wrapped key, no decryption
    bundled("motion")         the free presets that ship with the app (core_daemon/presets/bundled/), by asset id

A bundled preset is a plain file of the installation: every verb below serves it signed out and offline, and it stands
in for a cloud preset of the same id. The rest of this text is about the cloud's.

Under <data>/presets/ the store keeps the last catalogue, ciphertext blobs and the content keys wrapped to this
device. It never writes a decrypted preset: `temp_file` (Blender only) is the one exception, a private file removed
when the block ends. Logged out it serves nothing; offline it serves what is cached and licensed.
Failures carry stable codes: AUTH_REQUIRED, NOT_ENTITLED, OFFLINE_NOT_CACHED, LICENCE_EXPIRED (and INTEGRITY_FAILED).

Account, device key, cloud URL and the signed licence belong to the accounts side: cloud_client (session token,
X25519 device key, `cloud_url()`) and commercial.licence_state (the one licence verifier: signature, kid, device,
expiry, clock). This module only adds the per-asset decision from the verified licence.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .. import damaged_files, shared_files

from . import crypto as preset_crypto
from ..i18n import tr
from ..store import Problem, Store, default_root

BUNDLED = Path(__file__).resolve().parent / "bundled"
CATALOG_TTL = 60.0
RETRY_OFFLINE = 15.0
DEFAULT_CACHE_LIMIT = 2 << 30
DEFAULT_PAID_GRANT_TTL = 180.0
_DERIVATIVE_INFO = b"assetstudio-derivative-v1|"

_lock = threading.RLock()
_file_lock = threading.Lock()  # held only while a cache file is read or replaced
_cfg: dict[str, Any] = {"store": None, "root": None, "client": None, "cache_limit": None, "pinned": False, "clock": None}
_progress: dict[str, dict[str, Any]] = {}
_net = {"online": None, "checked": 0.0}
_fetched: dict[str, float] = {}
_public_fetched: dict[str, float] = {}
_unanswered: dict[tuple[str, str], float] = {}  # (catalogue, family) -> when the cloud last gave no usable answer
# In-memory wrapped keys for paid tiers only. Never written to disk.
# Keyed by (asset_id, version_id_or_None).
_mem_grants: dict[tuple[str, str | None], dict[str, Any]] = {}
# Extension hook for WATERMARK.md: invoked whenever the core hands out decrypted paid bytes (viewport or export).
_decrypted_bytes_hook: Callable[..., bytes] | None = None


def register_decrypted_bytes_hook(hook: Callable[..., bytes] | None) -> None:
    """Register or clear the hook invoked whenever the core hands out decrypted paid bytes (viewport or export).
    Leaves one narrow plug-in point for invisible account watermarking (`WATERMARK.md`)."""
    global _decrypted_bytes_hook
    with _lock:
        _decrypted_bytes_hook = hook


def apply_decrypted_bytes_hook(
    data: bytes,
    *,
    purpose: str,
    asset_id: str,
    origin_presets: Sequence[str] = (),
    account_code: str | None = None,
    family: str | None = None,
    target: str | None = None,
) -> bytes:
    """Run the registered decrypted-bytes hook if one is installed; otherwise return `data` unchanged."""
    hook = _decrypted_bytes_hook
    if hook is None or not data:
        return data
    out = hook(
        data,
        purpose=purpose,
        asset_id=asset_id,
        origin_presets=tuple(origin_presets),
        account_code=account_code,
        family=family,
        target=target,
    )
    return bytes(out) if out is not None else data


def _now() -> float:
    clk = _cfg.get("clock")
    return float(clk()) if clk is not None else time.time()


def is_paid_tier(tier: str | None) -> bool:
    return str(tier or "free").strip().lower() != "free"


def clear_grants() -> None:
    """Drop every in-memory paid grant immediately (logout, account sync, offline detection, tests)."""
    with _lock:
        _mem_grants.clear()


def mark_offline() -> None:
    """Mark the cloud unreachable and drop in-memory paid grants."""
    with _lock:
        _net.update(online=False, checked=_now())
        _mem_grants.clear()


def configure(**options: Any) -> None:
    """store (the local daemon's Store: account secrets and licence), root (cache directory, default the store's),
    client (an httpx.Client-like object rooted at the cloud, default from cloud_client.cloud_url()), cache_limit
    (bytes), pinned (later `attach` calls leave the store alone; tests), clock (controllable clock callable for tests).
    Resets the in-memory timers."""
    unknown = set(options) - set(_cfg)
    if unknown:
        raise TypeError(f"unknown option {sorted(unknown)}")
    with _lock:
        _cfg.update(options)
        if set(options) != {"clock"}:
            _fetched.clear()
            _public_fetched.clear()
            _unanswered.clear()
            _progress.clear()
            _net.update(online=None, checked=0.0)
        if "store" in options or "root" in options:
            _mem_grants.clear()


def attach(store: Store) -> None:
    """The local daemon's store, set when its app is created (unless a test pinned another one)."""
    if not _cfg["pinned"]:
        configure(store=store)


def invalidate_catalog() -> None:
    """Drop the in-memory freshness timers and paid grants so the next read checks the cloud."""
    with _lock:
        _fetched.clear()
        _public_fetched.clear()
        _unanswered.clear()
        _mem_grants.clear()
        _net["checked"] = 0.0


def _store() -> Store | None:
    return _cfg["store"]


def _root() -> Path:
    store = _store()
    base = _cfg["root"] or (store.root if store is not None else default_root())
    root = Path(base) / "presets"
    (root / "blobs").mkdir(parents=True, exist_ok=True)
    (root / "thumbs").mkdir(parents=True, exist_ok=True)
    return root


def _token() -> str | None:
    from .. import cloud_client

    store = _store()
    return (cloud_client.session_token(store) or None) if store is not None else None


def _device_id() -> str:
    from .. import cloud_client

    store = _store()
    return cloud_client.device_id(store) if store is not None else ""


def _device_private_key() -> bytes:
    from cryptography.hazmat.primitives import serialization

    from .. import cloud_client

    store = _store()
    key = cloud_client.device_private_key(store) if store is not None else None
    if key is None:
        return b""
    return key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())


def _signed_out() -> None:
    """The cloud refused the session: sign this installation out the way cloud_client does."""
    from .. import cloud_client

    clear_grants()
    store = _store()
    if store is not None:
        cloud_client._forget_session(store)


def _client() -> Any:
    if _cfg["client"] is not None:
        return _cfg["client"]
    from .. import cloud_client

    url = cloud_client.cloud_url()
    if not url:
        return None
    import httpx

    with _lock:
        if _cfg.get("_http_url") != url:
            _cfg["_http"] = httpx.Client(base_url=url, timeout=httpx.Timeout(30.0, connect=4.0), follow_redirects=False)
            _cfg["_http_url"] = url
        return _cfg["_http"]


def _offline_error() -> tuple[type[BaseException], ...]:
    import httpx

    return (httpx.TransportError, OSError)


def _mark(online: bool) -> None:
    with _lock:
        _net.update(online=online, checked=_now())
        if not online:
            _mem_grants.clear()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def _auth_required() -> Problem:
    return Problem(401, tr("预设需要登录账号后才能使用，登录后会自动下载"), code="AUTH_REQUIRED")


def _online_required(asset_id: str) -> Problem:
    return Problem(503, tr("付费内容需要联网使用"), code="ONLINE_REQUIRED", extra={"assetId": asset_id})


def _not_entitled(entry: dict[str, Any]) -> Problem:
    price = int(entry.get("price") or 0)
    your_price = int(entry["yourPrice"]) if entry.get("yourPrice") is not None else price
    tier = entry.get("tier")
    unlocked = bool(entry.get("unlocked"))
    plan_free = bool(entry.get("planFree"))
    lapsed = bool(entry.get("subscriptionLapsed"))
    sub_req = bool(entry.get("subscriptionRequired")) or entry.get("access") == "plan" or lapsed
    reason = "subscription_lapsed" if lapsed else ("subscription_required" if sub_req else "credits_required")
    extra = {
        "assetId": entry.get("id"),
        "access": entry.get("access"),
        "tier": tier,
        "price": price,
        "yourPrice": your_price,
        "unlocked": unlocked,
        "subscriptionRequired": sub_req,
        "subscriptionLapsed": lapsed,
        "reason": reason,
    }
    if lapsed:
        if unlocked:
            return Problem(403, tr("商业授权订阅已到期，续费后即可恢复使用，无需再次消耗点数"), code="NOT_ENTITLED", extra=extra)
        return Problem(403, tr("商业授权订阅已到期，续费后即可恢复使用"), code="NOT_ENTITLED", extra=extra)
    if sub_req:
        if tier == "credits" and not plan_free and not unlocked and your_price > 0:
            return Problem(403, tr("需要商业授权（订阅后需 {price} 点解锁）", price=your_price), code="NOT_ENTITLED", extra=extra)
        return Problem(403, tr("需要商业授权"), code="NOT_ENTITLED", extra=extra)
    return Problem(403, tr("这个预设需要 {price} 点解锁", price=your_price), code="NOT_ENTITLED", extra=extra)


def _offline(asset_id: str) -> Problem:
    return Problem(503, tr("当前离线，这个预设还没有下载到本机"), code="OFFLINE_NOT_CACHED", extra={"assetId": asset_id})


def _licence_expired(reason: str) -> Problem:
    return Problem(401, tr("账号授权已失效，请联网登录后再试"), code="LICENCE_EXPIRED", extra={"reason": reason})


def _integrity(asset_id: str) -> Problem:
    return Problem(502, tr("预设文件校验失败，已删除本地缓存，请重新下载"), code="INTEGRITY_FAILED", extra={"assetId": asset_id})


# ---------------------------------------------------------------------------
# Small JSON files
# ---------------------------------------------------------------------------
def _read(name: str, default: Any) -> Any:
    """A file of the preset cache. The cloud delivers its content again, and every way to refresh it reads it first, so a
    damaged one is set aside (and listed for the user) and the cache starts anew."""
    path = _root() / name
    return damaged_files.for_saving(_store(), path, lambda: _read_file(path, name, default))


def _read_file(path: Path, name: str, default: Any) -> Any:
    try:
        with _file_lock:
            raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except OSError as exc:
        raise Problem(500, tr("无法读取预设缓存文件 {name}：{exc}", name=name, exc=exc)) from exc
    try:
        return json.loads(raw_text)
    except ValueError as exc:
        raise Problem(500, tr("预设缓存文件 {name} 格式损坏：{exc}", name=name, exc=exc)) from exc


def _write(name: str, doc: Any) -> None:
    path = _root() / name
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        with _file_lock:
            shared_files.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def cache_limit() -> int:
    if _cfg["cache_limit"]:
        return int(_cfg["cache_limit"])
    env = os.getenv("ASSET_STUDIO_PRESET_CACHE_MB", "").strip()
    if env.isdigit():
        return int(env) << 20
    return int(_read("settings.json", {}).get("cacheLimitBytes") or DEFAULT_CACHE_LIMIT)


def set_cache_limit(limit_bytes: int) -> dict[str, Any]:
    limit = max(64 << 20, int(limit_bytes))
    with _lock:
        _write("settings.json", {**_read("settings.json", {}), "cacheLimitBytes": limit})
        _evict(None)
    return status()


# ---------------------------------------------------------------------------
# Licence (verified by the accounts side; this module only reads the asset part)
# ---------------------------------------------------------------------------
def licence() -> dict[str, Any]:
    """The verified licence payload of this device. AUTH_REQUIRED when logged out, LICENCE_EXPIRED (with the
    verifier's reason: format, unknown_key, signature, device, expired, clock, none) otherwise."""
    from .. import commercial

    if not _token():
        raise _auth_required()
    state = commercial.licence_state(_store())
    if not state["valid"]:
        raise _licence_expired(str(state.get("reason") or "none"))
    return state["payload"]


def _licensed(lic: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Same answer as cloud_accounts.has_asset for a published asset: free for everyone; every paid tier requires
    an active Commercial subscription ('plan' in licence tiers), and credits without planFree additionally requires
    an unlock."""
    assets = lic.get("assets") if isinstance(lic.get("assets"), dict) else {}
    tiers, unlocks = assets.get("tiers") or [], assets.get("unlocks") or []
    tier = entry.get("tier")
    if tier == "free":
        return True
    if "plan" not in tiers:
        return False
    if tier == "plan":
        return True
    return tier == "credits" and (
        bool(entry.get("planFree"))
        or entry.get("id") in unlocks
        or entry.get("slug") in unlocks
    )


def _local_plan_lapsed() -> bool:
    """True when this device's stored licence was Commercial and its subscription period has passed."""
    from .. import commercial

    store = _store()
    if store is None or not _token():
        return False
    state = commercial.licence_state(store)
    if state["valid"]:
        payload = state["payload"] or {}
        return bool(payload.get("subscriptionLapsed") and not state["commercial"])
    if state.get("reason") != "expired":
        return False
    doc = (commercial._read_state(store).get("licence") or {})
    try:
        payload = json.loads(doc.get("payload") or "{}")
    except (TypeError, ValueError) as exc:
        raise Problem(500, tr("已保存的授权载荷无法解析：{exc}", exc=exc)) from exc
    if not isinstance(payload, dict):
        raise Problem(500, tr("已保存的授权载荷格式无效"))
    return bool(payload.get("commercial") or (str(payload.get("plan") or "free").lower() != "free"))


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------
def family_of(asset_id: str) -> str:
    return asset_id.split(".", 1)[0]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _catalog_cache(session: str) -> dict[str, Any]:
    """The cached catalogue. Access in it is per account: a new session (new token) starts from an empty one."""
    cache = _read("catalog.json", {})
    if cache.get("session") != session:
        cache = {"session": session, "families": {}}
        _fetched.clear()
    return cache


def _waiting(catalogue: str, family: str) -> bool:
    """The cloud gave no usable answer for this catalogue moments ago, so asking again would only make the caller
    wait again. Holds with nothing cached too: every screen that looks a preset up comes through here."""
    return _now() - _unanswered.get((catalogue, family), float("-inf")) < RETRY_OFFLINE


def _fetch_catalog(family: str, token: str, *, force: bool = False) -> dict[str, Any]:
    session = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    cache = _catalog_cache(session)
    current = cache["families"].get(family) or {}
    now = _now()
    fresh = (now - _fetched.get(family, 0) < CATALOG_TTL) and not _local_plan_lapsed()
    backoff = _net["online"] is False and now - _net["checked"] < RETRY_OFFLINE
    client = _client()
    if client is None or (not force and (((fresh or backoff) and current) or _waiting(session, family))):
        return current
    headers = _headers(token)
    if current.get("etag"):
        headers["If-None-Match"] = current["etag"]
    try:
        resp = client.get("/cloud/assets/catalog", params={"family": family}, headers=headers)
    except _offline_error():
        _mark(False)
        _unanswered[(session, family)] = _now()
        return current
    _mark(True)
    if resp.status_code == 401:
        _signed_out()
        return {}
    if resp.status_code == 304 and current:
        _fetched[family] = now
        return current
    if resp.status_code != 200:
        _unanswered[(session, family)] = _now()
        return current
    doc = resp.json()
    current = {"etag": resp.headers.get("etag"), "fetchedAt": now, "items": list(doc.get("items") or [])}
    with _lock:
        cache = _catalog_cache(session)  # another family may have been saved during the request
        cache["families"][family] = current
        _write("catalog.json", cache)
    _fetched[family] = now
    return current


def _catalog_tiers() -> dict[str, str]:
    cache = _read("catalog.json", {})
    out: dict[str, str] = {}
    for fam in (cache.get("families") or {}).values():
        for item in (fam or {}).get("items") or []:
            if isinstance(item, dict) and item.get("id") and item.get("tier"):
                out[str(item["id"])] = str(item["tier"])
    return out


def _index() -> dict[str, Any]:
    """Read presets/index.json and strip any persisted wrappedKey from non-free records (including legacy builds)."""
    raw, dirty = _stripped_index()
    if dirty:
        with _lock:
            raw, _ = _stripped_index()  # as it is now: a download may have added a record
            _write("index.json", raw)
    return raw


def _stripped_index() -> tuple[dict[str, Any], bool]:
    raw = _read("index.json", {})
    if not isinstance(raw, dict):
        return {}, False
    tiers = _catalog_tiers()
    dirty = False
    for aid, rec in list(raw.items()):
        if not isinstance(rec, dict):
            continue
        tier = tiers.get(aid) or rec.get("tier")
        if "wrappedKey" in rec and (tier is not None and is_paid_tier(tier)):
            rec.pop("wrappedKey", None)
            dirty = True
    return raw, dirty


def _entry(item: dict[str, Any], index: dict[str, Any], *, local_lapsed: bool = False) -> dict[str, Any]:
    rec = index.get(item["id"]) or {}
    cached = bool(rec) and rec.get("deviceId") == _device_id() and \
        (_root() / "blobs" / f"{rec.get('versionId')}.blob").is_file()
    tier = str(item.get("tier") or "free")
    paid = is_paid_tier(tier)
    price = int(item.get("price") or 0)
    your_price = int(item["yourPrice"]) if item.get("yourPrice") is not None else price
    unlocked = bool(item.get("unlocked"))
    plan_free = bool(item.get("planFree"))
    sub_lapsed = bool(item.get("subscriptionLapsed"))
    sub_req = bool(item.get("subscriptionRequired"))
    access = item.get("access", "granted")
    if paid and local_lapsed and (access == "granted" or tier == "plan" or plan_free or unlocked):
        sub_lapsed = True
        sub_req = True
        access = "plan"
    entry = {
        **item,
        "tier": tier,
        "price": price,
        "yourPrice": your_price,
        "planFree": plan_free,
        "access": access,
        "unlocked": unlocked,
        "subscriptionRequired": sub_req,
        "subscriptionLapsed": sub_lapsed,
        "cached": cached,
        "cachedVersion": rec.get("version") if cached else None,
    }
    progress = _progress.get(item["id"])
    if progress and progress.get("state") == "downloading":
        entry["state"], entry["progress"] = "downloading", dict(progress)
    elif paid and sub_lapsed:
        entry["state"] = "expired"
    elif access != "granted":
        entry["state"] = "locked"
    elif paid and _net["online"] is False:
        entry["state"] = "online_required"
    elif cached:
        entry["state"] = "ready"
    else:
        entry["state"] = "offline" if _net["online"] is False else "download"
    return entry


def bundled(family: str) -> dict[str, dict[str, Any]]:
    """The presets of `family` that ship with the app, by asset id. Each lies in <family>/<slug>/: meta.json, thumb.png
    if it has a picture, and what it is made of (`files`), which is one payload.* or, for a skill, its chapters."""
    return dict(_shipped(BUNDLED, family))


@lru_cache(maxsize=32)
def _shipped(root: Path, family: str) -> dict[str, dict[str, Any]]:
    folder, out = root / family, {}
    for place in sorted(folder.iterdir()) if folder.is_dir() else ():
        doc = json.loads((place / "meta.json").read_text(encoding="utf-8"))
        if (doc["family"], doc["slug"], doc["tier"]) != (family, place.name, "free"):
            raise ValueError(f"{place}: what ships with the app is free and lies in <family>/<slug>")
        asset_id = f"{family}.{place.name}"
        # Not .DS_Store and the like, and not gas/, which vfx/gas.py reads.
        names = sorted(file.name for file in place.iterdir() if file.is_file() and not file.name.startswith("."))
        out[asset_id] = {
            **{k: doc[k] for k in ("slug", "family", "tier", "i18n", "meta")},
            "id": asset_id, "bundled": True, "price": 0, "yourPrice": 0, "planFree": False, "unlocked": False,
            "subscriptionRequired": False, "subscriptionLapsed": False, "access": "granted", "state": "ready",
            "cached": True, "cachedVersion": None,
            "files": [name for name in names if name not in ("meta.json", "thumb.png")],
            "thumbUrl": f"/production/presets/{asset_id}/thumbnail" if "thumb.png" in names else None,
        }
    return out


def bundled_files(asset_id: str) -> dict[str, bytes] | None:
    """What a bundled preset is made of, by file name; None when `asset_id` is not one. Of a skill this is the original:
    agents get agent_skills.files_in_effect."""
    entry = bundled(family_of(asset_id)).get(asset_id)
    if entry is None:
        return None
    return {name: (BUNDLED / entry["family"] / entry["slug"] / name).read_bytes() for name in entry["files"]}


def _bundled_payload(asset_id: str) -> bytes | None:
    files = bundled_files(asset_id)
    if files is None:
        return None
    payload = [data for name, data in files.items() if name.startswith("payload.")]
    if len(payload) != 1:
        raise ValueError(f"{asset_id} has no single payload, bundled_files gives what it is made of")
    return payload[0]


def catalog(family: str, *, refresh: bool = False) -> list[dict[str, Any]]:
    ours = bundled(family)
    token = _token()
    if not token:
        return list(ours.values())
    items = _fetch_catalog(family, token, force=refresh).get("items") or []
    index = _index()
    local_lapsed = _local_plan_lapsed() if _net["online"] is not True else False
    return [*ours.values(), *(_entry(item, index, local_lapsed=local_lapsed) for item in items if item["id"] not in ours)]


def signed_in() -> bool:
    """A session token is stored (the cloud may still refuse it, or the licence may have expired)."""
    return bool(_token())


def _public_cache() -> dict[str, Any]:
    cache = _read("public_catalog.json", {})
    if not isinstance(cache, dict) or not isinstance(cache.get("families"), dict):
        return {"families": {}}
    return cache


def _fetch_public_catalog(family: str, *, force: bool = False) -> dict[str, Any]:
    cache = _public_cache()
    current = cache["families"].get(family) or {}
    now = _now()
    fresh = now - _public_fetched.get(family, 0) < CATALOG_TTL
    backoff = _net["online"] is False and now - _net["checked"] < RETRY_OFFLINE
    client = _client()
    if client is None or (not force and (((fresh or backoff) and current) or _waiting("public", family))):
        return current
    headers: dict[str, str] = {}
    if current.get("etag"):
        headers["If-None-Match"] = current["etag"]
    try:
        resp = client.get("/public/assets/catalog", params={"family": family}, headers=headers)
    except _offline_error():
        _mark(False)
        _unanswered[("public", family)] = _now()
        return current
    _mark(True)
    if resp.status_code == 304 and current:
        _public_fetched[family] = now
        return current
    if resp.status_code != 200:
        _unanswered[("public", family)] = _now()
        return current
    doc = resp.json()
    current = {"etag": resp.headers.get("etag"), "fetchedAt": now, "items": list(doc.get("items") or [])}
    with _lock:
        cache = _public_cache()  # another family may have been saved during the request
        cache["families"][family] = current
        _write("public_catalog.json", cache)
    _public_fetched[family] = now
    return current


def public_catalog(family: str, *, refresh: bool = False) -> list[dict[str, Any]]:
    """Public read-only catalogue for browsing when logged out (names, thumbnails, metadata and list prices), after the
    bundled presets, which need no account.
    Falls back to `remembered(family)` when offline with no public cache. Entries can be previewed in memory
    through `open_preview` via short-lived signed cloud links, while `open`, caching and export require signing
    in and holding entitlement."""
    items = _fetch_public_catalog(family, force=refresh).get("items") or []
    if not items:
        items = remembered(family)
    ours = bundled(family)
    out: list[dict[str, Any]] = list(ours.values())
    for item in items:
        if not isinstance(item, dict) or not item.get("id") or item["id"] in ours:
            continue
        price = int(item.get("price") or 0)
        out.append({
            **item,
            "price": price,
            "yourPrice": price,
            "cached": False,
            "state": "login",
            "access": "login",
            "unlocked": False,
            "subscriptionRequired": False,
            "subscriptionLapsed": False,
        })
    return out


def remembered(family: str) -> list[dict[str, Any]]:
    """What the last signed-in account here saw in `family`, for a screen that wants to name a preset it cannot
    open right now (a design that uses a volume the user is not signed in for). Needs neither session nor network;
    every entry says it is locked behind a login and cannot be opened with `open` without signing in (online
    viewport preview still goes through `open_preview`)."""
    if _store() is None:
        return []
    items = (_read("catalog.json", {}).get("families", {}).get(family) or {}).get("items") or []
    return [{**item, "cached": False, "state": "locked", "access": "login"}
            for item in items if isinstance(item, dict) and item.get("id")]


def get(asset_id: str) -> dict[str, Any]:
    ours = bundled(family_of(asset_id)).get(asset_id)
    if ours is not None:
        return ours
    if not _token():
        raise _auth_required()
    entry = next((e for e in catalog(family_of(asset_id)) if e["id"] == asset_id), None)
    if entry is None:
        if _net["online"] is False and not _read("catalog.json", {}).get("families", {}).get(family_of(asset_id)):
            raise _offline(asset_id)
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=asset_id), code="PRESET_NOT_FOUND")
    return entry


def status() -> dict[str, Any]:
    index = _index()
    used = sum(int(r.get("size") or 0) for r in index.values())
    out: dict[str, Any] = {"loggedIn": bool(_token()), "online": _net["online"],
                           "cloudConfigured": bool(_client()), "cacheBytes": used, "cacheLimit": cache_limit(),
                           "cachedAssets": len(index)}
    if out["loggedIn"]:
        try:
            lic = licence()
            out["licence"] = {"valid": True, "plan": lic.get("plan"), "notAfter": lic.get("notAfter")}
        except Problem as exc:
            out["licence"] = {"valid": False, "code": exc.code}
    return out


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _set_progress(asset_id: str, **fields: Any) -> None:
    with _lock:
        _progress[asset_id] = {**_progress.get(asset_id, {}), **fields, "at": _now()}


def progress() -> dict[str, dict[str, Any]]:
    with _lock:
        return {k: dict(v) for k, v in _progress.items()}


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _get_mem_grant(asset_id: str, token: str, *, version_id: str | None = None) -> dict[str, Any] | None:
    th, dev = _token_hash(token), _device_id()
    now = _now()
    with _lock:
        if _net["online"] is False:
            return None
        cached = _mem_grants.get((asset_id, version_id))
        if not cached:
            return None
        if cached["expiresAt"] <= now or cached["tokenHash"] != th or cached["deviceId"] != dev:
            _mem_grants.pop((asset_id, version_id), None)
            return None
        return dict(cached["grant"])


def _put_mem_grant(asset_id: str, token: str, grant: dict[str, Any], *, version_id: str | None = None) -> None:
    raw_ttl = grant.get("grantTtl")
    ttl = float(raw_ttl) if raw_ttl is not None and float(raw_ttl) > 0 else DEFAULT_PAID_GRANT_TTL
    entry = {
        "grant": dict(grant),
        "tokenHash": _token_hash(token),
        "deviceId": grant.get("deviceId") or _device_id(),
        "expiresAt": _now() + ttl,
    }
    with _lock:
        if version_id is None:
            _mem_grants[(asset_id, None)] = entry
        _mem_grants[(asset_id, grant["versionId"])] = entry


def _drop_mem_grant(asset_id: str) -> None:
    with _lock:
        for key in [k for k in _mem_grants if k[0] == asset_id]:
            _mem_grants.pop(key, None)


def _grant(asset_id: str, token: str, *, version_id: str | None = None, entry: dict[str, Any] | None = None) -> dict[str, Any]:
    client = _client()
    if client is None:
        raise _online_required(asset_id) if (entry is None or is_paid_tier(entry.get("tier"))) else _offline(asset_id)
    params = {"versionId": version_id} if version_id else None
    resp = client.post(f"/cloud/assets/{asset_id}/grant", params=params, headers=_headers(token))
    if resp.status_code == 401:
        _signed_out()
        raise _auth_required()
    if resp.status_code == 403:
        _drop_mem_grant(asset_id)
        with _lock:
            _fetched.pop(family_of(asset_id), None)
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        base = entry or {}
        raise _not_entitled({
            "id": asset_id,
            "tier": body.get("tier", base.get("tier")),
            "planFree": base.get("planFree", False),
            "access": body.get("access", base.get("access")),
            "price": body.get("price", base.get("price")),
            "yourPrice": body.get("yourPrice", base.get("yourPrice")),
            "unlocked": body.get("unlocked", base.get("unlocked", False)),
            "subscriptionRequired": body.get("subscriptionRequired", False),
            "subscriptionLapsed": body.get("subscriptionLapsed", False),
        })
    if resp.status_code == 410:
        # Withdrawn: the account had it, nobody gets it any more (scenes show it as taken down).
        _drop_mem_grant(asset_id)
        with _lock:
            _fetched.pop(family_of(asset_id), None)
        raise Problem(410, tr("这个预设已下架"), code="PRESET_WITHDRAWN", extra={"assetId": asset_id})
    if resp.status_code == 404:
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=asset_id), code="PRESET_NOT_FOUND")
    if resp.status_code != 200:
        raise Problem(502, tr("云端暂时无法提供这个预设（HTTP {status}）", status=resp.status_code), code="CLOUD_ERROR")
    return resp.json()


def _live_grant(asset_id: str, *, version_id: str | None = None, entry: dict[str, Any] | None = None,
                force: bool = False) -> dict[str, Any]:
    """Obtain a live (or valid short-lived in-memory) grant from the cloud for a paid asset.
    Never reads a wrapped key from disk; fails with ONLINE_REQUIRED when the cloud cannot be reached."""
    token = _token()
    if not token:
        raise _auth_required()
    if not force:
        cached = _get_mem_grant(asset_id, token, version_id=version_id)
        if cached is not None:
            return cached
    client = _client()
    if client is None:
        _mark(False)
        raise _online_required(asset_id)
    try:
        grant = _grant(asset_id, token, version_id=version_id, entry=entry)
    except _offline_error():
        _mark(False)
        raise _online_required(asset_id) from None
    _mark(True)
    if is_paid_tier(grant.get("tier") or (entry or {}).get("tier")):
        _put_mem_grant(asset_id, token, grant, version_id=version_id)
    return grant


def _download(asset_id: str, grant: dict[str, Any], on_progress: Callable[[int, int], None] | None) -> Path:
    blobs = _root() / "blobs"
    final, part = blobs / f"{grant['versionId']}.blob", blobs / f"{grant['versionId']}.part"
    total = int(grant["size"])
    have = part.stat().st_size if part.is_file() else 0
    if have > total:
        part.unlink()
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with _client().stream("GET", grant["blobUrl"], headers=headers) as resp:
        if resp.status_code == 200:
            have, mode = 0, "wb"
        elif resp.status_code == 206:
            mode = "ab"
        elif resp.status_code == 416 and have == total:
            mode = None
        else:
            raise Problem(502, tr("云端暂时无法提供这个预设（HTTP {status}）", status=resp.status_code), code="CLOUD_ERROR")
        if mode:
            with part.open(mode) as out:
                for chunk in resp.iter_bytes(1 << 20):
                    have += len(chunk)
                    if have > total:
                        break
                    out.write(chunk)
                    if on_progress:
                        on_progress(have, total)
    data = part.read_bytes()
    try:
        ok = len(data) == total and hashlib.sha256(data).hexdigest() == grant["blobSha256"] and \
            preset_crypto.blob_header(data)["versionId"] == grant["versionId"]
    except preset_crypto.IntegrityError:
        ok = False
    if not ok:
        part.unlink(missing_ok=True)
        raise _integrity(asset_id)
    os.replace(part, final)
    return final


def _evict(keep: str | None) -> None:
    index = _index()
    limit, blobs = cache_limit(), _root() / "blobs"
    used = sum(int(r.get("size") or 0) for r in index.values())
    for ident, rec in sorted(index.items(), key=lambda kv: kv[1].get("lastUsed") or 0):
        if used <= limit:
            break
        if ident == keep:
            continue
        (blobs / f"{rec.get('versionId')}.blob").unlink(missing_ok=True)
        used -= int(rec.get("size") or 0)
        index.pop(ident)
    _write("index.json", index)


def _cached_record(asset_id: str) -> dict[str, Any] | None:
    rec = _index().get(asset_id)
    if rec and (_root() / "blobs" / f"{rec['versionId']}.blob").is_file() and rec.get("deviceId") == _device_id():
        return rec
    return None


def ensure(asset_id: str, on_progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Makes the current version's encrypted blob available locally (and the wrapped key on disk for free tier only;
    paid tiers keep their wrapped key in memory only). Returns the cache record."""
    entry = get(asset_id)
    paid = is_paid_tier(entry.get("tier"))
    if entry.get("access") != "granted":
        raise _not_entitled(entry)
    rec = _cached_record(asset_id)
    if not paid and rec and rec.get("versionId") == entry.get("versionId") and rec.get("wrappedKey"):
        return rec
    token, client = _token(), _client()
    if not token:
        raise _auth_required()
    if paid:
        grant = _live_grant(asset_id, entry=entry)
        blob_path = _root() / "blobs" / f"{grant['versionId']}.blob"
        need_download = not (rec and rec.get("versionId") == grant["versionId"] and blob_path.is_file())
        if not need_download:
            return {**rec, "tier": entry.get("tier"), "wrappedKey": grant["wrappedKey"]}

        def report_paid(received: int, total: int) -> None:
            _set_progress(asset_id, state="downloading", received=received, total=total)
            if on_progress:
                on_progress(received, total)

        with _lock:
            _progress[asset_id] = {"state": "downloading", "received": 0, "total": int(grant.get("size") or 0), "at": _now()}
        try:
            path = _download(asset_id, grant, report_paid)
        except _offline_error():
            _mark(False)
            _set_progress(asset_id, state="error", code="ONLINE_REQUIRED")
            raise _online_required(asset_id) from None
        except Problem as exc:
            _set_progress(asset_id, state="error", code=exc.code, detail=str(exc))
            raise
        _mark(True)
        # Paid tier: NEVER write wrappedKey to index.json.
        record = {"assetId": asset_id, "tier": grant.get("tier") or entry.get("tier"), "versionId": grant["versionId"],
                  "version": grant["version"], "blobSha256": grant["blobSha256"], "size": int(grant["size"]),
                  "plainSha256": grant["plainSha256"], "plainSize": int(grant["plainSize"]), "meta": grant.get("meta") or {},
                  "deviceId": grant.get("deviceId") or _device_id(), "fetchedAt": _now(), "lastUsed": _now()}
        with _lock:
            index = _index()
            old = index.get(asset_id)
            if old and old.get("versionId") != record["versionId"]:
                (_root() / "blobs" / f"{old['versionId']}.blob").unlink(missing_ok=True)
            index[asset_id] = record
            _write("index.json", index)
            _evict(asset_id)
            _progress.pop(asset_id, None)
        if not path.is_file():
            raise _integrity(asset_id)
        return {**record, "wrappedKey": grant["wrappedKey"]}

    if client is None or (_net["online"] is False and _now() - _net["checked"] < RETRY_OFFLINE):
        if rec and rec.get("wrappedKey"):
            return rec
        raise _offline(asset_id)

    def report(received: int, total: int) -> None:
        _set_progress(asset_id, state="downloading", received=received, total=total)
        if on_progress:
            on_progress(received, total)

    with _lock:
        _progress[asset_id] = {"state": "downloading", "received": 0, "total": int(entry.get("size") or 0), "at": _now()}
    try:
        grant = _grant(asset_id, token, entry=entry)
        path = _download(asset_id, grant, report)
    except _offline_error():
        _mark(False)
        _set_progress(asset_id, state="error", code="OFFLINE_NOT_CACHED")
        if rec and rec.get("wrappedKey"):
            return rec
        raise _offline(asset_id) from None
    except Problem as exc:
        _set_progress(asset_id, state="error", code=exc.code, detail=str(exc))
        raise
    _mark(True)
    record = {"assetId": asset_id, "tier": "free", "versionId": grant["versionId"], "version": grant["version"],
              "wrappedKey": grant["wrappedKey"], "blobSha256": grant["blobSha256"], "size": int(grant["size"]),
              "plainSha256": grant["plainSha256"], "plainSize": int(grant["plainSize"]), "meta": grant.get("meta") or {},
              "deviceId": grant.get("deviceId") or _device_id(), "fetchedAt": _now(), "lastUsed": _now()}
    with _lock:
        index = _index()
        old = index.get(asset_id)
        if old and old.get("versionId") != record["versionId"]:
            (_root() / "blobs" / f"{old['versionId']}.blob").unlink(missing_ok=True)
        index[asset_id] = record
        _write("index.json", index)
        _evict(asset_id)
        _progress.pop(asset_id, None)
    if not path.is_file():
        raise _integrity(asset_id)
    return record


def check(asset_id: str) -> dict[str, Any]:
    """Without downloading: the error a use of this preset would fail with now, if any (else its entry)."""
    entry = get(asset_id)
    if entry.get("bundled"):
        return entry
    paid = is_paid_tier(entry.get("tier"))
    if entry.get("access") != "granted":
        raise _not_entitled(entry)
    offline = _client() is None or (_net["online"] is False and _now() - _net["checked"] < RETRY_OFFLINE)
    if paid:
        if _client() is None or _net["online"] is False:
            raise _online_required(asset_id)
        return entry
    if offline and not _cached_record(asset_id):
        raise _offline(asset_id)
    return entry


def start_download(asset_id: str) -> dict[str, Any]:
    """ensure() on a background thread; progress() reports it."""
    entry = check(asset_id)
    if entry.get("state") == "ready":
        return {"state": "ready"}
    with _lock:
        if (_progress.get(asset_id) or {}).get("state") == "downloading":
            return progress()[asset_id]
        _progress[asset_id] = {"state": "downloading", "received": 0, "total": int(entry.get("size") or 0), "at": _now()}

    def run() -> None:
        try:
            ensure(asset_id)
        except Problem as exc:
            with _lock:
                cur = _progress.get(asset_id)
            if not cur or cur.get("state") != "error":
                _set_progress(asset_id, state="error", code=exc.code or "CLOUD_ERROR", detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - reported through progress
            _set_progress(asset_id, state="error", code="CLOUD_ERROR", detail=type(exc).__name__)

    threading.Thread(target=run, name=f"preset-{asset_id}", daemon=True).start()
    return progress()[asset_id]


# ---------------------------------------------------------------------------
# Opening and protected derivatives
# ---------------------------------------------------------------------------
def _check_first_gate(entry: dict[str, Any], *, paid: bool) -> None:
    """Client-side licence check as a first gate. Never grants what the cloud refuses.
    For paid tiers, an expired local licence (e.g. planExpiresAt passed or just renewed) defers to the live cloud
    grant so the cloud decides whether the account is currently active or lapsed (NOT_ENTITLED)."""
    try:
        lic = licence()
    except Problem as exc:
        if paid and exc.code == "LICENCE_EXPIRED" and exc.extra.get("reason") == "expired":
            return
        raise
    if not paid:
        if not _licensed(lic, entry) or entry.get("access") not in ("granted", None):
            raise _not_entitled(entry)
    else:
        if entry.get("access") not in ("granted", None) and not _licensed(lic, entry):
            raise _not_entitled(entry)


def open(asset_id: str, *, purpose: str = "viewport") -> bytes:  # noqa: A001 - the store's verb
    """The decrypted payload, in memory. Free tier works offline when cached and licensed; every paid tier requires
    a live (or unexpired short-lived in-memory) cloud grant and never reads a key from disk."""
    ours = _bundled_payload(asset_id)
    if ours is not None:
        return ours
    entry = get(asset_id)
    paid = is_paid_tier(entry.get("tier"))
    _check_first_gate(entry, paid=paid)
    if paid:
        # Remove any stale legacy key on disk if present, then obtain live grant in memory.
        with _lock:
            idx = _index()
            if asset_id in idx and "wrappedKey" in idx[asset_id]:
                idx[asset_id].pop("wrappedKey", None)
                _write("index.json", idx)
        rec = ensure(asset_id)
        wrapped_key = rec["wrappedKey"]
    else:
        rec = ensure(asset_id)
        wrapped_key = rec.get("wrappedKey")
        if not wrapped_key:
            _forget(asset_id)
            raise _integrity(asset_id)
    path = _root() / "blobs" / f"{rec['versionId']}.blob"
    try:
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != rec["blobSha256"]:
            raise preset_crypto.IntegrityError("cached blob changed")
        key = preset_crypto.unwrap_for_device(wrapped_key, _device_private_key(), rec["versionId"])
        plain = preset_crypto.decrypt_payload(blob, key, rec["versionId"])
        if hashlib.sha256(plain).hexdigest() != rec["plainSha256"] or len(plain) != rec["plainSize"]:
            raise preset_crypto.IntegrityError("payload hash differs")
    except (OSError, preset_crypto.IntegrityError):
        _forget(asset_id)
        raise _integrity(asset_id) from None
    with _lock:
        index = _index()
        if asset_id in index:
            index[asset_id]["lastUsed"] = _now()
            if paid:
                index[asset_id].pop("wrappedKey", None)
            _write("index.json", index)
    if paid and purpose in ("viewport", "export"):
        return apply_decrypted_bytes_hook(
            plain,
            purpose=purpose,
            asset_id=asset_id,
            origin_presets=(asset_id,),
            family=family_of(asset_id),
        )
    return plain


def require_live_grant(
    asset_id: str,
    *,
    force: bool = False,
    version_id: str | None = None,
) -> dict[str, Any]:
    """Verify a live (or valid in-memory) cloud grant for a paid preset without returning decrypted bytes.
    Used for exports/deliveries containing paid assets (e.g. placed paid VFX designs)."""
    try:
        entry = get(asset_id)
    except Problem as exc:
        if exc.code == "OFFLINE_NOT_CACHED":
            raise _online_required(asset_id) from None
        raise
    if entry.get("bundled"):
        return entry
    if not is_paid_tier(entry.get("tier")):
        licence()
        return entry
    _check_first_gate(entry, paid=True)
    return _live_grant(asset_id, version_id=version_id, entry=entry, force=force)


def is_paid_preset(asset_id: str) -> bool:
    """True when `asset_id` is known (from catalogue or remembered cache) to be a non-free cloud preset."""
    if not asset_id or asset_id in bundled(family_of(asset_id)):
        return False
    tiers = _catalog_tiers()
    if asset_id in tiers:
        return is_paid_tier(tiers[asset_id])
    for item in remembered(family_of(asset_id)):
        if item.get("id") == asset_id:
            return is_paid_tier(item.get("tier"))
    try:
        entry = get(asset_id)
        return is_paid_tier(entry.get("tier"))
    except Problem as exc:
        if exc.code == "PRESET_NOT_FOUND":
            return False
        raise


def grant_key(asset_id: str, *, version_id: str | None = None) -> tuple[bytes, str]:
    """Return `(raw_cek, version_id)` in memory for a paid preset via live grant (never persisted on disk)."""
    if not _token():
        raise _auth_required()
    entry: dict[str, Any] | None = None
    try:
        entry = get(asset_id)
    except Problem as exc:
        if exc.code == "OFFLINE_NOT_CACHED":
            raise _online_required(asset_id) from None
        if exc.code != "PRESET_NOT_FOUND":
            raise
    if entry is not None:
        _check_first_gate(entry, paid=is_paid_tier(entry.get("tier")))
    grant = _live_grant(asset_id, version_id=version_id, entry=entry)
    vid = grant["versionId"]
    cek = preset_crypto.unwrap_for_device(grant["wrappedKey"], _device_private_key(), vid)
    return cek, vid


def _derivative_key(origin_presets: list[str], ceks: list[bytes], derivative_id: str) -> bytes:
    ordered = sorted(set(origin_presets))
    info = _DERIVATIVE_INFO + "|".join(ordered).encode("utf-8")
    return HKDF(hashes.SHA256(), 32, salt=derivative_id.encode("utf-8"), info=info).derive(b"".join(ceks))


def seal_derivative(origin_presets: list[str], plain: bytes, derivative_id: str) -> tuple[bytes, dict[str, str]]:
    """Encrypt a user-edited derivative of one or more paid presets using keys derived from their live grants.
    No key is ever written to disk; returns `(ciphertext_blob, {preset_id: version_id})`."""
    ordered = sorted(set(origin_presets))
    if not ordered:
        raise ValueError("origin_presets must not be empty")
    ceks: list[bytes] = []
    versions: dict[str, str] = {}
    for pid in ordered:
        cek, vid = grant_key(pid)
        ceks.append(cek)
        versions[pid] = vid
    key = _derivative_key(ordered, ceks, derivative_id)
    return preset_crypto.encrypt_payload(plain, key, derivative_id), versions


def open_derivative(origin_presets: list[str], origin_versions: dict[str, str], blob: bytes, derivative_id: str) -> bytes:
    """Decrypt a protected derivative in memory after obtaining live grants for every origin preset."""
    ordered = sorted(set(origin_presets))
    if not ordered:
        raise ValueError("origin_presets must not be empty")
    ceks: list[bytes] = []
    for pid in ordered:
        cek, _ = grant_key(pid, version_id=origin_versions.get(pid))
        ceks.append(cek)
    key = _derivative_key(ordered, ceks, derivative_id)
    try:
        return preset_crypto.decrypt_payload(blob, key, derivative_id)
    except preset_crypto.IntegrityError:
        raise _integrity(derivative_id) from None


def _forget(asset_id: str) -> None:
    _drop_mem_grant(asset_id)
    with _lock:
        index = _index()
        rec = index.pop(asset_id, None)
        if rec:
            (_root() / "blobs" / f"{rec.get('versionId')}.blob").unlink(missing_ok=True)
        _write("index.json", index)


@contextlib.contextmanager
def temp_file(asset_id: str, suffix: str = ".glb", directory: Path | None = None) -> Iterator[Path]:
    """For tools that only read files (Blender): the payload in an owner-only temporary file, removed afterwards."""
    data = open(asset_id)
    fd, name = tempfile.mkstemp(prefix="as_preset_", suffix=suffix, dir=directory)
    path = Path(name)
    try:
        os.chmod(path, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


def open_preview(asset_id: str) -> bytes:
    """In-memory payload for live 3D viewport preview only (works logged out or locked; requests a short-lived
    signed link from the cloud and retries once on PREVIEW_LINK_EXPIRED; never writes plaintext or links to disk
    and never grants export rights)."""
    ours = _bundled_payload(asset_id)
    if ours is not None:
        return ours
    if _token():
        try:
            return open(asset_id, purpose="viewport")
        except Problem as exc:
            if exc.code not in ("AUTH_REQUIRED", "NOT_ENTITLED", "LICENCE_EXPIRED"):
                raise
    client = _client()
    if client is None:
        raise _offline(asset_id)
    for attempt in range(2):
        try:
            ticket = client.post(f"/public/assets/{asset_id}/preview-link")
        except _offline_error():
            _mark(False)
            raise _offline(asset_id) from None
        _mark(True)
        if ticket.status_code == 404:
            raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=asset_id), code="PRESET_NOT_FOUND")
        if ticket.status_code != 200:
            raise Problem(502, tr("预览素材拉取失败"), code="CLOUD_ERROR")
        try:
            doc = ticket.json()
        except ValueError:
            raise Problem(502, tr("预览素材拉取失败"), code="CLOUD_ERROR") from None
        url = doc.get("url") if isinstance(doc, dict) else None
        if not isinstance(url, str) or not url.startswith("/public/assets/"):
            raise Problem(502, tr("预览素材拉取失败"), code="CLOUD_ERROR")
        try:
            resp = client.get(url)
        except _offline_error():
            _mark(False)
            raise _offline(asset_id) from None
        _mark(True)
        if resp.status_code == 200:
            return resp.content
        if resp.status_code == 410 and attempt == 0:
            try:
                err_doc = resp.json()
            except ValueError:
                err_doc = None
            if isinstance(err_doc, dict) and err_doc.get("code") == "PREVIEW_LINK_EXPIRED":
                continue
        if resp.status_code == 404:
            raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=asset_id), code="PRESET_NOT_FOUND")
        raise Problem(502, tr("预览素材拉取失败"), code="CLOUD_ERROR")
    raise Problem(502, tr("预览素材拉取失败"), code="CLOUD_ERROR")


def thumbnail(asset_id: str) -> bytes | None:
    """Public catalogue thumbnail, cached on disk (thumbnails are not protected, so signed out the one the last
    account saw is still shown)."""
    ours = bundled(family_of(asset_id)).get(asset_id)
    if ours is not None:
        return (BUNDLED / ours["family"] / ours["slug"] / "thumb.png").read_bytes() if ours["thumbUrl"] else None
    try:
        entry = get(asset_id)
    except Problem as exc:
        if exc.code != "AUTH_REQUIRED":
            raise
        fam = family_of(asset_id)
        entry = next((e for e in remembered(fam) if e["id"] == asset_id), None)
        if entry is None:
            entry = next((e for e in public_catalog(fam) if e["id"] == asset_id), None)
        if entry is None:
            raise
    if not entry.get("thumbUrl"):
        return None
    path = _root() / "thumbs" / f"{entry['versionId']}.img"
    if path.is_file():
        return path.read_bytes()
    client = _client()
    if client is None:
        return None
    try:
        resp = client.get(entry["thumbUrl"])
    except _offline_error():
        _mark(False)
        raise _offline(asset_id) from None
    if resp.status_code != 200 or len(resp.content) > 2 << 20:
        return None
    path.write_bytes(resp.content)
    return resp.content


def unlock(asset_id: str, expected: int | None = None) -> dict[str, Any]:
    """Spends credits on a credit-priced preset through the account service (POST /cloud/account/unlock, which also
    returns the new licence), then refreshes the catalogue."""
    from .. import cloud_client

    if asset_id in bundled(family_of(asset_id)):
        raise Problem(422, tr("{asset_id} 随软件附带，不用解锁", asset_id=asset_id), code="NOTHING_TO_UNLOCK")
    store = _store()
    if store is None or not _token():
        raise _auth_required()
    try:
        result = cloud_client.unlock(store, asset_id, expected)
    except Problem as exc:
        if exc.code == "CLOUD_UNREACHABLE":
            _mark(False)
            raise _online_required(asset_id) from None
        raise
    _fetched.clear()
    return {**result, "entry": get(str(result.get("assetId") or asset_id))}


def require(family: str) -> None:
    """For planners that need the catalogue: AUTH_REQUIRED logged out, OFFLINE_NOT_CACHED with no cached catalogue."""
    if not _token():
        raise _auth_required()
    if not catalog(family) and _net["online"] is False:
        raise _offline(family)
