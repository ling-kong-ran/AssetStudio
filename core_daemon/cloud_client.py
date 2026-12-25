"""The local daemon's client of the cloud account service.

Holds the two secrets of this installation, the session token and the device key (X25519), and keeps the
cloud's last answer in `commercial.json` as a cache together with the signed licence. Secrets are stored:
- in the packaged app by the Electron shell with `safeStorage`: the shell writes them to the daemon's stdin
  at start (`ASSET_STUDIO_SECRET_CHANNEL=stdio`) and the daemon prints changes on stdout for the shell to seal;
- otherwise in `<data>/cloud/secrets.json` with owner-only permissions.
The UI reaches all of this through `/production/commercial/account/*`; it never talks to the cloud itself.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import re
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from fastapi import APIRouter, Request
from pydantic import Field

from . import damaged_files
from .i18n import current_locale, tr
from .store import Problem, Store
from .request_body import RequestBody

SECRET_MARKER = "@@assetstudio-secrets@@ "
BUILD_FILE = Path(__file__).with_name("data") / "cloud_public_key.json"
_LOCK = threading.RLock()
_SHELL: dict[str, Any] | None = None
_REFRESH_LOCK = threading.Lock()
_LAST_REFRESH_TRY: dict[str, float] = {}


# ---------------------------------------------------------------------------------------------- secrets

def load_shell_secrets(stream=None, timeout: float = 5.0) -> None:
    """Read the secrets the Electron shell hands over on stdin (one JSON line). Called once at daemon start."""
    global _SHELL
    if os.getenv("ASSET_STUDIO_SECRET_CHANNEL") != "stdio":
        return
    source = stream or sys.stdin
    box: dict[str, Any] = {}

    def _read() -> None:
        try:
            box["line"] = source.readline()
        except Exception as exc:
            box["error"] = exc

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        raise RuntimeError("Timed out reading shell secrets from stdin")
    if "error" in box:
        raise RuntimeError(f"Failed to read shell secrets from stdin: {box['error']}") from box["error"]
    raw_line = box.get("line")
    if not raw_line:
        raise RuntimeError("Empty shell secrets payload on stdin")
    try:
        data = json.loads(raw_line)
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON in shell secrets payload: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Shell secrets payload must be a JSON object")
    _SHELL = data


def _secret_file(store: Store) -> Path:
    return store.root / "cloud" / "secrets.json"


def read_secrets(store: Store) -> dict[str, Any]:
    with _LOCK:
        if _SHELL is not None:
            return dict(_SHELL)
        target = _secret_file(store)
        try:
            raw_text = target.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise Problem(500, tr("无法读取本地账号凭据文件：{exc}", exc=exc)) from exc
        try:
            data = json.loads(raw_text)
        except ValueError as exc:
            raise Problem(500, tr("本地账号凭据文件格式损坏：{exc}", exc=exc)) from exc
        if not isinstance(data, dict):
            raise Problem(500, tr("本地账号凭据文件格式无效"))
        return data


def _secrets_for_saving(store: Store) -> dict[str, Any]:
    return damaged_files.for_saving(store, _secret_file(store), lambda: read_secrets(store))


def write_secrets(store: Store, data: dict[str, Any]) -> None:
    global _SHELL
    clean = {k: v for k, v in data.items() if v}
    with _LOCK:
        if _SHELL is not None:
            _SHELL = clean
            sys.stdout.write(SECRET_MARKER + base64.b64encode(json.dumps(clean).encode("utf-8")).decode("ascii") + "\n")
            sys.stdout.flush()
            return
        target = _secret_file(store)
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(target.parent, 0o700)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".secrets-", suffix=".tmp")
        try:
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(clean, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)


def session_token(store: Store) -> str:
    return str(read_secrets(store).get("token") or "")


def device_id(store: Store) -> str:
    return str(read_secrets(store).get("deviceId") or "")


def device_private_key(store: Store) -> X25519PrivateKey | None:
    """This installation's device key (used to unwrap asset keys); None before the first login."""
    raw = read_secrets(store).get("deviceKey")
    if not raw:
        return None
    return X25519PrivateKey.from_private_bytes(base64.b64decode(raw))


def _ensure_device_key(store: Store) -> tuple[str, dict[str, Any]]:
    secrets_ = _secrets_for_saving(store)
    if not secrets_.get("deviceKey"):
        key = X25519PrivateKey.generate()
        secrets_["deviceKey"] = base64.b64encode(key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())).decode("ascii")
        secrets_.pop("deviceId", None)
        write_secrets(store, secrets_)
    key = X25519PrivateKey.from_private_bytes(base64.b64decode(secrets_["deviceKey"]))
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(public).decode("ascii"), secrets_


def _device_info(store: Store) -> dict[str, str]:
    public, _ = _ensure_device_key(store)
    return {"publicKey": public, "name": (socket.gethostname() or "AssetStudio")[:80], "platform": f"{sys.platform} {platform.machine()}"[:40]}


# ---------------------------------------------------------------------------------------------- cloud URL and keys

def _build_config() -> dict[str, Any]:
    try:
        raw_text = BUILD_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise Problem(500, tr("无法读取云端构建配置：{exc}", exc=exc)) from exc
    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        raise Problem(500, tr("云端构建配置格式损坏：{exc}", exc=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("云端构建配置格式无效"))
    return data


def cloud_url() -> str:
    """The account service: `ASSET_STUDIO_CLOUD_URL` (development) or the URL the build step wrote."""
    url = (os.getenv("ASSET_STUDIO_CLOUD_URL", "").strip() or str(_build_config().get("cloudUrl") or "").strip()).rstrip("/")
    if not url:
        return ""
    parts = urlsplit(url)
    local = parts.hostname in ("127.0.0.1", "localhost", "::1")
    if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment or \
            not (parts.scheme == "https" or (parts.scheme == "http" and local)):
        return ""
    return url


def pinned_keys(store: Store) -> dict[str, bytes]:
    """Licence verification keys: the ones pinned in the build, else the ones first seen in development."""
    keys = _build_config().get("keys")
    if not isinstance(keys, list) or not keys:
        from . import commercial

        keys = commercial._read_state(store).get("pinnedLicenceKeys") or []
    out: dict[str, bytes] = {}
    for item in keys:
        try:
            out[str(item["kid"])] = base64.b64decode(item["publicKey"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise Problem(500, tr("固定授权公钥配置格式无效：{exc}", exc=exc)) from exc
    return out


def _pin_first_keys(store: Store, offered: Any) -> None:
    from . import commercial

    if _build_config().get("keys") or not isinstance(offered, list):
        return
    state = commercial._read_state(store)
    if state.get("pinnedLicenceKeys"):
        known = {k.get("kid") for k in state["pinnedLicenceKeys"] if isinstance(k, dict)}
        # Development only: a rotated key from the same cloud is accepted next to the first one.
        extra = [k for k in offered if isinstance(k, dict) and k.get("kid") not in known]
        if not extra:
            return
        state["pinnedLicenceKeys"] = [*state["pinnedLicenceKeys"], *extra]
    else:
        state["pinnedLicenceKeys"] = [{"kid": k.get("kid"), "publicKey": k.get("publicKey")} for k in offered if isinstance(k, dict)]
    commercial._write_state(store, state)


# ---------------------------------------------------------------------------------------------- requests

def call(store: Store, method: str, path: str, body: dict[str, Any] | None = None, *, auth: bool = True,
         timeout: float = 15.0) -> dict[str, Any]:
    """One request to the cloud. Cloud errors keep their status and code; no connection is CLOUD_UNREACHABLE. What goes away by
    itself is a `Passing`: no connection, a server that is starting or overloaded, and what the cloud itself calls temporary."""
    import httpx

    from .ai.net import Passing

    base = cloud_url()
    if not base:
        raise Problem(503, tr("没有配置账号服务地址"), code="CLOUD_NOT_CONFIGURED")
    headers = {"X-Studio-Locale": current_locale()}
    if auth:
        token = session_token(store)
        if not token:
            raise Problem(401, tr("请先登录账号"), code="AUTH_REQUIRED")
        headers["Authorization"] = "Bearer " + token
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            res = client.request(method, base + path, json=body, headers=headers)
    except httpx.HTTPError as exc:
        raise Passing(503, tr("无法连接账号服务，请检查网络后重试"), code="CLOUD_UNREACHABLE") from exc
    try:
        data = res.json()
    except ValueError:
        data = None
    if res.status_code >= 400:
        detail = data.get("detail") if isinstance(data, dict) else None
        code = data.get("code") if isinstance(data, dict) else None
        extra = {k: v for k, v in data.items() if k not in ("detail", "code")} if isinstance(data, dict) else {}
        if res.status_code == 401 and auth:
            _forget_session(store)
            code = "AUTH_REQUIRED"
        passes = res.status_code in (429, 502, 503, 504) or extra.get("temporary") is True
        problem = (Passing if passes else Problem)(
            res.status_code, detail if isinstance(detail, str) else tr("账号服务返回错误（HTTP {status}）", status=res.status_code),
            code=code if isinstance(code, str) else None)
        problem.extra.update(extra)
        raise problem
    if not isinstance(data, dict):
        raise Problem(502, tr("账号服务返回了无效的数据"), code="CLOUD_BAD_RESPONSE")
    return data


def _forget_session(store: Store) -> None:
    """Logged out locally: drop the token and the cached account; keep the device key so this stays one device."""
    from . import commercial
    from .presets import store as preset_store

    with _LOCK:
        secrets_ = _secrets_for_saving(store)
        secrets_.pop("token", None)
        write_secrets(store, secrets_)
        commercial.clear_account_cache(store)
    preset_store.invalidate_catalog()


def _accept(store: Store, result: dict[str, Any]) -> dict[str, Any]:
    """Store what login, register, password change or `me` returned."""
    from . import commercial
    from .presets import store as preset_store

    _pin_first_keys(store, result.get("licenceKeys"))
    with _LOCK:
        if result.get("token"):
            secrets_ = _secrets_for_saving(store)
            secrets_["token"] = result["token"]
            if isinstance(result.get("device"), dict) and result["device"].get("id"):
                secrets_["deviceId"] = str(result["device"]["id"])
            write_secrets(store, secrets_)
        elif isinstance(result.get("device"), dict) and result["device"].get("id") and not device_id(store):
            secrets_ = _secrets_for_saving(store)
            secrets_["deviceId"] = str(result["device"]["id"])
            write_secrets(store, secrets_)
        commercial.cache_cloud_answer(store, result)
    preset_store.invalidate_catalog()
    return commercial.get_commercial_status(store)


def _plans_from_cloud(store: Store) -> str | None:
    from . import commercial

    try:
        metrics = call(store, "GET", "/public/catalog/metrics", auth=False, timeout=8.0)
    except Problem as exc:
        commercial.mark_offline(store, str(exc))
        return str(exc)
    if isinstance(metrics.get("plans"), list):
        commercial.cache_cloud_plans(
            store,
            metrics["plans"],
            metrics.get("activePaymentChannels") or [],
            metrics.get("creditPacks") or [],
            # A cloud from before the switch does not send it, and has not opened subscriptions.
            subscription_open=metrics.get("subscriptionOpen") is True,
        )
    return None


# Registering and signing in cost the server one scrypt run (docs/ACCOUNTS_AND_PRESETS.md): on a busy machine that alone
# can pass the default 15 s, and the client would then report an unreachable cloud for a server that was only slow.
PASSWORD_CALL_TIMEOUT = 60.0


def register(store: Store, username: str, password: str) -> dict[str, Any]:
    result = call(store, "POST", "/cloud/account/register",
                  {"username": username, "password": password, "device": _device_info(store)}, auth=False,
                  timeout=PASSWORD_CALL_TIMEOUT)
    _accept(store, result)
    plans_err = _plans_from_cloud(store)
    status = commercial_status(store)
    if plans_err:
        status = {**status, "warnings": [*(status.get("warnings") or []), plans_err]}
    return status


def login(store: Store, username: str, password: str, replace_device_id: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"username": username, "password": password, "device": _device_info(store)}
    if replace_device_id:
        body["replaceDeviceId"] = replace_device_id
    _accept(store, call(store, "POST", "/cloud/account/login", body, auth=False, timeout=PASSWORD_CALL_TIMEOUT))
    plans_err = _plans_from_cloud(store)
    status = commercial_status(store)
    if plans_err:
        status = {**status, "warnings": [*(status.get("warnings") or []), plans_err]}
    return status


def commercial_status(store: Store) -> dict[str, Any]:
    from . import commercial

    _secrets_for_saving(store)

    return commercial.get_commercial_status(store)


def logout(store: Store) -> dict[str, Any]:
    from . import commercial

    remote_error: str | None = None
    if session_token(store):
        try:
            call(store, "POST", "/cloud/account/logout", {}, timeout=6.0)
        except Problem as exc:
            remote_error = str(exc)
    _forget_session(store)
    status = commercial.get_commercial_status(store)
    if remote_error:
        status = {
            **status,
            "remoteLogoutFailed": True,
            "remoteLogoutError": remote_error,
            "warnings": [*(status.get("warnings") or []), tr("本地已退出登录，但云端会话注销失败：{exc}", exc=remote_error)],
        }
    return status


def refresh(store: Store) -> dict[str, Any]:
    """Ask the cloud for the account and a fresh licence. Offline keeps the cache and says so."""
    from . import commercial

    if not cloud_url():
        return commercial.get_commercial_status(store)
    if not session_token(store):
        plans_err = _plans_from_cloud(store)
        status = commercial.get_commercial_status(store)
        if plans_err:
            status = {**status, "warnings": [*(status.get("warnings") or []), plans_err]}
        return status
    _LAST_REFRESH_TRY[str(store.root)] = time.time()
    try:
        result = call(store, "GET", "/cloud/account/me")
    except Problem as exc:
        if exc.code == "CLOUD_UNREACHABLE" or exc.status >= 500:
            from .presets import store as preset_store

            commercial.mark_offline(store, str(exc))
            preset_store.mark_offline()
            return commercial.get_commercial_status(store)
        if exc.code == "AUTH_REQUIRED":  # revoked or expired: `call` already signed this installation out
            return {**commercial.get_commercial_status(store), "sessionEnded": True}
        raise
    _accept(store, result)
    plans_err = _plans_from_cloud(store)
    status = commercial.get_commercial_status(store)
    if plans_err:
        status = {**status, "warnings": [*(status.get("warnings") or []), plans_err]}
    return status


def refresh_in_background(store: Store, max_age: float) -> None:
    """Renew the licence without blocking the caller when it is older than `max_age` seconds."""
    key = str(store.root)
    if not session_token(store) or not cloud_url() or time.time() - _LAST_REFRESH_TRY.get(key, 0) < 600:
        return
    _LAST_REFRESH_TRY[key] = time.time()

    def _run() -> None:
        if _REFRESH_LOCK.acquire(blocking=False):
            try:
                refresh(store)
            except Exception as exc:
                from . import commercial

                commercial.mark_offline(store, str(exc) or type(exc).__name__)
            finally:
                _REFRESH_LOCK.release()

    threading.Thread(target=_run, name="licence-refresh", daemon=True).start()


def unlock(store: Store, asset_id: str, expected: int | None) -> dict[str, Any]:
    from . import commercial

    body: dict[str, Any] = {"assetId": asset_id}
    if expected is not None:
        body["expectedCredits"] = int(expected)
    result = call(store, "POST", "/cloud/account/unlock", body)
    commercial.cache_cloud_answer(store, {"licence": result.get("licence"), "credits": result.get("credits")})
    return result


# ---------------------------------------------------------------------------------------------- local routes

class LoginBody(RequestBody):
    username: str = Field(default="", max_length=128)
    password: str = Field(default="", max_length=4096)
    replaceDeviceId: str | None = Field(default=None, max_length=64)


class EmailBody(RequestBody):
    email: str = Field(default="", max_length=320)


class CodeBody(RequestBody):
    code: str = Field(default="", max_length=32)


class PasswordBody(RequestBody):
    currentPassword: str = Field(default="", max_length=4096)
    newPassword: str = Field(default="", max_length=4096)


class ResetStart(RequestBody):
    login: str = Field(default="", max_length=320)


class ResetConfirm(RequestBody):
    login: str = Field(default="", max_length=320)
    code: str = Field(default="", max_length=32)
    newPassword: str = Field(default="", max_length=4096)


class OrderBody(RequestBody):
    product: str = Field(default="", max_length=60)
    channel: str | None = Field(default=None, max_length=60)


def create_local_router() -> APIRouter:
    """`/production/commercial/account/*` on the local daemon (behind the workspace token)."""
    from starlette.concurrency import run_in_threadpool

    from . import commercial

    routes = APIRouter(prefix="/production/commercial/account", tags=["account"])

    def store_of(request: Request) -> Store:
        return request.app.state.store

    async def run(fn, *args, **kwargs):
        return await run_in_threadpool(fn, *args, **kwargs)

    @routes.post("/register")
    async def register_route(body: LoginBody, request: Request):
        return await run(register, store_of(request), body.username, body.password)

    @routes.post("/login")
    async def login_route(body: LoginBody, request: Request):
        return await run(login, store_of(request), body.username, body.password, body.replaceDeviceId)

    @routes.post("/logout")
    async def logout_route(request: Request):
        return await run(logout, store_of(request))

    @routes.get("/me")
    async def me_route(request: Request):
        return await run(refresh, store_of(request))

    @routes.post("/email/bind/start")
    async def bind_start(body: EmailBody, request: Request):
        return await run(call, store_of(request), "POST", "/cloud/account/email/bind/start", {"email": body.email})

    @routes.post("/email/bind/confirm")
    async def bind_confirm(body: CodeBody, request: Request):
        store = store_of(request)
        result = await run(call, store, "POST", "/cloud/account/email/bind/confirm", {"code": body.code})
        return await run(_accept, store, result)

    @routes.post("/password/change")
    async def password_change(body: PasswordBody, request: Request):
        store = store_of(request)
        result = await run(call, store, "POST", "/cloud/account/password/change",
                           {"currentPassword": body.currentPassword, "newPassword": body.newPassword})
        return await run(_accept, store, result)

    @routes.post("/password/reset/start")
    async def reset_start(body: ResetStart, request: Request):
        return await run(call, store_of(request), "POST", "/cloud/account/password/reset/start", {"login": body.login}, auth=False)

    @routes.post("/password/reset/confirm")
    async def reset_confirm(body: ResetConfirm, request: Request):
        return await run(call, store_of(request), "POST", "/cloud/account/password/reset/confirm",
                         {"login": body.login, "code": body.code, "newPassword": body.newPassword}, auth=False)

    @routes.get("/devices")
    async def devices(request: Request):
        return await run(call, store_of(request), "GET", "/cloud/account/devices")

    @routes.delete("/devices/{device}")
    async def device_remove(device: str, request: Request):
        store = store_of(request)
        result = await run(call, store, "DELETE", "/cloud/account/devices/" + re.sub(r"[^A-Za-z0-9_\-]", "", device)[:64])
        if result.get("current"):
            await run(_forget_session, store)
        return {**result, "status": commercial.get_commercial_status(store)}

    @routes.post("/orders")
    async def order_create(body: OrderBody, request: Request):
        return await run(call, store_of(request), "POST", "/cloud/account/orders", {"product": body.product, "channel": body.channel})

    @routes.get("/orders")
    async def orders(request: Request):
        return await run(call, store_of(request), "GET", "/cloud/account/orders")

    return routes
