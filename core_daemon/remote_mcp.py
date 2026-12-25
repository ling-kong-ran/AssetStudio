"""Opt-in remote MCP listener bound only to specific Tailscale / LAN interface addresses."""
from __future__ import annotations

import asyncio
import contextlib
import errno
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import uvicorn
from fastapi.responses import JSONResponse
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings

from . import damaged_files
from .i18n import tr
from .mcp_compact import MAX_BODY_BYTES, MCP_CLIENT_INFO
from .store import Problem, Store

_LOG = logging.getLogger(__name__)

_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
_TAILSCALE_V6_NET = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_PRIVATE_LAN_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_NET_CACHE: tuple[float, dict[str, list[str]]] = (0.0, {"tailscaleIps": [], "lanIps": []})

# One computer serves them all; what comes beyond is refused with this reason.
REMOTE_MCP_MAX_SESSIONS = 16
REMOTE_MCP_MAX_INFLIGHT = 32
REMOTE_MCP_RECHECK_SECONDS = 15.0
_PORT_SEARCH_SPAN = 32
_EADDRINUSE_CODES = {errno.EADDRINUSE, 10048}  # POSIX EADDRINUSE + Windows WSAEADDRINUSE


def _clean_ip_literal(raw: str | None) -> str:
    s = (raw or "").strip()
    if s.startswith("[") and "]" in s:
        s = s[1 : s.index("]")]
    return s.split("%", 1)[0].strip()


def is_loopback_host(raw: str | None) -> bool:
    """Return True only for explicit loopback hostnames/addresses (never 0.0.0.0, ::, or empty)."""
    ip_str = _clean_ip_literal(raw)
    if not ip_str:
        return False
    if ip_str.lower() in ("localhost", "testclient"):
        return True
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        return addr.is_loopback
    except ValueError:
        return False


def is_loopback_ip(raw_ip: str | None) -> bool:
    if not raw_ip:
        return True
    return is_loopback_host(raw_ip)


def classify_client_ip(raw_ip: str | None) -> tuple[str, bool, str]:
    """Return (clean_ip, is_remote, source_kind: 'local'|'tailscale'|'lan'|'public')."""
    ip_str = _clean_ip_literal(raw_ip or "127.0.0.1")
    if is_loopback_host(ip_str):
        return (ip_str, False, "local")
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        if isinstance(addr, ipaddress.IPv4Address):
            if addr in _TAILSCALE_NET:
                return (str(addr), True, "tailscale")
            if any(addr in net for net in _PRIVATE_LAN_NETS):
                return (str(addr), True, "lan")
            return (str(addr), True, "public")
        if addr in _TAILSCALE_V6_NET:
            return (str(addr), True, "tailscale")
        if addr.is_private and not addr.is_loopback:
            return (str(addr), True, "lan")
        return (str(addr), True, "public")
    except ValueError:
        return (ip_str, True, "public")


def _extract_os_ipv4_candidates() -> set[str]:
    candidates: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip:
                candidates.add(ip)
    except Exception:
        pass

    def _run_cmd(cmd: list[str]) -> str:
        kw: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": 2.0,
        }
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.run(cmd, **kw).stdout or ""

    try:
        if os.name == "nt":
            out = _run_cmd(["ipconfig"])
            for line in out.splitlines():
                if "ipv4" not in line.lower():
                    continue
                for match in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", line):
                    candidates.add(match)
        elif sys.platform == "darwin":
            out = _run_cmd(["ifconfig"])
            for match in re.findall(r"\binet\s+((?:\d{1,3}\.){3}\d{1,3})\b", out):
                candidates.add(match)
        else:
            out = ""
            try:
                out = _run_cmd(["ip", "-4", "-o", "addr", "show"])
            except FileNotFoundError:
                out = _run_cmd(["ifconfig"])
            for match in re.findall(r"\binet\s+((?:\d{1,3}\.){3}\d{1,3})(?:/|\b)", out):
                candidates.add(match)
    except Exception:
        pass
    return candidates


def detect_network_interfaces(force: bool = False) -> dict[str, list[str]]:
    """Detect local Tailscale (100.64.0.0/10) and RFC 1918 LAN IPv4 addresses."""
    global _NET_CACHE
    now = time.monotonic()
    if not force and (now - _NET_CACHE[0]) < 10.0:
        return _NET_CACHE[1]

    tailscale_ips: list[str] = []
    lan_ips: list[str] = []
    for ip in sorted(_extract_os_ipv4_candidates()):
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if not isinstance(addr, ipaddress.IPv4Address):
            continue
        if addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified or addr.is_reserved:
            continue
        if ip.endswith(".255") or ip.startswith("255."):
            continue
        if addr in _TAILSCALE_NET:
            tailscale_ips.append(ip)
        elif any(addr in net for net in _PRIVATE_LAN_NETS):
            lan_ips.append(ip)

    result = {"tailscaleIps": tailscale_ips, "lanIps": lan_ips}
    _NET_CACHE = (now, result)
    return result


def remote_config_path(store: Store) -> Path:
    return store.root / "mcp_remote.json"


def load_remote_config(store: Store | None) -> dict[str, Any]:
    """Read opt-in remote MCP config. Ignores legacy enabled/allowLan keys and never writes on read."""
    if store is None:
        return {"remoteEnabled": False, "lanEnabled": False, "remoteToken": ""}
    path = remote_config_path(store)
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(500, tr("无法读取远程 MCP 配置文件：{exc}", exc=exc)) from exc
        if not isinstance(raw, dict):
            raise Problem(500, tr("远程 MCP 配置文件格式无效"))
        data = raw
    token = data.get("remoteToken") if isinstance(data.get("remoteToken"), str) else ""
    return {
        "remoteEnabled": bool(data.get("remoteEnabled", False)),
        "lanEnabled": bool(data.get("lanEnabled", False)),
        "remoteToken": token.strip(),
    }


def save_remote_config(store: Store, data: dict[str, Any]) -> None:
    path = remote_config_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {
        "remoteEnabled": bool(data.get("remoteEnabled", False)),
        "lanEnabled": bool(data.get("lanEnabled", False)),
        "remoteToken": str(data.get("remoteToken") or "").strip(),
    }
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)


def update_remote_config(
    store: Store,
    *,
    remote_enabled: bool | None = None,
    lan_enabled: bool | None = None,
    rotate_token: bool = False,
) -> dict[str, Any]:
    cfg = damaged_files.for_saving(store, remote_config_path(store), lambda: load_remote_config(store))
    if remote_enabled is not None:
        cfg["remoteEnabled"] = bool(remote_enabled)
    if lan_enabled is not None:
        cfg["lanEnabled"] = bool(lan_enabled)
    if rotate_token or (cfg["remoteEnabled"] and len(cfg["remoteToken"]) < 16):
        cfg["remoteToken"] = "as_mcp_" + secrets.token_hex(16)
    save_remote_config(store, cfg)
    return cfg


def _origin_allowed_for_remote(origin: str, allowed_sources: frozenset[str]) -> bool:
    if not origin:
        return True
    try:
        parsed = urllib.parse.urlparse(origin)
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip()
        if not host:
            return False
        _, _, kind = classify_client_ip(host)
        return kind in allowed_sources
    except Exception:
        return False


def build_remote_mcp_app(
    mcp_asgi_handler,
    store: Store,
    *,
    bind_kind: Literal["tailscale", "lan"] = "tailscale",
    allowed_sources: frozenset[str] | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    max_inflight: int = REMOTE_MCP_MAX_INFLIGHT,
):
    """Minimal ASGI app serving ONLY /mcp for remote clients: header Bearer token, origin & source checks, body/concurrency limits."""
    permitted = allowed_sources if allowed_sources is not None else frozenset({bind_kind})
    inflight_sem = asyncio.Semaphore(max(1, int(max_inflight)))

    async def _remote_mcp_asgi(scope, receive, send):
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope_type != "http":
            return

        path = scope.get("path") or ""
        if path not in ("/mcp", "/mcp/"):
            resp = JSONResponse({"detail": "Not Found"}, status_code=404)
            await resp(scope, receive, send)
            return

        method = (scope.get("method") or "GET").upper()
        if method not in ("GET", "POST", "DELETE", "OPTIONS"):
            resp = JSONResponse({"detail": "Method Not Allowed"}, status_code=405)
            await resp(scope, receive, send)
            return

        cfg = load_remote_config(store)
        if not cfg["remoteEnabled"] or (bind_kind == "lan" and not cfg["lanEnabled"]):
            resp = JSONResponse({"error": "Remote MCP access is disabled"}, status_code=403)
            await resp(scope, receive, send)
            return

        client_tuple = scope.get("client")
        raw_ip = client_tuple[0] if isinstance(client_tuple, (tuple, list)) and client_tuple else ""
        clean_ip, _, source_kind = classify_client_ip(raw_ip)
        if source_kind not in permitted:
            resp = JSONResponse(
                {"error": f"Remote MCP access rejected for source {clean_ip} on {bind_kind} listener"},
                status_code=403,
            )
            await resp(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        origin = headers.get("origin", "").strip()
        if origin and not _origin_allowed_for_remote(origin, permitted):
            resp = JSONResponse({"error": "Forbidden origin for remote MCP endpoint"}, status_code=403)
            await resp(scope, receive, send)
            return

        # Header-only Bearer auth; query string ?token= is intentionally rejected so tokens never leak into logs.
        rtok = cfg["remoteToken"].strip()
        supplied = headers.get("authorization", "").strip()
        if len(rtok) < 16 or not supplied or not hmac.compare_digest(
            supplied.encode("utf-8"), ("Bearer " + rtok).encode("utf-8")
        ):
            resp = JSONResponse(
                {"error": "Missing or invalid Bearer token for remote MCP access"},
                status_code=401,
            )
            await resp(scope, receive, send)
            return

        cl_raw = headers.get("content-length")
        if cl_raw is not None:
            try:
                cl_val = int(cl_raw)
            except ValueError:
                resp = JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
                await resp(scope, receive, send)
                return
            if cl_val < 0:
                resp = JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
                await resp(scope, receive, send)
                return
            if cl_val > max_body_bytes:
                resp = JSONResponse({"error": f"Request body too large: one call takes at most {max_body_bytes >> 20} MiB"}, status_code=413)
                await resp(scope, receive, send)
                return

        forward_receive = receive
        if method in ("POST", "PUT", "PATCH"):
            buf = bytearray()
            while True:
                msg = await receive()
                mtype = msg.get("type")
                if mtype == "http.disconnect":
                    return
                if mtype != "http.request":
                    continue
                chunk = msg.get("body") or b""
                buf.extend(chunk)
                if len(buf) > max_body_bytes:
                    resp = JSONResponse({"error": f"Request body too large: one call takes at most {max_body_bytes >> 20} MiB"}, status_code=413)
                    await resp(scope, receive, send)
                    return
                if not msg.get("more_body", False):
                    break

            body_bytes = bytes(buf)
            body_sent = False

            async def _replayed_receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return await receive()

            forward_receive = _replayed_receive

        if inflight_sem.locked():
            resp = JSONResponse({"error": "Too many concurrent remote MCP requests"}, status_code=503)
            await resp(scope, receive, send)
            return

        async with inflight_sem:
            from .projects import use_project
            raw_qs = scope.get("query_string") or b""
            q_proj = (urllib.parse.parse_qs(raw_qs.decode("latin1")).get("project") or [""])[0].strip() if raw_qs else ""
            req_project = (headers.get("x-studio-project", "").strip() or q_proj or "")[:64]
            ctx_token = MCP_CLIENT_INFO.set({
                "mcp": True,
                "ip": clean_ip,
                "isRemote": True,
                "source": source_kind,
                **({"projectId": req_project} if req_project else {}),
            })
            try:
                if req_project:
                    with use_project(req_project):
                        await mcp_asgi_handler(scope, forward_receive, send)
                else:
                    await mcp_asgi_handler(scope, forward_receive, send)
            finally:
                MCP_CLIENT_INFO.reset(ctx_token)

    return _remote_mcp_asgi


class _EmbeddedUvicornServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        # Secondary listener must never overwrite the main daemon's signal handlers.
        yield


def _bind_remote_socket(ip: str, preferred_port: int) -> tuple[socket.socket, int]:
    addr = ipaddress.ip_address(_clean_ip_literal(ip))
    if addr.is_unspecified:
        raise ValueError(f"Refusing to bind remote MCP listener to wildcard address {ip!r}")
    family = socket.AF_INET6 if isinstance(addr, ipaddress.IPv6Address) else socket.AF_INET
    base = max(1, min(int(preferred_port), 65535))
    candidate_ports = [p for p in range(base, min(base + _PORT_SEARCH_SPAN, 65536))] + [0]
    last_err: OSError | None = None
    for port in candidate_ports:
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((str(addr), port))
            sock.setblocking(False)
            actual_port = int(sock.getsockname()[1])
            return sock, actual_port
        except OSError as exc:
            sock.close()
            last_err = exc
            if exc.errno in _EADDRINUSE_CODES:
                continue
            raise
    assert last_err is not None
    raise last_err


@dataclass
class _BoundListener:
    ip: str
    port: int
    kind: Literal["tailscale", "lan"]
    server: _EmbeddedUvicornServer
    task: asyncio.Task[None]
    sock: socket.socket

    @property
    def address(self) -> str:
        if ":" in self.ip:
            return f"[{self.ip}]:{self.port}"
        return f"{self.ip}:{self.port}"

    @property
    def endpoint(self) -> str:
        return f"http://{self.address}/mcp"


class RemoteMcpManager:
    """Manages the opt-in in-process remote MCP listeners and reconciles address changes."""

    def __init__(
        self,
        store: Store,
        compact_mcp,
        *,
        main_host: str = "127.0.0.1",
        main_port: int = 4178,
        recheck_interval: float = REMOTE_MCP_RECHECK_SECONDS,
        interface_detector: Callable[[bool], dict[str, list[str]]] | None = None,
        max_body_bytes: int = MAX_BODY_BYTES,
        max_sessions: int = REMOTE_MCP_MAX_SESSIONS,
        max_inflight: int = REMOTE_MCP_MAX_INFLIGHT,
        bind_socket: Callable[[str, int], tuple[socket.socket, int]] | None = None,
        allowed_sources_for_kind: Callable[[str], frozenset[str]] | None = None,
    ):
        self._store = store
        self._compact_mcp = compact_mcp
        self._main_host = main_host
        self._main_port = int(main_port)
        self._recheck_interval = float(recheck_interval)
        self._detect = interface_detector or detect_network_interfaces
        self._max_body_bytes = max_body_bytes
        self._max_sessions = max_sessions
        self._max_inflight = max_inflight
        self._bind_socket = bind_socket or _bind_remote_socket
        self._allowed_sources_for_kind = allowed_sources_for_kind

        self._lock = asyncio.Lock()
        self._bindings: dict[str, _BoundListener] = {}
        self._session_mgr: StreamableHTTPSessionManager | None = None
        self._session_stop: asyncio.Event | None = None
        self._session_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._started = False
        self._stopped = False

        self._last_net: dict[str, list[str]] = {"tailscaleIps": [], "lanIps": []}
        self._reason_code: str | None = None
        self._bind_errors: dict[str, str] = {}
        self._sync_error: str | None = None

    @property
    def main_address(self) -> str:
        host = _clean_ip_literal(self._main_host) or "127.0.0.1"
        if ":" in host:
            return f"[{host}]:{self._main_port}"
        return f"{host}:{self._main_port}"

    @property
    def is_started(self) -> bool:
        return self._started and not self._stopped

    async def start(self) -> None:
        self._stopped = False
        self._started = True
        await self.sync(force_detect=True)
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self._poll_loop(), name="assetstudio-remote-mcp-poll")

    async def stop(self) -> None:
        self._stopped = True
        self._started = False
        if self._poll_task is not None:
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
            self._poll_task = None
        async with self._lock:
            await self._stop_all_locked()

    async def _poll_loop(self) -> None:
        while not self._stopped:
            await asyncio.sleep(self._recheck_interval)
            if self._stopped:
                break
            try:
                cfg = load_remote_config(self._store)
                if cfg["remoteEnabled"] or self._bindings:
                    await self.sync(force_detect=True)
                self._sync_error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._sync_error = str(exc) or type(exc).__name__
                _LOG.exception("Remote MCP address re-evaluation failed")

    async def _ensure_session_manager(self) -> StreamableHTTPSessionManager:
        if self._session_mgr is not None and self._session_task is not None and not self._session_task.done():
            return self._session_mgr
        mgr = StreamableHTTPSessionManager(
            app=self._compact_mcp._mcp_server,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
            max_request_body_size=self._max_body_bytes,
            max_sessions=self._max_sessions,
        )
        ready = asyncio.Event()
        stop_ev = asyncio.Event()
        start_err: list[BaseException] = []

        async def _runner():
            try:
                async with mgr.run():
                    ready.set()
                    await stop_ev.wait()
            except BaseException as exc:
                if not ready.is_set():
                    start_err.append(exc)
                    ready.set()
                raise

        task = asyncio.create_task(_runner(), name="assetstudio-remote-mcp-sessions")
        await ready.wait()
        if start_err:
            raise start_err[0]
        self._session_mgr = mgr
        self._session_stop = stop_ev
        self._session_task = task
        return mgr

    async def _stop_session_manager(self) -> None:
        if self._session_stop is not None:
            self._session_stop.set()
        if self._session_task is not None:
            try:
                await asyncio.wait_for(self._session_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._session_task.cancel()
                with contextlib.suppress(BaseException):
                    await self._session_task
        self._session_mgr = None
        self._session_stop = None
        self._session_task = None

    async def _stop_binding(self, binding: _BoundListener) -> None:
        binding.server.should_exit = True
        try:
            await asyncio.wait_for(binding.task, timeout=4.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            binding.task.cancel()
            with contextlib.suppress(BaseException):
                await binding.task
        with contextlib.suppress(OSError):
            binding.sock.close()

    async def _stop_all_locked(self) -> None:
        for ip in list(self._bindings.keys()):
            await self._stop_binding(self._bindings.pop(ip))
        await self._stop_session_manager()

    async def _start_binding(
        self,
        ip: str,
        kind: Literal["tailscale", "lan"],
        session_mgr: StreamableHTTPSessionManager,
    ) -> _BoundListener:
        sock, actual_port = self._bind_socket(ip, self._main_port)
        allowed = self._allowed_sources_for_kind(kind) if self._allowed_sources_for_kind else None
        remote_app = build_remote_mcp_app(
            session_mgr.handle_request,
            self._store,
            bind_kind=kind,
            allowed_sources=allowed,
            max_body_bytes=self._max_body_bytes,
            max_inflight=self._max_inflight,
        )
        config = uvicorn.Config(
            app=remote_app,
            host=ip,
            port=actual_port,
            access_log=False,
            log_level="warning",
            lifespan="off",
            timeout_graceful_shutdown=2,
        )
        server = _EmbeddedUvicornServer(config)
        task = asyncio.create_task(server.serve(sockets=[sock]), name=f"assetstudio-remote-mcp-{ip}")
        deadline = time.monotonic() + 5.0
        while not server.started and not task.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        if not server.started:
            server.should_exit = True
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task
            with contextlib.suppress(OSError):
                sock.close()
            raise RuntimeError(f"Remote MCP server failed to start on {ip}:{actual_port}")
        return _BoundListener(ip=ip, port=actual_port, kind=kind, server=server, task=task, sock=sock)

    async def sync(self, *, force_detect: bool = False) -> None:
        async with self._lock:
            cfg = load_remote_config(self._store)
            net = await asyncio.to_thread(self._detect, force_detect)
            ts_ips = list(net.get("tailscaleIps") or [])
            lan_ips = list(net.get("lanIps") or [])
            self._last_net = {"tailscaleIps": ts_ips, "lanIps": lan_ips}
            self._bind_errors = {}
            self._sync_error = None

            if not cfg["remoteEnabled"]:
                await self._stop_all_locked()
                self._reason_code = None
                return

            desired: dict[str, Literal["tailscale", "lan"]] = {}
            for raw_ip in ts_ips:
                clean = _clean_ip_literal(raw_ip)
                try:
                    if ipaddress.ip_address(clean).is_unspecified:
                        continue
                except ValueError:
                    continue
                desired[clean] = "tailscale"
            if cfg["lanEnabled"]:
                for raw_ip in lan_ips:
                    clean = _clean_ip_literal(raw_ip)
                    try:
                        if ipaddress.ip_address(clean).is_unspecified:
                            continue
                    except ValueError:
                        continue
                    if clean not in desired:
                        desired[clean] = "lan"

            if not desired:
                await self._stop_all_locked()
                self._reason_code = "NO_ELIGIBLE_ADDRESS" if cfg["lanEnabled"] else "NO_TAILSCALE_ADDRESS"
                return

            # Stop removed, kind-changed, or dead listeners first.
            for ip in list(self._bindings.keys()):
                cur = self._bindings[ip]
                if ip not in desired or cur.kind != desired[ip] or cur.task.done():
                    await self._stop_binding(self._bindings.pop(ip))

            session_mgr = await self._ensure_session_manager()

            # Start missing listeners.
            for ip, kind in desired.items():
                if ip in self._bindings:
                    continue
                try:
                    self._bindings[ip] = await self._start_binding(ip, kind, session_mgr)
                except Exception as exc:
                    self._bind_errors[ip] = str(exc)
                    _LOG.warning("Failed to bind remote MCP listener on %s: %s", ip, exc)

            if not self._bindings:
                await self._stop_session_manager()
                self._reason_code = "BIND_FAILED"
            else:
                self._reason_code = None

    def _localized_reason(self, cfg: dict[str, Any]) -> str | None:
        if not cfg["remoteEnabled"]:
            return None
        if self._bindings:
            return None
        if self._reason_code == "NO_TAILSCALE_ADDRESS":
            return tr("未检测到本机 Tailscale 地址；启动 Tailscale 或开启局域网接入后将自动监听")
        if self._reason_code == "NO_ELIGIBLE_ADDRESS":
            return tr("未检测到可用的 Tailscale 或局域网地址")
        if self._reason_code == "BIND_FAILED":
            detail = "; ".join(f"{ip}: {err}" for ip, err in self._bind_errors.items())
            return tr("远程 MCP 监听启动失败：{detail}", detail=detail) if detail else tr("远程 MCP 监听启动失败")
        return tr("远程 MCP 监听尚未启动")

    def status(self, *, main_port: int | None = None, refresh_interfaces: bool = False) -> dict[str, Any]:
        cfg = load_remote_config(self._store)
        net = self._detect(refresh_interfaces) if refresh_interfaces else self._last_net
        if not net["tailscaleIps"] and not net["lanIps"]:
            net = self._detect(False)
            self._last_net = net
        ts_ips = list(net.get("tailscaleIps") or [])
        lan_ips = list(net.get("lanIps") or [])

        # Order Tailscale bindings ahead of LAN bindings so primaryEndpoint prefers Tailscale.
        ordered = sorted(
            self._bindings.values(),
            key=lambda b: (0 if b.kind == "tailscale" else 1, b.ip, b.port),
        )
        bound_list = [
            {
                "ip": b.ip,
                "port": b.port,
                "kind": b.kind,
                "address": b.address,
                "endpoint": b.endpoint,
            }
            for b in ordered
        ]

        remote_on = cfg["remoteEnabled"]
        running = remote_on and len(bound_list) > 0
        token_val = cfg["remoteToken"] if remote_on else ""
        primary_url = bound_list[0]["endpoint"] if running else ""
        effective_port = bound_list[0]["port"] if running else int(main_port or self._main_port)
        configs = None
        if running and token_val:
            auth_hdr = {"Authorization": f"Bearer {token_val}"}
            configs = {
                "claudeCode": f'claude mcp add --transport http --header "Authorization: Bearer {token_val}" assetstudio {primary_url}',
                "cursor": {"mcpServers": {"assetstudio": {"url": primary_url, "headers": auth_hdr}}},
                "antigravity": {"mcpServers": {"assetstudio": {"serverUrl": primary_url, "headers": auth_hdr}}},
            }

        host = _clean_ip_literal(self._main_host) or "127.0.0.1"
        mport = int(main_port or self._main_port)
        main_addr = f"[{host}]:{mport}" if ":" in host else f"{host}:{mport}"

        warnings: list[str] = []
        if self._bind_errors and running:
            detail = "; ".join(f"{ip}: {err}" for ip, err in self._bind_errors.items())
            warnings.append(tr("部分地址监听启动失败：{detail}", detail=detail))
        if self._sync_error:
            warnings.append(tr("远程 MCP 地址监测异常：{detail}", detail=self._sync_error))

        return {
            "mainAddress": main_addr,
            "remoteEnabled": remote_on,
            "lanEnabled": cfg["lanEnabled"],
            "running": running,
            "boundAddresses": bound_list,
            "reason": self._localized_reason(cfg),
            "reasonCode": None if (not remote_on or running) else self._reason_code,
            **({"bindErrors": dict(self._bind_errors)} if self._bind_errors else {}),
            **({"syncError": self._sync_error} if self._sync_error else {}),
            **({"warnings": warnings} if warnings else {}),
            "port": effective_port,
            "token": token_val,
            "tailscaleIps": ts_ips,
            "lanIps": lan_ips,
            "hasTailscale": len(ts_ips) > 0,
            "primaryEndpoint": primary_url,
            "configs": configs,
        }
