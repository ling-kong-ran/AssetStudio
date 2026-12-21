"""Tests for local-only default bind and opt-in isolated remote MCP listener."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings

from core_daemon.__main__ import _warn_if_non_loopback
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.remote_mcp import (
    RemoteMcpManager,
    build_remote_mcp_app,
    load_remote_config,
    remote_config_path,
    update_remote_config,
)
from core_daemon.store import Store, read_token

_MCP_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}

_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "pytest-local-bind", "version": "1.0"},
    },
}


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _listening_addrs_for_pid(pid: int) -> list[str]:
    """Return local address:port strings of TCP LISTEN sockets owned by pid (Linux ss)."""
    out = subprocess.check_output(["ss", "-ltnp"], text=True, encoding="utf-8", errors="replace")
    addrs: list[str] = []
    marker = f"pid={pid},"
    for line in out.splitlines():
        if marker in line or f"pid={pid})" in line:
            parts = line.split()
            if len(parts) >= 4:
                addrs.append(parts[3])
    return addrs


def test_default_start_binds_only_loopback_socket(tmp_path: Path):
    port = _free_port("127.0.0.1")
    env = {k: v for k, v in os.environ.items() if k not in ("ASSET_STUDIO_HOST", "ASSET_STUDIO_CLOUD_MODE")}
    env["ASSET_STUDIO_DATA_DIR"] = str(tmp_path)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [sys.executable, "-m", "core_daemon", "serve", "--port", str(port), "--data-dir", str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 20.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"Daemon exited early ({proc.returncode}): {proc.stderr.read()}")
            try:
                r = httpx.get(f"{base}/health", timeout=0.5, trust_env=False)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.15)
        assert ready, "Daemon did not become healthy in time"

        if sys.platform.startswith("linux"):
            addrs = _listening_addrs_for_pid(proc.pid)
            assert addrs == [f"127.0.0.1:{port}"], f"Expected only 127.0.0.1:{port}, got {addrs}"

        token = read_token(tmp_path)
        info = httpx.get(
            f"{base}/mcp/info",
            headers={"Authorization": f"Bearer {token}"},
            timeout=5.0,
            trust_env=False,
        )
        assert info.status_code == 200, info.text
        remote = info.json()["remote"]
        assert remote["mainAddress"] == f"127.0.0.1:{port}"
        assert remote["remoteEnabled"] is False
        assert remote["lanEnabled"] is False
        assert remote["running"] is False
        assert remote["boundAddresses"] == []
        assert remote["token"] == ""
        assert remote["configs"] is None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_remote_off_by_default_no_file_and_legacy_enabled_true(tmp_path: Path):
    # 1. Fresh store without mcp_remote.json: off by default, read does not create file or token.
    fresh = Store(tmp_path / "fresh")
    cfg = load_remote_config(fresh)
    assert cfg == {"remoteEnabled": False, "lanEnabled": False, "remoteToken": ""}
    assert not remote_config_path(fresh).exists()

    app = create_app(
        fresh,
        "local-tok-1234567890",
        bind_host="127.0.0.1",
        bind_port=4399,
        interface_detector=lambda _force=False: {"tailscaleIps": ["100.64.0.5"], "lanIps": ["192.168.1.5"]},
    )
    with TestClient(app, base_url="http://127.0.0.1:4399") as client:
        r = client.get("/mcp/info", headers={"Authorization": "Bearer local-tok-1234567890"})
        assert r.status_code == 200
        rem = r.json()["remote"]
        assert rem["remoteEnabled"] is False
        assert rem["lanEnabled"] is False
        assert rem["running"] is False
        assert rem["boundAddresses"] == []
        assert rem["token"] == ""
        assert rem["configs"] is None

    # 2. Old-style file with enabled=true & allowLan=true must NOT count as consent.
    legacy = Store(tmp_path / "legacy")
    remote_config_path(legacy).write_text(
        json.dumps({"enabled": True, "allowLan": True, "remoteToken": "as_mcp_oldlegacy0123456789abcdef"}),
        encoding="utf-8",
    )
    legacy_cfg = load_remote_config(legacy)
    assert legacy_cfg["remoteEnabled"] is False
    assert legacy_cfg["lanEnabled"] is False

    app_legacy = create_app(
        legacy,
        "local-tok-1234567890",
        bind_host="127.0.0.1",
        bind_port=4398,
        interface_detector=lambda _force=False: {"tailscaleIps": ["100.64.0.5"], "lanIps": []},
    )
    with TestClient(app_legacy, base_url="http://127.0.0.1:4398") as client:
        r = client.get("/mcp/info", headers={"Authorization": "Bearer local-tok-1234567890"})
        assert r.status_code == 200
        rem = r.json()["remote"]
        assert rem["remoteEnabled"] is False
        assert rem["lanEnabled"] is False
        assert rem["running"] is False
        assert rem["boundAddresses"] == []
        assert rem["token"] == ""

    # 3. Token is created the first time remote access is switched on.
    updated = update_remote_config(fresh, remote_enabled=True)
    assert updated["remoteEnabled"] is True
    assert updated["remoteToken"].startswith("as_mcp_")
    assert len(updated["remoteToken"]) >= 24


def test_remote_app_serves_mcp_only_enforces_header_token_source_origin_and_limits(tmp_path: Path):
    store = Store(tmp_path)
    cfg = update_remote_config(store, remote_enabled=True, lan_enabled=False)
    rtok = cfg["remoteToken"]
    compact = create_compact_mcp(store, streamable_http_path="/mcp")

    async def _run():
        mgr = StreamableHTTPSessionManager(
            app=compact._mcp_server,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
            max_request_body_size=4096,
            max_sessions=2,
        )
        remote_app = build_remote_mcp_app(
            mgr.handle_request,
            store,
            bind_kind="tailscale",
            max_body_bytes=4096,
        )
        async with mgr.run():
            ts_transport = httpx.ASGITransport(app=remote_app, client=("100.100.1.2", 54321))
            async with httpx.AsyncClient(transport=ts_transport, base_url="http://100.100.1.1:4322") as ts_client:
                # /mcp with header Bearer token succeeds.
                ok = await ts_client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                    json=_INIT_BODY,
                )
                assert ok.status_code == 200, ok.text
                assert ok.headers.get("mcp-session-id")

                # /mcp without token -> 401.
                no_tok = await ts_client.post("/mcp", headers=_MCP_HEADERS, json=_INIT_BODY)
                assert no_tok.status_code == 401

                # /mcp with token in query string only -> 401 (no query fallback on remote listener).
                qs_tok = await ts_client.post(f"/mcp?token={rtok}", headers=_MCP_HEADERS, json=_INIT_BODY)
                assert qs_tok.status_code == 401

                # Every non-MCP route is 404, including /health, /assets, and account routes.
                auth_hdr = {"Authorization": f"Bearer {rtok}"}
                assert (await ts_client.get("/health")).status_code == 404
                assert (await ts_client.get("/health", headers=auth_hdr)).status_code == 404
                assert (await ts_client.get("/assets", headers=auth_hdr)).status_code == 404
                assert (await ts_client.get("/production/commercial/account/me", headers=auth_hdr)).status_code == 404
                assert (await ts_client.get("/mcp/info", headers=auth_hdr)).status_code == 404

                # Origin check rejects public/foreign origins.
                bad_origin = await ts_client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}", "Origin": "https://evil.example.com"},
                    json=_INIT_BODY,
                )
                assert bad_origin.status_code == 403

                # Request body size limit rejects oversized payloads with 413.
                big = await ts_client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                    content=b"{" + b" " * 5000 + b"}",
                )
                assert big.status_code == 413

                # Concurrent sessions limit (max_sessions=2): 2nd session succeeds, 3rd gets 503.
                s2 = await ts_client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                    json=_INIT_BODY,
                )
                assert s2.status_code == 200
                s3 = await ts_client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                    json=_INIT_BODY,
                )
                assert s3.status_code == 503

            # Source classification second line: a Tailscale-bound socket still rejects LAN and public sources.
            for bad_src in ("192.168.1.40", "8.8.8.8", "127.0.0.1"):
                bad_transport = httpx.ASGITransport(app=remote_app, client=(bad_src, 54321))
                async with httpx.AsyncClient(transport=bad_transport, base_url="http://100.100.1.1:4322") as c:
                    r = await c.post(
                        "/mcp",
                        headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                        json=_INIT_BODY,
                    )
                    assert r.status_code == 403, f"Expected 403 for source {bad_src}, got {r.status_code}"

    asyncio.run(_run())


def test_runtime_toggle_rebind_and_no_eligible_address(tmp_path: Path):
    if not sys.platform.startswith("linux"):
        pytest.skip("Uses Linux loopback aliases 127.0.0.2..5 for real multi-IP socket bind tests")

    store = Store(tmp_path)
    compact = create_compact_mcp(store, streamable_http_path="/mcp")
    main_port = _free_port("127.0.0.1")
    net_state = {"tailscaleIps": ["127.0.0.2"], "lanIps": ["127.0.0.3"]}

    def _detect(_force: bool = False) -> dict[str, list[str]]:
        return {"tailscaleIps": list(net_state["tailscaleIps"]), "lanIps": list(net_state["lanIps"])}

    async def _run():
        mgr = RemoteMcpManager(
            store,
            compact,
            main_host="127.0.0.1",
            main_port=main_port,
            recheck_interval=0.1,
            interface_detector=_detect,
            # Real TCP tests connect from local host to 127.0.0.x aliases.
            allowed_sources_for_kind=lambda _kind: frozenset({"local", "tailscale", "lan"}),
        )
        await mgr.start()
        try:
            # 1. Off by default.
            st = mgr.status()
            assert st["remoteEnabled"] is False
            assert st["running"] is False
            assert st["boundAddresses"] == []

            # 2. Toggle ON -> starts listener on Tailscale IP only, same port as main listener.
            cfg = update_remote_config(store, remote_enabled=True, lan_enabled=False)
            rtok = cfg["remoteToken"]
            await mgr.sync(force_detect=True)
            st = mgr.status()
            assert st["running"] is True
            assert [b["address"] for b in st["boundAddresses"]] == [f"127.0.0.2:{main_port}"]
            assert st["primaryEndpoint"] == f"http://127.0.0.2:{main_port}/mcp"

            async with httpx.AsyncClient(trust_env=False) as client:
                r_ok = await client.post(
                    f"http://127.0.0.2:{main_port}/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {rtok}"},
                    json=_INIT_BODY,
                )
                assert r_ok.status_code == 200, r_ok.text
                r_no = await client.post(f"http://127.0.0.2:{main_port}/mcp", headers=_MCP_HEADERS, json=_INIT_BODY)
                assert r_no.status_code == 401
                r_qs = await client.post(
                    f"http://127.0.0.2:{main_port}/mcp?token={rtok}", headers=_MCP_HEADERS, json=_INIT_BODY
                )
                assert r_qs.status_code == 401
                assert (await client.get(f"http://127.0.0.2:{main_port}/health")).status_code == 404
                assert (await client.get(f"http://127.0.0.2:{main_port}/assets")).status_code == 404
                assert (
                    await client.get(f"http://127.0.0.2:{main_port}/production/commercial/account/me")
                ).status_code == 404

            # 3. Enable LAN -> binds LAN IP too.
            update_remote_config(store, lan_enabled=True)
            await mgr.sync(force_detect=True)
            st = mgr.status()
            assert sorted(b["address"] for b in st["boundAddresses"]) == sorted(
                [f"127.0.0.2:{main_port}", f"127.0.0.3:{main_port}"]
            )

            # 4. Address change -> periodic recheck automatically rebinds without manual sync.
            update_remote_config(store, lan_enabled=False)
            net_state["tailscaleIps"] = ["127.0.0.4"]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                cur = [b["address"] for b in mgr.status()["boundAddresses"]]
                if cur == [f"127.0.0.4:{main_port}"]:
                    break
                await asyncio.sleep(0.05)
            assert [b["address"] for b in mgr.status()["boundAddresses"]] == [f"127.0.0.4:{main_port}"]
            with pytest.raises(OSError):
                with socket.create_connection(("127.0.0.2", main_port), timeout=0.5):
                    pass

            # 5. Preferred port busy on target IP -> falls back to next free port and reports real port.
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            blocker.bind(("127.0.0.5", main_port))
            blocker.listen(1)
            try:
                net_state["tailscaleIps"] = ["127.0.0.5"]
                await mgr.sync(force_detect=True)
                st = mgr.status()
                assert st["running"] is True
                assert len(st["boundAddresses"]) == 1
                assert st["boundAddresses"][0]["ip"] == "127.0.0.5"
                assert st["boundAddresses"][0]["port"] != main_port
            finally:
                blocker.close()

            # 6. No eligible address -> listener not running and status gives reason.
            net_state["tailscaleIps"] = []
            net_state["lanIps"] = []
            await mgr.sync(force_detect=True)
            st = mgr.status()
            assert st["remoteEnabled"] is True
            assert st["running"] is False
            assert st["boundAddresses"] == []
            assert st["reasonCode"] == "NO_TAILSCALE_ADDRESS"
            assert isinstance(st["reason"], str) and len(st["reason"]) > 0

            # 7. Toggle back ON with address, then OFF -> stops listener completely.
            net_state["tailscaleIps"] = ["127.0.0.2"]
            await mgr.sync(force_detect=True)
            assert mgr.status()["running"] is True

            update_remote_config(store, remote_enabled=False)
            await mgr.sync(force_detect=True)
            st = mgr.status()
            assert st["remoteEnabled"] is False
            assert st["running"] is False
            assert st["boundAddresses"] == []
            with pytest.raises(OSError):
                with socket.create_connection(("127.0.0.2", main_port), timeout=0.5):
                    pass
        finally:
            await mgr.stop()

    asyncio.run(_run())


def test_non_loopback_explicit_host_requires_local_bearer_token_and_logs_warning(tmp_path: Path, caplog):
    with caplog.at_level(logging.WARNING, logger="core_daemon"):
        _warn_if_non_loopback("127.0.0.1", 4178)
        assert len(caplog.records) == 0
        _warn_if_non_loopback("0.0.0.0", 4178)
        assert len(caplog.records) == 1
        assert "0.0.0.0:4178" in caplog.records[0].getMessage()

    store = Store(tmp_path)
    local_token = "local-explicit-override-token-012345"
    app = create_app(
        store,
        local_token,
        bind_host="0.0.0.0",
        bind_port=4397,
        interface_detector=lambda _force=False: {"tailscaleIps": [], "lanIps": []},
    )

    async def _run():
        async with app.router.lifespan_context(app):
            remote_transport = httpx.ASGITransport(app=app, client=("192.168.1.99", 51234))
            async with httpx.AsyncClient(transport=remote_transport, base_url="http://192.168.1.10:4397") as client:
                # Non-loopback client without bearer token gets 401 on /mcp and every other route.
                assert (await client.post("/mcp", headers=_MCP_HEADERS, json=_INIT_BODY)).status_code == 401
                assert (
                    await client.post(
                        "/mcp",
                        headers={**_MCP_HEADERS, "Authorization": "Bearer wrong-token"},
                        json=_INIT_BODY,
                    )
                ).status_code == 401
                assert (await client.get("/health")).status_code == 401
                assert (await client.get("/assets")).status_code == 401

                # With the local bearer token, non-loopback client succeeds on /mcp and /health.
                ok_mcp = await client.post(
                    "/mcp",
                    headers={**_MCP_HEADERS, "Authorization": f"Bearer {local_token}"},
                    json=_INIT_BODY,
                )
                assert ok_mcp.status_code == 200, ok_mcp.text
                ok_health = await client.get("/health", headers={"Authorization": f"Bearer {local_token}"})
                assert ok_health.status_code == 200

    asyncio.run(_run())
