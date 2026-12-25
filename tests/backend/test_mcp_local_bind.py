"""The daemon listens on this computer only; the MCP listener for other computers is a separate one the user switches on."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from limits_fixture import changed
from mcp.server.transport_security import TransportSecuritySettings

from core_daemon.__main__ import _warn_if_non_loopback
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.remote_mcp import RemoteMcpManager, _Sessions, build_remote_mcp_app, load_remote_config, remote_config_path, update_remote_config
from core_daemon.store import Store, read_token

OFF = {"remoteEnabled": False, "lanEnabled": False, "running": False, "boundAddresses": [], "token": "", "configs": None}
INITIALIZE = {"json": {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest-local-bind", "version": "1.0"}}}}


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _mcp(client: httpx.AsyncClient, token: str = "", url: str = "/mcp", body: dict = INITIALIZE, **headers) -> int:
    """The status an MCP request gets."""
    base = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    return (await client.post(url, headers={**base, **(_bearer(token) if token else {}), **headers}, **body)).status_code


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _nothing_listens(ip: str, port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection((ip, port), timeout=0.5):
        return False
    return True


def test_default_start_binds_only_loopback_socket(tmp_path: Path):
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("ASSET_STUDIO_HOST", "ASSET_STUDIO_CLOUD_MODE")}
    env["ASSET_STUDIO_DATA_DIR"] = str(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-m", "core_daemon", "serve", "--port", str(port), "--data-dir", str(tmp_path)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5.0, trust_env=False) as client:
            deadline = time.monotonic() + 60.0
            while True:
                assert proc.poll() is None, f"Daemon exited early ({proc.returncode}): {proc.stderr.read()}"
                assert time.monotonic() < deadline, "Daemon did not become healthy in time"
                with contextlib.suppress(httpx.HTTPError):
                    if client.get("/health").status_code == 200:
                        break
                time.sleep(0.15)

            assert _nothing_listens("127.0.0.2", port)
            if sys.platform.startswith("linux"):
                sockets = subprocess.check_output(["ss", "-ltnp"], text=True, encoding="utf-8", errors="replace")
                assert re.findall(rf"^LISTEN +\d+ +\d+ +(\S+).*pid={proc.pid}\b", sockets, re.M) == [f"127.0.0.1:{port}"]
            remote = client.get("/mcp/info", headers=_bearer(read_token(tmp_path))).json()["remote"]
            assert remote["mainAddress"] == f"127.0.0.1:{port}"
            assert {key: remote[key] for key in OFF} == OFF
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_remote_access_is_off_until_it_is_switched_on(tmp_path: Path):
    fresh, legacy = Store(tmp_path / "fresh"), Store(tmp_path / "legacy")
    # The switches of an older version do not count as consent to this one.
    remote_config_path(legacy).write_text(
        json.dumps({"enabled": True, "allowLan": True, "remoteToken": "as_mcp_oldlegacy0123456789abcdef"}), encoding="utf-8")
    for store in (fresh, legacy):
        app = create_app(store, "local-tok-1234567890", bind_host="127.0.0.1", bind_port=4399,
                         interface_detector=lambda _force=False: {"tailscaleIps": ["100.64.0.5"], "lanIps": ["192.168.1.5"]})
        with TestClient(app, base_url="http://127.0.0.1:4399", headers=_bearer("local-tok-1234567890")) as client:
            remote = client.get("/mcp/info").json()["remote"]
        assert {key: remote[key] for key in OFF} == OFF, store.root.name

    assert load_remote_config(fresh) == {"remoteEnabled": False, "lanEnabled": False, "remoteToken": ""}
    assert not remote_config_path(fresh).exists()  # reading makes neither the file nor a token
    updated = update_remote_config(fresh, remote_enabled=True)
    assert updated["remoteEnabled"] is True and updated["lanEnabled"] is False
    assert updated["remoteToken"].startswith("as_mcp_") and len(updated["remoteToken"]) >= 24


def test_remote_app_serves_mcp_only_enforces_header_token_source_origin_and_limits(tmp_path: Path):
    store = Store(tmp_path)
    token = update_remote_config(store, remote_enabled=True, lan_enabled=False)["remoteToken"]
    compact = create_compact_mcp(store, streamable_http_path="/mcp")

    async def run():
        manager = _Sessions(
            app=compact._mcp_server, max_request_body_size=4096,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False))
        app = build_remote_mcp_app(manager.handle_request, store, bind_kind="tailscale", max_body_bytes=4096)

        def caller(ip: str) -> httpx.AsyncClient:
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(ip, 54321)), base_url="http://100.100.1.1:4322")

        async with manager.run():
            async with caller("100.100.1.2") as client:
                assert await _mcp(client, token) == 200
                assert await _mcp(client) == 401
                assert await _mcp(client, url=f"/mcp?token={token}") == 401  # the token is only read from the header
                for path in ("/health", "/assets", "/production/commercial/account/me", "/mcp/info"):
                    assert (await client.get(path, headers=_bearer(token))).status_code == 404, path
                assert (await client.get("/health")).status_code == 404
                assert await _mcp(client, token, Origin="https://evil.example.com") == 403
                assert await _mcp(client, token, body={"content": b"{" + b" " * 5000 + b"}"}) == 413
                with changed(tmp_path, together__remote=2):
                    assert [await _mcp(client, token) for _ in range(2)] == [200, 503]  # two sessions at a time
                assert await _mcp(client, token) == 200, "what the settings allow counts for the next one"
            # A listener on the Tailscale address still turns away callers from other networks.
            for ip in ("192.168.1.40", "8.8.8.8", "127.0.0.1"):
                async with caller(ip) as client:
                    assert await _mcp(client, token) == 403, ip

    asyncio.run(run())


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no 127.0.0.2 to 127.0.0.5 to listen on")
def test_the_remote_listener_follows_the_switches_and_the_addresses(tmp_path: Path):
    store = Store(tmp_path)
    port = _free_port()
    network: dict = {"tailscaleIps": ["127.0.0.2"], "lanIps": ["127.0.0.3"]}

    def detect(_force: bool = False) -> dict[str, list[str]]:
        if "fails" in network:
            raise OSError(network["fails"])
        return {key: list(network[key]) for key in ("tailscaleIps", "lanIps")}

    async def run():
        manager = RemoteMcpManager(
            store, create_compact_mcp(store, streamable_http_path="/mcp"), main_host="127.0.0.1", main_port=port,
            recheck_interval=0.1, interface_detector=detect,
            allowed_sources_for_kind=lambda _kind: frozenset({"local", "tailscale", "lan"}))  # the test itself calls from 127.0.0.1

        async def synced(**settings) -> dict:
            if settings:
                update_remote_config(store, **settings)
            await manager.sync(force_detect=True)
            return manager.status()

        async def rechecked(done) -> dict:
            """The status once the periodic check, with nobody asking, has made `done` true."""
            deadline = time.monotonic() + 3.0
            while not done(manager.status()) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            return manager.status()

        def addresses(status: dict) -> list[str]:
            return sorted(b["address"] for b in status["boundAddresses"])

        await manager.start()
        try:
            status = manager.status()
            assert status["running"] is False and addresses(status) == []

            # The same port as the main listener, on the Tailscale address only.
            status = await synced(remote_enabled=True, lan_enabled=False)
            assert status["running"] is True and addresses(status) == [f"127.0.0.2:{port}"]
            assert status["primaryEndpoint"] == f"http://127.0.0.2:{port}/mcp"
            async with httpx.AsyncClient(trust_env=False, base_url=f"http://127.0.0.2:{port}") as client:
                assert await _mcp(client, status["token"]) == 200
                assert await _mcp(client) == 401
                assert (await client.get("/health")).status_code == 404
            assert addresses(await synced(lan_enabled=True)) == [f"127.0.0.2:{port}", f"127.0.0.3:{port}"]

            update_remote_config(store, lan_enabled=False)
            network["tailscaleIps"] = ["127.0.0.4"]
            moved = [f"127.0.0.4:{port}"]
            assert addresses(await rechecked(lambda status: addresses(status) == moved)) == moved
            assert _nothing_listens("127.0.0.2", port)

            # A check that fails, or an address that cannot be listened on, is reported and the rest goes on.
            network["fails"] = "interface scan failed"
            status = await rechecked(lambda status: "syncError" in status)
            assert "interface scan failed" in status["syncError"] and "interface scan failed" in "".join(status["warnings"])
            assert addresses(status) == moved
            del network["fails"]
            network["tailscaleIps"] = ["127.0.0.4", "203.0.113.9"]
            status = await synced()
            assert addresses(status) == moved and set(status["bindErrors"]) == {"203.0.113.9"}
            assert "203.0.113.9" in "".join(status["warnings"])

            # A busy port gives way to the next free one, and the status says which.
            with socket.socket() as busy:
                busy.bind(("127.0.0.5", port))
                busy.listen(1)
                network["tailscaleIps"] = ["127.0.0.5"]
                status = await synced()
                bound, = status["boundAddresses"]
                assert status["running"] is True and bound["ip"] == "127.0.0.5" and bound["port"] != port

            network.update(tailscaleIps=[], lanIps=[])
            status = await synced()
            assert status["remoteEnabled"] is True and status["running"] is False and addresses(status) == []
            assert status["reasonCode"] == "NO_TAILSCALE_ADDRESS" and status["reason"]

            network["tailscaleIps"] = ["127.0.0.2"]
            assert (await synced())["running"] is True
            status = await synced(remote_enabled=False)
            assert status["remoteEnabled"] is False and status["running"] is False and addresses(status) == []
            assert _nothing_listens("127.0.0.2", port)
        finally:
            await manager.stop()

    asyncio.run(run())


def test_an_explicit_host_for_other_computers_warns_and_needs_the_local_token(tmp_path: Path, caplog):
    with caplog.at_level(logging.WARNING, logger="core_daemon"):
        _warn_if_non_loopback("127.0.0.1", 4178)
        assert caplog.records == []
        _warn_if_non_loopback("0.0.0.0", 4178)
        assert ["0.0.0.0:4178" in r.getMessage() for r in caplog.records] == [True]

    token = "local-explicit-override-token-012345"
    app = create_app(Store(tmp_path), token, bind_host="0.0.0.0", bind_port=4397,
                     interface_detector=lambda _force=False: {"tailscaleIps": [], "lanIps": []})

    async def run():
        transport = httpx.ASGITransport(app=app, client=("192.168.1.99", 51234))
        async with app.router.lifespan_context(app), httpx.AsyncClient(transport=transport, base_url="http://192.168.1.10:4397") as client:
            assert [await _mcp(client), await _mcp(client, "wrong-token"), await _mcp(client, token)] == [401, 401, 200]
            for path in ("/health", "/assets"):
                assert (await client.get(path)).status_code == 401, path
            assert (await client.get("/health", headers=_bearer(token))).status_code == 200

    asyncio.run(run())
