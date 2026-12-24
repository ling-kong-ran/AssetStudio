"""An app-started run reaches its own job directory, the asset store and the app's output folders, not another job's."""
from __future__ import annotations

import asyncio
import json
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_single_asset import _sheet

from core_daemon import agent_cli, gltf_guard, single_asset
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.mcp_workflows import app_run_params
from core_daemon.store import Problem, Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _jobs(store: Store):
    mine = store.root / "agent_model_jobs" / "am_aaaaaaaaaaaa"
    other = store.root / "agent_model_jobs" / "am_bbbbbbbbbbbb"
    for d in (mine, other):
        d.mkdir(parents=True)
        Image.new("RGB", (64, 64), "white").save(d / "ref.png")
        (d / "build.py").write_text("import bpy\n", encoding="utf-8")
        (d / "model.bin").write_bytes(b"bin!")
    return mine, other


def _as_run(workdir: Path | None):
    info = {"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True}
    if workdir is not None:
        info["workDir"] = str(workdir)
    return MCP_CLIENT_INFO.set(info)


def test_the_mcp_url_carries_the_runs_own_directory(tmp_path: Path) -> None:
    store, work = Store(tmp_path / "data"), tmp_path / "job"
    work.mkdir()
    _cmd, env, _cfg = agent_cli.build_mcp_command(store, "claude", "/bin/claude", "x", work, "http://127.0.0.1:4178/mcp?run=app&scope=model_3d", "tok")
    url = env["ASSETSTUDIO_MCP_URL"]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert query["run"] == ["app"] and query["scope"] == ["model_3d"] and query["workdir"] == [str(work.resolve())]
    # A caller that is not an app-started run gets its url untouched.
    _cmd, env, _cfg = agent_cli.build_mcp_command(store, "claude", "/bin/claude", "x", work, "http://127.0.0.1:4178/mcp", "tok")
    assert env["ASSETSTUDIO_MCP_URL"] == "http://127.0.0.1:4178/mcp"


def test_own_job_and_app_folders_are_reachable_another_job_is_not(store: Store) -> None:
    mine, other = _jobs(store)
    export = store.exports / "single_assets" / "sa_x" / "concept.png"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"png")
    token = _as_run(mine)
    try:
        assert agent_cli.confine_agent_file(store, mine / "ref.png", "f") == (mine / "ref.png").resolve()
        assert agent_cli.confine_agent_file(store, export, "f", assets=True) == export.resolve()
        for path in (other / "ref.png", mine / ".." / "am_bbbbbbbbbbbb" / "ref.png"):
            with pytest.raises(Problem) as err:
                agent_cli.confine_agent_file(store, path, "f", assets=True)
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_a_workdir_that_is_not_a_job_directory_is_ignored(store: Store, tmp_path: Path) -> None:
    mine, other = _jobs(store)
    token = _as_run(tmp_path)  # not under any agent folder: falls back to the known job directories, never widens
    try:
        assert agent_cli.current_work_roots(store) == agent_cli.agent_work_roots(store)
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_script_path_of_a_run_cannot_name_another_jobs_script(store: Store, tmp_path: Path) -> None:
    mine, other = _jobs(store)
    Image.new("RGB", (64, 64), "white").save(tmp_path / "ref.png")
    key = single_asset.create(store, {"reference": str(tmp_path / "ref.png")})["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    token = _as_run(mine)
    try:
        with pytest.raises(Problem) as err:
            single_asset.run(store, "asset_preview", key, {"script_path": str(other / "build.py"), "inventory": {"A": "box"}})
        assert err.value.code == "PATH_OUTSIDE_JOB_DIR"

        seen: list[str] = []

        def build(code, controls, title):
            seen.append(code)
            raise RuntimeError("stop after the script was read")

        with pytest.raises(RuntimeError):
            single_asset.run(store, "asset_preview", key, {"script_path": str(mine / "build.py"), "inventory": {"A": "box"}}, build)
        assert seen
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_a_gltf_cannot_point_into_another_job(store: Store) -> None:
    mine, other = _jobs(store)
    doc = lambda uri: {"asset": {"version": "2.0"}, "images": [{"uri": uri}], "buffers": [{"uri": "model.bin", "byteLength": 4}]}  # noqa: E731
    token = _as_run(mine)
    try:
        for uri in ("ref.png", "./ref.png"):
            (mine / "m.gltf").write_text(json.dumps(doc(uri)), encoding="utf-8")
            gltf_guard.check_model_uris(store, mine / "m.gltf", "f")
        for uri in ("../am_bbbbbbbbbbbb/ref.png", str(other / "ref.png"), (other / "ref.png").as_uri()):
            (mine / "m.gltf").write_text(json.dumps(doc(uri)), encoding="utf-8")
            with pytest.raises(Problem) as err:
                gltf_guard.check_model_uris(store, mine / "m.gltf", "f")
            assert err.value.code == "PATH_OUTSIDE_JOB_DIR"
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_over_http_the_workdir_in_the_url_decides(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mine, other = _jobs(store)
    app = create_app(store, "tok")
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    def call(client, url: str, reference: Path):
        init = client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
        sess = {**headers, "Mcp-Session-Id": init.headers["mcp-session-id"]}
        client.post(url, headers=sess, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = client.post(url, headers=sess, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "model_3d", "arguments": {"action": "create_asset", "params": {"reference": str(reference)}}}})
        data = None
        for line in resp.text.splitlines():
            if line.startswith("data: "):
                data = json.loads(line[6:])
                break
        return json.loads((data or resp.json())["result"]["content"][0]["text"])

    marked = "/mcp?" + urllib.parse.urlencode({**app_run_params(), "scope": "model_3d"})
    url = marked + "&workdir=" + urllib.parse.quote(str(mine), safe="")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        assert call(client, url, mine / "ref.png")["ok"]
        refused = call(client, url, other / "ref.png")
        assert not refused["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(refused)
        # Without a workdir (the earlier behaviour of a marked run) every job directory is still known.
        assert call(client, marked, other / "ref.png")["ok"]
