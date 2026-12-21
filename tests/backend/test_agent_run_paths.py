"""Files named by an agent the app started (url marker run=app) must sit in a job directory or the app's own folders."""
from __future__ import annotations

import asyncio
import json
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_cli
from core_daemon.api import create_app
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.mcp_workflows import app_run_params
from core_daemon.store import Store


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _call(mcp, tool: str, **args):
    res = asyncio.run(mcp.call_tool(tool, args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def _images(store: Store, tmp_path: Path):
    outside = tmp_path / "Pictures" / "private.png"
    outside.parent.mkdir()
    Image.new("RGB", (64, 64), "white").save(outside)
    job = store.root / "agent_model_jobs" / "am_0123456789ab" / "reference.png"
    job.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), "white").save(job)
    return outside, job


def _as_app_run():
    return MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True})


def test_the_mcp_url_the_app_hands_to_its_clis_carries_the_marker(store: Store) -> None:
    url, _token = agent_cli.resolve_mcp_connection(store, 4178, scope="model_3d")
    assert "run=app" in url and "scope=model_3d" in url


def test_an_app_run_cannot_name_a_file_outside_its_folders(store: Store, tmp_path: Path) -> None:
    outside, job = _images(store, tmp_path)
    mcp = create_compact_mcp(store)
    token = _as_app_run()
    try:
        for tool, args in (
            ("model_3d", {"action": "create_asset", "params": {"reference": str(outside), "views": "off"}}),
            ("model_3d", {"action": "concept_check", "params": {"image_path": str(outside)}}),
            ("model_3d", {"action": "asset_views", "job_id": "sa_" + "0" * 20, "params": {"sheet_path": str(outside)}}),
            ("model_3d", {"action": "asset_views", "job_id": "sa_" + "0" * 20, "params": {"images": {"front": str(outside)}}}),
            ("model_3d", {"action": "concept_draft", "params": {"images": [str(outside)], "description": "x"}}),
            ("model_3d", {"action": "concept_draft", "params": {"redraw_from": str(outside)}}),
            ("model_3d", {"action": "component_views", "params": {"ref_image_path": str(outside)}}),
            ("model_3d", {"action": "reference_check", "params": {"ref_image_path": str(outside)}}),
            ("model_3d", {"action": "blender_session", "params": {"op": "init", "base_glb_path": str(outside)}}),
            ("model_3d", {"action": "component_views", "params": {"components": [{"name": "a", "sheet_path": str(outside)}]}}),
            ("vfx", {"action": "set_texture", "params": {"imagePath": str(outside)}}),
            ("sfx", {"action": "import_audio", "params": {"filePath": str(outside)}}),
            ("assets", {"action": "import_glb", "path": str(outside)}),
        ):
            out = _call(mcp, tool, **args)
            assert not out["ok"], (tool, args)
            assert "PATH_OUTSIDE_JOB_DIR" in json.dumps(out) or "job directory" in json.dumps(out), (tool, args, out)
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_an_app_run_can_use_its_own_job_directory_and_the_app_folders(store: Store, tmp_path: Path) -> None:
    _outside, job = _images(store, tmp_path)
    mcp = create_compact_mcp(store)
    token = _as_app_run()
    try:
        made = _call(mcp, "model_3d", action="create_asset", params={"reference": str(job), "views": "off"})
        assert made["ok"], made
        concept = made["data"]["conceptPath"]  # in the export folder: the agent passes tool output back in
        again = _call(mcp, "model_3d", action="concept_check", params={"image_path": concept})
        assert again["ok"], again
        # "views" as a mode word is not a file.
        assert _call(mcp, "model_3d", action="create_asset", params={"reference": str(job), "views": "auto"})["ok"]
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_the_users_own_agent_is_not_confined(store: Store, tmp_path: Path) -> None:
    outside, _job = _images(store, tmp_path)
    mcp = create_compact_mcp(store)
    made = _call(mcp, "model_3d", action="create_asset", params={"reference": str(outside), "views": "off"})
    assert made["ok"], made


def test_over_http_only_the_marked_url_is_confined(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    outside, _job = _images(store, tmp_path)
    app = create_app(store, "tok")
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    def call(client, url: str):
        init = client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
        sid = init.headers["mcp-session-id"]
        sess = {**headers, "Mcp-Session-Id": sid}
        client.post(url, headers=sess, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = client.post(url, headers=sess, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "model_3d", "arguments": {"action": "create_asset", "params": {"reference": str(outside), "views": "off"}}}})
        text = resp.text
        data = None
        for line in text.splitlines():
            if line.startswith("data: "):
                data = json.loads(line[6:])
                break
        data = data or resp.json()
        return json.loads(data["result"]["content"][0]["text"])

    app_url = "/mcp?" + urllib.parse.urlencode({**app_run_params(), "scope": "model_3d"})
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        confined = call(client, app_url)
        assert not confined["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(confined)


def test_app_run_accepts_verified_cli_brain_images_but_blocks_non_images(
    store: Store, tmp_path: Path, monkeypatch
) -> None:
    fake_brain = tmp_path / "fake_home" / ".gemini" / "antigravity-cli" / "brain"
    conv_dir = fake_brain / "conv-123"
    conv_dir.mkdir(parents=True)
    sheet = conv_dir / "turnaround_sheet.jpg"
    Image.new("RGB", (64, 64), "white").save(sheet, format="JPEG")
    spoof_png = conv_dir / "not_an_image.png"
    spoof_png.write_text("secret text", encoding="utf-8")
    sys_dir = conv_dir / ".system_generated" / "browser"
    sys_dir.mkdir(parents=True)
    sys_img = sys_dir / "shot.png"
    Image.new("RGB", (64, 64), "white").save(sys_img)

    monkeypatch.setattr(agent_cli, "_cli_image_artifact_roots", lambda: [fake_brain.resolve()])
    mcp = create_compact_mcp(store)
    token = _as_app_run()
    try:
        ok = _call(mcp, "model_3d", action="concept_check", params={"image_path": str(sheet)})
        assert ok["ok"], ok

        for bad_tool, bad_args in (
            ("model_3d", {"action": "concept_check", "params": {"image_path": str(spoof_png)}}),
            ("model_3d", {"action": "concept_check", "params": {"image_path": str(sys_img)}}),
            ("sfx", {"action": "import_audio", "params": {"filePath": str(sheet)}}),
            ("assets", {"action": "import_glb", "path": str(sheet)}),
        ):
            out = _call(mcp, bad_tool, **bad_args)
            assert not out["ok"], (bad_tool, bad_args)
            assert "PATH_OUTSIDE_JOB_DIR" in json.dumps(out), (bad_tool, bad_args, out)
    finally:
        MCP_CLIENT_INFO.reset(token)
