"""A client the user connects over MCP reaches the workshops through their input boxes only (core_daemon/mcp_workflows.py).

The surface is decided by the MCP url: the app's own CLIs carry `run=app` and this process's key; everyone else,
including a url that only claims `run=app`, gets the `workflow` tool.
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_cli, mcp_workflows
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _rpc(client, url: str, headers: dict, body: dict) -> dict:
    resp = client.post(url, headers=headers, json=body)
    assert resp.status_code == 200, resp.text
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            return json.loads(line[6:])
    return resp.json()


def _session(client, url: str) -> dict:
    init = client.post(url, headers=HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
    assert init.status_code == 200, init.text
    sess = {**HEADERS, "Mcp-Session-Id": init.headers["mcp-session-id"]}
    client.post(url, headers=sess, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return sess


def _tool_names(client, url: str) -> list[str]:
    sess = _session(client, url)
    return [t["name"] for t in _rpc(client, url, sess, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]


def test_only_the_key_the_app_hands_out_opens_the_internal_tools(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    app = create_app(store, "tok")
    app_url = agent_cli.resolve_mcp_connection(store, 4178, scope="vfx")[0].replace("http://127.0.0.1:4178", "")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        assert _tool_names(client, "/mcp") == ["workflow"]
        # Claiming to be an app run, scoped or not, without the key changes nothing.
        assert _tool_names(client, "/mcp?run=app") == ["workflow"]
        assert _tool_names(client, "/mcp?run=app&runKey=guess&scope=vfx") == ["workflow"]
        assert sorted(_tool_names(client, app_url)) == ["assets", "studio_info", "vfx"]

        sess = _session(client, "/mcp?run=app")
        for name, args in (("vfx", {"action": "list_presets"}), ("model_3d", {"action": "task_get"})):
            out = _rpc(client, "/mcp?run=app", sess, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                       "params": {"name": name, "arguments": args}})
            assert out["result"]["isError"] is True, out
        templates = _rpc(client, "/mcp", sess, {"jsonrpc": "2.0", "id": 4, "method": "resources/templates/list"})
        assert templates["result"]["resourceTemplates"] == []
        read = _rpc(client, "/mcp", sess, {"jsonrpc": "2.0", "id": 5, "method": "resources/read",
                                           "params": {"uri": "assetstudio://guide"}})
        assert "error" in read

        # The app's agents do not see the entry (no run starting runs).
        app_sess = _session(client, app_url)
        out = _rpc(client, app_url, app_sess, {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                                               "params": {"name": "workflow", "arguments": {"action": "list"}}})
        assert out["result"]["isError"] is True


class _Runtime:
    def __init__(self):
        self.started: list[tuple[str, dict, str | None]] = []

    def start(self, domain, data, *, title=None):
        self.started.append((domain, data, title))
        return {"run_id": f"{domain}-1"}

    def summary(self, run):
        return {"status": run["status"], "currentLabel": "check", "assetId": None, "error": None, "passed": None}


class _Records:
    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.pending: list[dict] = []

    def run(self, run_id):
        return self.runs.get(run_id)

    def pending_interrupts(self, root):
        return self.pending


class _Services:
    def __init__(self):
        self.runtime, self.records = _Runtime(), _Records()


@pytest.fixture
def entry(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / "data")
    svc = _Services()
    monkeypatch.setattr(mcp_workflows, "_services", lambda _store: svc)
    turns: list[dict] = []

    def start_turn(_store, *, scope, prompt, context=None, **_):
        turns.append({"scope": scope, "prompt": prompt, "context": context})
        return {"id": "turn_1", "scope": scope, "status": "running", "assetId": None, "error": None, "reply": ""}

    monkeypatch.setattr(agent_cli, "start_workshop_turn", start_turn)
    server = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(server.call_tool("workflow", args))
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    return store, svc, turns, call


def _png(path: Path) -> Path:
    Image.new("RGB", (8, 8), "white").save(path)
    return path


def test_list_names_each_workshop_and_its_input_box(entry) -> None:
    _store, _svc, _turns, call = entry
    out = call(action="list")
    assert out["ok"], out
    rows = {row["workshop"]: row for row in out["data"]["workshops"]}
    assert set(rows) == {"model_3d", "vfx", "motion", "sfx", "ui", "scene"}
    assert "image" in rows["model_3d"]["accepts"] and "image" not in rows["vfx"]["accepts"]
    assert "workflow_pack" in rows["vfx"]["accepts"] and "workflow_pack" not in rows["motion"]["accepts"]
    assert out["data"]["workflowPacks"] == []  # signed out and offline: nothing listed, no error


def test_run_hands_the_workflow_what_the_input_box_would(entry, tmp_path: Path) -> None:
    store, svc, turns, call = entry
    svc.records.runs["vfx-1"] = {"run_id": "vfx-1", "root_run_id": "vfx-1", "domain": "vfx", "status": "running"}
    ref = _png(tmp_path / "ref.png")
    out = call(action="run", workshop="vfx", prompt="一团地面爆炸", attachments=[str(ref)],
               workflow_pack="workflow.pixel_vfx")
    assert out["ok"], out
    assert out["data"] == {"runId": "vfx-1", "workshop": "vfx", "status": "running", "step": "check",
                           "assetId": None, "error": None}
    domain, data, title = svc.runtime.started[0]
    assert domain == "vfx" and title == "一团地面爆炸"
    assert data["prompt"] == "一团地面爆炸" and data["workflowPack"] == "workflow.pixel_vfx"
    staged = Path(data["attachments"][0]["path"])
    assert staged.parent == (store.exports / "agent_attachments").resolve() and staged.read_bytes() == ref.read_bytes()
    assert set(data) == {"prompt", "attachments", "workflowPack"}
    assert not turns

    # The model workshop's picture slot and box options; nothing else gets through.
    svc.records.runs["model_3d-1"] = {"run_id": "model_3d-1", "root_run_id": "model_3d-1", "domain": "model_3d",
                                      "status": "queued"}
    out = call(action="run", workshop="model_3d", image=str(ref), options={"engines": ["godot"], "platform": "mobile"})
    assert out["ok"], out
    _domain, data, title = svc.runtime.started[1]
    assert data["imageBase64"].startswith("data:image/png;base64,") and data["engines"] == ["godot"]
    assert data["prompt"] == "" and title is None


@pytest.mark.parametrize("args, text", [
    ({"workshop": "vfx", "prompt": "x", "image": "a.png"}, "no image slot"),
    ({"workshop": "vfx", "prompt": "x", "options": {"cli": "codex"}}, "no option cli"),
    ({"workshop": "model_3d", "prompt": "x", "options": {"conceptPath": "/etc/passwd"}}, "no option conceptPath"),
    ({"workshop": "motion", "prompt": "x", "workflow_pack": "workflow.a"}, "takes no workflow pack"),
])
def test_run_refuses_what_the_input_box_does_not_have(entry, args, text) -> None:
    _store, svc, turns, call = entry
    out = call(action="run", **args)
    assert not out["ok"] and text in out["error"]["message"], out
    assert not svc.runtime.started and not turns


def test_effect_box_takes_images_only(entry, tmp_path: Path) -> None:
    _store, svc, _turns, call = entry
    clip = tmp_path / "ref.mp4"
    clip.write_bytes(b"\x00" * 16)
    out = call(action="run", workshop="vfx", prompt="x", attachments=[str(clip)])
    assert not out["ok"] and "images only" in out["error"]["message"]
    assert not svc.runtime.started


def test_workshops_without_a_text_workflow_start_their_agent_turn(entry, tmp_path: Path) -> None:
    _store, svc, turns, call = entry
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"\x00" * 16)
    out = call(action="run", workshop="motion", prompt="走路循环", attachments=[str(clip)])
    assert out["ok"], out
    assert out["data"]["runId"] == "turn_1" and out["data"]["status"] == "running"
    assert turns[0]["scope"] == "motion" and turns[0]["prompt"] == "走路循环"
    assert turns[0]["context"]["attachments"][0]["kind"] == "video"
    assert not svc.runtime.started


def test_status_reports_a_stop_for_the_person_and_keeps_workshops_apart(entry, monkeypatch) -> None:
    _store, svc, _turns, call = entry
    svc.records.runs["vfx-9"] = {"run_id": "vfx-9", "root_run_id": "vfx-9", "domain": "vfx", "status": "waiting_human"}
    svc.records.pending = [{"payload": {"title": "效果确认", "summary": "看一下第 24 帧", "data": {"secret": 1}}}]
    out = call(action="status", workshop="vfx", run_id="vfx-9")
    assert out["data"]["status"] == "waiting_for_person"
    assert out["data"]["waitingFor"] == [{"title": "效果确认", "summary": "看一下第 24 帧"}]

    wrong = call(action="status", workshop="model_3d", run_id="vfx-9")
    assert not wrong["ok"] and wrong["error"]["code"] == "HTTP_404"

    monkeypatch.setattr(agent_cli, "get_live_turn", lambda tid, store=None: {
        "id": tid, "scope": "sfx", "status": "completed", "assetId": "a1", "error": None, "reply": "做好了",
        "events": [{"text": "internal"}], "toolLogs": ["internal"]})
    done = call(action="status", workshop="sfx", run_id="turn_1")
    assert done["data"] == {"runId": "turn_1", "workshop": "sfx", "status": "completed", "assetId": "a1",
                            "error": None, "reply": "做好了"}
    assert not call(action="status", workshop="ui", run_id="turn_1")["ok"]


def test_missing_attachment_is_reported(entry, tmp_path: Path) -> None:
    _store, _svc, _turns, call = entry
    out = call(action="run", workshop="vfx", prompt="x", attachments=[str(tmp_path / "nope.png")])
    assert not out["ok"] and "nope.png" in out["error"]["message"]


def test_stage_attachment_matches_the_upload_route(tmp_path: Path) -> None:
    from core_daemon.production import stage_attachment

    store = Store(tmp_path / "data")
    src = _png(tmp_path / "参考 图.png")
    app = create_app(store, "tok")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        uploaded = client.post("/production/agent-attachments?name=" + urllib.parse.quote(src.name),
                               content=src.read_bytes(), headers={"Authorization": "Bearer tok",
                                                                  "Content-Type": "image/png"}).json()["attachment"]
    staged = stage_attachment(store, src)
    for key in ("name", "size", "mime", "kind"):
        assert staged[key] == uploaded[key]
    assert Path(staged["path"]).name.split("_", 1)[1] == Path(uploaded["path"]).name.split("_", 1)[1]
    with pytest.raises(Problem):
        stage_attachment(store, tmp_path)


def test_the_remote_listener_serves_the_entry_even_with_the_app_key(tmp_path: Path) -> None:
    import httpx
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings

    from core_daemon.remote_mcp import build_remote_mcp_app, update_remote_config

    store = Store(tmp_path / "data")
    token = update_remote_config(store, remote_enabled=True, lan_enabled=False)["remoteToken"]
    server = create_compact_mcp(store, streamable_http_path="/mcp")
    url = "/mcp?" + urllib.parse.urlencode(mcp_workflows.app_run_params())

    async def run() -> list[str]:
        mgr = StreamableHTTPSessionManager(app=server._mcp_server, security_settings=TransportSecuritySettings(
            enable_dns_rebinding_protection=False))
        remote = build_remote_mcp_app(mgr.handle_request, store, bind_kind="tailscale")
        async with mgr.run():
            transport = httpx.ASGITransport(app=remote, client=("100.100.1.2", 54321))
            async with httpx.AsyncClient(transport=transport, base_url="http://100.100.1.1:4322") as client:
                headers = {**HEADERS, "Authorization": f"Bearer {token}"}
                init = await client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
                headers["Mcp-Session-Id"] = init.headers["mcp-session-id"]
                await client.post(url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
                resp = await client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                body = next(json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: "))
                return [t["name"] for t in body["result"]["tools"]]

    assert asyncio.run(run()) == ["workflow"]
