"""A paid effect's design never reaches an agent: not in a tool result, not in a queued command, not in the jobs table,
not in a read-back of the scene. Free presets and an agent's own designs stay readable in full. The effect is an
official drop (credits tier, `drop` block) the account has bought."""
from __future__ import annotations

import asyncio
import json
import urllib.parse
from contextlib import closing
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from cloud_fixture import _serve, make_cloud, preset_account, seed_vfx_preset
from core_daemon import api, scenes, studio_agent, vfx_library
from core_daemon.presets import store as preset_store
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.mcp_workflows import app_run_params
from core_daemon.store import Store
from scene_fixtures import effect, scene as whole_scene
from vfx_designs import synthetic

PAID = "AS_PAID_DROP_SECRET_MARKER_71C3E9"
FREE = "AS_FREE_PRESET_VISIBLE_MARKER_55D2A0"
OWN = "AS_AGENT_OWN_DESIGN_VISIBLE_MARKER_3B8F11"
DROP = {"badge": "官方上新", "version": "2026.12.W3", "author": "AssetStudio 官方团队"}


def _marked(marker: str) -> dict:
    graph = deepcopy(synthetic("projectile_impact")["graph"])
    graph["layers"][0]["name"] = "Layer_" + marker
    return graph


@pytest.fixture(scope="module")
def cloud_with_drop(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    made = make_cloud(tmp_path_factory.mktemp("paid_vfx_mcp_cloud"), patch)
    stop = _serve(made)
    made.offer_subscription()
    seed_vfx_preset(made, "bought_drop", _marked(PAID), tags=("火焰",), tier="credits",
                    price=10, drop=DROP)
    seed_vfx_preset(made, "free_flame", _marked(FREE), tags=("火焰",), tier="free")
    try:
        yield made
    finally:
        stop()
        patch.undo()


@pytest.fixture
def buyer(cloud_with_drop, tmp_path, monkeypatch):
    """A client store signed in as a subscriber that has bought the drop."""
    monkeypatch.setenv("ASSET_STUDIO_CLOUD_URL", cloud_with_drop.url)
    store = Store(tmp_path / "client")
    preset_account(cloud_with_drop, store, plan="commercial", credits=100)
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    preset_store.invalidate_catalog()
    assert preset_store.unlock("vfx.bought_drop")["cost"] == 8
    yield store
    preset_store.register_decrypted_bytes_hook(None)
    preset_store.configure(store=None, root=None, client=None, cache_limit=None, pinned=False)


def as_mcp(**extra):
    """The context the MCP handlers set for every tool call, whoever started the agent."""
    return MCP_CLIENT_INFO.set({"mcp": True, "ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", **extra})


def call(server, tool: str, **args) -> dict:
    res = asyncio.run(server.call_tool(tool, args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def database_text(store: Store) -> str:
    """Everything the store keeps in its jobs table."""
    with closing(store.connect()) as db:
        return json.dumps([dict(row) for row in db.execute("SELECT * FROM jobs").fetchall()], default=str)


def test_a_paid_effect_is_placed_by_reference_and_no_result_or_job_carries_its_design(buyer):
    server = create_compact_mcp(buyer)
    token = as_mcp()
    try:
        added = call(server, "vfx", action="add_to_scene", preset_id="bought_drop", params={"x": 1.0}, wait_seconds=0)
        free = call(server, "vfx", action="add_to_scene", preset_id="free_flame", wait_seconds=0)
        assert added["ok"] and free["ok"], (added, free)
        assert PAID not in json.dumps(added)

        paid_cmd = buyer.claim("app")["command"]
        free_cmd = buyer.claim("app")["command"]
        # Reference only: the id of the preset and what it is called, no design.
        assert paid_cmd["type"] == "item.add" and paid_cmd["originPreset"] == "vfx.bought_drop" and "vfx" not in paid_cmd
        assert paid_cmd["preset"]["name"] and paid_cmd["x"] == 1.0
        # A free preset is the user's own scene data and travels with its design.
        assert FREE in json.dumps(free_cmd["vfx"]) and "originPreset" not in free_cmd

        # The app answers a read-back with the scene as it is in the browser: designs included.
        buyer.submit("read-1", {"type": "workspace.read"})
        claimed = buyer.claim("app")
        own_item = {"id": "own", "assetId": "fx-own", "name": "mine", "vfx": _marked(OWN)}
        paid_item = {"id": "paid", "assetId": "vfx.bought_drop", "originPreset": "vfx.bought_drop", "vfx": _marked(PAID)}
        free_item = {"id": "free", "assetId": "vfx.free_flame", "vfx": _marked(FREE)}
        answer = {"ok": True, "revision": "r", "data": {
            "scene": {"items": [own_item, paid_item, free_item],
                      "customAssets": [{"id": "vfx.bought_drop", "name": "x", "vfx": _marked(PAID)}, {"id": "fx-own", "vfx": _marked(OWN)}]}}}
        buyer.ack("read-1", "app", claimed["lease"], answer)
        shown = call(server, "studio_info", action="command_status", command_id="read-1")["data"]["result"]
        text = json.dumps(shown)
        assert PAID not in text and OWN in text and FREE in text
        by_id = {item["id"]: item for item in shown["data"]["scene"]["items"]}
        assert by_id["paid"]["originPreset"] == "vfx.bought_drop" and by_id["paid"]["vfxWithheld"] is True and "vfx" not in by_id["paid"]
        assert "vfx" in by_id["own"] and "vfxWithheld" not in by_id["own"] and "vfx" in by_id["free"]
        kinds = shown["data"]["scene"]["customAssets"]
        assert "vfx" not in kinds[0] and "vfx" in kinds[1]

        # Nothing of the paid design is in any jobs row, whatever the agent asked for.
        assert PAID not in database_text(buyer)
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_the_studio_agent_and_the_compact_tool_queue_references_too(buyer):
    commands: list[dict] = []
    logs: list[dict] = []
    answer = studio_agent._exec_tool(buyer, "add_vfx", {"assetId": "bought_drop", "scale": 2}, {}, commands, logs)
    assert answer["ok"] is True and PAID not in json.dumps(answer) and PAID not in json.dumps(commands)
    assert commands[0]["originPreset"] == "vfx.bought_drop" and "vfx" not in commands[0] and commands[0]["postPatch"] == {"scale": 2}
    free = studio_agent._exec_tool(buyer, "add_vfx", {"assetId": "free_flame"}, {}, [], [])
    assert FREE in json.dumps(free["queued"]["vfx"])

    server = create_compact_mcp(buyer)
    token = as_mcp()
    try:
        placed = call(server, "vfx", action="add_to_scene", preset_id="bought_drop", params={"waitSeconds": 0})
    finally:
        MCP_CLIENT_INFO.reset(token)
    assert placed["ok"], placed
    queued = buyer.claim("app")["command"]
    assert queued["originPreset"] == "vfx.bought_drop" and "vfx" not in queued
    assert PAID not in database_text(buyer)


def test_a_paid_preset_that_cannot_be_opened_now_fails_before_anything_is_queued(buyer, monkeypatch):
    from core_daemon import cloud_client

    cloud_client.logout(buyer)
    preset_store.invalidate_catalog()
    with pytest.raises(Exception) as caught:
        vfx_library.place_command("bought_drop")
    assert getattr(caught.value, "code", None) in ("AUTH_REQUIRED", "ONLINE_REQUIRED", "OFFLINE_NOT_CACHED", "NOT_ENTITLED")
    assert buyer.claim("app") is None


def test_a_saved_scene_is_unsealed_for_the_interface_and_withheld_from_every_mcp_caller(buyer):
    scene = whole_scene(items=[
        effect("paid", assetId="vfx.bought_drop", originPreset="vfx.bought_drop", vfx=_marked(PAID)),
        effect("free", assetId="vfx.free_flame", vfx=_marked(FREE)), effect("own", assetId="fx-own", vfx=_marked(OWN))])
    saved = scenes.save_scene(buyer, name="Mixed", scene=scene)
    stored = json.dumps(scenes.stored_scene_json(scene))
    assert PAID not in stored

    # The interface session: the design of the bought drop is unsealed with the live grant.
    shown = scenes.get_scene(buyer, saved["id"])["scene"]["items"]
    assert PAID in json.dumps(shown[0]["vfx"]) and "vfxWithheld" not in shown[0]

    # Every MCP caller gets the marker, whether or not the app started it, and nothing is decrypted for it.
    for extra in ({}, {"appRun": True}):
        token = as_mcp(**extra)
        try:
            items = scenes.get_scene(buyer, saved["id"])["scene"]["items"]
            assert PAID not in json.dumps(items)
            assert items[0]["originPreset"] == "vfx.bought_drop" and items[0]["vfxWithheld"] is True and "vfx" not in items[0]
            assert FREE in json.dumps(items[1]["vfx"]) and OWN in json.dumps(items[2]["vfx"])
            # Daemon code whose result stays on disk (the engine bundle, the export preflight) still reads the design.
            assert PAID in json.dumps(scenes.get_scene(buyer, saved["id"], reveal=True)["scene"]["items"][0]["vfx"])
        finally:
            MCP_CLIENT_INFO.reset(token)

    # The same over the MCP URL. An agent the app started (run=app with the daemon's key) reads the scene with the
    # marker; any other client reaches only the workshop entry and gets no scene tool at all.
    app = api.create_app(buyer, "tok")
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    def over_http(client, url: str) -> dict:
        init = client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
        sess = {**headers, "Mcp-Session-Id": init.headers["mcp-session-id"]}
        client.post(url, headers=sess, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = client.post(url, headers=sess, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "scene", "arguments": {"action": "get_saved", "scene_id": saved["id"]}}})
        data = next((json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")), None) or resp.json()
        if data["result"].get("isError"):
            return {"ok": False, "text": data["result"]["content"][0]["text"]}
        return json.loads(data["result"]["content"][0]["text"])

    app_url = "/mcp?" + urllib.parse.urlencode(app_run_params())
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        out = over_http(client, app_url)
        assert out["ok"], out
        assert PAID not in json.dumps(out) and OWN in json.dumps(out)
        for url in ("/mcp", "/mcp?run=app"):
            refused = over_http(client, url)
            assert refused == {"ok": False, "text": "Unknown tool: scene"}, url
        interface = client.get(f"/scenes/{saved['id']}", headers={"Authorization": "Bearer tok"}).json()
        assert PAID in json.dumps(interface["scene"]["scene"]["items"][0]["vfx"])

    # Loading it through MCP hands the app references: no design in the command, none in the jobs table, no marker.
    token = as_mcp()
    try:
        server = create_compact_mcp(buyer)
        loaded = call(server, "scene", action="load", scene_id=saved["id"], wait_seconds=0)
        assert loaded["ok"], loaded
        command = buyer.claim("app")["command"]
        assert command["type"] == "scene.load"
        paid = command["scene"]["items"][0]
        assert paid["originPreset"] == "vfx.bought_drop" and "vfx" not in paid and "vfxWithheld" not in paid
        assert FREE in json.dumps(command["scene"]["items"][1]) and OWN in json.dumps(command["scene"]["items"][2])
        assert PAID not in database_text(buyer)
        saved_again = call(server, "scene", action="ai_frame_edit", scene_id=saved["id"], params={"instruction": ""})
        assert PAID not in json.dumps(saved_again)
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_composing_a_scene_with_a_bought_drop_returns_no_design(buyer):
    from core_daemon import scene_compose

    result = scene_compose.compose_scene(buyer, {"name": "Composed", "items": [{"assetId": "vfx.bought_drop"}]})
    assert PAID not in json.dumps(result)
    assert result["counts"]["vfx"] == 1
