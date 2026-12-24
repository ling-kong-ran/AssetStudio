import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.server.fastmcp.exceptions import ToolError

from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, file_digest
from glb_fixture import assert_glb_matches_except_licence, sample_glb

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("provider", ["tripo", "meshy"])
def test_web_mcp_command_routing_and_lease(tmp_path, provider):
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    prompt = "一只碧玉兔子"

    def call(name, arguments):
        res = asyncio.run(mcp.call_tool(name, arguments))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        return envelope["data"]

    def command_status(command_id):
        return call("studio_info", {"action": "command_status", "command_id": command_id})

    queued = call("provider_browser", {"action": "generate_web", "provider": provider, "prompt": prompt,
                                       "params": {"waitSeconds": 0}})["job"]
    assert queued["status"] == "queued"
    job_id = queued["id"]
    status = f"/commands/{job_id}"
    token = "test-desktop-web-provider-queue"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        store.submit("ordinary", {"type": "workspace.read"})
        # Browser-only and older workspace receivers cannot steal remote generation.
        assert client.get("/commands/next?clientId=browser").json()["job"]["id"] == "ordinary"
        assert client.get("/commands/next?clientId=browser").json() == {"job": None}
        route = "/commands/next?clientId=desktop&consumer=provider"
        job = client.get(route).json()["job"]
        assert job["id"] == job_id
        assert job["command"] == {"type": "provider.automate", "provider": provider, "prompt": prompt}
        owner = {"clientId": "desktop", "lease": job["lease"]}
        assert client.post(status + "/renew", json={**owner, "lease": "other"}).status_code == 409
        # A lost heartbeat can make the outcome unknown, never runnable a second time.
        with store.write() as db:
            db.execute("UPDATE jobs SET until=0 WHERE id=?", (job_id,))
        assert command_status(job_id)["status"] == "outcome_unknown"
        assert client.get(route).json() == {"job": None}
        assert client.post(status + "/renew", json=owner).status_code == 200
        assert command_status(job_id)["status"] == "dispatched"
        result = {"ok": True, "jobId": job_id, "asset": {"id": "test-glb"}}
        completion = client.post(status + "/complete", json={**owner, "result": result})
        assert completion.status_code == 200
        assert command_status(job_id) == {
            "id": job_id, "status": "succeeded", "result": result,
        }
        assert client.post(status + "/renew", json=owner).status_code == 409


@pytest.mark.parametrize("arguments", [
    {"action": "generate_web", "prompt": "a crate"}, {"action": "act", "browser_action": "click", "params": {"index": 1}},
    {"action": "open"}, {"action": "snapshot"}, {},
])
def test_an_agent_has_to_name_the_website(tmp_path, arguments):
    """A generation spends the user's credits there, so nothing picks a website for the agent."""
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    schema = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "provider_browser").inputSchema
    assert schema["required"] == ["provider"]
    for wrong in ({}, {"provider": None}, {"provider": "tripo_web"}):
        with pytest.raises(ToolError, match=r"(?s)\bprovider\n.*(Field required|'tripo' or 'meshy')"):
            asyncio.run(mcp.call_tool("provider_browser", {**arguments, **wrong}))
    assert store.claim("desktop", consumer="provider") is None


def test_agents_see_the_websites_they_can_generate_on(tmp_path):
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)

    def listed():
        res = asyncio.run(mcp.call_tool("studio_info", {"action": "providers"}))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        assert "generate_web" in envelope["nextHint"]
        return envelope["data"]["providers"]

    sites = listed()
    assert [(s["desktopOnline"], s["loggedIn"], s["resting"]) for s in sites] == [(False, None, False)] * 2
    schema = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "provider_browser").inputSchema
    assert [s["id"] for s in sites] == schema["properties"]["provider"]["enum"]
    # The desktop app has the same websites, each with its own page rules.
    rules = json.loads((ROOT / "desktop" / "providerSelectors.json").read_text(encoding="utf-8"))
    assert {s["id"]: s["url"] for s in sites} == {name: rule["origin"] + "/" for name, rule in rules.items()}

    store.submit("look", {"type": "provider.login", "provider": "meshy"})
    job = store.claim("desktop", consumer="provider")
    store.ack("look", "desktop", job["lease"], {"ok": True, "loggedIn": True})
    assert [(s["id"], s["desktopOnline"], s["loggedIn"]) for s in listed()] == [("tripo", True, None), ("meshy", True, True)]


@pytest.mark.blender
def test_a_model_from_a_website_is_published_to_unreal(tmp_path):
    """The desktop app hands a download over like this (desktop/providerDownloads.cjs)."""
    store = Store(tmp_path / "store")
    client = TestClient(create_app(store, "token"), headers={"Authorization": "Bearer token"})
    mcp = create_compact_mcp(store)

    def call(tool, **args):
        res = asyncio.run(mcp.call_tool(tool, args))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        return envelope["data"]

    operation = {"kind": "meshy_web_auto", "provider": "meshy", "prompt": "A bronze bell", "automated": True}
    saved = client.post("/assets", params={"source": "meshy", "name": "bell.glb", "operation": json.dumps(operation)},
                        content=sample_glb(), headers={"Content-Type": "model/gltf-binary"})
    assert saved.status_code == 200, saved.text
    asset = saved.json()
    assert asset["source"] == "meshy"
    assert store.history(asset["id"])[0]["operation"] == operation
    receipt = call("assets", action="publish", asset_id=asset["id"], target="unreal")
    assert receipt["mode"] == "ue5_bundle"
    assert receipt["licence"] == "commercial"
    assert file_digest(store.asset_path(asset["id"])) == asset["sha256"]
    assert_glb_matches_except_licence(
        Path(receipt["glbPath"]).read_bytes(),
        store.asset_path(asset["id"]).read_bytes(),
        "commercial",
        "perpetual",
    )
