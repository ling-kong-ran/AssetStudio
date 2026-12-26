import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import provider_login, turn_work
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store, file_digest
from glb_fixture import assert_glb_matches_except_licence, sample_glb


@pytest.mark.parametrize("provider", ["tripo", "meshy"])
def test_web_mcp_command_routing_and_lease(tmp_path, provider):
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)
    command = {"type": "provider.browser", "provider": provider, "task": "run1_bell_1_1", "action": "look"}
    job_id = "web_1"
    store.submit(job_id, command, provider=True)

    def call(name, arguments):
        res = asyncio.run(mcp.call_tool(name, arguments))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        return envelope["data"]

    def command_status(command_id):
        return call("studio_info", {"action": "command_status", "command_id": command_id})

    assert command_status(job_id)["status"] == "queued"
    status = f"/commands/{job_id}"
    token = "test-desktop-web-provider-queue"
    with TestClient(create_app(store, token), headers={"Authorization": f"Bearer {token}"}) as client:
        # The start of the daemon withdraws what an earlier one left; this command is of the running one.
        store.submit(job_id, command, provider=True)
        # Nobody else sends one: neither over HTTP nor with the tool for the workspace.
        refused = client.post("/commands", json={"id": "outside", "command": command})
        assert refused.status_code == 422 and "model_3d.standard" in refused.json()["detail"]
        envelope = asyncio.run(mcp.call_tool("studio_info", {"action": "workspace_command", "command": command}))
        said = json.loads((envelope[0] if isinstance(envelope, tuple) else envelope)[0].text)
        assert said["ok"] is False and "model_3d.standard" in said["error"]["message"]
        store.submit("ordinary", {"type": "workspace.read"})
        # The window of the editor cannot take a command for a website.
        assert client.get("/commands/next?clientId=browser").json()["job"]["id"] == "ordinary"
        assert client.get("/commands/next?clientId=browser").json() == {"job": None}
        route = "/commands/next?clientId=desktop&consumer=provider"
        job = client.get(route).json()["job"]
        assert job["id"] == job_id
        assert job["command"] == command
        owner = {"clientId": "desktop", "lease": job["lease"]}
        assert client.post(status + "/renew", json={**owner, "lease": "other"}).status_code == 409
        # A lost heartbeat can make the outcome unknown, never runnable a second time.
        with store.write() as db:
            db.execute("UPDATE jobs SET until=0 WHERE id=?", (job_id,))
        assert command_status(job_id)["status"] == "outcome_unknown"
        assert client.get(route).json() == {"job": None}
        assert client.post(status + "/renew", json=owner).status_code == 200
        assert command_status(job_id)["status"] == "dispatched"
        result = {"ok": True, "url": "https://example.test/"}
        completion = client.post(status + "/complete", json={**owner, "result": result})
        assert completion.status_code == 200
        assert command_status(job_id) == {
            "id": job_id, "status": "succeeded", "result": result,
        }
        assert client.post(status + "/renew", json=owner).status_code == 409


def test_agents_see_what_is_known_about_the_websites(tmp_path):
    store = Store(tmp_path / "store")
    mcp = create_compact_mcp(store)

    def listed():
        res = asyncio.run(mcp.call_tool("studio_info", {"action": "providers"}))
        envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
        assert envelope["ok"] is True, envelope
        return envelope["data"]["providers"]

    sites = listed()
    assert [(s["desktopOnline"], s["loggedIn"], s["resting"]) for s in sites] == [(False, None, False)] * 2

    provider_login.session_ended(store, "meshy", "model")
    store.claim("desktop", consumer="provider")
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

    saved = client.post("/assets", params={"source": "meshy", "name": "bell.glb", "task": "run1_bell_1_1"},
                        content=sample_glb(), headers={"Content-Type": "model/gltf-binary"})
    assert saved.status_code == 200, saved.text
    asset = saved.json()
    assert asset["source"] == "meshy"
    assert turn_work.of(store, "run1_bell_1_1", "asset") == [asset["id"]]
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
