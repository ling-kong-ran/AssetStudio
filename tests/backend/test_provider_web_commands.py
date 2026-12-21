import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store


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


def test_list_providers_advertises_web_capabilities(tmp_path):
    mcp = create_compact_mcp(Store(tmp_path / "store"))
    res = asyncio.run(mcp.call_tool("studio_info", {"action": "providers"}))
    envelope = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
    assert envelope["ok"] is True, envelope
    providers = envelope["data"]["providers"]
    for capability in ("automation", "cookiePersistence"):
        assert {p["id"] for p in providers if p.get(capability) is True} == {"tripo_web", "meshy_web"}
