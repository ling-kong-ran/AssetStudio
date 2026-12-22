"""Compile, check and format over HTTP and MCP."""

import asyncio
import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.vfx import native, schema

FIXTURES = Path(__file__).parents[1] / "fixtures/vfx"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["graph"]


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Store(tmp_path / "studio"), "t"), headers={"Authorization": "Bearer t"}) as c:
        yield c


def test_compile_returns_the_tables_and_follows_the_picked_colour(client):
    g = fixture("shield")
    own = client.post("/production/vfx/compile", json={"graph": g})
    assert own.status_code == 200 and own.content[:4] == b"AVX2"
    other = client.post("/production/vfx/compile", json={"graph": g, "color": "#FF0000"})
    assert other.status_code == 200 and other.content != own.content
    assert client.post("/production/vfx/compile", json={"graph": g, "color": "red"}).status_code == 422


def test_what_is_wrong_is_named_with_its_place(client):
    g = fixture("shield")
    g["layers"][0]["kind"] = "sparkle"
    refused = client.post("/production/vfx/compile", json={"graph": g})
    assert refused.status_code == 422 and "layers[0].kind" in refused.text
    del g["design"]["radius"]
    found = client.post("/production/vfx/check", json={"graph": g}).json()
    assert not found["ok"] and {"layers[0].kind", "design"} == {p["path"] for p in found["problems"]}
    assert client.post("/production/vfx/check", json={"graph": g, "kind": "x"}).status_code == 422


def test_the_form_is_built_from_the_definitions_of_the_format(client):
    out = client.get("/production/vfx/format").json()
    assert out["targets"] == list(native.TARGETS)
    assert set(out["kinds"]) == set(schema.KINDS) and out["version"] == schema.VERSION and "blast" in out["gases"]


def test_agents_get_the_same_contract_and_check(tmp_path):
    server = create_compact_mcp(Store(tmp_path))

    def call(**arguments):
        result = asyncio.run(server.call_tool("vfx", arguments))
        blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)

    assert schema.contract(pictures=True) in call(action="contract")["data"]["contract"]
    g = fixture("lightning")
    assert call(action="check", params={"graph": g})["data"]["ok"]
    broken = copy.deepcopy(g)
    broken["layers"][0]["width"] = "wide"
    assert call(action="check", params={"graph": broken})["data"]["problems"][0]["path"] == "layers[0].width"
