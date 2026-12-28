"""Compile, check and format over HTTP and MCP."""

import asyncio
import copy
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from places import TESTS

from core_daemon import vfx_textures
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.vfx import native, schema

FIXTURES = TESTS / "fixtures/vfx"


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


def test_editor_can_freeze_an_asset_while_a_portability_check_never_fetches_it(client, monkeypatch):
    import numpy as np
    from glb_fixture import sample_glb
    from core_daemon.vfx import meshes

    requested = []
    original = fixture("shield")
    g = copy.deepcopy(original)
    key = "separate"
    g["layers"][0]["shape"] = {"type": "asset", "asset": key, "fileScale": 2, "projection": "cylindrical"}
    monkeypatch.setattr(Store, "asset", lambda self, key: {})
    monkeypatch.setattr(Store, "read_asset_bytes", lambda self, key, *, purpose: requested.append(key) or sample_glb())
    url = "/production/vfx/check"
    assert not client.post(url, json={"graph": g}).json()["ok"] and not requested
    saved = client.post(url, json={"graph": g, "attachMeshes": True}).json()
    assert saved["ok"] and requested == [key] and saved["removedMeshes"] == []
    g["meshes"] = saved["addedMeshes"]
    assert set(g["meshes"]) == {key}
    assert client.post(url, json={"graph": g, "attachMeshes": True}).json()["addedMeshes"] == {}
    assert client.post("/production/vfx/compile", json={"graph": g}).content[:4] == b"AVX2"
    assert requested == [key]
    original["meshes"] = g["meshes"]
    assert client.post(url, json={"graph": original, "attachMeshes": True}).json()["removedMeshes"] == [key]
    assert client.post(url, json={"graph": original, "resolveAsset": True}).status_code == 422
    assert np.allclose(meshes.unpack(g["meshes"][key], key)[0].mean(0), [0, 1 / 3, 0])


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
    assert out["targets"] == list(native.TARGETS) and set(out["compiled"]) <= set(out["targets"])
    assert set(out["kinds"]) == set(schema.KINDS) and out["version"] == schema.VERSION


def test_agents_get_the_same_contract_and_check(tmp_path):
    server = create_compact_mcp(Store(tmp_path))

    def call(**arguments):
        result = asyncio.run(server.call_tool("vfx", arguments))
        blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)

    assert schema.contract() in call(action="contract")["data"]["contract"]
    g = fixture("lightning")
    assert call(action="check", params={"graph": g})["data"]["ok"]
    broken = copy.deepcopy(g)
    broken["layers"][0]["width"] = "wide"
    assert call(action="check", params={"graph": broken})["data"]["problems"][0]["path"] == "layers[0].width"


def test_an_agent_plans_from_a_video_alone_and_only_from_its_own_folders(tmp_path, monkeypatch):
    from vfx_designs import planned

    from core_daemon.mcp_compact import MCP_CLIENT_INFO
    from core_daemon.vfx import api as effects

    store = Store(tmp_path / "studio")
    server, asked = create_compact_mcp(store), []
    monkeypatch.setattr(effects, "planned", lambda store, **request: asked.append(request) or planned("shield"))
    attached = store.root / "agent_attachments" / "clip.webm"
    attached.parent.mkdir(parents=True, exist_ok=True)
    clip = TESTS / "fixtures/clip.webm"
    attached.write_bytes(clip.read_bytes())

    def plan(prompt=None, **params):
        result = asyncio.run(server.call_tool("vfx", {"action": "plan", "params": params, **({"prompt": prompt} if prompt else {})}))
        return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)

    out = plan(pictures=[{"video_path": str(attached), "shows": "reference"}])
    assert out["ok"], out
    labels = [p.label for p in asked[0]["pictures"]]
    assert asked[0]["prompt"] == "" and len(labels) == 16 and labels[0] == "REFERENCE at 0 s" and all(label.startswith("REFERENCE at ") for label in labels)
    counted = asked[0]["counted"]["measured"]
    assert [f"REFERENCE at {row['seconds']:g} s" for row in counted] == labels and all(set(row) == {"seconds", "reference"} for row in counted)

    # A picture of the present state says nothing about what is wanted, nor does a video that is named twice over.
    for wrong in ({"video_path": str(attached), "shows": "current"}, {"video_path": str(attached), "image_path": str(attached), "shows": "reference"}):
        assert not plan(pictures=[wrong])["ok"]
    assert not plan()["ok"] and len(asked) == 1

    token = MCP_CLIENT_INFO.set({"ip": "127.0.0.1", "isRemote": False, "source": "local", "scope": "all", "appRun": True})
    try:
        refused = plan(pictures=[{"video_path": str(clip), "shows": "reference"}])
        assert not refused["ok"] and "PATH_OUTSIDE_JOB_DIR" in json.dumps(refused)
        assert plan(pictures=[{"video_path": str(attached), "shows": "reference"}])["ok"]
    finally:
        MCP_CLIENT_INFO.reset(token)


def test_whoever_changes_an_effect_sees_how_it_looks_now(tmp_path, monkeypatch):
    """Asked for by an agent and over HTTP: the design is photographed unless pictures of it came along. What cannot be shown yet is said."""
    from test_vfx_gas import STEAM
    from vfx_designs import planned

    from core_daemon.vfx import api as effects, design, gas, review

    store, asked, shot = Store(tmp_path / "studio"), [], []
    monkeypatch.setattr(effects, "planned", lambda store, **request: asked.append(request["pictures"]) or planned("shield"))
    seen = [io.BytesIO(), io.BytesIO()]
    for n, png in enumerate(seen):
        Image.new("RGB", (32, 18), (90 * n,) * 3).save(png, "PNG")
    monkeypatch.setattr(review, "moments", lambda compiled, _check: shot.append(compiled) or [(0.0, seen[0].getvalue()), (0.5, seen[1].getvalue())])
    client, server = TestClient(create_app(store, "t"), headers={"Authorization": "Bearer t"}), create_compact_mcp(store)

    def by_agent(**params):
        out = asyncio.run(server.call_tool("vfx", {"action": "plan", "prompt": "slower", "params": {"revision": "slower", **params}}))
        out = json.loads((out[0] if isinstance(out, tuple) else out)[0].text)
        assert out["ok"], out
        return out["data"]["notices"]

    def by_http(**body):
        return client.post("/production/vfx", json={"prompt": "slower", "revision": "slower", **body}).json()["notices"]

    known, gaseous = fixture("lightning"), fixture("shield")
    steam, _ = gas.remember([2, 3, 2], STEAM)
    monkeypatch.setattr(design, "to_simulate", lambda graph: [steam] if graph == gaseous else [])
    for ask in (by_agent, by_http):
        asked.clear(), shot.clear()
        assert ask(graph=known) == [] and [(p.label, p.png, p.series) for p in asked[0]] == [
            ("CURRENT at 0 s", seen[0].getvalue(), "current"), ("CURRENT at 0.5 s", seen[1].getvalue(), "current")]
        assert ask() == [] and asked[1] == [], "a new effect has no look yet"
        assert any("气体" in note for note in ask(graph=gaseous)) and asked[2] == [] and len(shot) == 1
    asked.clear(), shot.clear()
    by_http(graph=known, pictures=[{"shows": "current", "image": vfx_textures.data_url(seen[1].getvalue())}])
    assert [p.label for p in asked[0]] == ["CURRENT 1"] and not shot, "what came along is what the person sees"


def test_a_plan_over_http_names_the_textures_that_are_still_to_be_drawn(tmp_path, monkeypatch):
    from vfx_designs import planned, textured

    from core_daemon.vfx import api as effects

    plan = planned("lightning")
    plan["graph"] = textured("lightning")["graph"]
    del plan["graph"]["textures"]["ramp"]["url"]
    monkeypatch.setattr(effects, "planned", lambda store, **request: plan)
    client = TestClient(create_app(Store(tmp_path / "studio"), "t"), headers={"Authorization": "Bearer t"})
    assert client.post("/production/vfx", json={"prompt": "x"}).json()["texturesToDraw"] == {"ramp": "a grey ramp"}
    assert client.post("/production/vfx", json={"prompt": "x", "drawTextures": False}).status_code == 422


def test_the_moments_a_client_sends_are_counted_and_other_pictures_are_not():
    """One moment of the reference and of the current state share a row; a picture without a time has no moment."""
    from core_daemon import vfx_textures
    from core_daemon.vfx import api as effects

    def picture(colour):
        data = io.BytesIO()
        Image.new("RGB", (64, 32), colour).save(data, "PNG")
        return vfx_textures.data_url(data.getvalue())

    rows = [{"shows": "reference", "seconds": 0.5, "image": picture((255, 255, 255))}, {"shows": "current", "seconds": 0.5, "image": picture((0, 0, 0))},
            {"shows": "reference", "seconds": 1.0, "image": picture((255, 0, 0))}, {"shows": "reference", "seconds": None, "image": picture((0, 255, 0))}]
    both, one = effects.counted(rows)
    assert both["seconds"] == 0.5 and both["reference"]["mean"] == 1 and both["current"]["mean"] == 0
    assert set(one) == {"seconds", "reference"} and one["reference"]["colour"] == "#ff0000"
