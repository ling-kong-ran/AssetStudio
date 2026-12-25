"""Pictures of an effect: from a file or an image provider into the archive, into a design and to the workshop."""
import asyncio
import base64
import hashlib
import json
import socket
import threading
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import vfx_textures
from core_daemon.ai import channels, net
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.vfx import schema
from image_channel import artist
from vfx_designs import synthetic, textured

TOKEN = "vfx-texture-integration-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def encode(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def noise():
    return encode(Image.fromarray(np.random.default_rng(543).integers(0, 256, (512, 512, 4), dtype=np.uint8)))


@pytest.fixture
def provider(monkeypatch):
    """What the image channel was asked for."""
    calls = []
    artist(monkeypatch, lambda prompt, task: (calls.append(prompt), noise())[1])
    return calls


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as made:
        yield made


def tool(store, **arguments):
    result = asyncio.run(create_compact_mcp(store).call_tool("vfx", arguments))
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_a_picture_becomes_a_grey_pattern_of_limited_size(fmt):
    source = Image.new("RGB", (2400, 1200), "black")
    source.paste((40, 90, 250), (800, 0, 1600, 1200))
    source.paste("white", (1600, 0, 2400, 1200))
    png, width, height = vfx_textures.process_texture_bytes(encode(source, fmt))
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "LA" and image.size == (width, height) == (1024, 512)
        black, colour, white = (image.getpixel((x, 256))[0] for x in (170, 512, 850))
        assert black <= 3 < colour < white and white >= 250


def test_transparency_is_kept():
    source = Image.new("RGBA", (48, 16), (0, 0, 0, 255))
    source.paste((255, 255, 255, 88), (16, 0, 32, 16))
    png, *_ = vfx_textures.process_texture_bytes(encode(source))
    with Image.open(BytesIO(png)) as image:
        assert image.getchannel("A").tobytes() == source.getchannel("A").tobytes()


def test_corrupt_and_oversized_pictures_are_refused():
    png = encode(Image.new("RGB", (4, 4)))
    for invalid in (b"not an image", png[:-1], png[:-25], bytes(16 * 1024 * 1024 + 1)):
        with pytest.raises(Problem) as error:
            vfx_textures.process_texture_bytes(invalid)
        assert error.value.status == 422


def test_import_answers_an_entry_a_design_takes_as_it_is(client):
    body = {"imageBase64": base64.b64encode(encode(Image.new("RGB", (80, 40), "white"), "JPEG")).decode(), "prompt": "a plain field"}
    assert client.post("/vfx/textures/import", json=body, headers={"Authorization": ""}).status_code == 401
    made = client.post("/vfx/textures/import", json=body).json()
    png = base64.b64decode(made["url"].split(",", 1)[1])
    assert made["textureId"] == hashlib.sha256(png).hexdigest()[:16] and (made["width"], made["height"]) == (80, 40)
    assert "path" not in made
    kept = client.get(f"/vfx/textures/{made['textureId']}")
    assert kept.content == png and kept.headers["content-type"] == "image/png"
    graph = textured()["graph"]
    graph["textures"]["ramp"] = vfx_textures.entry(made)
    assert schema.validate(graph)
    assert client.get("/vfx/textures/0000000000000000").status_code == 404
    assert client.post("/vfx/textures/import", json={**body, "prompt": " "}).status_code == 422
    assert client.post("/vfx/textures/import", json={**body, "layerId": "x"}).status_code == 422


def test_the_words_reach_the_provider_unchanged(client, provider):
    for prompt in ("哥特血纹法阵", "没有闪电的圆环", "a hexagon, twice"):
        assert client.post("/vfx/textures/generate", json={"prompt": prompt}).json()["source"] == "mine"
        assert prompt in provider[-1]
    client.post("/vfx/textures/generate", json={"prompt": "smoke", "grid": [4, 2]})
    assert "4 columns and 2 rows" in provider[-1] and len(provider) == 4


@pytest.mark.parametrize("answers", [False, True])
def test_a_channel_that_cannot_be_reached_is_named_with_the_reason(tmp_path, monkeypatch, answers):
    """Nobody listens at its address, or the connection is closed without an answer."""
    monkeypatch.setattr(net, "SHORT_PAUSES", (0, 0))
    with socket.create_server(("127.0.0.1", 0)) as server, TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as client:
        channels.configure_ai_provider(client.app.state.store, "openai_image", base_url=f"http://127.0.0.1:{server.getsockname()[1]}/v1",
                                      model="painter", api_key="sk-test-0123456789", enabled=True)
        if answers:
            def close():
                while True:
                    with server.accept()[0] as line:
                        line.recv(65536)

            threading.Thread(target=close, daemon=True).start()
        else:
            server.close()
        told = client.post("/vfx/textures/generate", json={"prompt": "a spark"})
    assert told.status_code == 503 and told.json()["detail"].startswith("生图渠道出错（") and len(told.json()["detail"]) > 12


def test_a_failed_provider_is_an_error_and_never_a_stand_in(tmp_path, monkeypatch):
    def fail(prompt, task):
        raise Problem(503, "provider unavailable")

    settings = artist(monkeypatch, fail)
    with pytest.raises(Problem, match="provider unavailable"):
        vfx_textures.generate_vfx_texture(Store(tmp_path), prompt="material")
    settings.chosen = None
    with pytest.raises(Problem, match="生图渠道") as nobody:
        vfx_textures.generate_vfx_texture(Store(tmp_path), prompt="material")
    assert nobody.value.code == "IMAGE_GEN_NOT_CONFIGURED"


def test_a_picture_smaller_than_asked_for_is_only_mentioned_when_the_pattern_is_smaller_too(tmp_path, monkeypatch):
    store, sides = Store(tmp_path), [64, vfx_textures.PATTERN_SIDE]
    artist(monkeypatch, lambda prompt, task: encode(Image.new("RGB", (sides.pop(0),) * 2, "white")), warning="it came out smaller")
    made = [vfx_textures.generate_vfx_texture(store, prompt=prompt) for prompt in ("a leaf", "a leaf")]
    assert [(one["width"], one.get("warning")) for one in made] == [(64, "it came out smaller"), (vfx_textures.PATTERN_SIDE, None)]


def test_agents_name_pictures_and_the_server_fills_them_in(tmp_path):
    store = Store(tmp_path)
    source = tmp_path / "noise.png"
    source.write_bytes(noise())
    made = tool(store, action="set_texture", prompt="grain", params={"image_path": str(source)})
    entry = made["data"]["entry"]
    assert made["ok"] and set(entry) == {"textureId", "prompt"} and "base64" not in json.dumps(made)

    item = textured()
    item["graph"]["textures"]["ramp"] = entry
    found = tool(store, action="check", params={"graph": item["graph"]})["data"]
    assert found["ok"] and found["texturesToDraw"] == {}
    item["graph"]["textures"]["ramp"] = {"prompt": "still to be drawn"}
    assert tool(store, action="check", params={"graph": item["graph"]})["data"]["texturesToDraw"] == {"ramp": "still to be drawn"}
    refused = tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})
    assert not refused["ok"] and "ramp" in json.dumps(refused)
    item["graph"]["textures"]["ramp"] = {"textureId": "0" * 16, "prompt": "x"}
    assert not tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})["ok"]
    assert store.claim("app") is None

    item["graph"]["textures"]["ramp"] = entry
    assert tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})["ok"]
    command = store.claim("app")["command"]
    assert command["type"] == "vfx.create" and command["graph"]["textures"]["ramp"]["url"].startswith("data:image/png;base64,")
    assert schema.validate(command["graph"])


@pytest.mark.parametrize("action", ["set_texture", "generate_texture"])
def test_a_picture_goes_into_a_placed_effect_by_its_name(tmp_path, provider, action):
    store = Store(tmp_path)
    source = tmp_path / "noise.png"
    source.write_bytes(noise())
    params = {"waitSeconds": 0, **({"image_path": str(source)} if action == "set_texture" else {})}
    assert not tool(store, action=action, prompt="grain", item_id="effect-7", params=params)["ok"]
    out = tool(store, action=action, prompt="grain", item_id="effect-7", texture="ramp", params=params)
    assert out["ok"] and out["data"]["job"]["status"] == "queued"
    command = store.claim("app")["command"]
    assert {k: command[k] for k in ("type", "id", "name", "target")} == {"type": "vfx.texture", "id": "effect-7", "name": "ramp", "target": "vfx"}
    assert set(command["texture"]) == set(vfx_textures.ENTRY_FIELDS)


def test_agents_change_a_placed_effect_with_a_checked_design(tmp_path):
    store = Store(tmp_path)
    graph = synthetic("shield")["graph"]
    assert tool(store, action="update_item", item_id="a", params={"waitSeconds": 0, "patch": {"vfx": graph, "scale": 2}})["ok"]
    assert store.claim("app")["command"]["patch"] == {"vfx": graph, "scale": 2}
    graph["layers"][0]["kind"] = "sparkle"
    for params in ({"patch": {"vfx": graph}}, {"scale": 2}, {"patch": {}}):
        assert not tool(store, action="update_item", item_id="a", params={"waitSeconds": 0, **params})["ok"]
    assert store.claim("app") is None
