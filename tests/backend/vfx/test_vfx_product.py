"""The request to a configured model and the native package of an effect over HTTP."""

import base64
import io
import json
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.store import Store
from ai_stand_ins import in_place_of_the_network
from cloud_fixture import served_cloud, sign_in  # noqa: F401
from cloud_server_fixture import seed_vfx_preset
from vfx_designs import synthetic

PNG = b"\x89PNG\r\n\x1a\npixels"


@pytest.mark.parametrize("protocol", ["openai", "ollama", "anthropic", "gemini"])
def test_configured_model_receives_inline_contact_sheet(monkeypatch, tmp_path, protocol):
    from core_daemon import ai
    from core_daemon.ai import channels

    store = Store(tmp_path / "library")
    channels.configure_ai_provider(store, "own", capability="dialogue", protocol=protocol, base_url="https://example.invalid", model="vision",
                                   api_key="example-key", enabled=True, set_active=True)

    def answer(request):
        body = json.loads(request.content)
        assert request.extensions["timeout"]["read"] == 15 and "example-key" not in str(request.url)
        assert base64.b64encode(PNG).decode() in json.dumps(body) and "tools" not in body
        reply = '{"ok":true}'
        if protocol == "anthropic":
            return httpx.Response(200, json={"stop_reason": "end_turn", "content": [{"type": "text", "text": reply}]})
        if protocol == "gemini":
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": reply}]}}]})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": reply}}]})

    in_place_of_the_network(monkeypatch, answer)
    assert ai.ask(ai.Outside(store), "study", dict, files={"study.png": PNG}, seconds=15).value == {"ok": True}


def test_native_api_packs_a_placed_design(tmp_path, served_cloud):  # noqa: F811
    """An effect placed in a scene carries its own design (a cloud preset or the user's own); engine packages are a
    member export and nothing else gates the design."""
    store = Store(tmp_path / "client")
    own = synthetic("shield")
    seed_vfx_preset(served_cloud, "synthetic", own["graph"], tier="paid", price=10)
    preset = {**own, "originPreset": "vfx.synthetic"}
    native = "/production/vfx/native/godot"
    with TestClient(create_app(store, "test"), headers={"Authorization": "Bearer test"}) as client:
        # The user's own design (no preset reference) exports signed out too; the package carries the licence mark.
        assert client.post(native, json={"item": own}).status_code == 200
        # A cloud preset reference cannot be priced signed out, so it is not treated as free: sign in first.
        signed_out = client.post(native, json={"item": preset})
        assert signed_out.status_code == 401 and signed_out.json()["code"] == "AUTH_REQUIRED"
        sign_in(served_cloud, store, plan="commercial", unlocks=("vfx.synthetic",))
        result = client.post(native, json={"item": preset})
        assert result.status_code == 200, result.text
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            names = z.namelist()
            assert len(set(names)) == len(names)
            source = json.loads(z.read(next(n for n in names if n.endswith("source.json"))))
        assert source["graph"] == own["graph"]
        assert client.post("/production/vfx/source", json=source).json()["graph"] == own["graph"]
        # Only a complete design leaves; nothing is made up for a missing one.
        for graph in (None, {"version": 1, "layers": []}, {**own["graph"], "layers": []}):
            refused = client.post(native, json={"item": {**own, "graph": graph}})
            assert refused.status_code == 422, refused.text
        assert client.post("/production/vfx/native/nowhere", json={"item": own}).status_code == 422
