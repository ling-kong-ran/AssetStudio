"""Contracts between authoring, contact queries and engine packaging."""

import base64
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vfx_designs import form, synthetic, roof_rain
from core_daemon import vfx_design, vfx_native
from core_daemon.api import create_app
from core_daemon.store import Store


def test_spatial_flag_validation():
    g = synthetic("rain")["graph"]
    assert g["design"]["spatial"] is True
    del g["design"]["spatial"]
    assert "spatial" not in vfx_design.validate(g)["design"]
    g["design"]["spatial"] = "true"
    with pytest.raises(ValueError):
        vfx_design.validate(g)


def test_ground_alignment_and_variable_count():
    item = roof_rain()
    graph = item["graph"]
    layers = vfx_native.scene(item)["layers"]
    assert layers[0]["landing"] == layers[1]["landing"]
    assert set(layers[0]["landing"][1::3]) == {0, graph["design"]["roof"]["height"]}
    graph["layers"][0]["nodes"][0]["keys"]["count"] = [
        dict(frame=0, value=10),
        dict(frame=15, value=32),
    ]
    data = vfx_native.scene(item)
    drops = data["layers"][0]
    stride = drops["count"] * 3
    assert len(drops["landing"]) == stride * (data["frames"] + 1)
    assert drops["landing"][:stride] == drops["landing"][-stride:]
    assert drops["landing"][:stride] != drops["landing"][15 * stride : 16 * stride]
    graph["design"]["spatial"] = False
    assert "landing" not in vfx_native.scene(item)["layers"][0]


def atlas(size=1536, empty=False):
    im = Image.new("RGBA", (size, size))
    if not empty:
        im.paste((193, 145, 20, 190), (125, 125, 370, 350))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


@pytest.mark.parametrize("engine", ["godot", "unity", "unreal"])
def test_engine_package_refuses_a_retired_sheet_and_builds_mesh_layers(tmp_path, engine):
    """Clients before phase 3c baked some layers into a fixed-camera sheet. That field is retired: a body that
    still carries it is refused by name instead of being dropped, and art layers are meshes, never a flat picture."""
    store = Store(tmp_path)
    token = "test-native-spatial-integration"
    with TestClient(
        create_app(store, token), headers={"Authorization": f"Bearer {token}"}
    ) as client:
        item = form("portal", "portal")
        item["graph"]["design"]["frames"] = 6
        item["graph"]["design"]["loop"] = True
        sheet = dict(width=2.3, height=0.8, pitch=0.14, layers=["form2"], png=atlas())
        path = "/production/vfx/native/" + engine
        refused = client.post(path, json=dict(name="test", items=[item], sheet=sheet))
        assert refused.status_code == 422 and refused.json()["code"] == "REQUEST_INVALID"
        assert refused.json()["errors"] == [
            {"field": "sheet", "type": "extra_forbidden", "message": "Extra inputs are not permitted"}
        ]
        assert "sheet" in refused.json()["detail"]
        res = client.post(path, json=dict(name="test", items=[item]))
        assert res.status_code == 200, res.text[:200] if res.status_code != 200 else ""
        with zipfile.ZipFile(io.BytesIO(res.content)) as z:
            names = z.namelist()

            def read(name):
                return z.read(next(p for p in names if p.endswith("/" + name)))

            assert json.loads(read("source.json"))["graph"] == item["graph"]
            assert not any(p.endswith("/spatial.png") for p in names)
            if engine == "godot":
                assert b'"mesh":' in read("effect.gd")
            else:
                clip = json.loads(read("motion.json"))
                assert any(l.get("mesh") or l.get("art") for l in clip["layers"])

