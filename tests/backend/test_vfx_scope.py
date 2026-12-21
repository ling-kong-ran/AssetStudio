"""End-to-end acceptance for composed families (generation, layers, contacts, packages and review)."""

import io
import json
import zipfile

import pytest

from core_daemon import (
    vfx_design,
    vfx_export,
    vfx_native,
)
from core_daemon.api import create_app
from core_daemon.store import Store
from vfx_designs import form, roof_rain, synthetic


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    monkeypatch.delenv("ASSET_STUDIO_VFX_STORE_URL", raising=False)
    monkeypatch.delenv("ASSET_STUDIO_VFX_STORE_TOKEN", raising=False)


@pytest.mark.parametrize("kind", sorted(vfx_export.KINDS))
def test_delivery_is_independent_of_category(kind, tmp_path):
    item = synthetic("rain")
    item["kind"] = kind
    original = item["graph"]
    glb = vfx_export.compile_vfx([item], tmp_path / "fx.glb").read_bytes()
    doc = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
    assert doc["scenes"][0]["extras"]["assetStudioVfx"]["items"][0]["graph"] == original
    # At least one mesh per layer: bolt and slash ribbons add one crossed-strip mesh per
    # design frame, standing surfaces add shells and a glow (core_daemon/vfx_forms.py).
    assert len(doc["meshes"]) >= len(original["layers"])
    for engine in ("unity", "godot", "unreal"):
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, engine))) as pack:
            assert pack.testzip() is None
            source = json.loads(
                pack.read(next(f for f in pack.namelist() if f.endswith("source.json")))
            )
            assert source["graph"] == original
            if engine == "unreal":
                meta = json.loads(
                    pack.read(
                        next(f for f in pack.namelist() if f.endswith("layers.json"))
                    )
                )
                # Fire and smoke volumes are ray-marched, never baked into Niagara flipbooks.
                marched = len(vfx_native.scene(item).get("volumes", []))
                assert len(meta["layers"]) == len(original["layers"]) - marched


def test_contact_constraints_and_layer_identity():
    item = synthetic("strike")
    item["graph"]["design"]["radius"] = 3
    item["graph"]["layers"] = [item["graph"]["layers"][0], item["graph"]["layers"][3]]
    item["graph"]["layers"][1]["id"] = item["graph"]["layers"][1]["nodes"][0]["id"] = "form1"
    g = item["graph"]
    d = g["design"]
    assert d["frames"] == 30 and d["radius"] == 3 and d["event"] == 12
    assert not any(vfx_design.particle(l) for l in g["layers"])
    hit = next(l for l in vfx_design.sample(g, [1, 1, 1]) if l["shape"] == "flare")
    assert max(range(31), key=lambda i: hit["frames"][i][0][4]) == 12
    d["locks"] = ["radius", "frames", "event"]
    g["layers"][0]["locked"] = True
    from copy import deepcopy
    from core_daemon import vfx_direction
    candidate = deepcopy(g)
    candidate["layers"][0]["name"] = "discard"
    candidate["layers"][1]["nodes"][0]["params"]["speed"] = .8
    edited = vfx_direction.preserve_locks(candidate, g)
    assert edited["design"] == d and g["layers"][0] == edited["layers"][0]
    assert edited["layers"][1]["nodes"][0]["params"]["speed"] < 1
    rain = roof_rain()["graph"]
    sky, wet = list(vfx_design.sample(rain, [1, 1, 1]))
    assert sky["vertical"] and not wet["vertical"]
    assert sky["frames"][0] == sky["frames"][-1]
    assert any(y > 0.65 for _, y, *_ in wet["frames"][10]) and any(
        y < 0.1 for _, y, *_ in wet["frames"][10]
    )
    assert len(rain["layers"]) == 2


def test_sprite_and_service_review(tmp_path):
    item = form("portal", "portal")
    g = item["graph"]
    g["layers"][0]["texture"] = {
        "url": vfx_design.textures()["flake"],
        "alphaFromLuma": False,
        "strength": 1,
        "tile": 1,
    }
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "unity"))) as z:
        assert any(f.endswith("/form0.png") for f in z.namelist())
    from fastapi.testclient import TestClient

    with TestClient(
        create_app(Store(tmp_path), "local"), headers={"Authorization": "Bearer local"}
    ) as c:
        assert c.get("/cloud/vfx/catalog").status_code == 404
        review = c.post("/production/vfx/review", json={"graph": g}).json()
        assert len(review["components"]) == len(g["layers"]) and not review["missing"]
        g["layers"][0]["nodes"][0]["params"]["opacity"] = 0
        assert (
            "form0"
            in c.post("/production/vfx/review", json={"graph": g}).json()["missing"]
        )
