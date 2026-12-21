"""Exercise the same description, agent, layer, package and commerce routes as the studio."""

import io
import json
import zipfile

from fastapi.testclient import TestClient
import pytest

from core_daemon import (
    planner,
    vfx_design,
    vfx_export,
    vfx_native,
)
from core_daemon.api import create_app
from core_daemon.store import Store


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")


def structured(*parts, loop=False, radius=2, frames=60):
    return vfx_design.explicit_plan(dict(
        title="layer study", kind="rune", category="交互特效", color="#11cccc",
        design=dict(version=1, radius=radius, frames=frames, seed=12, loop=loop),
        parts=list(parts),
    ))


def test_forms_are_independent_of_catalog_and_export(tmp_path):
    for shape in ("petal", "koi", "cell"):
        item = structured(vfx_design.part(shape, "radial", "open", 3))
        g = item["graph"]
        assert g["layers"][0]["nodes"][0]["params"]["count"] == 3
        assert len(g["layers"]) == 1 and "variants" not in item
        glb = vfx_export.compile_vfx([item], tmp_path / f"{shape}.glb").read_bytes()
        doc = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
        assert shape in {m["name"] for m in doc["meshes"]}
        assert doc["scenes"][0]["extras"]["assetStudioVfx"]["items"][0]["graph"] == g


def test_explicit_combination_order_and_radius():
    parts = [vfx_design.part("petal", "radial", "open", 9, order="left"),
             vfx_design.part("koi", "radial", "chase", 5)]
    first, second = [structured(*parts, radius=r) for r in (1, 3)]
    assert [vfx_native.scene(s)["radius"] for s in (first, second)] == [1, 3]
    assert first["graph"]["layers"] == second["graph"]["layers"]
    flower, fish = first["graph"]["layers"]
    assert flower["order"] == "left" and fish["nodes"][0]["params"]["count"] == 5


def test_incomplete_or_invalid_parts_do_not_fall_back():
    for part in ({"shape": "petal"}, vfx_design.part("unknown"), vfx_design.part("petal", count=9999)):
        with pytest.raises(planner.PlannerValidationError):
            structured(part)


@pytest.mark.parametrize(
    "target,ext",
    [("godot", ".tscn"), ("unity", ".cs"), ("unreal", "import_niagara.py")],
)
def test_native_delivery_from_source(tmp_path, target, ext):
    store = Store(tmp_path)
    token = "test-native-design-integration"
    with TestClient(
        create_app(store, token), headers={"Authorization": f"Bearer {token}"}
    ) as client:
        item = structured(vfx_design.part("cell", "grid", "pulse", 7), frames=15)
        body = {"name": "test", "items": [item]}
        url = "/production/vfx/native/" + target
        content = client.post(url, json=body)
        assert content.status_code == 200, content.text[:100]
        with zipfile.ZipFile(io.BytesIO(content.content)) as z:
            assert any(s.endswith(ext) for s in z.namelist())
            assert not any(s.endswith(".glb") for s in z.namelist())
            assert (
                json.loads(
                    z.read(next(s for s in z.namelist() if s.endswith("source.json")))
                )["graph"]
                == item["graph"]
            )
        item["previewOnly"] = True
        assert client.post(url, json=body).status_code == 402
        item.pop("previewOnly")
        item["graph"]["layers"][0]["nodes"][0]["params"]["count"] = 50000
        assert client.post(url, json=body).status_code == 400


def test_looping_chase_orbits_and_burst_has_no_flash_at_wrap():
    g = structured(vfx_design.part("koi", "radial", "chase", 3, spin=1),
                   vfx_design.part("shard", "scatter", "burst", 9), loop=True)["graph"]
    samples = {p["shape"]: p["frames"] for p in vfx_design.sample(g, [1, 1, 1])}
    path = samples["koi"]
    assert path[0] == path[-1] and path[0][0][2] < -0.6 and path[30][0][2] > 0.6
    burst = samples["shard"]
    assert burst[10][0][4] > 0
    assert burst[0][0][4] == burst[-2][0][4] == 0
