"""Preset designs and historical catalogue sources can be edited and packaged offline. The finished presets are cloud
presets; their designs come from the content pack when there is one (vfx_designs.py) and from synthetic designs always."""

import json
import zipfile
from copy import deepcopy
from io import BytesIO
from pathlib import PurePosixPath

import pytest
from PIL import Image

from core_daemon import (
    vfx_delivery,
    vfx_design,
    vfx_export,
    vfx_native,
    vfx_raster,
)
from core_daemon.store import Problem
from vfx_designs import mask, pack_designs, pack_gas, pack_params, synthetic, textured  # noqa: F401


@pytest.mark.parametrize("key", pack_params())
def test_pack_designs_keep_their_colours_and_validate(key, pack_gas):
    entry = pack_designs()[key]
    graph, meta = entry["graph"], entry["doc"]["meta"]
    item = {"kind": meta["kind"], "assetId": "vfx." + key, "color": meta["color"], "graph": graph}
    assert vfx_native.editable(item)["graph"] == graph
    assert vfx_design.validate(deepcopy(graph)) == graph
    review = vfx_raster.review(graph)
    assert not review["missing"] and review["visiblePixels"] > 100
    assert {l["shape"] for l in graph["layers"]}


def check_native_packages(item, graph):
    """The three engine packages carry the design as source.json and play it from its samples."""
    assert vfx_design.validate(deepcopy(graph))["design"].get("surface", "classic") in ("flow", "classic")
    review = vfx_raster.review(graph)
    assert review["changes"] and review["visiblePixels"] > 100
    assert not review["missing"]
    assert vfx_native.editable(item)["graph"] == graph
    for target, entry in (("godot", "Effect.tscn"), ("unity", "Flow.shader"), ("unreal", "import_effect.py")):
        archive = vfx_native.package(item, target)
        with zipfile.ZipFile(BytesIO(archive)) as z:
            files = {PurePosixPath(path).name: path for path in z.namelist()}
            assert z.testzip() is None and entry in files
            source = json.loads(z.read(files["source.json"]))
            assert source["graph"] == graph
            assert source["color"] == item["color"]
            if target == "godot":
                assert b"__SAMPLES__" not in z.read(files["effect.gd"])
            else:
                playback = json.loads(z.read(files["motion.json"]))
                assert playback["frames"] == graph["design"]["frames"]
                for layer in playback["layers"]:
                    sprite = layer["sprite"] if target == "unreal" else layer["shape"]
                    # Grains and debris trails are computed by the engine from the art data.
                    if not layer.get("derive"):
                        assert len(layer["samples"]) == 6 * layer["count"] * (playback["frames"] + 1)
                    with Image.open(BytesIO(z.read(files[sprite + ".png"]))) as image:
                        assert image.convert("RGBA").getchannel("A").getbbox()


@pytest.mark.parametrize("name", ["shield", "campfire", "strike"])
def test_synthetic_design_packages_for_three_engines(name):
    item = synthetic(name)
    check_native_packages({**item, "assetId": "vfx.synthetic"}, item["graph"])


def test_textured_design_packages_for_three_engines():
    item = textured()
    assert any("texture" in layer for layer in item["graph"]["layers"])
    check_native_packages({**item, "assetId": "vfx.synthetic"}, item["graph"])


@pytest.mark.parametrize("key", pack_params())
def test_pack_design_packages_for_three_engines(key, pack_gas):
    entry = pack_designs()[key]
    graph, meta = entry["graph"], entry["doc"]["meta"]
    item = {"kind": meta["kind"], "assetId": "vfx." + key, "color": meta["color"], "graph": graph}
    check_native_packages(item, graph)
    edited = deepcopy(graph)
    edited["design"].update(radius=3.47, seed=53)
    edited["layers"][0]["nodes"][0]["params"]["spin"] = 0.7
    assert vfx_native.editable({**item, "graph": edited})["graph"] == edited


OLD_GRAPH = {"version": 1, "layers": [{"id": "surface", "name": "表面", "visible": True, "nodes": [
    {"id": "surface", "kind": "surface", "name": "表面图形", "params": {"opacity": 1, "size": 1, "spin": 0}, "keys": {}}]}]}


@pytest.mark.parametrize("kind", sorted(vfx_export.KINDS))
def test_a_kind_alone_gets_its_layered_design_and_an_old_fixed_layer_graph_is_refused(kind):
    """A kind without a layered design and an old fixed-layer graph are both refused; an explicit layered graph passes through."""
    with pytest.raises(Problem) as missing_err:
        vfx_export.design_of({"kind": kind})
    assert missing_err.value.status == 422
    design = synthetic("strike")["graph"]
    assert vfx_export.design_of({"kind": kind, "graph": design}) == design   # a design is used as it is
    with pytest.raises(Problem) as err:
        vfx_export.design_of({"kind": kind, "graph": deepcopy(OLD_GRAPH)})
    assert err.value.status == 422
    source = {"name": kind, "kind": kind, "color": "#aabbcc", "category": "战斗特效", "graph": deepcopy(OLD_GRAPH)}
    with pytest.raises(Problem):
        vfx_delivery.verify(source)
    with pytest.raises(Problem):
        vfx_native.editable({"kind": kind, "graph": deepcopy(OLD_GRAPH)})


def test_missing_or_damaged_old_source_does_not_turn_into_a_free_default():
    spec = {
        "name": "legacy",
        "kind": "lightning",
        "category": "交互特效",
        "color": "#123456",
        "graph": synthetic("strike")["graph"],
    }
    for change in (
        {"graph": {"version": 1, "layers": []}},
        {"previewOnly": True},
        {"graph": {**spec["graph"], "previewWatermarked": True}},
    ):
        with pytest.raises(Problem):
            vfx_delivery.verify({**spec, **change})
    spec["graph"]["layers"][2].update(visible=False, texture={"url": "https://example.invalid/layer.png"})
    with pytest.raises(Problem):
        vfx_delivery.verify(spec)
    spec["graph"]["layers"][2]["texture"]["url"] = "data:image/png;base64,bm90LWEtcG5n"
    with pytest.raises(Problem):
        vfx_delivery.verify(spec)


@pytest.mark.parametrize("key,event", [("orbital_beam", 24), ("level_up_burst", 32)])
def test_pack_designs_keep_their_authored_timing(key, event):
    designs = pack_designs()
    if key not in designs:
        pytest.skip("no content pack next to the repository")
    design = designs[key]["graph"]["design"]
    assert design["event"] == event and design["frames"] == 90
    meta = designs[key]["doc"]["meta"]
    assert meta["event"] == event and meta["frames"] == 90 and meta["loop"] is True


def test_dense_rain_preserves_relative_particle_counts_and_landing_sites():
    designs = pack_designs()
    if "tropical_rain" not in designs:
        pytest.skip("no content pack next to the repository")
    graph = deepcopy(designs["tropical_rain"]["graph"])
    for layer in graph["layers"]:
        if layer["motion"] in ("fall", "splash"):
            layer["nodes"][0]["keys"]["count"] = [{"frame": 40, "value": 32}, {"frame": 80, "value": 64}]
    scene = vfx_native.scene({"kind": "mist", "assetId": "vfx.tropical_rain", "graph": graph})
    fall, splash = [layer for layer in scene["layers"] if layer["motion"] in ("fall", "splash")]
    assert fall["landing"] == splash["landing"]
    assert fall["count"] == splash["count"] == 64
    for f, expected in ((40, 32), (80, 64)):
        row = fall["landing"][f * 64 * 3 : (f + 1) * 64 * 3]
        assert sum(bool(x or z) for x, _, z in zip(*[iter(row)] * 3)) == expected
