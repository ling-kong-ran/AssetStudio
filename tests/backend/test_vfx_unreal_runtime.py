"""UE retains every pre-composite transform alongside the compatibility export."""

import base64
import io
import json
import zipfile
from copy import deepcopy

from vfx_designs import form, synthetic, band, roof_rain
from core_daemon import vfx_design, vfx_flow, vfx_native


def export(item):
    previous = deepcopy(item)
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, "unreal"))) as pack:
        assert pack.testzip() is None
        assert len(set(pack.namelist())) == len(pack.namelist())
        files = {
            name.partition("/")[2] or name: pack.read(name) for name in pack.namelist()
        }
    assert item == previous == json.loads(files["source.json"])
    return files, json.loads(files["motion.json"])


def test_independent_3d_tracks_and_flow_atlas():
    item = band("grid")
    item["intensity"] = 0.63
    original = vfx_native.scene(item, target="unreal")
    files, clip = export(item)
    assert clip["fps"] == 30 and clip["frames"] == 60 and clip["loop"]
    assert len(clip["layers"]) == len(original["layers"])
    assert any(
        len(set(layer["samples"][2 : 6 * layer["count"] : 6])) > 1
        for layer in clip["layers"]
    )
    assert any(len(set(layer.get("azimuth", []))) > 1 for layer in clip["layers"])
    for layer, reference in zip(clip["layers"], original["layers"]):
        for key in ("samples", "alpha", "azimuth", "cells", "vertical", "count"):
            assert layer.get(key) == reference.get(key)
        stride = layer["count"] * 6
        assert len(layer["samples"]) == (clip["frames"] + 1) * stride
        assert layer["samples"][:stride] == layer["samples"][-stride:]
        sprite = files[layer["sprite"] + ".png"]
        if layer.get("cells"):
            assert layer["columns"] == 4 and len(set(layer["cells"])) > 8
            assert layer["color"] == [1, 1, 1]
            assert sprite == vfx_flow.atlas(layer["form"], tuple(reference["color"]))
    plugin = "Plugins/AssetStudioVFX/"
    descriptor = json.loads(files[plugin + "AssetStudioVFX.uplugin"])
    assert descriptor["Modules"][0]["Type"] == "Runtime"
    sources = plugin + "Source/AssetStudioVFX/"
    assert sources + "AssetStudioVFX.Build.cs" in files
    assert sources + "Private/AssetStudioEffect.cpp" in files
    assert sources + "Public/AssetStudioEffect.h" in files
    assert sources + "Private/AssetStudioSurfaceEffect.cpp" in files
    assert sources + "Public/AssetStudioSurfaceEffect.h" in files
    assert "import_niagara.py" in files and "layers.json" in files
    compile(files["import_effect.py"], "import_effect.py", "exec")
    assert "Attach And Trigger" in files["README.txt"].decode()


def test_no_fixed_camera_picture():
    """Every layer plays in 3D: art layers as meshes, nothing baked into spatial.png."""
    item = form("portal", "portal")
    item["graph"]["design"]["frames"] = 6
    files, clip = export(item)
    assert "spatial.png" not in files
    assert any(layer.get("art") for layer in clip["layers"])
    legacy = json.loads(files["layers.json"])
    assert "spatial" not in [layer["id"] for layer in legacy["layers"]]


def test_classic_custom_sprite_and_non_looping_endpoint():
    item = synthetic("strike")
    design = item["graph"]["design"]
    design.update(surface="classic", loop=False)
    texture = vfx_design.textures()["flake"]
    item["graph"]["layers"][0]["texture"] = {"url": texture}
    files, clip = export(item)
    layer = clip["layers"][0]
    assert not clip["loop"] and "texture" not in layer and "cells" not in layer
    assert files[layer["sprite"] + ".png"] == base64.b64decode(texture.split(",")[1])
    assert layer["samples"] == vfx_native.scene(item)["layers"][0]["samples"]


def test_rain_exports_paired_endpoints_for_constant_and_variable_counts():
    item = roof_rain()
    graph = item["graph"]
    graph["design"]["frames"] = 12
    for variable in (False, True):
        if variable:
            for layer in graph["layers"]:
                layer["nodes"][0]["keys"]["count"] = [
                    dict(frame=0, value=12), dict(frame=6, value=36)
                ]
        files, clip = export(item)
        drops, rings = clip["layers"]
        assert clip["spatial"] and clip["surface"] == "flow"
        assert (drops["motion"], drops["form"], rings["motion"]) == ("fall", "drop", "splash")
        assert drops["landing"] == rings["landing"]
        assert set(drops["landing"][1::3]) == {0, clip["roof"]["height"]}
        stride = drops["count"] * 3
        assert len(drops["landing"]) == stride * (13 if variable else 1)
        assert drops["landing"][:stride] == drops["landing"][-stride:]
        assert drops["lift"] == 0.015 and rings["lift"] == 0.024
        assert "Rain Trace Channel" in files["README.txt"].decode()
        if variable:
            assert drops["landing"][:stride] != drops["landing"][6 * stride : 7 * stride]

    graph["design"]["spatial"] = False
    _, clip = export(item)
    assert all("landing" not in layer for layer in clip["layers"])
