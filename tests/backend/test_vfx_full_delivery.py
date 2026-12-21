"""Coverage for a finished design from the preset payload to GLB and Unity inputs.
A preset is its layered design; the GLB is that design (vfx_design.build). The designs come from the content pack when
there is one and from synthetic designs always (vfx_designs.py)."""

from copy import deepcopy
import zipfile
from pathlib import Path

import numpy as np
import pytest

from core_daemon import (
    publish,
    vfx_export,
    vfx_library,
)
from core_daemon.motion_edit import _load_glb, _read_accessor
from core_daemon.production import _validate_vfx_bake_items
from core_daemon.store import Problem, file_digest
from vfx_designs import content_pack, mask, pack_designs, pack_gas, pack_params, synthetic, textured  # noqa: F401


@pytest.mark.parametrize("key", pack_params())
def test_pack_presets_are_stored_designs(key):
    graph, doc = pack_designs()[key]["graph"], pack_designs()[key]["doc"]
    assert doc["family"] == "vfx" and doc["meta"]["kind"]
    assert vfx_library.facts(graph) == {k: doc["meta"][k] for k in ("loop", "frames", "event", "volumes")}
    payload = next((content_pack() / "vfx" / key).glob("payload.*"))
    if any("texture" in layer for layer in graph["layers"]):
        # A design with pictures is a zip of design.json and one PNG per textured layer.
        assert payload.suffix == ".zip"
        with zipfile.ZipFile(payload) as packed:
            for layer in graph["layers"]:
                if "texture" in layer:
                    assert f"textures/{layer['id']}.png" in packed.namelist()
                    assert layer["texture"]["url"].startswith("data:image/png;base64,")
    else:
        assert payload.suffix == ".json"


def export_and_unity_inputs(tmp_path, item, graph):
    (item,) = _validate_vfx_bake_items([{**item, "graph": graph}])
    assert item["graph"] == graph
    file = vfx_export.compile_vfx([item], tmp_path / "scene.glb")
    glb = _load_glb(file)
    doc = glb.gltf
    assert doc["meshes"]
    assert all(len(skin["joints"]) <= 64 for skin in doc.get("skins", []))
    assert len(doc["animations"]) == 1
    for track in doc["animations"][0]["samplers"]:
        data = _read_accessor(glb, track["output"])
        assert len(data) == 180 and np.isfinite(data).all()
    materials, files = publish._unity_vfx_inputs(file, tmp_path / "project", Path("Assets"), tmp_path)
    assert {m["name"] for m in materials} == {m["name"] for m in doc["materials"]}
    assert all(f.is_file() for f in files)
    authored = deepcopy(item)
    authored.update(color="#46bbde", scale=0.76, startFrame=12)
    # A layer that names a gas volume cannot take a picture, so the first one that does not gets it.
    index = next((i for i, each in enumerate(authored["graph"]["layers"]) if "volume" not in each), None)
    if index is not None:
        authored["graph"]["layers"][index]["texture"] = {**mask("ripple"), "strength": 0.5, "tile": 2, "alphaFromLuma": False}
    (edited,) = _validate_vfx_bake_items([authored])
    assert edited["color"].lower() == "#46bbde"
    changed = _load_glb(vfx_export.compile_vfx([edited], tmp_path / "edited.glb"))
    stored = changed.gltf["scenes"][0]["extras"]["assetStudioVfx"]["items"][0]
    if index is not None:
        binding = stored["graph"]["layers"][index]["texture"]
        assert "url" not in binding and binding["tile"] == 2 and binding["strength"] == 0.5
        assert changed.gltf["images"][binding["image"]]["mimeType"] == "image/png"
    clip = changed.gltf["animations"][0]
    root = changed.gltf["scenes"][0]["nodes"][0]
    scale = next(ch["sampler"] for ch in clip["channels"] if ch["target"] == {"node": root, "path": "scale"})
    values = _read_accessor(changed, clip["samplers"][scale]["output"])
    assert values[11, 0] < 0.001 and values[12, 0] == pytest.approx(0.76)


@pytest.mark.parametrize("name", ["shield", "campfire"])
def test_synthetic_design_exports_and_has_unity_inputs(tmp_path, name):
    item = synthetic(name)
    export_and_unity_inputs(tmp_path, {"kind": item["kind"], "color": item["color"], "assetId": "vfx.synthetic"}, item["graph"])


def test_textured_design_exports_and_has_unity_inputs(tmp_path):
    item = textured()
    export_and_unity_inputs(tmp_path, {"kind": item["kind"], "color": item["color"], "assetId": "vfx.synthetic"}, item["graph"])


@pytest.mark.parametrize("key", pack_params())
def test_pack_design_exports_and_has_unity_inputs(tmp_path, key, pack_gas):
    entry = pack_designs()[key]
    meta = entry["doc"]["meta"]
    export_and_unity_inputs(tmp_path, {"kind": meta["kind"], "color": meta["color"], "assetId": "vfx." + key}, entry["graph"])


@pytest.mark.parametrize("key,delay", [("orbital_beam", 90), ("plasma_shield", 0)])
def test_vfx_unreal_reference_pose(tmp_path, key, delay):
    designs = pack_designs()
    if key not in designs:
        pytest.skip("no content pack next to the repository")
    try:
        publish.editor_path("blender")
    except Problem:
        pytest.skip("Blender unavailable")
    meta = designs[key]["doc"]["meta"]
    item = {"kind": meta["kind"], "color": meta["color"], "assetId": "vfx." + key, "graph": designs[key]["graph"],
            "startFrame": delay}
    src = vfx_export.compile_vfx([item], tmp_path / "effect.glb")
    _, manifest = publish.unreal_bundle(src, tmp_path / "bundle", tmp_path, "glb-" + file_digest(src))
    conversion = manifest["conversion"]
    assert conversion["isVfx"] and conversion["fbx"]["actions"] > 0
