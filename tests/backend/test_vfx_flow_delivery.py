"""Motion, timing, authored transparency and portable engine data."""

import copy
import io
import json
import math
import zipfile

from PIL import Image
import pytest
from vfx_designs import form, synthetic, band
from core_daemon import vfx_design as design, vfx_native, vfx_flow


def test_alpha_is_not_scale_and_is_restorable():
    graph = band("grid")["graph"]
    layer = next(l for l in graph["layers"] if l["motion"] == "burn")
    full = copy.deepcopy(graph)
    layer["nodes"][0]["keys"]["opacity"] = [
        dict(frame=0, value=0.01),
        dict(frame=25, value=1),
    ]

    def sample(g):
        return next(
            l for l in design.sample(g, [1, 0.2, 0.01]) if l["id"] == layer["id"]
        )

    first, second = sample(graph), sample(full)
    assert first["frames"] == second["frames"]
    assert first["alpha"][0] == first["alpha"][-1] == 0.01
    assert len(set(first["azimuth"])) == len(first["azimuth"])
    assert first["cells"][0] == first["cells"][-1]
    assert len(set(first["cells"])) >= 12
    assert len(set(second["alpha"])) == 1
    saved = copy.deepcopy(graph)
    saved["design"].pop("surface")
    saved["design"].pop("spatial", None)
    for item in saved["layers"]:
        for key in ("volume", "atmosphere", "art", "solid", "ignition", "smokeCover"):
            item.pop(key, None)
    assert "cells" not in sample(saved) and "alpha" not in sample(saved)
    for key in ("volume", "ignition", "smokeCover"):
        layer.pop(key, None)
    layer["texture"] = {"url": design.textures()["petal"]}
    assert "cells" not in sample(graph)
    graph["design"]["surface"] = "../../image"
    with pytest.raises(ValueError):
        design.validate(graph)


def test_meteor_arrives_head_first():
    g = form("comet_meteor", "meteor")["graph"]
    g["design"]["event"] = 28
    comet = next(l for l in design.sample(g, [1, 1, 1]) if l["shape"] == "comet")
    x, y, _, a, _, length = comet["frames"][28][0]
    assert math.sin(a) < 0 and math.cos(a) < 0
    assert abs(x - 0.375 * length * math.sin(a)) < 0.001
    assert abs(y + 0.375 * length * math.cos(a) - 0.24) < 0.08


def test_timing_and_color_survive_all_engine_packages():
    item = form("portal", "portal")
    item["intensity"] = 0.7
    item["graph"]["design"]["frames"] = 30
    node = next(l for l in item["graph"]["layers"] if l["shape"] == "coil")["nodes"][0]
    node["keys"]["opacity"] = [
        dict(frame=0, value=0),
        dict(frame=8, value=0.9),
        dict(frame=29, value=0),
    ]
    for target in ("godot", "unity", "unreal"):
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, target))) as archive:

            def get(suffix):
                return archive.read(
                    next(p for p in archive.namelist() if p.endswith(suffix))
                )

            assert json.loads(get("source.json"))["graph"] == item["graph"]
            if target == "unreal":
                d = json.loads(get("layers.json"))
                l = next(l for l in d["layers"] if l.get("shape") == "coil" and l.get("tintedAtlas"))
                assert l["opacity"] == 1
                content = get(l["id"] + ".png")
                assert b'link(sample, "RGB"' in get("import_niagara.py")
            else:
                if target == "unity":
                    assert b"_FrameAlpha" in get("Flow.shader")
                    d = json.loads(get("motion.json"))
                else:
                    script = get("effect.gd").decode()
                    d = json.loads(script.split("const CLIP = ")[1].splitlines()[0])
                # The coil is an art layer (a portal's throat): real meshes with the effect
                # material carry its colour; its opacity curve is the same.
                l = next(l for l in d["layers"] if l["form"] == "coil")
                assert l["alpha"][8] == pytest.approx(0.63) and l["alpha"][0] == 0
                assert l["mesh"] and l["quads"] is False and "cells" not in l
                assert len(l["paint"]) == 3 and len(set(l["paint"])) > 1
                continue
            with Image.open(io.BytesIO(content)) as image:
                r, g, b, a = image.split()
                assert g.tobytes() != r.tobytes() and a.getbbox() and b.getbbox()
                if target == "unreal":
                    size = image.width // d["side"]
                    assert not a.crop((0, 0, size, size)).getbbox()
                else:
                    assert image.size == vfx_flow.raw("coil").size


def test_explicit_layout_controls_spread():
    def spread(g):
        l = next(l for l in design.sample(g, [1, 0.4, 0.1]) if l["shape"] == "flame")
        xs = [p[0] for p in l["frames"][24]]
        return max(xs) - min(xs)

    assert spread(synthetic("campfire")["graph"]) == 0
    assert spread(band("grid")["graph"]) > 0.65
