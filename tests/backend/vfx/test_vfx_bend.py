"""Layers that bend the picture behind them move it without folding it over: nothing behind them shows twice. Needs Edge or
Chrome and Node."""

import io

import numpy as np
import pytest
from glb_fixture import pack_glb
from PIL import Image
from vfx_designs import synthetic

from core_daemon.vfx import stage
from core_daemon.vfx.compile import compile_design

SIZE = (640, 400)


def ramp(corners) -> bytes:
    """A shining wall that grows brighter from its first two corners to the other two."""
    places = np.array(corners, "<f4")
    shades = np.array([[.01] * 3, [.01] * 3, [1] * 3, [1] * 3], "<f4")
    data = places.tobytes() + shades.tobytes() + np.array([0, 1, 2, 2, 1, 3], "<u2").tobytes()
    return pack_glb({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "extensionsUsed": ["KHR_materials_unlit"],
        "materials": [{"doubleSided": True, "extensions": {"KHR_materials_unlit": {}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2, "material": 0}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 48},
                        {"buffer": 0, "byteOffset": 96, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": places.min(0).tolist(), "max": places.max(0).tolist()},
                      {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                      {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}]}, data)


# The same band three metres up, seen nearly from its edge, from above, and small: where it is narrow in the picture, it has less room to move things in.
VIEWS = {
    "from the side": ((0, 3.65, 3.6), (0, 3.3, 0), 1, [[-9, 1.2, -1.2], [9, 1.2, -1.2], [-9, 5.3, -1.2], [9, 5.3, -1.2]]),
    "from above": ((0, 8.95, .1), (0, 1.95, 0), 1, [[-6, 2.05, 2.8], [6, 2.05, 2.8], [-6, 2.05, -2.8], [6, 2.05, -2.8]]),
    "small": ((0, 5.35, .1), (0, 2.95, 0), .3, [[-3, 2.25, 1.3], [3, 2.25, 1.3], [-3, 2.25, -1.3], [3, 2.25, -1.3]]),
}


@pytest.mark.parametrize("view", VIEWS)
def test_what_is_behind_a_bending_band_is_moved_and_never_shown_twice(page_browser, view):
    eye, target, scale, corners = VIEWS[view]
    graph = synthetic("melee_slash")["graph"]
    band = {**graph, "layers": [layer for layer in graph["layers"] if (layer.get("look") or {}).get("blend") == "refract"]}
    with stage.stage(effects=[stage.Effect(compile_design(band).pack(), {"y": 3, "scale": scale})], actors=[stage.Actor(ramp(corners))], eye=eye, target=target) as shot:
        def picture(**more):
            return np.asarray(Image.open(io.BytesIO(shot(6, *SIZE, **more))).convert("RGB"), float).mean(2)[::-1]
        plain, bent = picture(without=band["layers"][0]["id"]), picture()
    rows = np.arange(SIZE[1])
    assert (np.diff(plain[:, ::40], axis=0) >= 0).all() and np.ptp(plain[:, 0]) > 100  # each brightness stands at one height only
    # The row of the wall that every pixel shows.
    shown = np.stack([np.interp(bent[:, x], plain[:, x], rows) for x in range(0, SIZE[0], 4)], 1)
    moved = np.abs(shown - rows[:, None]).max()
    back = (np.maximum.accumulate(shown, 0) - shown).max()
    # One step of brightness covers up to three rows.
    assert moved > 3 and back < 7, (moved, back)
