"""Models of known size, rows of a scene, and a pinhole camera of its own to judge the baked one with."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from glb_fixture import GlbBuilder, rotation
from vfx_designs import synthetic

from core_daemon import motion_edit
from core_daemon.scene_design import camera, schema

FIGURE = Path(__file__).resolve().parents[2] / "bridges/mannequins/male_mannequin.glb"
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
# Quickly built: an open floor under an even sky and one sun.
PLAIN = {
    "sky": {"type": "colors", "top": "#d3d7dc", "horizon": "#c2c7cd", "ground": "#8b8e92", "strength": 250},
    "lights": [{"id": "key", "type": "sun", "kelvin": 5600, "strength": 900, "at": [-4, 7, 6], "to": [0, 1, 0], "size": 2, "shadow": True}],
    "ground": {"material": {"color": "#9b9ea2", "rough": .85, "metal": 0}, "size": 60}, "finish": {"exposure": 8.5}}
SIDES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def box(size, low=None, grey=None) -> bytes:
    """A box of `size` metres, its lowest corner at `low`; without it the origin is under its middle. Matt if it gets a `grey`."""
    size = np.asarray(size, float)
    low = np.array([-size[0] / 2, 0, -size[2] / 2]) if low is None else np.asarray(low, float)
    glb = GlbBuilder()
    faces = [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])]
    return glb.pack([{"name": "box", "mesh": 0}], [glb.primitive({"pos": CORNERS * size + low, "faces": faces}, **({} if grey is None else {"material": 0}))],
                    **({} if grey is None else {"materials": [{"pbrMetallicRoughness": {"baseColorFactor": [grey, grey, grey, 1], "metallicFactor": 0}}]}))


def walker(metres=4.0, seconds=4.0) -> bytes:
    """The figure of the app going `metres` along z, with its left arm turning."""
    doc = motion_edit._load_glb(FIGURE.read_bytes())
    nodes, times = doc.gltf["nodes"], np.linspace(0, seconds, 9)
    named = {n.get("name"): i for i, n in enumerate(nodes)}
    clip = {"name": "walk", "samplers": [], "channels": []}
    clock = motion_edit._append_float32_accessor(doc, times, "SCALAR")
    ways = {("Mannequin", "translation", "VEC3"): [[0, 0, metres * u] for u in np.linspace(0, 1, 9)],
            ("LeftArm", "rotation", "VEC4"): [motion_edit._euler_xyz_deg_to_quat(0, 0, 80 * math.sin(3 * t)) for t in times]}
    for (name, path, kind), rows in ways.items():
        clip["channels"].append({"sampler": len(clip["samplers"]), "target": {"node": named[name], "path": path}})
        clip["samplers"].append({"input": clock, "interpolation": "LINEAR",
                                 "output": motion_edit._append_float32_accessor(doc, np.asarray(rows, float), kind)})
    doc.gltf["animations"] = [clip]
    return motion_edit._dump_glb(doc)


def actor(ident, asset, **fields):
    return {"id": ident, "assetId": asset, "name": ident, "role": "prop", "x": 0, "y": 0, "z": 0, "rotation": 0, "scale": 1, "pivot": [0, 0, 0],
            "clipIndex": 0, "speed": 1, "loop": False, "startFrame": 0, "visible": True, **fields}


def effect(ident, design="shield", **fields):
    made = synthetic(design)
    return {"id": ident, "assetId": "designed." + ident, "name": made["name"], "category": made["category"], "color": made["color"], "vfx": made["graph"],
            "x": 0, "y": 0, "z": 0, "rotation": 0, "scale": 1, "intensity": 1, "startFrame": 0, "visible": True, **fields}


def shot(ident="one", start=0, mm=50, **fields):
    framing = {"fill": .8, "side": 0, "tilt": 0, "follow": "start"}
    kept = {k: fields.pop(k) for k in ("move", "blend", "pose") if k in fields}
    return {"id": ident, "name": ident, "from": start, "lens": {"mm": mm}, **({} if "pose" in kept else {"frame": {**framing, **fields}}), **kept}


def scene(actors=(), shots=None, items=(), **fields):
    made = schema.blank(name="Test", actors=list(actors), items=list(items), **{"set": copy.deepcopy(PLAIN), **fields})
    if shots:
        made["shots"] = shots
    wrong = schema.problems(made)
    assert not wrong, wrong
    return made


def eye(track, frame):
    """(place, axes right/up/back as columns, degrees) of a baked frame."""
    here = camera.at(track, frame)
    return np.array(here["position"]), rotation(here["rotation"]), here["fov"]


def projected(track, frame, points):
    """Where points are in the picture, [right, up] from -1 to 1, by the rule of a pinhole."""
    place, axes, fov = eye(track, frame)
    local = (np.asarray(points) - place) @ axes
    assert (local[:, 2] < 0).all(), "behind the camera"
    high = -local[:, 2] * math.tan(math.radians(fov) / 2)
    return np.stack([local[:, 0] / high / (track["width"] / track["height"]), local[:, 1] / high], 1)
