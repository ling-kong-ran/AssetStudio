"""Models of known size, rows of a scene, and a pinhole camera of its own to judge the baked one with."""
from __future__ import annotations

import base64
import copy
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from glb_fixture import GlbBuilder, quaternion, rotation
from PIL import Image
from vfx_designs import synthetic

import ui_documents
from core_daemon import motion_edit, motion_library, ui_vector
from core_daemon import presets as library_folder
from core_daemon.scene_design import camera, engines, schema
from core_daemon.scene_design.engines import godot
from core_daemon.sound_design import deal, library
from core_daemon.sound_design import files as sound_files
from places import ROOT

FIGURE = ROOT / "bridges/mannequins/male_mannequin.glb"
ROOMS = Path(library_folder.__file__).parent / "bundled/set"
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
# Quickly built: an open floor under an even sky and one sun.
PLAIN = {
    "sky": {"type": "colors", "top": "#d3d7dc", "horizon": "#c2c7cd", "ground": "#8b8e92", "strength": 250},
    "lights": [{"id": "key", "type": "sun", "kelvin": 5600, "strength": 900, "at": [-4, 7, 6], "to": [0, 1, 0], "size": 2, "shadow": True}],
    "ground": {"material": {"color": "#9b9ea2", "rough": .85, "metal": 0}, "size": 60}, "finish": {"exposure": 8.5}}
SIDES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def shown(*frames, side=48) -> list[dict]:
    """Pictures of these frames as the window sends them along with a request for a change, each of another grey."""
    rows = []
    for frame in frames:
        data = io.BytesIO()
        Image.new("RGB", (side, 27), (frame % 256,) * 3).save(data, "PNG")
        rows.append({"frame": frame, "image": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()})
    return rows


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
    kept = {k: fields.pop(k) for k in ("lens", "move", "blend", "pose") if k in fields}
    return {"id": ident, "name": ident, "from": start, "lens": {"mm": mm}, **({} if "pose" in kept else {"frame": {**framing, **fields}}), **kept}


def scene(actors=(), shots=None, items=(), **fields):
    made = schema.blank(name="Test", actors=list(actors), items=list(items), **{"set": copy.deepcopy(PLAIN), **fields})
    if shots:
        made["shots"] = shots
    wrong = schema.problems(made)
    assert not wrong, wrong
    return made


def exported(store, made, target="godot", kind="project", *, ident="scene-test", title=None, **more):
    """What `engines.export` answers, with its manifest as `said`."""
    done = engines.export(store, made, target, kind, title=title or made["name"], ident=ident, **more)
    return {**done, "said": json.loads(Path(done["manifestPath"]).read_text(encoding="utf-8"))}


def bare_engine(monkeypatch, target="blender"):
    """An engine that can show neither effects nor interfaces, under the name of `target`."""
    monkeypatch.setitem(engines.ENGINES, target, SimpleNamespace(**{**vars(godot), "PLAYS": frozenset()}))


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


# ------------------------------------------------------------------------------------------- whole scenes to send to engines
def tone(store, name, pitch, seconds=.1):
    t = np.arange(round(48000 * seconds)) / 48000
    return library.add_file(store, data=sound_files.encode_wav((.4 * np.sin(2 * np.pi * pitch * t) * np.exp(-2 * t / seconds))[:, None], 48000), name=name, category="sfx")


def moving(store, *motions):
    """The figure of the app with motions of its library, one clip after the other."""
    body = store.import_path(FIGURE, skeleton_standard="assetstudio_mannequin")["id"]
    return motion_library.pack_clips_into_glb(store, body, [{"name": slug, "presetId": slug} for slug in motions])["asset"]["id"]


def courtyard(store):
    """Out of doors: two figures of one model that move differently, a chest, effects at bones and free, sounds, speech over the picture,
    three shots with two cuts, hills with a wall, haze and things dealt out."""
    figure, chest = moving(store, "walk_cycle", "casual_idle_breath"), store.import_bytes(box((1.2, .8, .7), grey=.3), "chest")["id"]
    steps, bell = [tone(store, name, pitch) for name, pitch in (("Step 1", 200), ("Step 2", 260))], tone(store, "Bell", 880, 1.5)
    talk = ui_vector.save_document(store, ui_documents.dialogue())["projectId"]
    deals = [{"id": "steps", "name": "Steps", "audioIds": [one["id"] for one in steps], "when": {"type": "contacts"}, "volume": .8, "spread": 6, "seed": 1}]
    stone = {"color": "#8a7f70", "rough": .9, "metal": 0}
    made = scene(
        [actor("guard", figure, name="Guard", role="character", x=-1.5, z=-1, rotation=25, speed=1.25, loop=True, startFrame=12, sounds=deals),
         actor("guest", figure, name="Guest", role="character", x=1.4, z=.6, rotation=-140, scale=.9, clipIndex=1, speed=.75, loop=True),
         actor("chest", chest, name="Guest", role="prop", x=.2, z=-1.8, rotation=30, pivot=[.1, 0, 0])],
        [shot("wide", 0, 35, fill=.7, side=20, tilt=8, move={"to": {"lens": {"mm": 60}, "frame": {"side": 50}}, "ease": "smooth"}),
         shot("close", 50, 85, fill=.9, side=-30, subjects=["guest"]),
         shot("after", 80, 40, fill=.6, side=10, tilt=15, follow="always", subjects=["guard", "chest"])],
        [effect("glow", "lasting_aura", name="Glow", scale=.4, x=0, y=.1, socketBinding={"actorId": "guard", "boneName": "RightHand", "mode": "follow"}, startFrame=20),
         effect("line", "held_lines", name="Line", x=.5, y=1, startFrame=30, pointBindings=[
             {"point": "a", "actorId": "guard", "boneName": "LeftHand"}, {"point": "b", "actorId": "chest", "boneName": schema.WHOLE, "offset": [0, .8, 0]}]),
         effect("burst", "area_burst", name="Burst/院子", x=2.5, z=-2, rotation=40, scale=.6, intensity=.8, startFrame=60)],
        fps=30, frames=120, frame={"width": 960, "height": 540}, ui=[{"id": "talk", "projectId": talk, "artboardId": "dialogue", "from": 55, "to": 100, "order": 0}],
        set={"sky": {"type": "colors", "top": "#6f8fb8", "horizon": "#d8c9b0", "ground": "#6b6255", "strength": 5000},
             "lights": [{"id": "key", "type": "sun", "kelvin": 4800, "strength": 30000, "at": [-6, 7, 5], "to": [0, 0, 0], "size": .2, "shadow": True}],
             "ground": {"size": 120, "material": {"color": "#7d715f", "rough": .95, "metal": 0}, "relief": {"flat": 16, "height": 5, "scale": 24, "sharp": .4, "seed": 3}},
             "back": {"radius": 45, "height": 9, "bend": 6, "material": {"color": "#a39c90", "rough": .9, "metal": 0}},
             "haze": {"color": "sky", "density": .01, "falloff": .1}, "finish": {"exposure": 13, "bloom": .2, "vignette": .25},
             "spread": [{"solid": {"shape": "box", "size": [.6, 1.1, .5], "edge": .05, "uneven": .5, "material": stone, "seed": 4}, "count": 40, "area": [7, 30], "gather": .5, "size": [.6, 1.8],
                         "sink": .2, "align": True, "seed": 2}]})
    made["audioClips"] = [deal.clip(bell, "bell", 5, .7), *deal.dealt(store, made)["audioClips"]]
    return checked(made)


def studio(store):
    """Indoors, with nothing but lamps: a turning thing, an effect that stays where a hand was, a lens that blurs what is not meant."""
    figure, stand = store.import_bytes(walker(1.5, 3), "Walker")["id"], store.import_bytes(box((.5, .9, .5), grey=.6), "stand")["id"]
    gong = tone(store, "Gong", 110, 1)
    made = scene(
        [actor("one", figure, name="A.B: C", role="character", x=.6, z=-1.2, rotation=90, startFrame=8), actor("two", stand, name="A.B: C", x=-.8, z=.4, scale=1.3)],
        [shot("near", 0, 70, fill=.8, side=-25, tilt=5, lens={"mm": 70, "sensor": 18, "fStop": 2.8, "focus": "subject"}, subjects=["one"]),
         shot("round", 36, 28, fill=.5, side=30, blend=12)],
        [effect("spark", "lightning", name="Spark", scale=.5, startFrame=24, socketBinding={"actorId": "one", "boneName": "LeftHand", "mode": "detach_at_start"})],
        fps=24, frames=72, frame={"width": 640, "height": 640}, audioClips=[deal.clip(gong, "gong", 0, 1.2, muted=True), deal.clip(gong, "again", 40, .5)],
        set={"sky": {"type": "colors", "top": "#20242c", "horizon": "#15181d", "ground": "#0b0b0c", "strength": 20},
             "lights": [{"id": "key", "type": "area", "kelvin": 5200, "strength": 3000, "at": [-2.5, 3.2, 2.6], "to": [0, 1, 0], "size": 1.2, "shadow": True},
                        {"id": "edge", "type": "spot", "color": "#7ca4ff", "strength": 2500, "at": [2.6, 3.4, -2.2], "to": [0, 1, 0], "angle": 60, "size": .3, "shadow": True},
                        {"id": "bulb", "type": "point", "kelvin": 2700, "strength": 200, "at": [1.8, 1.4, 1.6], "size": .1, "shadow": False}],
             "ground": {"size": 14, "material": {"color": "#8b8a88", "rough": .6, "metal": 0}}, "finish": {"exposure": 7.5}})
    return checked(made)


def mill() -> bytes:
    """A post with a wheel that goes round in steps of 120 degrees, jumps up once and swells: no bones, but every kind of motion."""
    glb, faces = GlbBuilder(), [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])]
    post, sail = (CORNERS - [.5, 0, .5]) * [.3, 1.2, .3], (CORNERS - .5) * [1.4, .25, .1]
    wheel = glb.primitive({"pos": sail, "faces": faces}, material=1, targets=[{"POSITION": glb.accessor(np.sign(sail) * [0, .15, .05])}])
    clock, jump = glb.accessor(np.array([0., 1, 2, 3])), glb.accessor(np.array([0., 1.5]))
    ways = [("rotation", clock, [quaternion((0, 0, 1), 120 * i) for i in range(4)], "LINEAR"), ("translation", jump, [[0, 1.3, .25], [0, 1.6, .25]], "STEP"),
            ("weights", clock, [0., 1, 0, 0], "LINEAR")]
    grey = [{"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*rgb, 1], "metallicFactor": 0, "roughnessFactor": .6}} for name, rgb in (("Post", (.2, .2, .22)), ("Sail/帆", (.7, .25, .1)))]
    clip = {"name": "turn/转 🎡", "channels": [{"sampler": i, "target": {"node": 1, "path": path}} for i, (path, *_) in enumerate(ways)],
            "samplers": [{"input": at, "output": glb.accessor(np.asarray(rows, float)), "interpolation": how} for _, at, rows, how in ways]}
    return glb.pack([{"name": "post", "mesh": 0, "children": [1]}, {"name": "wheel/轮", "mesh": 1, "translation": [0, 1.3, .25]}],
                    [glb.primitive({"pos": post, "faces": faces}, material=0), wheel], materials=grey, animations=[clip])


def hall(store):
    """A room of the app with walls and a roof and nobody in it: two mills of one name turn, and one long shot goes by in an upright picture."""
    body = store.import_bytes(mill(), "Mill")["id"]
    stands = [actor("left", body, name="风车 / Mill 🎡", x=-1.3, z=-2, rotation=15, loop=True, speed=.5), actor("right", body, name="风车 / Mill 🎡", x=1.1, z=-3.5, rotation=-20, scale=1.4, startFrame=30)]
    room = json.loads((ROOMS / "stone_hall/payload.json").read_text(encoding="utf-8"))
    pose = {"position": [1.8, 1.5, 5.5], "target": [0, 1.4, -2]}
    return checked(scene(stands, [shot("long", 0, 24, pose=pose, move={"to": {"pose": {"position": [-1.6, 1.9, 2.5]}}, "ease": "smooth"})], fps=24, frames=240, frame={"width": 540, "height": 960}, set=room))


def checked(made):
    wrong = schema.problems(made)
    assert not wrong, wrong
    return made
