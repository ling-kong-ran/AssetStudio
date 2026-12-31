"""The format of a scene: its fields, the check, and the text that explains it to the model that directs."""

from __future__ import annotations

import copy
import functools
import json
import math
from pathlib import Path
from typing import Any, Iterable

from ..formats import (EASES, SpecError, check, check_fields, choice, fail, fields_in_words, flag, group, integer, noting, number, real, ref,
                       rows, text, variant, vector, within, words)
from ..i18n import tr
from ..store import Problem
from ..vfx.schema import CATEGORIES

VERSION = 2
LONGEST = 1_000_000  # frames, more than an hour at the highest rate
SENSOR = 24.0  # mm, the height of a full frame
ROLES = ("character", "prop", "environment")
SOUNDS = ("sfx", "ambient", "voice")
HOLDS = ("follow", "detach_at_start")
FOLLOWS = ("start", "always")
EASED = tuple(e for e in EASES if e != "hold")
SKY_SUN = "sky-sun"  # the sun that belongs to the sky, in the list of lamps of a built set
LOOKS = dict(sun=3, point=6, spot=1, area=2)  # pictures of its surroundings that the shadow of a lamp needs (LOOKS in src/scene/picture/lights.ts)
MOST_LOOKS = 45  # of all lamps of a set; with the sun of the sky they just fit into one material
WHOLE = "Root"  # as a bone: the actor itself, where it stands

ACTOR = ref("actor", "id of an actor", "")
BONE = text(None, f"name of a bone of that actor, or {WHOLE} for the actor itself")
COLOR = dict(type="color")


def color(help, **k):
    return dict(COLOR, help=help, **k)


def metres(size, help, **k):
    return vector(-1000, 1000, size, help, "m", **k)


# -------------------------------------------------------------------------------------------------------------- things
SOUND_IDS = dict(type="names", most=None, said="list of text", help="sounds of the library")


def sounds(markers: str, **when):
    """The sounds of a row. `markers`: what gives its moments their names."""
    return rows(dict(
        id=text(80, "names it inside its row"),
        name=text(None, "for people", optional=True),
        audioIds=dict(SOUND_IDS, help="sounds of the library that take turns, so that no moment sounds like the one before. Empty while the sound is missing"),
        request=text(None, "a sound that is still missing, in words. Needed while audioIds is empty", optional=True),
        when=variant({"start": {}, **when, "marker": dict(name=text(None, f"one of {markers}"))}, "the moments at which one of them plays"),
        delay=integer(-LONGEST, LONGEST, "from the moment to the sound; negative lets it begin before", "frames", optional=True, standard=0),
        volume=number(0, 1.5, "of the strongest moment, 1 as the sound was made"),
        spread=number(0, 24, "up to this much quieter: half of it by how weak the moment is next to the strongest, half by chance. 0 plays all alike", "dB"),
        seed=integer(0, 1_000_000, "another one deals the sounds in another order"),
    ), None, "what is heard because of this row", least=0, once="id", optional=True)


ROW = dict(
    id=text(80, "names the row inside the scene; actors and items share the names"),
    assetId=text(160, "what it shows"),
    name=text(None, "for people"),
    x=number(-1000, 1000, "to the right, seen from the front", "m"),
    y=number(-1000, 1000, "up", "m"),
    z=number(-1000, 1000, "towards the front of the scene", "m"),
    rotation=number(-3600, 3600, "around the vertical axis, to its own left. At 0 its front looks along z", "deg"),
    scale=number(0.0001, 10000, "1 is the size it was made in", "times"),
    visible=flag("false leaves it out of every picture and every engine"),
    startFrame=integer(0, LONGEST, "when its motion, effect or sound begins", "frames"),
)

ACTORS = rows(dict(
    **ROW,
    role=choice(ROLES, "what it is to the camera: a shot of everything leaves out what is environment", optional=True),
    pivot=vector(-1e6, 1e6, 3, "the point of the model, in its own units and before scaling, that is put at x, y, z. [0, 0, 0] is the origin it was made with"),
    clipIndex=integer(0, 999, "which of its motions plays, counted from 0"),
    speed=number(0.05, 20, "of the motion", "times"),
    loop=flag("the motion begins again at its end; false holds the last pose"),
    clipName=text(None, "", optional=True),
    events=rows(dict(name=text(None, ""), frame=integer(0, LONGEST, "after its startFrame", "frames"), socket=text(None, "bone it happens at", optional=True)), None,
                "moments of its motion that effects and sounds can start from", least=0, once="name", optional=True),
    # contacts is measured in steps.py
    sounds=sounds("its events", contacts={}),
), None, "models with their motions", least=0, once="id")

ITEMS = rows(dict(
    **ROW,
    category=choice(CATEGORIES, "", optional=True),
    color=color("turns the colours of the design to this one; left out they stay as designed", optional=True),
    intensity=number(0, 2, "brightness, 1 as designed"),
    socketBinding=group(dict(actorId=ACTOR, boneName=BONE, mode=choice(HOLDS, "stays with the bone, or stays where the bone was at startFrame")),
                        "held by an actor. x, y, z then count from the bone, along its axes", optional=True),
    pointBindings=rows(dict(point=text(64, "an outside point of the design"), actorId=ACTOR, boneName=BONE,
                            offset=vector(-100, 100, 3, "along the axes of the bone", "m", optional=True)), None,
                       "actors that move the outside points of the effect", least=0, once="point", optional=True),
    bodyBindings=rows(dict(body=text(64, "an outside model of the design"), actorId=ACTOR), None,
                      "actors that layers of the effect lie on or leave", least=0, once="body", optional=True),
    triggerEvent=group(dict(actorId=ACTOR, eventName=text(None, ""), marker=text(None, "moment of the effect that meets the event, else its start", optional=True),
                            frameOffset=integer(-LONGEST, LONGEST, "", "frames", optional=True)), "the event of an actor it was timed to", optional=True),
    quality=choice(("low", "medium", "high"), "", optional=True),
    anchor=choice(("preview",), "", optional=True),
    tags=dict(type="names", most=None, said="list of text", help="", optional=True),
    description=dict(type="words", most=None, said="text", help="", optional=True),
    sounds=sounds("the markers of its design"),
    vfx=dict(type="design", said="the design of the effect | null", help="null while it cannot be opened", optional=True, nullable=True),
    originPreset=text(160, "", optional=True),
    previewOnly=flag("", optional=True),
    previewWatermarked=flag("", optional=True),
    vfxWithheld=flag("the design is not shown here", optional=True),
    vfxProtected=dict(type="design", said="sealed design", help="", optional=True),
    unavailable=dict(type="design", said="why the design cannot be opened now", help="", optional=True),
), None, "effects", least=0, once="id")

AUDIO = rows(dict(
    id=ROW["id"], audioId=text(128, "sound of the library"), name=ROW["name"], url=text(1024, "where the app plays it from"),
    startFrame=ROW["startFrame"], durationSec=number(0.001, 1_000_000, "", "s"), volume=number(0, 1.5, ""), muted=flag(""),
    category=choice(SOUNDS, ""),
    prompt=dict(type="words", most=None, said="text", help="", optional=True),
    waveform=dict(type="numbers", most=512, said="list of numbers", help="for drawing", optional=True),
    by=group(dict(row=text(80, "id of an actor or effect"), sound=text(80, "id of one of its sounds")),
             "it was dealt from `sounds` and is replaced when they are dealt again. Without it a person put it there, and it stays", optional=True),
), None, "sounds on the time line", least=0, once="id")

CUES = rows(dict(
    id=ROW["id"], startFrame=ROW["startFrame"], name=ROW["name"], request=text(None, "the sound that is wanted, in words"),
), None, "places where a sound is still missing that belongs to no row", least=0, once="id", optional=True)

UI = rows({
    "id": ROW["id"], "projectId": text(160, "interface project"), "artboardId": text(160, "artboard of that project"),
    "from": integer(0, LONGEST, "first frame it is seen", "frames"), "to": integer(1, LONGEST, "first frame it is gone", "frames"),
    "order": integer(-1000, 1000, "the higher one covers the lower one"),
}, None, "interfaces over the picture", least=0, once="id")

# -------------------------------------------------------------------------------------------------------------- shots
LENS = dict(
    mm=number(8, 400, "focal length. With the same framing a short one stands close and stretches depth, a long one stands far and flattens it", "mm"),
    sensor=number(4, 100, f"height of the sensor, {SENSOR:g} when left out", "mm", optional=True, standard=SENSOR),
    fStop=number(0.7, 32, "how open the lens is; left out everything is sharp", optional=True),
    focus=dict(type="focus", said='"subject" | metres from the lens', help="what is sharp when fStop is given", optional=True, standard="subject"),
)
FRAMING = dict(
    subjects=dict(type="subjects", most=None, said='list of actor id | item id | {"actor": id, "bone": name}',
                  help="what the picture is of. A bone stands for all that hangs on it. Left out: everything in the scene that is not environment", optional=True),
    fill=number(0.02, 3, "the share of the picture's height or width that the subjects take up together, whichever is reached first; above 1 the picture cuts them", "shares"),
    height=vector(0, 1, 2, "only this part of the subjects, from..to as share of their height at that moment, 0 the feet", "shares", rising=True, optional=True, standard=[0.0, 1.0]),
    side=number(-360, 360, "where the camera stands around them: 0 in front of the first subject, 90 at its left, 180 behind. Without subjects 0 is the front of the scene", "deg"),
    tilt=number(-89, 89, "how far the camera looks down on them; negative looks up from below", "deg"),
    roll=number(-180, 180, "turns the picture; positive lets the horizon fall to the right", "deg", optional=True, standard=0.0),
    offset=vector(-0.9, 0.9, 2, "moves the subjects from the middle of the picture, [right, up] as share of its width and height", "shares", optional=True, standard=[0.0, 0.0]),
    follow=choice(FOLLOWS, "start: framed where they are when the shot begins, the camera then stands. always: it goes along with them"),
)
POSE = dict(
    position=metres(3, "where the camera stands [x, y, z]"), target=metres(3, "what it looks at"),
    roll=FRAMING["roll"],
)


def standards(fields: dict[str, Any]) -> dict[str, Any]:
    """What it means to leave out the fields that say so."""
    return {k: v["standard"] for k, v in fields.items() if "standard" in v}


def _part(fields, without=()):
    """The same fields, each of them optional: what is left out does not change."""
    return {k: dict(v, optional=True) for k, v in fields.items() if k not in without}


SHOTS = rows({
    "id": ROW["id"], "name": ROW["name"],
    "from": integer(0, LONGEST, "first frame; the shot lasts until the next one begins. The first shot begins at 0", "frames"),
    "lens": group(LENS, "the camera"),
    "frame": group(FRAMING, "the camera finds its place from what is to be seen. Either this or pose", optional=True),
    "pose": group(POSE, "the camera stands where it is put", optional=True),
    "move": group(dict(
        to=group(dict(lens=group(_part(LENS, ("sensor",)), "", optional=True), frame=group(_part(FRAMING, ("follow",)), "", optional=True),
                      pose=group(_part(POSE), "", optional=True)), "what has changed at the end of the shot, in the same places as in the shot"),
        ease=choice(EASED, "how it gets there"),
    ), "moves the camera during the whole shot", optional=True),
    "blend": integer(1, 600, "goes over from the shot before during this time. Left out it is a cut", "frames", optional=True),
}, None, "the cameras of the scene, one after the other", once="id")

# -------------------------------------------------------------------------------------------------------------- set
def picture(help, **k):
    return dict(type="picture", said="id of a picture that was added to the library", help=help, **k)


MATERIAL = group(dict(
    color=color("colour, multiplies the colour map"), rough=number(0, 1, "0 a mirror, 1 chalk"), metal=number(0, 1, ""),
    maps=group(dict(color=picture("", optional=True), normal=picture("", optional=True), rough=picture("", optional=True),
                    tile=number(0.01, 1000, "edge of the piece that repeats", "m")), "pictures that repeat. They can show that they do", optional=True),
    grain=group(dict(
        scale=number(0.001, 100, "size of the largest spots or bodies", "m"), contrast=number(0, 1, "how much they change the colour"),
        bump=number(0, 1, "how much they stand out"),
        fine=number(0, 1, "0 only the largest ones, 1 smaller and smaller ones down to grains"),
        lumps=number(0, 1, "0 spots that run into one another, 1 separate bodies pressed side by side"),
        stretch=number(1, 20, "how much longer than wide the spots are, along x", "times", optional=True, standard=1.0),
        fill=group(dict(share=number(0, 1, "of the area it covers"), color=color(""), rough=number(0, 1, ""), bump=number(0, 1, "0 level like something that has run together")),
                   "something else that lies in the low places", optional=True),
        pieces=group(dict(size=vector(0.02, 2, 2, "length and height of one", "m"), gap=number(0, 0.2, "width of the joints", "m"),
                          shift=number(0, 1, "how far each row lies beside the one before", "shares"), uneven=number(0, 1, "how much one differs from the next")),
                     "cut into pieces of one size that lie in rows, on the ground along x and on solids level", optional=True),
        seed=integer(0, 1_000_000, "another one is another pattern"),
    ), "computed unevenness that never repeats. With maps it only changes their tone over larger stretches", optional=True),
    glow=group(dict(color=color(""), strength=number(0, 100_000, "brightness of white", "cd/m2")), "light it gives by itself. It is seen and mirrored; to light what is around it needs a lamp beside it", optional=True),
), "what it is made of", called="MATERIAL")
SOLID = group(dict(
    shape=choice(("box", "cylinder", "ball"), "a cylinder stands upright"), size=vector(0.001, 1000, 3, "width, height and depth", "m"),
    edge=number(0, 100, "radius of its rounded edges, 0 sharp. More than half of its smallest size is as round as it gets", "m"),
    taper=number(0, 1, "how much narrower its top is, 1 comes to a point", optional=True, standard=0.0),
    uneven=number(0, 1, "0 whole, 1 like a lump that was broken off"), material=MATERIAL, seed=integer(0, 1_000_000, "another one breaks in another way"),
), "what stands there. What its material has in low places lies on it where it faces up", called="SOLID")
AT, TO = metres(3, "where it is"), metres(3, "where it shines")
SHINING = number(0, 200, "how large the shining surface is; a large one makes soft shadows", "m", optional=True)
REACH = number(0.01, 1000, "where its light ends", "m", optional=True)
SET = dict(
    sky=variant(dict(
        air=dict(sun=group(dict(height=number(-20, 90, "over the horizon", "deg"), side=number(-360, 360, "around the scene, 0 in front, 90 at its left", "deg")), "where the sun stands"),
                 haze=number(0, 1, "0 clear mountain air, 1 a milky sky"), strength=number(0, 20, "1 as bright as in nature", "times"),
                 clouds=group(dict(cover=number(0, 1, "share of the sky. The sun shines through a gap as long as there is one"), size=number(100, 20000, "from one to the next", "m"),
                                   height=number(100, 12000, "of their lower side", "m"), depth=number(20, 5000, "how thick the layer is", "m"), seed=integer(0, 1_000_000, "")),
                              "a layer of them", optional=True)),
        colors=dict(top=color("overhead"), horizon=color("at the horizon"), ground=color("below it"), strength=number(0, 100_000, "brightness of white in it", "cd/m2")),
        picture=dict(asset=picture("all round"), turn=number(-360, 360, "where the middle of the picture stands, 0 in front, 90 at the left of the scene", "deg"),
                     strength=number(0, 100_000, "brightness of white in it, or of 1 in a picture with more range", "cd/m2")),
    ), "what is seen behind everything, and the light that comes from it"),
    lights=rows({
        "id": ROW["id"], "type": choice(("sun", "point", "spot", "area"), "sun: parallel light from `at` towards `to`"),
        "color": color("", optional=True), "kelvin": number(1000, 20000, "colour of the light as temperature, instead of color", "K", optional=True),
        "strength": number(0, 1_000_000, "sun: lux on a surface that faces it. The others: candela"),
        "shadow": flag(f"what it costs: {', '.join(f'{k} {n}' for k, n in LOOKS.items())}. All lamps together at most {MOST_LOOKS}"),
    }, 32, "lamps beside the sky", least=0, once="id", kinds=dict(
        sun=dict(at=AT, to=TO, size=number(0, 200, "how large it looks from `to`; a large one makes soft shadows", "m", optional=True)),
        point=dict(at=AT, size=SHINING, range=REACH),
        spot=dict(at=AT, to=TO, angle=number(1, 175, "how far it opens", "deg"), size=SHINING, range=REACH),
        area=dict(at=AT, to=TO, size=number(0.01, 200, "edge of the shining square; a large one makes soft shadows", "m")),
    )),
    ground=group(dict(material=MATERIAL, size=number(1, 2000, "length of its edge", "m"),
                      relief=group(dict(flat=number(0, 1000, "radius in the middle that stays level", "m"), height=number(0, 500, "of the highest hill", "m"),
                                        scale=number(0.1, 1000, "from hill to hill", "m"),
                                        sharp=number(0, 1, "0 rounded, 1 ridges and gullies"), seed=integer(0, 1_000_000, "")), "hills around the middle", optional=True)),
                 "what everything stands on. It dissolves into what is behind it towards its edge"),
    back=group(dict(radius=number(1, 1000, "how far from the middle", "m"), height=number(0.1, 500, "", "m"),
                    bend=number(0, 500, "radius of the bend in which it rises from the ground, 0 for an edge", "m"), material=MATERIAL),
               "a wall all round, seen from inside only and without a shadow", optional=True),
    haze=group(dict(color=dict(type="haze", said='"#RRGGBB" | "sky"', help="sky takes the colour behind it"), density=number(0, 1, "share of the light lost over one metre"),
                    falloff=number(0, 10, "how fast it thins out upwards", "per m")), "", optional=True),
    finish=group(dict(exposure=number(-6, 20, "what the camera is set to, for ISO 100: about 15 in full sun, 8 in a lit room, 0 in a street at night", "EV"),
                      bloom=number(0, 1, "", optional=True), vignette=number(0, 1, "", optional=True)), "how the picture is developed"),
    solids=rows(dict(solid=SOLID,
                     places=rows(dict(at=metres(3, "middle of its foot; the height counts from the ground there"),
                                      turn=vector(-360, 360, 3, "around x, then around the vertical, after a turn around z", "deg", optional=True, standard=[0.0, 0.0, 0.0])), None, "each is a copy")),
                None, "simple bodies put where they belong: walls, posts, steps, roofs, blocks", least=0, optional=True),
    spread=rows(dict(asset=dict(type="model", said="id of a model of the library", help="", optional=True), solid=dict(SOLID, help="a simple body instead of a model", optional=True),
                     count=integer(1, 5000, "the more copies of a simple body, the coarser each: together they get 500 thousand triangles"),
                     area=vector(0, 2000, 2, "nearest and farthest from the middle", "m", rising=True), gather=number(0, 1, "0 evenly, 1 in groups"),
                     size=vector(0.0001, 10000, 2, "smallest and largest scale", "times", rising=True), sink=number(0, 1, "share of its height below the ground"),
                     align=flag("leans with the slope of the ground"), seed=integer(0, 1_000_000, "")), None,
                "models or simple bodies dealt out over the ground", least=0, optional=True),
)

KEYS = tuple("Key" + c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ") + tuple("Digit" + c for c in "0123456789") + (
    "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
BUTTONS = ("MouseLeft", "MouseRight", "MouseMiddle")
CONTROL_ACTIONS = rows(dict(
    key=choice(KEYS + BUTTONS, "physical input that plays this action"),
    clipIndex=dict(ACTORS["fields"]["clipIndex"], optional=True),
    itemIds=dict(SOUND_IDS, help="effect row ids moved with the player"),
    interfaceIds=dict(SOUND_IDS, help="interface row ids timed to this action"),
    audioIds=dict(SOUND_IDS, help="sound row ids timed to this action"),
    actionFrom=integer(0, LONGEST, "first scene frame to play"),
    actionTo=integer(1, LONGEST, "first scene frame after this action"),
    actionSpeed=number(0.05, 20, "rate of the action, including effects and sound"),
), None, "actions for this player", least=0, once="key")
CONTROLS = group(dict(
    actorId=ACTOR,
    keys=group({key: choice(KEYS, "physical key") for key in ("forward", "backward", "left", "right")}, "movement relative to the camera"),
    hudIds=dict(SOUND_IDS, help="interface row ids shown throughout play"),
    players=rows(dict(
        actorId=ACTOR,
        idleClip=dict(ACTORS["fields"]["clipIndex"], optional=True), moveClip=dict(ACTORS["fields"]["clipIndex"], optional=True),
        metresPerSecond=number(0, None, "speed of travel", "m/s"),
        cameraPosition=metres(3, "camera relative to the player in world axes"),
        cameraTarget=metres(3, "point of interest relative to the player in world axes"),
        actions=CONTROL_ACTIONS,
    ), None, "selectable players", least=1, once="actorId"),
), "interactive playback and game controls, with actorId selecting the initial player", optional=True)

FORMAT = dict(
    version=integer(VERSION, VERSION, ""),
    name=ROW["name"],
    fps=integer(1, 240, "of the whole scene", "frames per second"),
    frames=integer(1, LONGEST, "length of the scene", "frames"),
    frame=group(dict(width=integer(16, 8192, "", "px"), height=integer(16, 8192, "", "px")), "size of the picture; its shape decides what the shots show"),
    actors=ACTORS, items=ITEMS, audioClips=AUDIO, audioCues=CUES, ui=UI, shots=SHOTS, controls=CONTROLS,
    set=group(SET, "where the scene is"),
    customAssets=dict(type="designs", most=None, said="list", help="effects made in the app that are not in the library", optional=True),
)


# -------------------------------------------------------------------------------------------------------------- own kinds
def _words(value, spec, path, ctx):
    if not isinstance(value, str):
        fail(path, "需要文字")


def _listed(value, spec, path):
    if not isinstance(value, list) or not within(len(value), spec):
        fail(path, "需要列表" + (f"，最多 {spec['most']} 项" if spec["most"] else ""))
    return value


def _names(value, spec, path, ctx):
    for i, one in enumerate(_listed(value, spec, path)):
        if not isinstance(one, str):
            fail(f"{path}[{i}]", "需要文字")


def _numbers(value, spec, path, ctx):
    for i, one in enumerate(_listed(value, spec, path)):
        real(one, -1e6, 1e6, f"{path}[{i}]")


def _design(value, spec, path, ctx):
    if not isinstance(value, dict):
        fail(path, "需要对象")


def _designs(value, spec, path, ctx):
    for i, one in enumerate(_listed(value, spec, path)):
        if not isinstance(one, dict) or not isinstance(one.get("id"), str):
            fail(f"{path}[{i}]", "需要带 id 的对象")


def _actor(value, spec, path, ctx):
    if not isinstance(value, str) or value not in ctx["actors"]:
        fail(path, tr("场景里没有角色 {id}", id=value))


def _focus(value, spec, path, ctx):
    if value != "subject":
        real(value, 0.01, 10000, path)


def _haze(value, spec, path, ctx):
    if value != "sky":
        check(value, COLOR, path, ctx)


def _library(value, spec, path, ctx):
    if not isinstance(value, str) or not 1 <= len(value) <= 160:
        fail(path, "需要素材的 id")


def _subjects(value, spec, path, ctx):
    if not isinstance(value, list) or not value:
        fail(path, "需要至少 1 项")
    for i, one in enumerate(value):
        at = f"{path}[{i}]"
        if isinstance(one, str):
            if one not in ctx["actors"] and one not in ctx["items"]:
                fail(at, f"场景里没有 {one}")
        else:
            check_fields(one, dict(actor=ACTOR, bone=BONE), at, ctx)
    if len({json.dumps(one, sort_keys=True) for one in value}) < len(value):
        fail(path, "同一个主体写了两次")


REFS = dict(words=_words, names=_names, numbers=_numbers, design=_design, designs=_designs, actor=_actor, focus=_focus, haze=_haze, subjects=_subjects, picture=_library, model=_library)
LISTS = ("actors", "items", "audioClips", "audioCues", "ui", "shots")


# -------------------------------------------------------------------------------------------------------------- the check
def problems(scene: Any) -> list[SpecError]:
    """Everything wrong with a scene, each with its place."""
    found: list[SpecError] = []
    if isinstance(scene, dict) and scene.get("version") != VERSION:
        return [SpecError("version", f"需要 {VERSION}")]
    ids = {key: {row["id"] for row in scene.get(key) or () if isinstance(row, dict) and isinstance(row.get("id"), str)}
           for key in LISTS if isinstance(scene.get(key), list)} if isinstance(scene, dict) else {}
    ctx = {"refs": REFS, "null": False, "found": found, "actors": ids.get("actors", set()), "items": ids.get("items", set())}
    with noting(found):
        check_fields(scene, FORMAT, "scene", ctx)
    if not found:
        with noting(found):
            json.dumps(scene, allow_nan=False)
        for shared in sorted(ctx["actors"] & ctx["items"]):
            found.append(SpecError("scene.items", f"{shared} 同时是角色和特效的 id"))
        _events(scene, found)
        if "controls" in scene:
            _control_problems(scene, ids, found)
        found.extend(rule_problems(scene))
        _seen(scene["ui"], found)
        _shots(scene, found)
        _set(scene["set"], found, "scene.set")
    return found


def _control_problems(scene, ids, found):
    control = scene["controls"]
    keys = set(control["keys"].values())
    if len(keys) != len(control["keys"]):
        found.append(SpecError("scene.controls.keys", tr("移动按键不能重复")))
    if control["actorId"] not in {p["actorId"] for p in control["players"]}:
        found.append(SpecError("scene.controls.actorId", tr("没有对应的操控设置")))
    hidden = {row["id"] for row in scene["items"] if not row["visible"]}

    def links(at, values, part):
        seen = set()
        for index, ident in enumerate(values):
            path = f"{at}[{index}]"
            if ident not in ids[part]:
                found.append(SpecError(path, tr("{part} 里没有编号为 {id} 的行。", part=part, id=ident)))
            elif ident in seen:
                found.append(SpecError(path, tr("重复引用了 {id}。", id=ident)))
            elif part == "items" and ident in hidden:
                found.append(SpecError(path, tr("特效 {id} 已隐藏。显示特效或解除按键绑定。", id=ident)))
            seen.add(ident)

    links("scene.controls.hudIds", control["hudIds"], "ui")
    visible = {a["id"] for a in scene["actors"] if a["visible"]}
    for i, player in enumerate(control["players"]):
        path = f"scene.controls.players[{i}]"
        if player["actorId"] not in visible:
            found.append(SpecError(path + ".actorId", tr("操控的角色已隐藏")))
        if player["cameraTarget"][::2] == player["cameraPosition"][::2]:
            found.append(SpecError(path + ".cameraTarget", tr("相机缺少水平朝向")))
        for j, action in enumerate(player["actions"]):
            at = f"{path}.actions[{j}]"
            if action["key"] in keys:
                found.append(SpecError(at + ".key", tr("动作键和移动键冲突")))
            if not action["actionFrom"] < action["actionTo"] <= scene["frames"]:
                found.append(SpecError(at + ".actionTo", tr("动作的播放区间无效")))
            for key, part in (("itemIds", "items"), ("interfaceIds", "ui"), ("audioIds", "audioClips")):
                links(at + "." + key, action[key], part)
            if set(action["interfaceIds"]) & set(control["hudIds"]):
                found.append(SpecError(at + ".interfaceIds", tr("同一界面不能既常驻又由动作触发")))
            if "clipIndex" not in action and not any(action[k] for k in ("itemIds", "interfaceIds", "audioIds")):
                found.append(SpecError(at, tr("这个按键没有绑定内容")))


def row_problems(row: Any, spec: dict[str, Any], path: str, actors: Iterable[str] = (), items: Iterable[str] = ()) -> list[SpecError]:
    """What is wrong with one part of a scene, for instance a row of ACTORS. `actors`, `items`: the ids it may name."""
    found: list[SpecError] = []
    with noting(found):
        check(row, spec, path, {"refs": REFS, "null": False, "found": found, "actors": set(actors), "items": set(items)})
    return found


def refuse(wrong: list[SpecError]) -> None:
    """Stops a request in which something is wrong, and says all of it."""
    if wrong:
        raise Problem(422, "\n".join(map(str, wrong)), code="SCENE_FORMAT", extra={"problems": [{"path": p.path, "message": p.message} for p in wrong]})


def set_problems(set_: Any) -> list[SpecError]:
    found = row_problems(set_, FORMAT["set"], "set")
    if not found:
        _set(set_, found, "set")
    return found


def _events(scene, found):
    events = {a["id"]: {e["name"] for e in a.get("events") or ()} for a in scene["actors"]}
    for i, item in enumerate(scene["items"]):
        trigger = item.get("triggerEvent")
        if trigger and trigger["eventName"] not in events[trigger["actorId"]]:
            found.append(SpecError(f"scene.items[{i}].triggerEvent.eventName", f"角色 {trigger['actorId']} 没有事件 {trigger['eventName']}"))


def rule_problems(scene: dict[str, Any]) -> list[SpecError]:
    """What is wrong with the sounds of the rows, and with clips that say they were dealt from them."""
    found, rules = [], set()
    for key in ("actors", "items"):
        for i, row in enumerate(scene[key]):
            for k, sound in enumerate(row.get("sounds") or ()):
                at = f"scene.{key}[{i}].sounds[{k}]"
                rules.add((row["id"], sound["id"]))
                if not sound["audioIds"] and not sound.get("request"):
                    found.append(SpecError(f"{at}.request", "没有 audioIds 时，用文字写明缺的是什么声音"))
                if len(set(sound["audioIds"])) < len(sound["audioIds"]):
                    found.append(SpecError(f"{at}.audioIds", "同一个声音写了两次"))
                if key == "actors" and sound["when"]["type"] == "marker" and sound["when"]["name"] not in {e["name"] for e in row.get("events") or ()}:
                    found.append(SpecError(f"{at}.when.name", f"角色 {row['id']} 没有事件 {sound['when']['name']}"))
    for i, clip in enumerate(scene["audioClips"]):
        by = clip.get("by")
        if by and (by["row"], by["sound"]) not in rules:
            found.append(SpecError(f"scene.audioClips[{i}].by", f"{by['row']} 没有声音 {by['sound']}"))
    return found


def _seen(ui, found):
    found.extend(SpecError(f"scene.ui[{i}].to", "需要在 from 之后") for i, row in enumerate(ui) if row["to"] <= row["from"])


def _shots(scene, found):
    shots, last = scene["shots"], -1
    for i, shot in enumerate(shots):
        at = f"scene.shots[{i}]"
        if i == 0 and shot["from"] != 0:
            found.append(SpecError(f"{at}.from", "第一个镜头从 0 开始"))
        if shot["from"] <= last:
            found.append(SpecError(f"{at}.from", "镜头按开始的帧排列，不能同时开始"))
        if shot["from"] >= scene["frames"]:
            found.append(SpecError(f"{at}.from", f"场景只有 {scene['frames']} 帧"))
        last = shot["from"]
        if bool(shot.get("frame")) == bool(shot.get("pose")):
            found.append(SpecError(at, "frame 和 pose 写其中一个"))
            continue
        kind, other = ("frame", "pose") if shot.get("frame") else ("pose", "frame")
        blend, move = shot.get("blend"), shot.get("move")
        if i == 0 and blend:
            found.append(SpecError(f"{at}.blend", "第一个镜头之前没有镜头"))
        if blend and shot["from"] + blend > (shots[i + 1]["from"] if i + 1 < len(shots) else scene["frames"]):
            found.append(SpecError(f"{at}.blend", "过渡比镜头还长"))
        to = move["to"] if move else {}
        if to.get(other):
            found.append(SpecError(f"{at}.move.to.{other}", f"这个镜头用的是 {kind}"))
        if move and not any(to.get(k) for k in ("lens", kind)):
            found.append(SpecError(f"{at}.move.to", "写明什么会变"))
        for where, pose in ((f"{at}.pose", shot.get("pose")), (f"{at}.move.to.pose", {**shot["pose"], **(to.get("pose") or {})} if kind == "pose" else None)):
            if pose and math.dist(pose["position"], pose["target"]) < 1e-4:
                found.append(SpecError(f"{where}.target", "不能和 position 是同一点"))


def _set(set_, found, where):
    _lights(set_["lights"], found, where)
    for i, row in enumerate(set_.get("spread") or ()):
        if (row.get("asset") is None) == (row.get("solid") is None):
            found.append(SpecError(f"{where}.spread[{i}]", "asset 和 solid 写其中一个"))


def _lights(lights, found, where):
    for i, light in enumerate(lights):
        at = f"{where}.lights[{i}]"
        if light["id"] == SKY_SUN:
            found.append(SpecError(f"{at}.id", f"{SKY_SUN} 是天空里太阳的名字"))
        if (light.get("color") is None) == (light.get("kelvin") is None):
            found.append(SpecError(at, "color 和 kelvin 写其中一个"))
        if light.get("to") is not None and math.dist(light["at"], light["to"]) < 1e-4:
            found.append(SpecError(f"{at}.to", "不能和 at 是同一点"))
    looks = sum(LOOKS[light["type"]] for light in lights if light["shadow"])
    if looks > MOST_LOOKS:
        found.append(SpecError(f"{where}.lights", f"带阴影的灯太多：一共算 {looks}，最多 {MOST_LOOKS}（{'，'.join(f'{k} 算 {n}' for k, n in LOOKS.items())}）。让不重要的灯 shadow 为 false"))


# -------------------------------------------------------------------------------------------------------------- in words, and as data
def contract(*parts: str) -> str:
    """The format, or only these parts of a scene, for the model that directs."""
    text = fields_in_words({k: FORMAT[k] for k in parts} if parts else FORMAT)
    return text + (f"\n\nSOLID = {words(dict(SOLID, called=None), 0)}\n\nMATERIAL = {words(dict(MATERIAL, called=None), 0)}" if not parts or "set" in parts else "")


def limits(*names: str) -> tuple[float, float]:
    """The smallest and the largest value of a number, named by a part of the scene and the fields on the way to it."""
    spec: dict[str, Any] = {"fields": FORMAT}
    for name in names:
        spec = spec["fields"][name]
    return spec["min"], spec["max"]


def tables() -> dict[str, Any]:
    """What the forms of the app are built from."""
    return {"version": VERSION, "longest": LONGEST, "eases": list(EASED), "scene": FORMAT, "blank": blank()}


@functools.cache
def _blank() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("blank.json").read_text(encoding="utf-8"))


def blank(**given: Any) -> dict[str, Any]:
    """A scene with nothing in it: a neutral studio and one shot of whatever will be there. It still needs a name."""
    return {**copy.deepcopy(_blank()), **given}


def bare(scene: dict[str, Any]) -> bool:
    """Whether nothing was put into it yet: no thing, sound or interface, and still the studio of a blank one."""
    return not any(scene[key] for key in ("actors", "items", "audioClips", "ui")) and scene["set"] == _blank()["set"]
