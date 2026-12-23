"""The effect format, version 2, declared once.

Validation, the contract sent to the design model and the fields the workshop shows are all read from the tables in
this file. A field is required unless it is marked optional; leaving an optional field out means that thing is not
done, it never selects a hidden look. Units are metres, seconds, degrees and frames at 30 fps. +Y is up and the
ground is y = 0.
"""

from __future__ import annotations

import contextlib
import math
import re
from typing import Any

FPS = 30
VERSION = 2
MAX_LAYERS = 32
MAX_FRAMES = 600
MAX_POINTS = 8
ID = re.compile(r"[a-z][a-z0-9_]{0,23}")
HEX = re.compile(r"#[0-9a-fA-F]{6}")
EASES = ("linear", "in", "out", "smooth", "hold")


class SpecError(ValueError):
    """A value outside the contract. `path` locates it, for example layers[2].particles.speed."""

    def __init__(self, path: str, message: str):
        super().__init__(f"{path}: {message}")
        self.path, self.message = path, message


# ------------------------------------------------------------------------------------------------ field declarations
def number(lo, hi, help, unit="", **k):
    return dict(type="number", min=lo, max=hi, help=help, unit=unit, **k)


def integer(lo, hi, help, unit="", **k):
    return dict(type="integer", min=lo, max=hi, help=help, unit=unit, **k)


def curve(lo, hi, help, unit="", **k):
    return dict(type="curve", min=lo, max=hi, help=help, unit=unit, **k)


def span(lo, hi, help, unit="", **k):
    return dict(type="range", min=lo, max=hi, help=help, unit=unit, **k)


def track(lo, hi, size, help, unit="", **k):
    return dict(type="track", min=lo, max=hi, size=size, help=help, unit=unit, **k)


def vector(lo, hi, size, help, unit="", **k):
    return dict(type="vector", min=lo, max=hi, size=size, help=help, unit=unit, **k)


def choice(options, help, **k):
    return dict(type="choice", options=list(options), help=help, **k)


def flag(help, **k):
    return dict(type="flag", help=help, **k)


def gradient(help, **k):
    return dict(type="gradient", help=help, **k)


def group(fields, help, **k):
    return dict(type="group", fields=fields, help=help, **k)


def variant(options, help, **k):
    """An object whose `type` picks one of several field sets."""
    return dict(type="variant", options=options, help=help, **k)


def rows(fields, most, help, **k):
    return dict(type="rows", fields=fields, most=most, help=help, **k)


def points(size, least, most, lo, hi, help, unit="", **k):
    return dict(type="points", size=size, least=least, most=most, min=lo, max=hi, help=help, unit=unit, **k)


def ref(help, **k):
    return dict(type="layer", help=help, **k)


def text(most, help, **k):
    return dict(type="text", most=most, help=help, **k)


# ------------------------------------------------------------------------------------------------ what a surface shows
MASKS = {
    "disc": dict(
        inner=number(0, 1, "radius fraction that is fully solid"),
        softness=number(0.01, 1, "width of the falloff from the solid part to the rim"),
    ),
    "ring": dict(
        radius=number(0.05, 0.98, "radius fraction of the line"),
        width=number(0.005, 0.6, "line width"),
        softness=number(0.01, 1, "0.01 crisp, 1 glow like"),
    ),
    "rings": dict(
        lines=rows(dict(
            radius=number(0.03, 0.98, "radius fraction"),
            width=number(0.003, 0.3, "line width"),
            segments=integer(0, 120, "0 continuous, otherwise the number of dashes around"),
            fill=number(0.05, 1, "share of each dash that is drawn"),
        ), 8, "concentric lines"),
        spokes=integer(0, 64, "radial lines between the innermost and outermost ring, 0 none"),
        softness=number(0.01, 1, "edge softness"),
    ),
    "rays": dict(
        count=integer(1, 48, "number of rays"),
        width=number(0.01, 1, "angular share of each ray"),
        variation=number(0, 1, "irregular length and spacing"),
        core=number(0, 1, "size of the solid centre"),
    ),
    "streak": dict(
        head=number(0, 1, "roundness of the leading end"),
        tail=number(0, 1, "how far the trailing end tapers"),
        width=number(0.05, 1, "body width"),
        softness=number(0.01, 1, "edge softness"),
    ),
    "polygon": dict(
        sides=integer(3, 12, "number of sides"),
        hollow=number(0, 0.98, "0 solid, towards 1 only the outline"),
        softness=number(0.01, 1, "edge softness"),
        roundness=number(-0.8, 1, "negative pinches the sides inward, positive bulges them out"),
    ),
    "branches": dict(
        arms=integer(1, 24, "lines leaving the centre"),
        splits=integer(0, 6, "side branches per line"),
        wander=number(0, 1, "0 straight, 1 crooked"),
        width=number(0.003, 0.12, "line width at the root, thins outward"),
        glow=number(0, 1, "soft halo around the lines"),
    ),
    "cells": dict(
        count=integer(3, 200, "number of cells"),
        width=number(0.005, 0.3, "gap width between cells"),
        irregular=number(0, 1, "0 honeycomb, 1 random"),
        invert=flag("true draws the gaps, false the cells"),
    ),
    "puff": dict(
        lumps=number(0.5, 8, "size of the billows, higher is finer"),
        ragged=number(0, 1, "how much noise eats into the outline"),
        softness=number(0.01, 1, "outline softness"),
    ),
    "band": dict(
        softness=number(0.01, 1, "falloff to both long edges"),
        ends=number(0, 1, "falloff to both ends"),
    ),
    "full": dict(),
    "image": dict(
        texture=dict(type="texture", help="a texture of this design; brightness times alpha is the pattern"),
        grid=vector(1, 16, 2, "columns and rows of a flipbook, [1, 1] is a single picture"),
        cycles=number(0, 60, "how often the flipbook plays over the life"),
    ),
}
MASK = variant(MASKS, "outline and structure, a square picture whose centre is the layer's centre")
NOISES = ("clouds", "cells", "streaks", "veins")
LOOK = dict(
    blend=choice(("add", "mix", "lit", "refract"), "add emits light, mix covers what is behind it, lit is an opaque body shaded by the scene lights, refract bends the picture behind it and `glow` is the bending strength"),
    color=gradient("colours from 0 to 1"),
    colorBy=choice(("life", "value", "along"), "what runs through the colours: age, brightness of the pattern, or distance along the shape"),
    glow=curve(0, 60, "brightness multiplier, 1 is a white sheet of paper; more burns out towards white but does not spread, a halo needs a layer of its own"),
    opacity=curve(0, 1, "opacity"),
    mask=MASK,
    noise=group(dict(
        type=choice(NOISES, "pattern"),
        scale=vector(0.05, 24, 2, "repeats across and along"),
        flow=vector(-12, 12, 2, "scroll speed across and along", "repeats/s"),
        amount=number(0, 1, "how strongly it modulates the mask"),
        warp=number(0, 1, "how far it bends the mask"),
    ), "moving detail", optional=True),
    erode=curve(0, 1, "0 whole, 1 fully dissolved along the pattern", optional=True),
    reveal=curve(0, 1, "share uncovered, from the centre outward or from the first end", optional=True),
    edge=number(0.005, 1, "softness of the eroded and uncovered border, required with either", optional=True),
    rim=number(0, 8, "extra glow where a surface turns away from the camera", optional=True),
    roughness=number(0.02, 1, "required with lit, unused otherwise", optional=True),
    metallic=number(0, 1, "required with lit, unused otherwise", optional=True),
)

# ------------------------------------------------------------------------------------------------ shapes
GEOMETRY = {
    "chunk": dict(
        detail=integer(0, 3, "facet subdivision"),
        rough=number(0, 1, "irregularity of the outline"),
        stretch=vector(0.05, 8, 3, "proportions x, y, z"),
        taper=number(0, 1, "narrows towards +Y, 1 is a point"),
    ),
    "revolve": dict(
        profile=points(2, 2, 24, 0, 100, "radius and height pairs from bottom to top", "m"),
        sweep=number(5, 360, "degrees around the axis"),
        twist=number(-1440, 1440, "degrees the surface turns from bottom to top"),
        sides=integer(3, 96, "segments around"),
        smooth=flag("smooth shading instead of facets"),
    ),
    "tube": dict(
        path=points(3, 2, 16, -100, 100, "points of the centre line", "m"),
        width=curve(0.001, 20, "diameter along the path", "m"),
        sides=integer(3, 32, "segments around"),
    ),
    "plate": dict(
        outline=points(2, 3, 32, -100, 100, "x, y corner points of the flat outline in order", "m"),
        thickness=number(0.001, 5, "thickness at the middle", "m"),
        bevel=number(0, 1, "0 flat plate, 1 sharp all the way from the middle"),
    ),
    "asset": dict(
        asset=text(80, "id of a model in the library"),
        size=number(0.01, 100, "longest side", "m"),
    ),
}
SHAPE = variant(GEOMETRY, "solid shape")
PATHS = {
    "points": dict(
        points=points(3, 2, 24, -100, 100, "points the ribbon passes through", "m"),
        smooth=flag("curved between the points"),
    ),
    "arc": dict(
        radius=number(0.02, 100, "radius", "m"),
        start=number(-720, 720, "start angle around +Y before the layer rotation", "deg"),
        sweep=number(-1440, 1440, "signed angle covered", "deg"),
        rise=number(-50, 50, "height gained along the arc", "m"),
        shrink=number(-1, 1, "share of the radius lost along the arc"),
    ),
    "bolt": dict(
        end=vector(-100, 100, 3, "end point, the start is the layer's position", "m"),
        jitter=number(0, 1, "sideways displacement as a share of the length"),
        branches=integer(0, 12, "side branches"),
        hold=integer(1, 60, "frames before the path is drawn anew", "frames"),
    ),
    "wake": dict(
        seconds=number(0.05, 5, "how far back it reaches", "s"),
    ),
}

# ------------------------------------------------------------------------------------------------ simulated gas
# The box is the layer's `size`: its floor is solid, gas leaves through the sides and the top. One second and one metre
# of the simulation are one of the layer while `play` runs once over `seconds` and the scale is 1.
SIMULATED = dict(
    play=curve(0, 40, "position in the recording, 1 is its end. A steady one closes into a loop and goes on past 1, any other holds its last picture"),
    seconds=number(0.1, 4, "length of the recording. It keeps 28 pictures at most, so what moves fast needs a short one", "s"),
    steady=flag("true: the gas has been flowing for a while and the recording loops, a burning source gives tall pointed tongues; let `scale`, `position` and `density` make it appear and go. false: the source opens into still air at the first picture, which gives a cloud with a round rolling front"),
    source=variant({
        "sphere": dict(radius=number(0.02, 50, "radius", "m"), inner=number(0, 50, "radius of an empty middle, 0 filled", "m")),
        "disc": dict(radius=number(0.02, 50, "radius", "m"), inner=number(0, 50, "radius of an empty middle, 0 filled", "m"),
                     thickness=number(0.02, 20, "height of the disc", "m")),
    }, "where the gas comes from, in the middle of the box"),
    height=number(0, 100, "middle of the source above the floor of the box", "m"),
    open=number(0.02, 1, "share of the recording in which the source is open, 1 when steady"),
    patches=number(0, 1, "0 an even source, 1 strong here and closed there, which splits the gas into strands"),
    grain=number(0.02, 10, "size of the patches and of the ragged rim of the source", "m"),
    velocity=vector(-60, 60, 3, "speed at which the gas leaves the source", "m/s"),
    outward=number(0, 60, "speed away from the middle on top of that, over the ground for a disc", "m/s"),
    swell=number(0, 60, "how fast the gas expands in the source: 0 a jet, 10 a burst, 30 a detonation", "1/s"),
    fuel=number(0, 4, "what is left to burn after the source: 0 nothing, 1.5 lively fire"),
    burn=number(0.5, 30, "how fast the fuel burns up: 4 carries flames far, 15 keeps them close to the source", "1/s"),
    smoke=number(0, 20, "smoke set free in the source; burning leaves some as well", "1/s"),
    cooling=number(0, 30, "how fast it cools: 2 lasting clouds, 10 thin tips that go out early", "1/s"),
    lift=number(-200, 200, "acceleration of the hottest gas upwards, negative sinks: 5 a slow camp fire, 40 to 100 the tall flames of games", "m/s2"),
    drag=number(0, 10, "air resistance per second"),
    turbulence=group(dict(
        strength=number(0, 200, "acceleration, 20 to 80 for lively fire", "m/s2"),
        size=number(0.02, 20, "size of the swirls, about a third of the source", "m"),
    ), "air that tears the gas"),
    seed=integer(0, 65535, "another number gives another course of the same gas"),
)

# ------------------------------------------------------------------------------------------------ layer kinds
STANDS = flag("true: `position` is the middle of its underside, which stays where it is however the layer is scaled or turned, so it grows out of the ground and shrinks back to it. false: `position` is its centre")
KINDS = {
    "particles": dict(
        count=integer(1, 4000, "particles released in total, or per source event when `source` is set"),
        release=vector(0, 1, 2, "share of the layer's length in which they are released, [0, 0] is one burst"),
        source=group(dict(
            layer=ref("particle layer whose events release these"),
            on=choice(("land", "death"), "event of each source particle"),
        ), "release at events of another particle layer", optional=True),
        area=variant({
            "point": {},
            "sphere": dict(radius=number(0, 50, "radius", "m"), shell=flag("only on the surface")),
            "disc": dict(radius=number(0, 50, "radius", "m"), inner=number(0, 50, "empty radius", "m")),
            "box": dict(size=vector(0, 100, 3, "size", "m")),
            "line": dict(end=vector(-100, 100, 3, "end point relative to the layer", "m")),
        }, "where they start, around the layer's position"),
        direction=choice(("axis", "outward", "random"), "axis is the layer's own +Y, outward leaves the centre of the area"),
        spread=number(0, 180, "cone half angle around that direction", "deg"),
        speed=span(-100, 100, "start speed", "m/s"),
        life=span(0.03, 20, "lifetime", "s"),
        gravity=number(-50, 50, "downward acceleration, earth is 9.8", "m/s2"),
        drag=number(0, 20, "air resistance per second"),
        size=span(0.001, 50, "size at birth", "m"),
        grow=curve(0, 20, "size multiplier over the particle's life"),
        draw=variant({
            "sprite": dict(turn=span(-1440, 1440, "in-plane rotation speed", "deg/s")),
            "streak": dict(
                aspect=number(0.2, 40, "length over width at rest"),
                smear=number(0, 0.3, "extra length from motion, exposure time", "s"),
            ),
            "solid": dict(shape=SHAPE, spin=span(0, 3000, "tumbling speed", "deg/s")),
        }, "how each particle is drawn: a picture facing the camera, a picture stretched along its motion, or a body"),
        collide=group(dict(
            bounce=number(0, 1, "vertical speed kept"),
            friction=number(0, 1, "horizontal speed lost at each contact"),
        ), "contact with the ground plane", optional=True),
        turbulence=group(dict(
            strength=number(0, 100, "acceleration", "m/s2"),
            scale=number(0.05, 50, "size of the swirls", "m"),
        ), "divergence free swirling air", optional=True),
        vortex=group(dict(
            spin=number(-60, 60, "orbital speed at 1 m", "m/s"),
            pull=number(-60, 60, "acceleration towards the axis", "m/s2"),
        ), "whirl around the layer's vertical axis", optional=True),
        wind=vector(-50, 50, 3, "steady acceleration", "m/s2", optional=True),
        attached=flag("true moves living particles with the layer, false leaves them behind"),
        trail=group(dict(
            length=number(0.03, 3, "how long the trail remembers", "s"),
            width=number(0.01, 4, "width relative to the particle"),
        ), "ribbon behind each particle, drawn with the same look", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "ribbon": dict(
        path=variant(PATHS, "centre line; wake is the way this layer has just come, by its own tracks and by the game moving the effect, and ends where the layer is now"),
        heldBy=dict(type="held", most=2, optional=True, help=(
            "design.points that hold the ribbon. A wake held by one point is the way that point has come, held by two it is the surface "
            "the line between them has swept. Any other path needs two: its first and last point are carried to them and the rest keeps "
            "its shape between them. `position` is then an offset from the points; for a path other than wake its x lies across the line, "
            "y up and z along it, `rotation` may only roll it around the line, and ring or scatter copies stand around the line")),
        width=curve(0, 30, "width along the ribbon, required except for a wake held by two points, whose width is their distance", "m", optional=True),
        tile=number(0.01, 100, "length of ribbon one picture covers before it repeats; without it one picture is stretched over the whole ribbon. Not for a wake without heldBy", "m", optional=True),
        facing=choice(("camera", "flat"), "camera always turns its width to the viewer, flat lies in the plane of the path, or for a wake stands along the layer's own X axis; flat for a wake held by one point lies level, and one held by two is always flat"),
        look=group(LOOK, "appearance, the picture runs along the ribbon"),
    ),
    "surface": dict(
        size=vector(0.02, 200, 2, "width and depth before the scale track", "m"),
        relief=curve(-20, 20, "height of the brightest part of the mask above the surface", "m", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "mesh": dict(
        shape=SHAPE,
        stands=STANDS,
        look=group(LOOK, "appearance, the picture wraps around the axis and runs from bottom to top"),
    ),
    "volume": dict(
        size=vector(0.02, 200, 3, "size of the box the gas fills", "m"),
        stands=STANDS,
        field=variant({
            "recorded": dict(
                name=dict(type="gas", help="a simulated gas sequence from the library"),
                play=curve(0, 1, "position in the recording over the layer's life"),
            ),
            "simulated": SIMULATED,
            "ellipsoid": dict(hollow=number(0, 0.95, "0 filled, towards 1 a shell")),
            "column": dict(top=number(0, 3, "width at the top relative to the bottom")),
            "slab": dict(falloff=number(0.05, 1, "share of the height that thins out")),
            "torus": dict(thickness=number(0.03, 0.9, "tube radius over ring radius")),
        }, "where there is gas: a simulation run from numbers, a recording from the library, or a shape broken up by noise. Flames, blasts and smoke that are seen as such need a simulation, the shapes suit mist, dust and glow"),
        detail=number(0, 1, "fine structure carved by noise"),
        detailScale=number(0.2, 16, "size of that structure, higher is finer"),
        drift=vector(-20, 20, 3, "how the fine structure moves", "m/s"),
        fire=group(dict(
            color=gradient("colours from the coolest visible gas at 0 to the hottest at 1"),
            glow=curve(0, 60, "brightness of the hottest gas, 1 is a white sheet of paper; more burns out towards white"),
            density=curve(0, 40, "opacity per metre of hot gas"),
            heat=curve(0, 1, "how hot the gas still is over the layer's life: 1 as it was made, lower slides its colours towards the cool end of `color` and thins the flame, 0 is out"),
        ), "gas that emits light", optional=True),
        smoke=group(dict(
            color=gradient("colour over the layer's life"),
            density=curve(0, 80, "opacity per metre"),
        ), "gas that catches light", optional=True),
    ),
    "light": dict(
        color=gradient("colour over the layer's life"),
        intensity=curve(0, 5000, "candela; divided by the square of the distance in metres, 10 clearly lights dark ground and 100 washes it out"),
        range=number(0.1, 200, "distance at which it has faded out", "m"),
        flicker=number(0, 1, "share of the intensity that varies irregularly"),
        flickerRate=number(0, 30, "variations per second"),
        shadows=flag("cast hard shadows, for small sources only; costly in games"),
    ),
    "shake": dict(
        strength=curve(0, 2, "how far the camera is thrown", "m"),
        roll=curve(0, 20, "how far it tilts", "deg"),
        rate=number(1, 40, "shakes per second"),
        range=number(0.5, 500, "distance at which it is no longer felt", "m"),
    ),
}
COMMON = dict(
    phase=dict(type="phase", help="the phase this layer belongs to"),
    marker=dict(type="marker", help="marker that `start` counts from, null counts from the first frame of the phase"),
    start=integer(-MAX_FRAMES, MAX_FRAMES, "first frame, relative to the marker", "frames"),
    length=integer(1, MAX_FRAMES, "frames the layer lives; curves run from 0 to 1 over it", "frames"),
    position=track(-200, 200, 3, "place of the layer, fixed or moving", "m"),
    rotation=track(-3600, 3600, 3, "pitch, yaw, roll", "deg", optional=True),
    scale=track(0, 100, 1, "uniform scale", optional=True),
    follow=ref("moves along with this layer, on top of its own position", optional=True),
    repeat=group(dict(
        count=integer(2, 64, "copies"),
        layout=choice(("ring", "line", "scatter"), "arrangement"),
        extent=number(0, 100, "ring radius, line length or scatter radius", "m"),
        stagger=integer(0, 120, "frames between one copy and the next", "frames"),
        vary=number(0, 1, "random difference in size and turn"),
        outward=flag("turn each copy to face away from the centre"),
    ), "several copies, not for particles", optional=True),
)
LISTS = ("phases", "markers", "points")  # what a design names for its layers and for the game
SWITCHES = {"visible": True, "locked": False}
PHASE = dict(
    frames=integer(3, MAX_FRAMES, "length", "frames"),
    loop=flag("true repeats seamlessly until the game moves on, false plays once"),
    repeats=integer(1, 20, "how often the preview plays it, 1 unless it loops"),
    fade=integer(0, 60, "loop only: how long its steady layers take to appear and to go, 0 when it does not loop", "frames"),
    travel=vector(-100, 100, 3, "speed at which the game carries the effect in this phase, [0, 0, 0] when it stays", "m/s"),
)
# A place outside the effect: a bone, a target, the tip of something. The game moves it; the preview uses what is written here.
POINT = dict(
    phase=dict(type="phase", help="phase in which it moves in the preview, again with every turn of a loop"),
    start=integer(0, MAX_FRAMES, "first frame of that movement in the phase, before it the point waits where the movement begins", "frames"),
    length=integer(1, MAX_FRAMES, "how long it moves, afterwards it stays where the movement ends", "frames"),
    position=track(-200, 200, 3, "where it is, measured from the place of the effect; `travel` does not carry it along", "m"),
    turn=group(dict(
        rotation=track(-3600, 3600, 3, "pitch, yaw, roll", "deg"),
        arm=vector(-100, 100, 3, "from `position` to the point before it is turned", "m"),
    ), "the point sits at the end of an arm that turns about `position`, for swings and orbits", optional=True),
)
DESIGN = dict(
    radius=number(0.1, 100, "gameplay radius; games scale the effect through it", "m"),
    color=dict(type="color", help="its main colour; when another one is picked for a use of it, every colour turns by the same step"),
    seed=integer(0, 65535, "random seed"),
)


# ------------------------------------------------------------------------------------------------ validation
def _fail(path, message):
    raise SpecError(path, message)


def _real(value, lo, hi, path, whole=False):
    if type(value) not in ((int,) if whole else (int, float)) or not math.isfinite(value):
        _fail(path, "需要整数" if whole else "需要数字")
    if not lo <= value <= hi:
        _fail(path, f"需要在 {lo:g} 到 {hi:g} 之间")
    return value


def _times(keys, path, least=1, most=12):
    if not isinstance(keys, list) or not least <= len(keys) <= most:
        _fail(path, f"需要 {least} 到 {most} 个关键点")
    last = -1.0
    for i, key in enumerate(keys):
        if not isinstance(key, list) or len(key) < 2:
            _fail(f"{path}[{i}]", "关键点写成 [时间, 值]")
        t = _real(key[0], 0, 1, f"{path}[{i}][0]")
        if t <= last:
            _fail(f"{path}[{i}][0]", "时间必须递增")
        last = t


def _object(value, allowed, needed, path):
    if not isinstance(value, dict):
        _fail(path, "需要对象")
    extra = sorted(set(value) - set(allowed))
    if extra:
        _fail(path, f"不认识的字段 {', '.join(extra)}；可用 {', '.join(allowed)}")
    missing = [k for k in needed if k not in value]
    if missing:
        _fail(path, f"缺少字段 {', '.join(missing)}")


def check(value, spec, path, ctx):
    kind = spec["type"]
    if value is None and (spec.get("optional") or kind == "marker"):
        return
    if kind in ("number", "integer"):
        _real(value, spec["min"], spec["max"], path, kind == "integer")
    elif kind == "flag":
        if type(value) is not bool:
            _fail(path, "需要 true 或 false")
    elif kind == "choice":
        if value not in spec["options"]:
            _fail(path, f"只能是 {', '.join(spec['options'])}")
    elif kind == "text":
        if not isinstance(value, str) or not value.strip() or len(value) > spec["most"]:
            _fail(path, f"需要 1 到 {spec['most']} 个字符")
    elif kind == "vector":
        if not isinstance(value, list) or len(value) != spec["size"]:
            _fail(path, f"需要 {spec['size']} 个数字")
        for i, v in enumerate(value):
            _real(v, spec["min"], spec["max"], f"{path}[{i}]")
        if path.endswith(".release") and value[0] > value[1]:
            _fail(path, "起点不能大于终点")
    elif kind == "range":
        pair = value if isinstance(value, list) else [value, value]
        if len(pair) != 2:
            _fail(path, "需要一个数字或 [最小, 最大]")
        for i, v in enumerate(pair):
            _real(v, spec["min"], spec["max"], f"{path}[{i}]")
        if pair[0] > pair[1]:
            _fail(path, "最小值不能大于最大值")
    elif kind == "curve":
        if not isinstance(value, list):
            _real(value, spec["min"], spec["max"], path)
            return
        _times(value, path)
        for i, key in enumerate(value):
            if len(key) != 2:
                _fail(f"{path}[{i}]", "关键点写成 [时间, 值]")
            _real(key[1], spec["min"], spec["max"], f"{path}[{i}][1]")
    elif kind == "track":
        size = spec["size"]

        def one(v, where):
            if size == 1:
                _real(v, spec["min"], spec["max"], where)
            else:
                check(v, dict(type="vector", min=spec["min"], max=spec["max"], size=size), where, ctx)

        if size == 1 and not isinstance(value, list) or size > 1 and isinstance(value, list) and value and not isinstance(value[0], list):
            one(value, path)
            return
        _times(value, path)
        for i, key in enumerate(value):
            one(key[1], f"{path}[{i}][1]")
            if len(key) > 3 or len(key) == 3 and key[2] not in EASES:
                _fail(f"{path}[{i}][2]", f"过渡方式只能是 {', '.join(EASES)}")
    elif kind == "color":
        if not isinstance(value, str) or not HEX.fullmatch(value):
            _fail(path, "颜色写成 #RRGGBB")
    elif kind == "gradient":
        _times(value, path, 1, 8)
        for i, key in enumerate(value):
            if len(key) != 2 or not isinstance(key[1], str) or not HEX.fullmatch(key[1]):
                _fail(f"{path}[{i}]", "颜色写成 [位置, \"#rrggbb\"]")
    elif kind == "points":
        if not isinstance(value, list) or not spec["least"] <= len(value) <= spec["most"]:
            _fail(path, f"需要 {spec['least']} 到 {spec['most']} 个点")
        for i, p in enumerate(value):
            check(p, dict(type="vector", min=spec["min"], max=spec["max"], size=spec["size"]), f"{path}[{i}]", ctx)
    elif kind == "rows":
        if not isinstance(value, list) or not 1 <= len(value) <= spec["most"]:
            _fail(path, f"需要 1 到 {spec['most']} 项")
        for i, row in enumerate(value):
            _fields(row, spec["fields"], f"{path}[{i}]", ctx)
    elif kind == "group":
        _fields(value, spec["fields"], path, ctx)
    elif kind == "variant":
        if not isinstance(value, dict) or value.get("type") not in spec["options"]:
            _fail(f"{path}.type", f"只能是 {', '.join(spec['options'])}")
        _fields({k: v for k, v in value.items() if k != "type"}, spec["options"][value["type"]], path, ctx)
    elif kind == "layer":
        if value not in ctx["layers"]:
            _fail(path, f"没有图层 {value}")
        if value == ctx["id"]:
            _fail(path, "不能引用自己")
    elif kind == "marker":
        if value not in ctx["markers"]:
            _fail(path, f"没有触发点 {value}；已有 {', '.join(ctx['markers']) or '无'}")
    elif kind == "phase":
        if value not in ctx["phases"]:
            _fail(path, f"没有阶段 {value}；已有 {', '.join(ctx['phases'])}")
    elif kind == "texture":
        if value not in ctx["textures"]:
            _fail(path, f"没有贴图 {value}")
    elif kind == "held":
        if not isinstance(value, list) or not 1 <= len(value) <= spec["most"] or any(not isinstance(v, str) for v in value) or len(set(value)) < len(value):
            _fail(path, f"需要 1 到 {spec['most']} 个不同的外部点名称")
        for i, name in enumerate(value):
            if name not in ctx["points"]:
                _fail(f"{path}[{i}]", f"没有外部点 {name}；已有 {', '.join(ctx['points']) or '无'}")
    elif kind == "gas":
        if value not in ctx["gases"]():
            _fail(path, f"没有体积数据 {value}；可用 {', '.join(sorted(ctx['gases']()))}")
    else:
        raise AssertionError(kind)


def _fields(value, fields, path, ctx):
    _object(value, fields, [k for k, s in fields.items() if not s.get("optional") and s["type"] != "marker"], path)
    for key, item in value.items():
        with _noting(ctx.get("found")):
            check(item, fields[key], f"{path}.{key}", ctx)


@contextlib.contextmanager
def _noting(found):
    """Collects a problem into `found` and goes on, or lets it pass when nothing collects."""
    try:
        yield
    except SpecError as exc:
        if found is None:
            raise
        found.append(exc)


def gas_names():
    from .. import vfx_volume

    return set(vfx_volume.manifest())


def problems(graph: Any) -> list[SpecError]:
    """Everything that is wrong with a graph, so that its author can put it right in one go."""
    found: list[SpecError] = []
    with _noting(found):
        validate(graph, found)
    return found


def validate(graph: Any, found: list | None = None) -> dict[str, Any]:
    """Return the graph when it follows the contract, else raise SpecError with the place that does not.
    With `found` every field is looked at and its problems are added there."""
    _object(graph, ("version", "design", "layers", "textures"), ("version", "design", "layers"), "graph")
    if graph["version"] != VERSION:
        _fail("version", f"只支持版本 {VERSION}")
    design = graph["design"]
    _object(design, (*DESIGN, *LISTS, "locks"), ("phases", "markers"), "design")
    for key, spec in DESIGN.items():
        with _noting(found):
            _object(design, design, (key,), "design")
            check(design[key], spec, f"design.{key}", {})
    before = len(found or ())
    phases = design["phases"]
    if not isinstance(phases, list) or not 1 <= len(phases) <= 8:
        _fail("design.phases", "需要 1 到 8 个阶段")
    names = []
    for i, phase in enumerate(phases):
        path = f"design.phases[{i}]"
        _object(phase, ("id", *PHASE), ("id", *PHASE), path)
        if not isinstance(phase["id"], str) or not ID.fullmatch(phase["id"]) or phase["id"] in names:
            _fail(f"{path}.id", "需要唯一的小写英文标识")
        names.append(phase["id"])
        for key, spec in PHASE.items():
            with _noting(found):
                check(phase[key], spec, f"{path}.{key}", {})
        if phase["repeats"] != 1 and not phase["loop"]:
            _fail(f"{path}.repeats", "只播一次的阶段 repeats 为 1")
        if phase["fade"] and not phase["loop"]:
            _fail(f"{path}.fade", "只播一次的阶段 fade 为 0，淡入淡出写在图层的 opacity 里")
    if len(found or ()) > before:
        return graph  # Layers are measured against the phases, which have to be right first.
    if length_of(design) > 1800:
        _fail("design.phases", "全部阶段合计不能超过 1800 帧")
    markers = design["markers"]
    if not isinstance(markers, dict) or len(markers) > 12:
        _fail("design.markers", "需要对象，最多 12 个触发点")
    for name, marker in markers.items():
        path = f"design.markers.{name}"
        if not ID.fullmatch(name):
            _fail(path, "名称用小写字母、数字和下划线")
        _object(marker, ("phase", "frame"), ("phase", "frame"), path)
        if marker["phase"] not in names:
            _fail(f"{path}.phase", f"没有阶段 {marker['phase']}")
        _real(marker["frame"], 0, phase_of(design, marker["phase"])["frames"] - 1, f"{path}.frame", True)
    points = design.get("points", {})
    if not isinstance(points, dict) or len(points) > MAX_POINTS:
        _fail("design.points", f"需要对象，最多 {MAX_POINTS} 个外部点")
    for name, point in points.items():
        path = f"design.points.{name}"
        if not ID.fullmatch(name):
            _fail(path, "名称用小写字母、数字和下划线")
        _fields(point, POINT, path, dict(phases=names, found=found))
        if len(found or ()) == before and point["start"] >= phase_of(design, point["phase"])["frames"]:
            _fail(f"{path}.start", f"需要在 0 到 {phase_of(design, point['phase'])['frames'] - 1} 之间")
    locks = design.get("locks") or []
    if not isinstance(locks, list) or any(k not in (*DESIGN, *LISTS) for k in locks):
        _fail("design.locks", f"只能锁定 {', '.join((*DESIGN, *LISTS))}")
    textures = graph.get("textures") or {}
    if not isinstance(textures, dict) or len(textures) > 12:
        _fail("textures", "需要对象，最多 12 张贴图")
    from .images import check_texture

    for name, entry in textures.items():
        if not ID.fullmatch(name):
            _fail(f"textures.{name}", "名称用小写字母、数字和下划线")
        check_texture(entry, f"textures.{name}")
    layers = graph["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        _fail("layers", f"需要 1 到 {MAX_LAYERS} 个图层")
    ids = [layer.get("id") if isinstance(layer, dict) else None for layer in layers]
    for i, ident in enumerate(ids):
        if not isinstance(ident, str) or not ID.fullmatch(ident) or ids.index(ident) != i:
            _fail(f"layers[{i}].id", "需要唯一的小写英文标识")
    before = len(found or ())
    for i, layer in enumerate(layers):
        path = f"layers[{i}]"
        with _noting(found):
            if layer.get("kind") not in KINDS:
                _fail(f"{path}.kind", f"只能是 {', '.join(KINDS)}")
            fields = {**COMMON, **KINDS[layer["kind"]]}
            if layer["kind"] == "particles":
                fields.pop("repeat")
            if layer.get("phase") not in names:
                _fail(f"{path}.phase", f"没有阶段 {layer.get('phase')}；已有 {', '.join(names)}")
            mates = [l["id"] for l in layers if l.get("phase") == layer["phase"]]
            ctx = dict(layers=mates, id=layer["id"], phases=names, textures=textures, gases=gas_names, points=points, found=found,
                       markers=[k for k, m in markers.items() if m["phase"] == layer["phase"]])
            _layer(layer, layers, fields, path, ctx, design)
    if len(found or ()) == before:
        _cycles(layers)
    return graph


def _layer(layer, layers, fields, path, ctx, design):
    found = ctx["found"]
    before = len(found or ())
    with _noting(found):
        _object(layer, ("id", "name", "kind", *SWITCHES, *fields),
                ("id", "name", "kind", *(k for k, s in fields.items() if not s.get("optional") and s["type"] != "marker")), path)
    for key, spec in dict(fields, name=text(60, "")).items():
        if key in layer:
            with _noting(found):
                check(layer[key], spec, f"{path}.{key}", ctx)
    for key in SWITCHES:
        if key in layer and type(layer[key]) is not bool:
            _fail(f"{path}.{key}", "需要 true 或 false")
    if len(found or ()) > before:
        return  # What follows compares fields with each other and needs them whole.
    look = layer.get("look") or {}
    needed = [(k, "受光的图层（lit）") for k in ("roughness", "metallic") if look.get("blend") == "lit"]
    needed += [("edge", "用了 erode 或 reveal 的图层")] if look.get("erode") is not None or look.get("reveal") is not None else []
    for key, who in needed:
        if look.get(key) is None:
            with _noting(found):
                _fail(f"{path}.look.{key}", f"{who}需要写明这一项")
    begin, frames = start_of(layer, design), phase_of(design, layer["phase"])["frames"]
    if not 0 <= begin < frames:
        _fail(f"{path}.start", f"开始帧是 {begin}，需要在 0 到 {frames - 1} 之间")
    if layer["kind"] == "volume" and not (layer.get("fire") or layer.get("smoke")):
        _fail(path, "体积图层需要 fire 或 smoke")
    if layer["kind"] == "volume" and layer["field"]["type"] == "simulated":
        _simulated(layer, path)
    if layer["kind"] == "particles":
        _particles(layer, layers, path, design)
    if layer["kind"] == "shake" and layer.get("repeat"):
        _fail(f"{path}.repeat", "震屏图层不能重复")
    if layer["kind"] == "ribbon":
        _ribbon(layer, path)


def _simulated(layer, path):
    """What the simulation cannot run, before a graphics card is busy with it."""
    size, field, path = layer["size"], layer["field"], f"{path}.field"
    source = field["source"]
    if source["inner"] >= source["radius"]:
        _fail(f"{path}.source.inner", f"需要小于 radius（{source['radius']:g}）")
    if source["radius"] > min(size[0], size[2]) / 2:
        _fail(f"{path}.source.radius", f"气源超出了图层的盒子，最大 {min(size[0], size[2]) / 2:g}")
    if field["height"] >= size[1]:
        _fail(f"{path}.height", f"气源超出了图层的盒子，需要小于 {size[1]:g}")
    if max(size) > 16 * min(size):
        _fail(f"{path[:-6]}.size", "模拟的盒子最长边不能超过最短边的 16 倍")
    if field["steady"] and field["open"] != 1:
        _fail(f"{path}.open", "steady 为 true 时气源一直开着，写 1")
    if layer.get("smoke") and not field["smoke"] and not field["fuel"]:
        _fail(f"{path}.smoke", "图层要画烟，但气源既不放烟（smoke）也没有燃料（fuel）")


def _ribbon(layer, path):
    if layer["look"]["blend"] == "lit":
        _fail(f"{path}.look.blend", "带状图层没有实体可受光，请用 add 或 mix")
    held, wake = layer.get("heldBy"), layer["path"]["type"] == "wake"
    between = wake and held is not None and len(held) == 2
    if between and layer.get("width") is not None:
        _fail(f"{path}.width", "两个外部点扫过的面以两点的距离为宽度，不能再写 width")
    if between and layer["facing"] != "flat":
        _fail(f"{path}.facing", "两个外部点扫过的面只能是 flat")
    if not between and layer.get("width") is None:
        _fail(f"{path}.width", "需要写明这一项")
    if layer.get("tile") is not None and wake and not held:
        _fail(f"{path}.tile", "没有 heldBy 的 wake 不能平铺图案")
    if not held:
        return
    for key in ("follow", *(("rotation", "scale", "repeat") if wake else ())):
        if layer.get(key) is not None:
            _fail(f"{path}.{key}", "由外部点带动的条带不能写这一项")
    if wake:
        return
    if len(held) != 2:
        _fail(f"{path}.heldBy", "除 wake 以外的路径需要两个外部点，对应它的两端")
    turned = layer.get("rotation")
    if turned is not None:
        keys = [k[1] for k in turned] if isinstance(turned[0], list) else [turned]
        if any(pitch or yaw for pitch, yaw, _ in keys):
            _fail(f"{path}.rotation", "由外部点带动时只能绕这条线转动，前两个数写 0")
    if math.dist(*ends_of(layer["path"])) < 1e-3:
        _fail(f"{path}.path", "首尾是同一个点的路径不能拉到两个外部点之间")


def ends_of(path):
    """First and last point of a path that is not a wake, in metres."""
    if path["type"] == "points":
        return path["points"][0], path["points"][-1]
    if path["type"] == "bolt":
        return [0, 0, 0], path["end"]
    first, last = math.radians(path["start"]), math.radians(path["start"] + path["sweep"])
    radius = path["radius"] * (1 - path["shrink"])
    return ([path["radius"] * math.sin(first), 0, path["radius"] * math.cos(first)],
            [radius * math.sin(last), path["rise"], radius * math.cos(last)])


def _particles(layer, layers, path, design):
    solid = layer["draw"]["type"] == "solid"
    if (layer["look"]["blend"] == "lit") and not solid:
        _fail(f"{path}.look.blend", "只有 solid 粒子能受光")
    phase = phase_of(design, layer["phase"])
    if phase["loop"]:
        top = layer["life"][1] if isinstance(layer["life"], list) else layer["life"]
        if top * FPS > phase["frames"]:
            _fail(f"{path}.life", f"循环阶段里粒子寿命不能超过一圈（{phase['frames'] / FPS:.2f} 秒）")
    source = layer.get("source")
    if source:
        parent = next(l for l in layers if l["id"] == source["layer"])
        if parent["kind"] != "particles":
            _fail(f"{path}.source.layer", "只能来自粒子图层")
        if source["on"] == "land" and not parent.get("collide"):
            _fail(f"{path}.source.on", f"图层 {parent['id']} 没有开启 collide，不会落地")
        if phase["loop"]:
            _fail(f"{path}.source", "循环阶段暂不支持由其他粒子触发")


def _cycles(layers):
    links = {l["id"]: [x for x in (l.get("follow"), (l.get("source") or {}).get("layer")) if x] for l in layers}

    def walk(ident, seen):
        if ident in seen:
            _fail("layers", f"图层 {' → '.join([*seen, ident])} 互相引用")
        for other in links[ident]:
            walk(other, [*seen, ident])

    for ident in links:
        walk(ident, [])


def start_of(layer, design):
    """First frame of a layer, counted from the start of its phase."""
    return (design["markers"][layer["marker"]]["frame"] if layer.get("marker") else 0) + layer["start"]


def phase_of(design, ident):
    return next(p for p in design["phases"] if p["id"] == ident)


def length_of(design):
    """Frames of the whole preview."""
    return sum(p["frames"] * p["repeats"] for p in design["phases"])


# ------------------------------------------------------------------------------------------------ the contract in words
def _range(spec):
    unit = f" {spec['unit']}" if spec.get("unit") else ""
    return f"{spec['min']:g}..{spec['max']:g}{unit}"


def _words(spec, depth):
    """One field as text for the model that designs. Written from the definitions above, so it cannot disagree with them."""
    kind, pad = spec["type"], "  " * depth
    note = f"  // {spec['help']}" if spec.get("help") else ""
    if kind in ("number", "integer", "curve", "range"):
        return f"{'span' if kind == 'range' else kind} {_range(spec)}{note}"
    if kind in ("track", "vector"):
        return f"{kind}{spec['size'] if spec['size'] > 1 else ''} {_range(spec)}{note}"
    if kind == "points":
        return f"points{spec['size']} {spec['least']}..{spec['most']} of them, {_range(spec)}{note}"
    if kind == "held":
        return f"list of 1..{spec['most']} names of design.points{note}"
    if kind == "choice":
        return " | ".join(f'"{o}"' for o in spec["options"]) + note
    if kind == "gas":
        from .. import vfx_volume

        known = vfx_volume.manifest()
        return " | ".join(f'"{n}" ({known[n]["i18n"]["en"]["description"]})' for n in sorted(known)) + note
    if kind == "text":
        return f"text up to {spec['most']} characters{note}"
    if kind == "group":
        return "{" + note + "\n" + fields_in_words(spec["fields"], depth + 1) + f"\n{pad}}}"
    if kind == "rows":
        return f"list of 1..{spec['most']} {{" + note + "\n" + fields_in_words(spec["fields"], depth + 1) + f"\n{pad}}}"
    if kind == "variant":
        for name, options in SHARED.items():
            if spec["options"] is options:
                return f"{name}{note}"
        return f"object with type{note}\n" + _options(spec["options"], depth + 1)
    return {"flag": "true | false", "gradient": "gradient", "color": '"#RRGGBB"', "layer": "id of a layer of the same phase",
            "phase": "id of a phase", "marker": "marker name | null", "texture": "name of a texture of this design"}[kind] + note


def _options(options, depth):
    pad = "  " * depth
    return "\n".join(f'{pad}"{name}"' + (":\n" + fields_in_words(fields, depth + 1) if fields else "") for name, fields in options.items())


def fields_in_words(fields, depth=0):
    pad = "  " * depth
    return "\n".join(f"{pad}{name}{'?' if spec.get('optional') else ''}: {_words(spec, depth)}" for name, spec in fields.items())


SHARED = {"MASK": MASKS, "SHAPE": GEOMETRY}


def contract(*, pictures: bool, gas: bool) -> str:
    """The whole format, for the model that designs. `pictures` says whether it may ask for drawn textures, `gas` whether
    this computer can simulate."""
    offered = dict(KINDS)
    if not gas:
        field = KINDS["volume"]["field"]
        offered["volume"] = {**KINDS["volume"], "field": {
            **field, "options": {k: v for k, v in field["options"].items() if k != "simulated"},
            "help": "where there is gas: a recording from the library, or a shape broken up by noise"}}
    masks = MASKS if pictures else {k: v for k, v in MASKS.items() if k != "image"}
    textures = (', "textures": {name: {"prompt": what the picture shows, white on black}, up to 12, only when a mask of type image uses them}'
                if pictures else "")
    kinds = "\n".join(
        f'kind "{name}"\n' + "\n".join(
            f"  look: LOOK  // {spec['help']}" if key == "look"
            else f"  {key}{'?' if spec.get('optional') else ''}: {_words(spec, 1)}" for key, spec in fields.items())
        for name, fields in offered.items())
    return f"""Values
number, integer: a JSON number inside the range.
curve: a number, or 1 to 12 [time, value] pairs with rising times 0..1 over the life.
span: a number, or [low, high] for a random value between them.
track, track3: a value, or 1 to 12 [time, value, ease] entries over the life; ease is optional: {', '.join(EASES)}.
vector2, vector3: a list of that many numbers. points2, points3: a list of such lists.
gradient: 1 to 12 [time, "#RRGGBB"] pairs.
A field marked ? may be left out or null. Every other field is needed. Unknown fields are refused.
All lengths are metres, +Y is up, the ground is y = 0, the effect sits at the origin. {FPS} frames are one second.

Design
{{"version": {VERSION}, "design": DESIGN, "layers": [1 to {MAX_LAYERS} LAYER, drawn in this order]{textures}}}
DESIGN
{fields_in_words(DESIGN, 1)}
  phases: list of 1..8, one after another, 1800 frames at most in total {{
    id: lower case letters, digits and _, unique
{fields_in_words(PHASE, 2)}
  }}
  markers: object of up to 12 named moments, each {{"phase": id, "frame": integer}}, may be {{}}
  points?: object of up to {MAX_POINTS} named places outside the effect that the game moves, such as a bone, a target or the tip of something, only for ribbons with heldBy, each {{
{fields_in_words(POINT, 2)}
  }}

LAYER
  id: lower case letters, digits and _, unique
  name: text up to 60 characters in the language of the request
  kind: one of the kinds below
{fields_in_words(COMMON, 1)}
{kinds}

LOOK
{fields_in_words(LOOK, 1)}
MASK, object with type
{_options(masks, 1)}
SHAPE, object with type
{_options(GEOMETRY, 1)}"""
