"""The effect format, version 2, declared once.

Validation, the contract sent to the design model and the fields the workshop shows are all read from the tables in
this file. A field is required unless it is marked optional; leaving an optional field out means that thing is not
done, it never selects a hidden look. Units are metres, seconds, degrees and frames at 30 fps. +Y is up and the
ground is y = 0.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..const import const
from ..formats import (EASES, SpecError, check, check_fields, choice, curve, fail, fields_in_words, flag, gradient, group,
                       integer, keys_of, noting, number, options_in_words, points, real, ref, rows, span, text, track, variant,
                       vector, words)

FPS = 30
VERSION = 2
CATEGORIES = ("战斗特效", "环境特效", "交互特效")  # i18n-ignore: stored content values, shown through tc()
ID = re.compile(r"[a-z][a-z0-9_]{0,23}")
LAYER_ID = "id of a layer of the same phase"


def longest():
    """Frames of a phase, which is played once or repeated."""
    return round(FPS * const("size.effect"))


# ------------------------------------------------------------------------------------------------ what a surface shows
MASKS = {
    "disc": dict(
        inner=number(0, 1, "radius fraction that is fully solid"),
        softness=number(0.01, 1, (
            "width of the falloff from the solid part to the rim. At 1 it falls off like light around a lamp: a quarter of the brightness is left a "
            "quarter of the way to the rim and a twentieth half way, so what is seen of it is far narrower than the disc")),
    ),
    "ring": dict(
        radius=number(0.05, 0.98, "radius fraction of the line"),
        width=number(0.005, 0.6, "line width"),
        softness=number(0.01, 1, "0.01 crisp, 1 glow like"),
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
        texture=ref("texture", "name of a texture of this design", (
            "a texture of this design, painted by an image model; brightness times alpha is the pattern. Use it wherever the pattern has "
            "a drawing of its own; the other types are bare geometry. Whoever paints it is told what kind of layer "
            "it is for and how it lies on that: a sprite and a surface show the square as it is, a streak flies towards its upper border, a ribbon, a "
            "solid and a body are covered from border to border")),
        grid=vector(1, 16, 2, "columns and rows of a flipbook, [1, 1] is a single picture"),
        cycles=number(0, 60, "how often the flipbook plays over the life"),
    ),
}
# The place of a reference that a texture is painted after. Which references there are is known to vfx/cutout.py.
REFERENCE = dict(
    picture=integer(1, math.inf, "n of the picture marked REFERENCE n; either this or `seconds`", optional=True),
    seconds=number(0, math.inf, "a second of the reference video", "s", optional=True),
    across=vector(-0.5, 0.5, 2, "its left and right edge, from the middle of the picture, in widths of the picture; of a video the picture is the `part` of its `view`"),
    up=vector(-math.inf, math.inf, 2, "its lower and upper edge, from the same middle, in the same widths"),
    flat=flag("true: what is seen there lies on the ground and is straightened to how it looks from above, which only a video with a `view` allows"),
)
TEXTURE = dict(
    prompt=text(None, "what the picture shows, white on black, and how it lies in the square: how much of it is filled, what reaches the borders and what stays clear of them. Nobody else decides that"),
    reference=group(REFERENCE, "the place of a reference that shows this pattern: it is cut out, and the pattern is painted after it",
                    optional=True),
)
MASK = variant(MASKS, called="MASK", help="outline and structure, a square picture whose centre is the layer's centre")
NOISES = ("clouds", "cells", "streaks", "veins")
LOOK = dict(
    blend=choice(("add", "mix", "lit", "refract"), "add emits light, mix covers what is behind it and shows its colours in its own `glow` alone, whatever light there is, lit is a surface with a side towards the light and one away from it, refract bends the picture behind it, and a `glow` of 1 moves it by up to a tenth of a metre"),
    color=gradient("colours from 0 to 1"),
    colorBy=choice(("life", "value", "along"), "what runs through the colours: age, brightness of the pattern, or distance along the shape"),
    glow=curve(0, 60, "brightness of its own, 1 is a white sheet of paper; without it add and refract are nothing and mix is black, lit is seen by the light of the scene as well; more burns out towards white but does not spread, a halo needs a layer of its own"),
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
    roughness=number(0.02, 1, "required with lit, unused otherwise: 0.02 mirrors sharply, 1 is dull", optional=True),
    metallic=number(0, 1, "required with lit, unused otherwise", optional=True),
    clear=number(0, 1, "with lit: share of the light from behind that comes through the body, 0 none, 1 all of it. It is bent by the shape of the body and takes on `color` on its way", optional=True),
    bump=number(-0.5, 0.5, "with lit: how far the brightest of the pattern seems to stand out of the surface, negative lies deep. Highlights and what comes through follow its slopes, the outline stays", "m", optional=True),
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
        smooth=flag("true: the profile is a curve through its points and the surface is round, false: straight lines and facets"),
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
SHAPE = variant(GEOMETRY, called="SHAPE", help="solid shape")
BODY_NAME = "name of design.bodies"
OFF_SURFACE = number(-10, 10, "distance from the surface of the model, along its normals; negative lies inside", "m")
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

# ------------------------------------------------------------------------------------------------ simulated fluid
# The box is the layer's `size`: its floor is solid, what is in it leaves through the sides and the top. One second and one metre
# of the simulation are one of the layer while `play` runs once over `seconds` and the scale is 1.
SIMULATED = dict(
    play=curve(0, 40, "position in the recording, 1 is its end. A steady one closes into a loop and goes on past 1, any other holds its last picture"),
    seconds=number(0.1, 4, "length of the recording. It keeps 28 pictures at most, so what moves fast needs a short one", "s"),
    cohesion=number(0, 1, "what holds the fluid together. 0 nothing: it has no volume of its own, the air carries it and curls it, it mixes with the air and thins out. Above 0 it is heavier than the air: it flies its own way, keeps its volume, is drawn out into sheets and threads, tears into drops, comes down on the floor of the box and runs out there. From there on the number says how far neighbouring parts take each other along: near 0 hardly, it runs apart into thin threads and small drops; towards 1 all the way, with few, smooth and slow parts"),
    steady=flag("true: the fluid has been flowing for a while and the recording loops, what rises fast is drawn out into points; let `scale`, `position` and `density` make it appear and go, within a few frames for a burst. false: the source opens into still air at the first picture, which gives a cloud with a round rolling front when nothing holds it together"),
    source=variant({
        "sphere": dict(radius=number(0.02, 50, "radius", "m"), inner=number(0, 50, "radius of an empty middle, 0 filled", "m")),
        "disc": dict(radius=number(0.02, 50, "radius", "m"), inner=number(0, 50, "radius of an empty middle, 0 filled", "m"),
                     thickness=number(0.02, 20, "height of the disc", "m")),
    }, "where the fluid comes from, in the middle of the box"),
    height=number(0, 100, "middle of the source above the floor of the box", "m"),
    open=number(0.02, 1, "share of the recording in which the source is open, 1 when steady. With `cohesion` and not steady the fluid leaves ever more slowly until it closes: a short one throws a body, a longer one draws out what stays in touch with the source"),
    patches=number(0, 1, "0 an even source, 1 strong here and closed there, which splits the fluid into strands. With `cohesion` the closed places are gaps and what leaves the weak ones is slower, which draws the fluid out into points and tears it; without patches it keeps its shape for longer"),
    grain=number(0.02, 10, "size of the patches and of the ragged rim of the source", "m"),
    velocity=vector(-60, 60, 3, "speed at which the fluid leaves the source", "m/s"),
    outward=number(0, 60, "speed away from the middle on top of that, over the ground for a disc", "m/s"),
    swell=number(0, 60, "how fast the fluid expands in the source and pushes away what is around it: 0 not at all, 10 strongly, 30 violently. 0 with `cohesion`", "1/s"),
    life=number(0.03, 20, "time in which the fluid is used up on its way. It is worth 1 where it leaves the source and falls evenly to 0, its colour, its opacity and its lift with it: short ends in thin tips close to the source, long carries far and lasts", "s"),
    lift=number(-400, 400, "upward acceleration, negative sinks. Without `cohesion` it is that of fluid worth 1: 5 is slow, 100 to 200 draws it out far. With it all of the fluid has it, whatever it is worth: -9.8 is its weight on earth", "m/s2"),
    drag=number(0, 10, "air resistance per second. 0 with `cohesion`"),
    second=group(dict(
        life=number(0.03, 60, "time after which it is gone, counted from when the fluid leaves the source; it may outlast the fluid's own `life`", "s"),
        amount=curve(0, 1, "how much of it there is, from leaving the source at 0 to the end of its `life` at 1: rising from 0 it appears on the way, falling to 0 it goes slowly"),
        lift=number(-400, 400, "upward acceleration where there is all of it, on top of the fluid's own `lift`. 0 with `cohesion`", "m/s2"),
    ), "another substance in the same fluid, which moves with it and has a course of its own. `scattering` then shows this one and `emission` the first, each hiding the other where it is dense; without it both show the first", optional=True),
    turbulence=group(dict(
        strength=number(0, 200, "acceleration, 20 to 80 tears the outline apart. 0 with `cohesion`", "m/s2"),
        size=number(0.02, 20, "size of the swirls, about a third of the source", "m"),
    ), "air that tears the fluid"),
    seed=integer(0, 65535, "another number gives another course of the same fluid"),
)

# ------------------------------------------------------------------------------------------------ layer kinds
SOURCE = group(dict(
    layer=ref("layer", LAYER_ID, "particle layer in this phase"),
    on=choice(("land", "death"), "first plane contact or end of each source particle"),
), "one emission per event in a non-looping phase; position relative to event. No follow, repeat or attached. "
   "For whole bodies start is delay from event, no marker. Particle release times count from event.", optional=True)
KINDS = {
    "particles": dict(
        count=integer(1, 4000, "particles released in total, or per source event when `source` is set"),
        release=vector(0, 1, 2, "share of the layer's length in which they are released, [0, 0] is one burst", rising=True),
        source=SOURCE,
        area=variant({
            "point": {},
            "sphere": dict(radius=number(0, 50, "radius", "m"), shell=flag("only on the surface")),
            "disc": dict(radius=number(0, 50, "radius", "m"), inner=number(0, 50, "empty radius", "m")),
            "box": dict(size=vector(0, 100, 3, "size", "m")),
            "line": dict(end=vector(-100, 100, 3, "end point relative to the layer", "m")),
            "body": dict(name=ref("body", BODY_NAME, (
                "they start all over the surface of this model, evenly, and `position` is an offset from there. `outward` then leaves the surface "
                "where each one starts, and `attached` keeps a living one at its place on the surface. Without follow, source, collide, vortex, "
                "carriedBy and trail")), offset=OFF_SURFACE),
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
            "sprite": dict(
                turn=span(-1440, 1440, "in-plane rotation speed", "deg/s"),
                aspect=curve(0.02, 40, "height over width over the particle's life, before it is turned; `size` and `grow` say the width", optional=True),
            ),
            "streak": dict(
                aspect=number(0.2, 40, "length over width at rest"),
                smear=number(0, 0.3, "extra length from motion, exposure time", "s"),
            ),
            "solid": dict(shape=SHAPE, spin=span(0, 3000, "tumbling speed", "deg/s")),
        }, "how each particle is drawn: a picture facing the camera, a picture stretched along its motion, or a body"),
        collide=group(dict(
            bounce=number(0, 1, "fraction of speed along the normal kept on rebound"),
            friction=number(0, 1, "fraction of tangential speed lost at each contact"),
            plane=group(dict(
                position=vector(-200, 200, 3, "point on the plane", "m"),
                normal=vector(-1, 1, 3, "non-zero direction towards the permitted half-space"),
            ), "oriented contact plane in particle simulation space (relative to emitter if attached)", optional=True),
        ), "contact with y=0 unless a plane is specified", optional=True),
        turbulence=group(dict(
            strength=number(0, 100, "acceleration", "m/s2"),
            scale=number(0.05, 50, "size of the swirls", "m"),
        ), "divergence free swirling air", optional=True),
        vortex=group(dict(
            spin=number(-60, 60, "orbital speed at 1 m", "m/s"),
            pull=number(-60, 60, "acceleration towards the axis", "m/s2"),
        ), "whirl around the layer's vertical axis", optional=True),
        wind=vector(-50, 50, 3, "steady acceleration", "m/s2", optional=True),
        carriedBy=ref("layer", LAYER_ID, "volume layer whose simulated fluid carries the particles: `drag` brings them to its speed where they are, a high one at once, a low one hardly. Outside its box, and without this field, `drag` works against still air", optional=True),
        attached=flag("true moves living particles with the layer, false leaves them behind"),
        trail=group(dict(
            length=number(0.03, 3, "how long the trail remembers", "s"),
            width=number(0.01, 4, "width relative to the particle"),
        ), "ribbon behind each particle, drawn with the same look", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "ribbon": dict(
        path=variant(PATHS, "centre line; wake is the way this layer has just come, by its own tracks and by the game moving the effect, and ends where the layer is now"),
        heldBy=ref("held", "list of 1..2 names of design.points", most=2, optional=True, help=(
            "design.points that hold the ribbon. A wake held by one point is the way that point has come, held by two it is the surface "
            "the line between them has swept. Any other path needs two: its first and last point are carried to them and the rest keeps "
            "its shape between them. `position` is then an offset from the points; for a path other than wake its x lies across the line, "
            "y up and z along it, `rotation` may only roll it around the line, and ring or scatter copies stand around the line")),
        width=curve(0, 30, "width along the ribbon, from the start of its path at 0 to its end at 1; of a wake 0 is the oldest place and 1 where it is now. Required except for a wake held by two points, whose width is their distance", "m", optional=True),
        tile=number(0.01, 100, "length of ribbon one picture covers before it repeats; without it one picture is stretched over the whole ribbon. Not for a wake without heldBy", "m", optional=True),
        facing=choice(("camera", "flat"), "camera always turns its width to the viewer, flat lies in the plane of the path, or for a wake stands along the layer's own X axis; flat for a wake held by one point lies level, and one held by two is always flat"),
        look=group(LOOK, "appearance. The pattern runs along the ribbon, and so does `colorBy` along, from the same start. A texture lies on it unrolled: its left border "
                         "where the path starts, its right border where it ends, its upper border on the outer side of a flat arc, at the second point of a wake "
                         "held by two, on the +X side of a flat wake, and otherwise on the left of the way. The path bends it, so the texture itself is straight"),
    ),
    "surface": dict(
        source=SOURCE,
        size=vector(0.02, 200, 2, "width and depth before the scale track", "m"),
        stretch=track(0, 100, 2, "width and depth change by these factors, each by itself, on top of `scale`", optional=True),
        relief=curve(-20, 20, "height of the brightest part of the mask above the surface", "m", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "mesh": dict(
        source=SOURCE,
        shape=variant(GEOMETRY, "solid shape", called="SHAPE", more={"body": dict(
            name=ref("body", BODY_NAME, (
                "the layer is drawn on the surface of this model and moves as it moves. `position`, `rotation`, `scale` and `stretch` move, turn and "
                "enlarge the layer about the place of the model, along the axes of the effect. Without follow and source")),
            offset=OFF_SURFACE,
        )}),
        stretch=track(0, 100, 3, "its own x, y and z change by these factors, each by itself, on top of `scale`", optional=True),
        look=group(LOOK, "appearance, the picture wraps around the axis and runs from bottom to top. On a body it is laid on from every side, once over the "
                         "longest side of the body, and `along` and `reveal` run from its lowest point to its highest, as it stands without a motion"),
    ),
    "volume": dict(
        source=SOURCE,
        size=vector(0.02, 200, 3, "size of the box the gas fills", "m"),
        stretch=track(0, 100, 3, "the box and what is in it change by these factors along its own x, y and z, each by itself, on top of `scale`", optional=True),
        field=variant({
            "simulated": SIMULATED,
            "ellipsoid": dict(hollow=number(0, 0.95, "0 filled, towards 1 a shell")),
            "column": dict(top=number(0, 3, "width at the top relative to the bottom")),
            "slab": dict(falloff=number(0.05, 1, "share of the height that thins out")),
            "torus": dict(thickness=number(0.03, 0.9, "tube radius over ring radius")),
        }, "where there is gas: a simulated fluid run from numbers, or a shape broken up by noise. Gas whose motion is seen needs a simulation, the shapes suit gas that hardly moves"),
        detail=number(0, 1, "fine structure carved by noise"),
        detailScale=number(0.2, 16, "size of that structure, higher is finer"),
        drift=vector(-20, 20, 3, "how the fine structure moves", "m/s"),
        emission=group(dict(
            color=gradient("colours from thin gas at 0 to full gas at 1; in a simulation from used up to fresh out of the source"),
            glow=curve(0, 60, "brightness of full gas, 1 is a white sheet of paper; more burns out towards white"),
            tint=gradient("over the layer's life `color` is multiplied by this: white leaves it as it is, any other colour takes from it what that one lacks", optional=True),
            density=curve(0, 40, "opacity per metre of full gas"),
        ), "gas that emits light", optional=True),
        scattering=group(dict(
            color=gradient("colour over the layer's life"),
            density=curve(0, 80, "opacity per metre of full fluid: at 1 a third of what is behind comes through one metre, at 10 through ten centimetres"),
            roughness=number(0.02, 1, "gives the fluid a closed surface that mirrors lamps and surroundings and bends what is seen through it, 0.05 sharply, 0.5 dull; `density` alone says how much is seen through it. Without it the fluid has no surface", optional=True),
        ), "gas that catches light", optional=True),
    ),
    "light": dict(
        source=SOURCE,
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
    phase=ref("phase", "id of a phase", "the phase this layer belongs to"),
    marker=ref("marker", "marker name | null", nullable=True, help="marker that `start` counts from, null counts from the first frame of the phase"),
    start=integer(lambda: -longest(), longest, "first frame, relative to the marker", "frames"),
    length=integer(1, longest, "frames the layer lives; curves run from 0 to 1 over it", "frames"),
    position=track(-200, 200, 3, "place of the layer, fixed or moving", "m"),
    rotation=track(-3600, 3600, 3, "pitch, yaw, roll", "deg", optional=True),
    scale=track(0, 100, 1, "uniform scale", optional=True),
    follow=ref("layer", LAYER_ID, "moves along with this layer, on top of its own position", optional=True),
    repeat=group(dict(
        count=integer(2, 64, "copies"),
        layout=choice(("ring", "line", "scatter"), "arrangement"),
        extent=number(0, 100, "ring radius, line length or scatter radius", "m"),
        stagger=integer(0, 120, "frames between one copy and the next", "frames"),
        vary=number(0, 1, "random difference in size and turn"),
        outward=flag("turn each copy to face away from the centre"),
    ), "several copies, not for particles", optional=True),
)
LISTS = ("phases", "markers", "points", "bodies")  # what a design names for its layers and for the game
SWITCHES = {"visible": True, "locked": False}
PHASE = dict(
    frames=integer(3, longest, "length", "frames"),
    loop=flag("true repeats seamlessly until the game moves on, false plays once"),
    repeats=integer(1, 20, "how often the preview plays it, 1 unless it loops"),
    fade=integer(0, 60, "loop only: how long its steady layers take to appear and to go, 0 when it does not loop", "frames"),
    travel=vector(-100, 100, 3, "speed at which the game carries the effect in this phase, [0, 0, 0] when it stays", "m/s"),
)
# A place outside the effect: a bone, a target, the tip of something. The game moves it; the preview uses what is written here.
POINT = dict(
    phase=ref("phase", "id of a phase", "phase in which it moves in the preview, again with every turn of a loop"),
    start=integer(0, longest, "first frame of that movement in the phase; until then it waits where the movement begins", "frames"),
    length=integer(1, longest, "how long it moves, afterwards it stays where the movement ends", "frames"),
    position=track(-200, 200, 3, "where it is, measured from the place of the effect; `travel` does not carry it along", "m"),
    turn=group(dict(
        rotation=track(-3600, 3600, 3, "pitch, yaw, roll", "deg"),
        arm=vector(-100, 100, 3, "from `position` to the point before it is turned", "m"),
    ), "the point sits at the end of an arm that turns about `position`, for swings and orbits", optional=True),
)
# A model outside the effect, whose surface layers lie on or leave. The game gives and moves it; the preview uses what is written here.
BODY = dict(
    shape=variant(GEOMETRY, "what stands there in the preview. In the game it is any model", called="SHAPE", more={"figure": dict(
        height=number(0.1, 20, "of an upright person, with the feet on the place of the body", "m"))}),
    **{key: POINT[key] for key in ("phase", "start", "length", "position")},
    turn={**POINT["turn"], "help": "it stands at the end of an arm that turns about `position`, and turns with the arm; an `arm` of [0, 0, 0] turns it on its place"},
)
DESIGN = dict(
    radius=number(0.1, 100, "gameplay radius; games scale the effect through it", "m"),
    color=dict(type="color", help="its main colour; when another one is picked for a use of it, every colour turns by the same step"),
    seed=integer(0, 65535, "random seed"),
)


# ------------------------------------------------------------------------------------------------ validation
def _layer_ref(value, spec, path, ctx):
    if value not in ctx["layers"]:
        fail(path, f"没有图层 {value}")
    if value == ctx["id"]:
        fail(path, "不能引用自己")


def _held_ref(value, spec, path, ctx):
    if not isinstance(value, list) or not 1 <= len(value) <= spec["most"] or any(not isinstance(v, str) for v in value) or len(set(value)) < len(value):
        fail(path, f"需要 1 到 {spec['most']} 个不同的外部点名称")
    for i, name in enumerate(value):
        if name not in ctx["points"]:
            fail(f"{path}[{i}]", f"没有外部点 {name}；已有 {', '.join(ctx['points']) or '无'}")


def body_of(layer):
    """The body of the design that a layer lies on or whose surface its particles leave, None for any other layer."""
    place = layer.get({"mesh": "shape", "particles": "area"}.get(layer.get("kind")))
    return place.get("name") if isinstance(place, dict) and place.get("type") == "body" else None


def _named(key, what, listed=True):
    def look_up(value, spec, path, ctx):
        if not isinstance(value, str) or value not in ctx[key]:
            fail(path, f"没有{what} {value}" + (f"；已有 {', '.join(ctx[key]) or '无'}" if listed else ""))

    return look_up


REFS = {"layer": _layer_ref, "held": _held_ref, "marker": _named("markers", "触发点"), "phase": _named("phases", "阶段"),
        "texture": _named("textures", "贴图", False), "body": _named("bodies", "外部模型")}


def problems(graph: Any) -> list[SpecError]:
    """Everything that is wrong with a graph, so that its author can put it right in one go."""
    found: list[SpecError] = []
    with noting(found):
        validate(graph, found)
    return found


def validate(graph: Any, found: list | None = None) -> dict[str, Any]:
    """Return the graph when it follows the contract, else raise SpecError with the place that does not.
    With `found` every field is looked at and its problems are added there."""
    keys_of(graph, ("version", "design", "layers", "textures"), ("version", "design", "layers"), "graph")
    if graph["version"] != VERSION:
        fail("version", f"只支持版本 {VERSION}")
    design = graph["design"]
    names = shared_design(design, found)
    if names is None:
        return graph
    markers, points, bodies = design["markers"], design.get("points", {}), design.get("bodies", {})
    textures = graph.get("textures") or {}
    if not isinstance(textures, dict):
        fail("textures", "需要对象")
    from .images import check_texture

    for name, entry in textures.items():
        if not ID.fullmatch(name):
            fail(f"textures.{name}", "名称用小写字母、数字和下划线")
        check_texture(entry, f"textures.{name}")
    layers = graph["layers"]
    if not isinstance(layers, list) or not layers:
        fail("layers", "需要至少 1 个图层")
    ids = [layer.get("id") if isinstance(layer, dict) else None for layer in layers]
    for i, ident in enumerate(ids):
        if not isinstance(ident, str) or not ID.fullmatch(ident) or ids.index(ident) != i:
            fail(f"layers[{i}].id", "需要唯一的小写英文标识")
    before = len(found or ())
    for i, layer in enumerate(layers):
        path = f"layers[{i}]"
        with noting(found):
            if not isinstance(layer.get("kind"), str) or layer["kind"] not in KINDS:
                fail(f"{path}.kind", f"只能是 {', '.join(KINDS)}")
            fields = {**COMMON, **KINDS[layer["kind"]]}
            if layer["kind"] == "particles":
                fields.pop("repeat")
            if layer.get("phase") not in names:
                fail(f"{path}.phase", f"没有阶段 {layer.get('phase')}；已有 {', '.join(names)}")
            mates = [l["id"] for l in layers if l.get("phase") == layer["phase"]]
            ctx = dict(refs=REFS, null=True, layers=mates, id=layer["id"], phases=names, textures=textures, points=points, bodies=bodies, found=found,
                       markers=[k for k, m in markers.items() if m["phase"] == layer["phase"]])
            _layer(layer, layers, fields, path, ctx, design)
    if len(found or ()) == before:
        _cycles(layers)
    return graph


def _layer(layer, layers, fields, path, ctx, design):
    found = ctx["found"]
    before = len(found or ())
    with noting(found):
        keys_of(layer, ("id", "name", "kind", *SWITCHES, *fields),
                ("id", "name", "kind", *(k for k, s in fields.items() if not s.get("optional") and s["type"] != "marker")), path)
    for key, spec in dict(fields, name=text(None, "")).items():
        if key in layer:
            with noting(found):
                check(layer[key], spec, f"{path}.{key}", ctx)
    for key in SWITCHES:
        if key in layer and type(layer[key]) is not bool:
            fail(f"{path}.{key}", "需要 true 或 false")
    if len(found or ()) > before:
        return  # What follows compares fields with each other and needs them whole.
    look = layer.get("look") or {}
    needed = [(k, "受光的图层（lit）") for k in ("roughness", "metallic") if look.get("blend") == "lit"]
    needed += [("edge", "用了 erode 或 reveal 的图层")] if look.get("erode") is not None or look.get("reveal") is not None else []
    if look.get("blend") != "lit":
        for key in ("clear", "bump"):
            if look.get(key):
                with noting(found):
                    fail(f"{path}.look.{key}", "只有受光的图层（lit）有这一项")
    for key, who in needed:
        if look.get(key) is None:
            with noting(found):
                fail(f"{path}.look.{key}", f"{who}需要写明这一项")
    begin, frames = start_of(layer, design), phase_of(design, layer["phase"])["frames"]
    if not 0 <= begin < frames:
        fail(f"{path}.start", f"开始帧是 {begin}，需要在 0 到 {frames - 1} 之间")
    _source(layer, layers, path, design)
    _on_body(layer, layers, path)
    if layer["kind"] == "volume" and not (layer.get("emission") or layer.get("scattering")):
        fail(path, "体积图层需要 emission 或 scattering")
    if layer["kind"] == "volume" and layer["field"]["type"] == "simulated":
        _simulated(layer, path)
    if layer["kind"] == "particles":
        _particles(layer, layers, path, design)
    if layer["kind"] == "shake" and layer.get("repeat"):
        fail(f"{path}.repeat", "震屏图层不能重复")
    if layer["kind"] == "ribbon":
        _ribbon(layer, path)


def _on_body(layer, layers, path):
    """Where a model of the game is, only the game knows: nothing can be worked out before that needs it."""
    if body_of(layer) is not None:
        for key in ("follow", "source", "collide", "vortex", "carriedBy", "trail"):
            if layer.get(key) is not None:
                fail(f"{path}.{key}", "在外部模型表面上的图层不能写这一项")
    for key, other in (("follow", layer.get("follow")), ("source.layer", (layer.get("source") or {}).get("layer"))):
        if other is not None and body_of(next(l for l in layers if l["id"] == other)) is not None:
            fail(f"{path}.{key}", f"图层 {other} 在外部模型的表面上，它的位置只有游戏知道")


def _simulated(layer, path):
    """What the simulation cannot run, before anything is busy with it."""
    size, field, path = layer["size"], layer["field"], f"{path}.field"
    source = field["source"]
    if source["inner"] >= source["radius"]:
        fail(f"{path}.source.inner", f"需要小于 radius（{source['radius']:g}）")
    if source["radius"] > min(size[0], size[2]) / 2:
        fail(f"{path}.source.radius", f"源头超出了图层的盒子，最大 {min(size[0], size[2]) / 2:g}")
    if field["height"] >= size[1]:
        fail(f"{path}.height", f"源头超出了图层的盒子，需要小于 {size[1]:g}")
    if max(size) > 16 * min(size):
        fail(f"{path[:-6]}.size", "模拟的盒子最长边不能超过最短边的 16 倍")
    if field["steady"] and field["open"] != 1:
        fail(f"{path}.open", "steady 为 true 时源头一直开着，写 1")
    second = field.get("second")
    if second and not layer.get("scattering"):
        fail(f"{path}.second", "由 scattering 画出来，这个图层没有写它")
    if field["cohesion"]:  # Blender's solver throws it, and has none of these
        for key, value in (("swell", field["swell"]), ("drag", field["drag"]), ("turbulence.strength", field["turbulence"]["strength"]),
                           ("second.lift", second["lift"] if second else 0)):
            if value:
                fail(f"{path}.{key}", "有 cohesion 的流体不用这一项，写 0")


def _ribbon(layer, path):
    held, wake = layer.get("heldBy"), layer["path"]["type"] == "wake"
    between = wake and held is not None and len(held) == 2
    if between and layer.get("width") is not None:
        fail(f"{path}.width", "两个外部点扫过的面以两点的距离为宽度，不能再写 width")
    if between and layer["facing"] != "flat":
        fail(f"{path}.facing", "两个外部点扫过的面只能是 flat")
    if not between and layer.get("width") is None:
        fail(f"{path}.width", "需要写明这一项")
    if layer.get("tile") is not None and wake and not held:
        fail(f"{path}.tile", "没有 heldBy 的 wake 不能平铺图案")
    if not held:
        return
    for key in ("follow", *(("rotation", "scale", "repeat") if wake else ())):
        if layer.get(key) is not None:
            fail(f"{path}.{key}", "由外部点带动的条带不能写这一项")
    if wake:
        return
    if len(held) != 2:
        fail(f"{path}.heldBy", "除 wake 以外的路径需要两个外部点，对应它的两端")
    turned = layer.get("rotation")
    if turned is not None:
        keys = [k[1] for k in turned] if isinstance(turned[0], list) else [turned]
        if any(pitch or yaw for pitch, yaw, _ in keys):
            fail(f"{path}.rotation", "由外部点带动时只能绕这条线转动，前两个数写 0")
    if math.dist(*ends_of(layer["path"])) < 1e-3:
        fail(f"{path}.path", "首尾是同一个点的路径不能拉到两个外部点之间")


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
        fail(f"{path}.look.blend", "只有 solid 粒子能受光")
    phase = phase_of(design, layer["phase"])
    if phase["loop"]:
        top = layer["life"][1] if isinstance(layer["life"], list) else layer["life"]
        if top * FPS > phase["frames"]:
            fail(f"{path}.life", f"循环阶段里粒子寿命不能超过一圈（{phase['frames'] / FPS:.2f} 秒）")
    if layer.get("carriedBy"):
        carrier = next(l for l in layers if l["id"] == layer["carriedBy"])
        if carrier["kind"] != "volume" or carrier["field"]["type"] != "simulated":
            fail(f"{path}.carriedBy", f"图层 {carrier['id']} 不是模拟的流体，带不动粒子")
        if not layer["drag"]:
            fail(f"{path}.drag", "写了 carriedBy，需要大于 0，否则流体带不动粒子")
        if layer["attached"]:
            fail(f"{path}.attached", "写了 carriedBy，需要 false：跟着图层走的粒子不会被流体带走")
    plane = (layer.get("collide") or {}).get("plane")
    if plane and math.hypot(*plane["normal"]) < 1e-9:
        fail(f"{path}.collide.plane.normal", "需要非零方向")


def _source(layer, layers, path, design):
    source = layer.get("source")
    if source:
        phase = phase_of(design, layer["phase"])
        if layer.get("follow") or layer.get("repeat") or layer.get("attached") or (layer["kind"] != "particles" and layer.get("marker")):
            fail(f"{path}.source", "事件位置不能同时跟随、重复或附着，整体触发也不能使用 marker")
        parent = next(l for l in layers if l["id"] == source["layer"])
        if parent["kind"] != "particles":
            fail(f"{path}.source.layer", "只能来自粒子图层")
        if source["on"] == "land" and not parent.get("collide"):
            fail(f"{path}.source.on", f"图层 {parent['id']} 没有开启 collide，不会落地")
        if phase["loop"]:
            fail(f"{path}.source", "循环阶段暂不支持由其他粒子触发")


def check_reference(where, path):
    """The fields of the place a texture is painted after. Whether there is such a place is asked in vfx/cutout.py."""
    check_fields(where, REFERENCE, path, dict(null=True))
    if (where.get("picture") is None) == (where.get("seconds") is None):
        fail(path, "需要 picture 和 seconds 中的一个")
    for key in ("across", "up"):
        if where[key][0] >= where[key][1]:
            fail(f"{path}.{key}", "写成 [小, 大]")


def _cycles(layers):
    links = {l["id"]: [x for x in (l.get("follow"), l.get("carriedBy"), (l.get("source") or {}).get("layer")) if x] for l in layers}

    def walk(ident, seen):
        if ident in seen:
            fail("layers", f"图层 {' → '.join([*seen, ident])} 互相引用")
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
def contract() -> str:
    """The whole format, for the model that designs. The same everywhere: what a computer lacks stops the step that needs
    it and never makes the design a lesser one."""
    kinds = "\n".join(
        f'kind "{name}"\n' + "\n".join(
            f"  look: LOOK  // {spec['help']}" if key == "look"
            else f"  {key}{'?' if spec.get('optional') else ''}: {words(spec, 1)}" for key, spec in fields.items())
        for name, fields in KINDS.items())
    return f"""Values
number, integer: a JSON number inside the range.
curve: a number, or [time, value] pairs with rising times 0..1 over the life.
span: a number, or [low, high] for a random value between them.
track, track2, track3: a value, or [time, value, ease] entries over the life; ease is optional: {', '.join(EASES)}.
vector2, vector3: a list of that many numbers. points2, points3: a list of such lists.
gradient: [time, "#RRGGBB"] pairs.
A field marked ? may be left out or null. Every other field is needed. Unknown fields are refused.
All lengths are metres, +Y is up, the ground is y = 0, the effect sits at the origin. {FPS} frames are one second.

Design
{{"version": {VERSION}, "design": DESIGN, "layers": [LAYER, ... drawn in this order], "textures": {{name: TEXTURE, only when a mask of type image uses them}}}}
DESIGN
{fields_in_words(DESIGN, 1)}
  phases: list of 1 or more, one after another {{
    id: lower case letters, digits and _, unique
{fields_in_words(PHASE, 2)}
  }}
  markers: object of named moments, each {{"phase": id, "frame": integer}}, may be {{}}
  points?: object of named places outside the effect that the game moves, such as a bone, a target or the tip of something, only for ribbons with heldBy, each {{
{fields_in_words(POINT, 2)}
  }}
  bodies?: object of named models outside the effect that the game gives and moves, only for a mesh with the shape body and particles with the area body, each {{
{fields_in_words(BODY, 2)}
  }}

LAYER
  id: lower case letters, digits and _, unique
  name: a few words in the language of the request
  kind: one of the kinds below
{fields_in_words(COMMON, 1)}
{kinds}

LOOK
{fields_in_words(LOOK, 1)}
TEXTURE
{fields_in_words(TEXTURE, 1)}
MASK, object with type
{options_in_words(MASKS, 1)}
SHAPE, object with type
{options_in_words(GEOMETRY, 1)}"""

# A still establishes spatial constraints only. No motion, guessed crop, threshold, camera or target.
STILL_CHECKS = rows(dict(type=choice(("style", "match"), "style: manual comparison only; match: measure a specified frame"),
                         picture=integer(1, math.inf, "REFERENCE number of a still")), None,
                    "Cover each still explicitly. Use style only for style guidance. Never infer motion from one picture.",
                    kinds={"style": {}, "match": dict(
                        target=variant({"composite": {}, "layer": dict(id=text(None, "exact visible layer id"))}, "what to render"),
                        frame=integer(0, math.inf, "absolute frame of the preview at 30 fps"),
                        required=flag("must pass for delivery"),
                        part=vector(0, 1, 4, "left, top, right, bottom fractions of the reference from the top left"),
                        mask=choice(("none", "alpha"), "whether to weight pixels by reference alpha"),
                        down=number(-20, 90, "camera pitch down, degrees"),
                        aim=number(-5, 50, "camera target height at origin in metres"),
                        width=number(0.5, 200, "width of the crop at the target in metres"),
                        daylight=number(0, 1, "stage illumination"),
                        limits=group(dict(
                            brightness=number(0, 1, "maximum mean absolute luminance error", optional=True),
                            colour=number(0, 1, "maximum mean absolute RGB error", optional=True),
                            position=number(0, 1, "maximum luminance centroid shift as a fraction of the diagonal", optional=True),
                            shape=number(0, 1, "maximum spatial variation distance between normalized luminance maps", optional=True),
                        ), "choose one or more explicit tolerances justified by the goal"))})


def draws_at(header, frame):
    """A phase's tail may remain visible beside the following phase."""
    begin = 0
    for phase in header["phases"]:
        lasts, local = phase["frames"] * phase["repeats"], frame - begin
        if local < 0:
            break
        begin += lasts
        if local > lasts + phase["tail"]:
            continue
        if phase["loop"]:
            local %= phase["frames"]
        for draw in phase["draws"]:
            intervals = draw.get("intervals", [(draw["first"], draw["first"] + draw["frames"] - 1)])
            if any(first <= local <= last for first, last in intervals):
                yield draw


def still_checks(value, stills, graph=None, header=None):
    check(value, STILL_CHECKS, "referenceChecks", dict(null=False))
    for i, row in enumerate(value):
        path = f"referenceChecks[{i}]"
        if row["picture"] not in stills:
            fail(path + ".picture", f"可用 REFERENCE {sorted(stills)}")
        if row["type"] == "style":
            continue
        l, t, r, b = row["part"]
        if l >= r or t >= b:
            fail(path + ".part", "需要左、上、右、下边界，宽高大于零")
        if not row["limits"]:
            fail(path + ".limits", "需要至少一项验收判据")
        if graph and row["target"]["type"] == "layer":
            if row["target"]["id"] not in [x["id"] for x in graph["layers"] if x.get("visible", True)]:
                fail(path + ".target.id", f"需要可见的图层，找不到 {row['target']['id']}")
        if header and row["frame"] >= header["total"]:
            fail(path + ".frame", f"需要 0 到 {header['total'] - 1} 的帧")
        if header and row["target"]["type"] == "layer":
            if not any(draw["layer"] == row["target"]["id"] for draw in draws_at(header, row["frame"])):
                fail(path + ".frame", f"图层 {row['target']['id']} 在第 {row['frame']} 帧没有绘制记录")
    if missing := set(stills) - {row["picture"] for row in value}:
        fail("referenceChecks", f"缺少 REFERENCE {sorted(missing)}，请在 referenceChecks 指定比对关系或明确为 style")


def shared_design(design, found=None):
    """Validate the time and space contract before any component is commissioned."""
    keys_of(design, (*DESIGN, *LISTS, "locks"), ("phases", "markers"), "design")
    for key, spec in DESIGN.items():
        with noting(found):
            keys_of(design, design, (key,), "design")
            check(design[key], spec, f"design.{key}", dict(null=True))
    before = len(found or ())
    phases = design["phases"]
    if not isinstance(phases, list) or not phases:
        fail("design.phases", "需要至少 1 个阶段")
    names = []
    for i, phase in enumerate(phases):
        path = f"design.phases[{i}]"
        keys_of(phase, ("id", *PHASE), ("id", *PHASE), path)
        if not isinstance(phase["id"], str) or not ID.fullmatch(phase["id"]) or phase["id"] in names:
            fail(f"{path}.id", "需要唯一的小写英文标识")
        names.append(phase["id"])
        for key, spec in PHASE.items():
            with noting(found):
                check(phase[key], spec, f"{path}.{key}", dict(null=True))
        if phase["repeats"] != 1 and not phase["loop"]:
            fail(f"{path}.repeats", "只播一次的阶段 repeats 为 1")
        if phase["fade"] and not phase["loop"]:
            fail(f"{path}.fade", "只播一次的阶段 fade 为 0，淡入淡出写在图层的 opacity 里")
    if len(found or ()) > before:
        return None  # Layers are measured against the phases, which have to be right first.
    markers = design["markers"]
    if not isinstance(markers, dict):
        fail("design.markers", "需要对象")
    for name, marker in markers.items():
        path = f"design.markers.{name}"
        if not ID.fullmatch(name):
            fail(path, "名称用小写字母、数字和下划线")
        keys_of(marker, ("phase", "frame"), ("phase", "frame"), path)
        if marker["phase"] not in names:
            fail(f"{path}.phase", f"没有阶段 {marker['phase']}")
        real(marker["frame"], 0, phase_of(design, marker["phase"])["frames"] - 1, f"{path}.frame", True)
    for key, spec in (("points", POINT), ("bodies", BODY)):
        named = design.get(key, {})
        if not isinstance(named, dict):
            fail(f"design.{key}", "需要对象")
        for name, one in named.items():
            path = f"design.{key}.{name}"
            if not ID.fullmatch(name):
                fail(path, "名称用小写字母、数字和下划线")
            check_fields(one, spec, path, dict(refs=REFS, null=True, phases=names, found=found))
            if len(found or ()) == before and one["start"] >= phase_of(design, one["phase"])["frames"]:
                fail(f"{path}.start", f"需要在 0 到 {phase_of(design, one['phase'])['frames'] - 1} 之间")
    locks = design.get("locks") or []
    if not isinstance(locks, list) or any(k not in (*DESIGN, *LISTS) for k in locks):
        fail("design.locks", f"只能锁定 {', '.join((*DESIGN, *LISTS))}")
    return names


ASSEMBLY = ("Use 'plan' to request component design, or provide an explicit object: "
            "{title, category, design: DESIGN, components: [{id, goal, layers: [layer ids in drawing order], after: [upstream component ids], "
            "locked: boolean}], outputs: [{id, components: [component ids]}], referenceChecks if still pictures, view and closer if videos}. "
            "All ids unique lower-case identifiers. Each component is independently renderable, has unique texture names and receives "
            "the shared design verbatim (same origin, metres, +Y up, phases, seed, markers, points, bodies and 30fps time base). "
            "Use after for information needed from a finished upstream component. Never invent undeclared dependencies. "
            "Specify concrete spatial and temporal interfaces in each goal. Components draw in list order even when execution differs. "
            "Outputs are independently reusable files in addition to the checked full composition. Use [] for only the composition.")


def assembly(value, *, stills, films, checks, category, color):
    keys = ["title", "category", "design", "components", "outputs"]
    if stills and not checks:
        keys.append("referenceChecks")
    if films:
        keys.extend(["view", "closer"])
    keys_of(value, keys, keys, "assembly")
    check(value["title"], text(None, ""), "assembly.title", dict(null=False))
    check(value["category"], choice([category] if category else CATEGORIES, ""), "assembly.category", dict(null=False))
    shared_design(value["design"])
    if color and value["design"]["color"] != color:
        fail("assembly.design.color", f"需要 {color}")
    if not isinstance(value["components"], list) or not value["components"]:
        fail("assembly.components", "需要组件清单")
    if not isinstance(value["outputs"], list):
        fail("assembly.outputs", "需要交付清单")

    def ids(items, where, allow_empty=False):
        if (not isinstance(items, list) or not (allow_empty or items)
                or not all(isinstance(i, str) and ID.fullmatch(i) for i in items) or len(set(items)) != len(items)):
            fail(where, "需要不重复的小写英文标识列表")
        return items

    layers, waits = [], {}
    for i, part in enumerate(value["components"]):
        path = f"assembly.components[{i}]"
        keys = ("id", "goal", "layers", "after", "locked")
        keys_of(part, keys, keys, path)
        check(part["goal"], text(None, ""), path + ".goal", dict(null=False))
        check(part["locked"], flag(""), path + ".locked", dict(null=False))
        layers.extend(ids(part["layers"], path + ".layers"))
        ids([*waits, part["id"]], path + ".id")
        waits[part["id"]] = set(ids(part["after"], path + ".after", True))
    ids(layers, "assembly.components.layers")
    done = set()
    while waiting := set(waits) - done:
        ready = {name for name in waiting if waits[name] <= done}
        if not ready:
            fail("assembly.components.after", f"缺少来源或循环依赖 {sorted(waiting)}")
        done |= ready
    names = []
    for i, output in enumerate(value["outputs"]):
        path = f"assembly.outputs[{i}]"
        keys_of(output, ("id", "components"), ("id", "components"), path)
        names.append(output["id"])
        ids(names, path + ".id")
        if unknown := set(ids(output["components"], path + ".components")) - done:
            fail(path + ".components", f"没有组件 {sorted(unknown)}")
    if stills:
        rows_ = checks or value["referenceChecks"]
        still_checks(rows_, stills)
        for row in rows_:
            if row["type"] == "match" and row["target"]["type"] == "layer" and row["target"]["id"] not in layers:
                fail("referenceChecks.target.id", f"可用 {layers}")


PROFILE = group(dict(
    counts=rows(dict(instances=integer(1, math.inf, "synchronized instances at the same origin")), None,
                "one run per count with the same design seed and camera", once="instances"),
    budgetMs=number(0, math.inf, "maximum P95 GPU frame time in milliseconds", optional=True),
), "Opt-in playback measurement on the preview machine at 640x360 over the preview key frames. "
   "No budget judgement without an explicit budget and a complete set of GPU timings.")
