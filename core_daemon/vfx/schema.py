"""The effect format, version 2, declared once.

Validation, the contract sent to the design model and the fields the workshop shows are all read from the tables in
this file. A field is required unless it is marked optional; leaving an optional field out means that thing is not
done, it never selects a hidden look. Units are metres, seconds, degrees and frames at 30 fps. +Y is up and the
ground is y = 0.

A bound stands only where a formula, a file, a graphics card or memory needs it, and the text of the field says which. 0.001
is the lowest value of what is divided by.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..const import const, shown
from ..workflow import dependencies
from ..formats import (EASES, SpecError, check, check_fields, choice, curve, fail, fields_in_words, flag, gradient, group,
                       integer, keys_of, noting, number, options_in_words, points, real, ref, rows, span, text, track, variant,
                       vector, words)

FPS = 30
VERSION = 2
CATEGORIES = ("战斗特效", "环境特效", "交互特效")  # i18n-ignore: stored content values, shown through tc()
ID = re.compile(r"[a-z][a-z0-9_]*")
LAYER_ID = "id of a layer of the same phase"


def longest():
    """Frames of a phase, which is played once or repeated."""
    return round(FPS * const("size.effect"))


# ------------------------------------------------------------------------------------------------ what a surface shows
# A pattern is a picture of 512 pixels across (images.py): what would be finer than two of them is not taken.
_PATTERNS = {
    "disc": dict(
        inner=number(0, 1, "radius fraction that is fully solid"),
        softness=number(0, 1, (
            "width of the falloff from the solid part to the rim. At 1 it falls off like light around a lamp: a quarter of the brightness is left a "
            "quarter of the way to the rim and a twentieth half way, so what is seen of it is far narrower than the disc")),
    ),
    "ring": dict(
        radius=number(0, 1, "radius fraction of the line"),
        width=number(0, None, "line width, in the same share"),
        softness=number(0, 1, "0 a crisp line, 1 one that fades out from its middle to twice its width"),
    ),
    "rays": dict(
        count=integer(1, 800, "number of rays; at 800 they are a pixel of the picture apart"),
        width=number(0, 1, "angular share of each ray"),
        variation=number(0, 1, "irregular length and spacing"),
        core=number(0, 1, "size of the solid centre"),
    ),
    "streak": dict(
        head=number(0, 1, "roundness of the leading end"),
        tail=number(0, 1, "how far the trailing end tapers"),
        width=number(0, 1, "body width"),
        softness=number(0, 1, "edge softness"),
    ),
    "polygon": dict(
        sides=integer(3, None, "number of sides"),
        hollow=number(0, 1, "0 solid, towards 1 only the outline"),
        softness=number(0, 1, "edge softness"),
        roundness=number(None, None, "0 straight sides. Negative pinches them inward, at -1 as far as the middle; positive bulges them out, at 1 to a circle and above it beyond"),
    ),
    "cells": dict(
        count=integer(1, 65536, "number of cells; at 65536 they are two pixels of the picture wide"),
        width=number(0, 1, "gap width between cells, as a share of a cell"),
        irregular=number(0, 1, "0 honeycomb, 1 random"),
        invert=flag("true draws the gaps, false the cells"),
    ),
    "puff": dict(
        lumps=number(0, 128, "billows across half the picture, higher is finer: up to 1 the coarsest there are, at 128 two pixels each"),
        ragged=number(0, 1, "how much noise eats into the outline"),
        softness=number(0, 1, "outline softness"),
    ),
    "band": dict(
        softness=number(0, 1, "falloff to both long edges"),
        ends=number(0, 1, "falloff to both ends"),
    ),
    "axes": dict(
        u=curve(0, 1, "brightness over U, across a ribbon, from sideA to sideB on edges"),
        v=curve(0, 1, "brightness over V, along a ribbon. Multiplied by u at each pixel. The reveal runs along V"),
    ),
    "full": dict(),
    "valueNoise": dict(
        grid=vector(1, None, 2, "periodic lattice counts along U and V. Spacing below two pixels aliases", whole=True),
        seed=integer(0, None, "random stream for this lattice alone. Without a seed it follows design.seed", optional=True),
    ),
}
_BAKE_UV = dict(
    tiles=vector(None, None, 2, "repeats on U and V about the centre. Negative mirrors"),
    rotation=number(None, None, "turn about the centre from U towards V", "deg"),
    offset=vector(None, None, 2, "shift of the picture in repeats along U and V"),
    wrap=choice(("repeat", "clip"), "repeat outside the tile or set those samples to zero"),
)
_SAMPLES = dict(
    pixels=dict(
        texture=ref("texture", "name of a texture of this design",
                    "a still picture, baked to the 512 by 512 pattern grid. Same orientation as image on this layer"),
        channel=choice(("value", "red", "green", "blue", "alpha"),
                       "value: brightness of the stored RGB times alpha. Other choices: a single stored channel, 0..1, "
                       "before lighting and tint, independent of the rgba flag. As base, the result supplies coverage and height. Reveal runs radially"),
    ))
_STAMP = variant({**_PATTERNS, **_SAMPLES}, called="STAMP", help="")
_OPERAND = dict(
    mask=_STAMP,
    mapping=group(_BAKE_UV, "UV transform of this operand only", optional=True),
    levels=curve(0, 1, "map the operand value 0..1 through this curve before use", optional=True),
)


def _along_path(use):
    return dict(
        path=points(2, 2, None, None, None, use + " Points [U,V] in the individual cell, V upwards. "
                    "Consecutive points must differ to define a tangent. On the straight strip V runs from 0 to 1 "
                    "by length along the path, U increases to the right looking from start to end."),
        smooth=flag("true interpolates the points with a Catmull-Rom curve, false joins them by straight segments"),
        width=curve(0, None, "full width normal to the path, in cell heights, by share of length. "
                    "Must be positive to map a distance across the strip to U"),
    )


_APPLY = variant({
    "blend": dict(
        **_OPERAND,
        mode=choice(("replace", "add", "subtract", "multiply", "screen", "min", "max", "difference"),
                    "combine the current channel A with operand value B. screen is 1-(1-A)(1-B), difference is abs(A-B). Clamped to 0..1"),
        opacity=number(0, 1, "interpolate from the input to the blended value. Omit for the blended value", optional=True),
    ),
    "displace": dict(
        **_OPERAND,
        distance=vector(None, None, 2, "image displacement along U and V in repeats, multiplied by operand value minus 0.5"),
        wrap=_BAKE_UV["wrap"],
    ),
    "transform": _BAKE_UV,
    "straighten": dict(**_along_path("Read along this path and lay the samples out as a straight strip over the tile."),
                       wrap=_BAKE_UV["wrap"]),
    "bend": _along_path("Lay a straight strip onto this path. Outside it writes zero. Ends are flat, joints round. "
                         "Overlaps use the closest covering segment, the earliest along the path on a tie."),
    "remap": dict(levels=curve(0, 1, "map the current channel 0..1 through this curve")),
}, "operation on selected channels of the result so far", called="OPERATION")
_BYPASS = flag("true omits this operation without removing its fields", optional=True)
MASKS = {
    **_PATTERNS,
    "stack": dict(
        base=_STAMP,
        operations=rows(dict(
            write=choice(("value", "reveal", "relief", "all"), (
                "value: coverage and colorBy value. reveal: uncover order except where the path or body supplies it. "
                "relief: surface displacement and erosion order. all: apply to each channel")),
            apply=_APPLY,
            bypass=_BYPASS,
        ), None, "in list order, baked into the same texture before look.mapping, moving noise and lighting"),
    ),
    "albedo": dict(),
    "image": dict(
        texture=ref("texture", "name of a texture of this design", (
            "a texture of this design, painted by an image model, baked or imported. Its rgba setting determines what the channels mean. Whoever "
            "paints it is told what kind of layer "
            "it is for and how it lies on that: a sprite and a surface show the square as it is, a streak flies towards its upper border, a ribbon, a "
            "solid and a body are covered from border to border")),
        grid=vector(1, None, 2, "columns and rows of a flipbook, [1, 1] is a single picture. Sampling within one cell takes at least two pixels on each axis", whole=True),
        cycles=number(0, None, "how often the flipbook plays over the life"),
        operations=rows(dict(
            write=choice(("red", "green", "blue", "alpha", "rgb", "all"),
                         "straight stored channel(s). rgb changes colour, all also includes opacity"),
            apply=_APPLY, bypass=_BYPASS,
        ), None, "in order within each frame after laying the picture on the layer, before brightness or linear colour conversion. "
                 "The image keeps its sampling resolution. Each operand has the 512 by 512 pattern grid", optional=True),
    ),
}
# The place of a reference that a texture is painted after. Which references there are is known to vfx/cutout.py.
REFERENCE = dict(
    picture=integer(1, None, "n of the picture marked REFERENCE n; either this or `seconds`", optional=True),
    seconds=number(0, None, "a second of the reference video", "s", optional=True),
    across=vector(-0.5, 0.5, 2, "its left and right edge, from the middle of the picture, in widths of the picture; of a video the picture is the `part` of its `view`"),
    up=vector(None, None, 2, "its lower and upper edge, from the same middle, in the same widths"),
    flat=flag("true: what is seen there lies on the ground and is straightened to how it looks from above, which only a video with a `view` allows"),
)
TEXTURE = dict(
    textureId=text(None, "id returned by a texture tool, for a picture already made. Mutually exclusive with reference", optional=True),
    prompt=text(None, "what the picture shows and how it lies in the square"),
    rgba=flag("true keeps the picture's sRGB colours and multiplies them by look.color in linear space. Alpha alone drives coverage, relief and erosion. Otherwise the picture is a brightness mask: brightness times alpha drives those quantities and look.color supplies all colour", optional=True),
    reference=group(REFERENCE, "the place of a reference that shows this pattern: it is cut out, and the pattern is painted after it",
                    optional=True),
)
MASK = variant(MASKS, called="MASK", help="outline and structure. albedo uses the assigned glTF baseColorFactor, baseColorTexture (TEXCOORD_0) and alpha mode per material on asset meshes or solid particles without a trail. Multiplied by look.color, uses look.mapping instead of file wrapping if provided. lit also reads metallicRoughnessTexture, normalTexture (tangent frame from the deformed surface and mapped UV, after bump) and occlusionTexture (indirect light) with their own transforms on TEXCOORD_0. Vertex colour and other texture channels do not transfer")
NOISES = ("clouds", "cells", "streaks", "veins")
RESPONSE_CHANNELS = ("value", "luminance", "red", "green", "blue")
LOOK = dict(
    blend=choice(("add", "mix", "lit", "refract"), "add adds light and mix covers previously drawn colour. Both use their own glow, in layer order without writing depth. Even opaque mix does not hide later layers. lit responds to scene light and with clear omitted or zero it writes surface depth, hiding geometry farther from the camera. refract bends the picture behind it by up to a tenth of a metre at glow 1"),
    color=gradient("colours from 0 to 1"),
    colorBy=choice(("life", "value", "along", "across", "grazing"), (
        "gradient coordinate: life is age, value is pattern brightness, along is distance along the shape, "
        "across is original U (across a ribbon, around a sweep, rest X on a model), "
        "grazing is 1 - abs(dot(normal, view)), 0 face-on and 1 edge-on. Lit uses the shaded normal. "
        "refract displaces the scene without tinting it")),
    glow=curve(0, 60, "brightness of its own, 1 is a white sheet of paper; without it add and refract are nothing and mix is black, lit is seen by the light of the scene as well; more burns out towards white but does not spread, a halo needs a layer of its own. Beyond 60 the steps show in which a picture keeps the faint parts of a pattern"),
    opacity=curve(0, 1, "opacity"),
    mask=MASK,
    mapping=group(dict(
        tiles=track(None, None, 2, "repetitions of the main pattern along U and V over life, about the centre. Negative reverses an axis"),
        offset=track(None, None, 2, "displacement of the main pattern over life in repeats. Positive follows U and V, across and along a ribbon"),
        rotation=track(None, None, 1, "turn of the pattern about its centre over life, positive from U towards V", "deg"),
        wrap=choice(("repeat", "clip"), "repeat on both axes or hide outside the transformed picture"),
    ), "move the mask and its height independently of geometry, noise and reveal. Each flipbook frame has its own UV rectangle", optional=True),
    noise=group(dict(
        type=choice(NOISES, "pattern"),
        scale=track(0.001, None, 2, "noise repetitions across and along, fixed or varying over life. Positive values keep the warp wavelength finite"),
        flow=vector(None, None, 2, "scroll speed across and along", "repeats/s"),
        amount=number(0, 1, "how strongly it modulates the mask"),
        warp=number(0, None, "how far it bends the mask: 1 moves places of it by up to half its size"),
    ), "moving detail", optional=True),
    erode=curve(0, 1, "0 whole, 1 fully dissolved along the pattern", optional=True),
    reveal=curve(0, 1, "share uncovered, from the centre outward or from the first end", optional=True),
    edge=number(0.005, None, "softness of the eroded and uncovered border, required with either: the share of `erode` or `reveal` in which a place goes from whole to gone. The order in which places go is kept in 256 steps, which would show below 0.005", optional=True),
    rim=number(0, 60, "extra glow where a surface turns away from the camera, counted and ended like `glow`", optional=True),
    roughness=number(0, 1, "required with lit unless mask is albedo. Omit with albedo to use the file factor times the green channel of metallicRoughnessTexture if present. A number replaces both. 0 mirrors sharply, 1 is dull", optional=True),
    metallic=number(0, 1, "required with lit unless mask is albedo. Omit with albedo to use the file factor times the blue channel of metallicRoughnessTexture if present. A number replaces both", optional=True),
    clear=number(0, 1, "with lit: share of the light from behind that comes through the body, 0 none, 1 all of it. It is bent by the shape of the body and takes on `color` on its way", optional=True),
    bump=number(None, None, "with lit: apparent height at pattern value 1 (opacity on RGBA), or at response.height 1. Negative inverts the relief. Changes light and refraction, not the outline", "m", optional=True),
    response=group(dict(
        channel=choice(RESPONSE_CHANNELS, "value reads pattern strength including noise. Luminance and RGB read the linear colour texture before tint and require an RGBA image or albedo mask"),
        height=curve(0, 1, "local height multiplied by bump, which must be nonzero. Does not change geometry or opacity", optional=True),
        roughness=curve(0, 1, "local multiplier of roughness", optional=True),
        metallic=curve(0, 1, "local multiplier of metallic", optional=True),
        glow=curve(0, 1, "local multiplier of glow, independent of rim", optional=True),
    ), "lit surface. Supply one or more curves indexed by the sampled channel (0 to 1) rather than age", optional=True),
)

# ------------------------------------------------------------------------------------------------ shapes
# As many points, sides and facets as wanted: what they take in memory is asked where they are built (compile.py, `shape`).
STATIC_GEOMETRY = {
    "chunk": dict(
        detail=integer(0, None, "facet subdivision: 20 facets at 0, four times as many with each step"),
        rough=number(0, 1, "irregularity of the outline"),
        stretch=vector(0.001, None, 3, "proportions x, y, z"),
        taper=number(0, 1, "narrows towards +Y, 1 is a point"),
    ),
    "revolve": dict(
        profile=points(2, 2, None, None, None, "radius and height pairs from bottom to top, the radius 0 or more; the shape turns and grows about height 0", "m"),
        sweep=number(0.001, 360, "degrees around the axis, 360 closes it"),
        twist=number(None, None, "degrees the surface turns from bottom to top"),
        sides=integer(3, None, "segments around"),
        smooth=flag("true: the profile is a curve through its points and the surface is round, false: straight lines and facets"),
    ),
    "tube": dict(
        path=points(3, 2, None, None, None, "points of the centre line, which is a curve through all of them", "m"),
        width=curve(0, None, "diameter along the path", "m"),
        sides=integer(3, None, "segments around"),
    ),
    "sweep": dict(
        path=points(3, 2, None, None, None, "centre line in local space, a curve through these distinct successive points", "m"),
        profile=points(2, 2, None, None, None, "cross-section in the plane perpendicular to the path. Each [x,y] is multiplied by width and height respectively"),
        closed=flag("connect last profile point to first. At least three distinct points enclose a section. The two ends of the path are open"),
        width=curve(0, None, "metres per unit of profile x along the path from 0 to 1", "m"),
        height=curve(0, None, "metres per unit of profile y along the path from 0 to 1", "m"),
        roll=curve(None, None, "turn of the section about the tangent along the path, positive from x towards y. The frame follows the bend", "deg"),
    ),
    "plate": dict(
        outline=points(2, 3, None, None, None, "x, y corner points of the flat outline in order, of any shape whose sides do not cross: only then it has an inside", "m"),
        thickness=number(0.001, None, "thickness at the middle", "m"),
        bevel=number(0, 1, "0 flat plate, 1 sharp all the way from the middle"),
    ),
    "asset": dict(
        asset=text(None, "exact id of a library model or a mesh embedded in this design. The file pose is used for registration. Its material base colours transfer with mask type albedo. Specify exactly one of size and fileScale"),
        size=number(0, None, "centre the model and fit its longest side to this positive length", "m", optional=True),
        fileScale=number(0, None, "positive multiplier on file coordinates in metres, keeping the file origin and relative offsets", optional=True),
        projection=choice(("cylindrical",), "replace the model's UVs by angle around Y and height. Required if any part has no TEXCOORD_0", optional=True),
    ),
}
GEOMETRY = {**STATIC_GEOMETRY, "asset": dict(
    STATIC_GEOMETRY["asset"],
    pose=curve(0, None, "shape over layer or particle life. 0 is the file pose. 1, 2, ... are the glTF morph targets in file order, or in a mesh recorded by asset(objects, frames=...) the frames listed after the first; fractions interpolate positions and normals. Same target index on all parts with morph targets (equal count required), other parts stay fixed. UVs, origin and scale are those of the file pose. Only mesh layers and solid particles, not design.bodies", optional=True),
)}
SHAPE = variant(GEOMETRY, called="SHAPE", help="solid shape")
BODY_NAME = "name of design.bodies"
OFF_SURFACE = number(None, None, "distance from the surface of the model, along its normals; negative lies inside", "m")
PATHS = {
    "edges": dict(
        sections=rows(dict(
            sideA=track(None, None, 3, "position on the first edge in layer space over the layer's life", "m"),
            sideB=track(None, None, 3, "position on the second edge in layer space over the layer's life", "m"),
        ), None, "successive lines across the surface. At least two to span an area. The picture runs along the sections, its upper border on sideB", least=2),
        smooth=flag("true joins successive positions along each edge by a Catmull-Rom curve, false by straight segments. The tracks control motion in time"),
    ),
    "points": dict(
        points=points(3, 2, None, None, None, "points the ribbon passes through", "m"),
        smooth=flag("curved between the points"),
    ),
    "arc": dict(
        radius=number(0.001, None, "radius", "m"),
        start=number(None, None, "start angle around +Y before the layer rotation", "deg"),
        sweep=number(None, None, "signed angle covered, more than 360 goes round again", "deg"),
        rise=number(None, None, "height gained along the arc", "m"),
        shrink=number(None, None, "share of the radius lost along the arc: 1 ends in the middle, negative widens it"),
    ),
    "bolt": dict(
        end=vector(None, None, 3, "end point, the start is the layer's position", "m"),
        jitter=number(0, None, "sideways displacement as a share of the length. The line breaks 31 times between its ends"),
        branches=integer(0, None, "side branches"),
        hold=integer(1, longest, "frames before the path is drawn anew", "frames"),
    ),
    "wake": dict(
        seconds=number(0.001, None, "how far back it reaches. What comes from the game moving the effect is remembered in 126 steps over that time", "s"),
    ),
}

# ------------------------------------------------------------------------------------------------ simulated fluid
# The box is the layer's `size`: its floor is solid, what is in it leaves through the sides and the top. One second and one metre
# of the simulation are one of the layer while `play` runs once over `seconds` and the scale is 1.
SIMULATED = dict(
    play=curve(0, None, "position in the recording, 1 is its end. A steady one closes into a loop and goes on past 1, any other holds its last picture"),
    seconds=number(0.01, lambda: const("size.effect"), "length of the recording. Its pictures are spread evenly over it and run into each other when they are shown", "s"),
    pictures=integer(6, lambda: const("size.recording"), "pictures the recording keeps, the last 6 of a loop run into its beginning. Without it 40 for a second, 8 at least and 28 at most. A game holds all of them in the memory of the graphics card, up to 1.7 MB each", optional=True),
    cohesion=number(0, 1, "what holds the fluid together. 0 nothing: it has no volume of its own, the air carries it and curls it, it mixes with the air and thins out. Above 0 it is heavier than the air: it flies its own way, keeps its volume, is drawn out into sheets and threads, tears into drops, comes down on the floor of the box and runs out there. From there on the number says how far neighbouring parts take each other along: near 0 hardly, it runs apart into thin threads and small drops; towards 1 all the way, with few, smooth and slow parts"),
    steady=flag("true: the fluid has been flowing for a while and the recording loops; `scale`, `position` and `density` make it appear and go. false: the source opens into still air at the first picture, which rolls up the front of what comes out when nothing holds it together"),
    source=variant({
        "sphere": dict(radius=number(0.001, None, "radius", "m"), inner=number(0, None, "radius of an empty middle, 0 filled", "m")),
        "disc": dict(radius=number(0.001, None, "radius", "m"), inner=number(0, None, "radius of an empty middle, 0 filled", "m"),
                     thickness=number(0.001, None, "height of the disc", "m")),
    }, "where the fluid comes from, in the middle of the box. The box is kept in about 400,000 cells, 75 along each side of a cube: what is smaller than one of them is lost"),
    height=number(0, None, "middle of the source above the floor of the box", "m"),
    open=number(0.001, 1, "share of the recording in which the source is open, 1 when steady. With `cohesion` and not steady the fluid leaves ever more slowly until it closes: a short one throws a body, a longer one draws out what stays in touch with the source"),
    patches=number(0, 1, "0 an even source, 1 strong here and closed there, which splits the fluid into strands. With `cohesion` the closed places are gaps and what leaves the weak ones is slower, which draws the fluid out into points and tears it; without patches it keeps its shape for longer"),
    grain=number(0.001, None, "size of the patches and of the ragged rim of the source, one cell of the box at least", "m"),
    velocity=vector(None, None, 3, "speed at which the fluid leaves the source. Without `cohesion` it goes at most 18 cells of the box from one picture to the next, a quarter of the side of a cube, however fast it is meant to be", "m/s"),
    outward=number(0, None, "speed away from the middle on top of that, over the ground for a disc", "m/s"),
    swell=number(0, None, "how fast the fluid expands in the source and pushes away what is around it: at 1 it takes up its own volume once more every second, 0 not at all. 0 with `cohesion`, whose solver keeps every volume", "1/s"),
    life=number(0.001, None, "time in which the fluid is used up on its way. It is worth 1 where it leaves the source and falls evenly to 0, its colour, its opacity and its lift with it: short ends in thin tips close to the source, long carries far and lasts", "s"),
    lift=number(None, None, "upward acceleration, negative sinks. Without `cohesion` it is that of fluid worth 1. With it all of the fluid has it, whatever it is worth: -9.8 is its weight on earth", "m/s2"),
    drag=number(0, None, "air resistance: at 1 a third of the speed is left after a second, at 2 a third after half of one. 0 with `cohesion`, whose solver has none", "1/s"),
    second=group(dict(
        life=number(0.001, None, "time after which it is gone, counted from when the fluid leaves the source; it may outlast the fluid's own `life`", "s"),
        amount=curve(0, 1, "how much of it there is, from leaving the source at 0 to the end of its `life` at 1: rising from 0 it appears on the way, falling to 0 it goes slowly"),
        lift=number(None, None, "upward acceleration where there is all of it, on top of the fluid's own `lift`. 0 with `cohesion`, whose solver knows one weight", "m/s2"),
    ), "another substance in the same fluid, which moves with it and has a course of its own. `scattering` then shows this one and `emission` the first, each hiding the other where it is dense; without it both show the first", optional=True),
    turbulence=group(dict(
        strength=number(0, None, "acceleration by which the swirls push the fluid. 0 with `cohesion`, whose solver has none", "m/s2"),
        size=number(0.001, None, "size of the swirls", "m"),
    ), "air that tears the fluid"),
    seed=integer(0, 65535, "another number gives another course of the same fluid"),
)

# ------------------------------------------------------------------------------------------------ layer kinds
SOURCE = group(dict(
    layer=ref("layer", LAYER_ID, "particle layer in this phase"),
    on=choice(("land", "death"), "first plane contact or end of each source particle"),
), "one emission per event, in a loop again with every turn; position relative to event. No follow, repeat or attached. "
   "The delay from each event is start, plus the marker frame if set (particles only). "
   "Particle release and position, rotation and scale tracks restart after this delay.", optional=True)
KINDS = {
    "particles": dict(
        count=integer(1, None, "particles released in total, by each copy of `repeat`, or per source event when `source` is set"),
        release=vector(0, 1, 2, "share of the layer's length in which they are released, [0, 0] is one burst", rising=True),
        source=SOURCE,
        area=variant({
            "point": {},
            "sphere": dict(radius=number(0, None, "radius", "m"), shell=flag("only on the surface")),
            "disc": dict(radius=number(0, None, "radius", "m"), inner=number(0, None, "empty radius", "m")),
            "box": dict(size=vector(0, None, 3, "size", "m")),
            "line": dict(end=vector(None, None, 3, "end point relative to the layer", "m")),
            "body": dict(name=ref("body", BODY_NAME, (
                "they start all over the surface of this model, evenly, and `position` is an offset from there. `outward` then leaves the surface "
                "where each one starts, and `attached` keeps a living one at its place on the surface. Without follow, source, repeat, collide, vortex, "
                "carriedBy and trail, because only the game knows where the model is, and in a loop without a life longer than one turn, because a player keeps one "
                "place on the model for every particle")), offset=OFF_SURFACE),
        }, "where they start, around the layer's position"),
        direction=choice(("axis", "outward", "random"), "axis is the layer's own +Y, outward leaves the centre of the area"),
        spread=number(0, 180, "cone half angle around that direction, 180 is every direction", "deg"),
        speed=span(None, None, "start speed, negative goes the other way", "m/s"),
        life=span(0, lambda: const("size.effect"), "lifetime, one frame at least. One that is longer than a loop goes on through its next turns", "s"),
        gravity=number(None, None, "downward acceleration, earth is 9.8", "m/s2"),
        drag=number(0, None, "air resistance: at 1 a third of the speed is left after a second, at 2 a third after half of one", "1/s"),
        size=span(0, None, "size at birth", "m"),
        grow=curve(0, None, "size multiplier over the particle's life"),
        draw=variant({
            "sprite": dict(
                turn=span(None, None, "in-plane rotation speed", "deg/s"),
                aspect=curve(0, None, "height over width over the particle's life, before it is turned; `size` and `grow` say the width", optional=True),
            ),
            "streak": dict(
                aspect=number(0, None, "length over width at rest"),
                smear=number(0, None, "extra length from motion, exposure time", "s"),
            ),
            "solid": dict(shape=SHAPE, spin=span(0, None, "tumbling speed, about an axis of its own for each", "deg/s")),
        }, "how each particle is drawn: a picture facing the camera, a picture stretched along its motion, or a body. With lit only a body: the players in the games let what faces the camera throw a shadow, which the preview does not show"),
        collide=group(dict(
            bounce=number(0, None, "fraction of speed along the normal kept on rebound, more than 1 adds to it"),
            friction=number(0, 1, "fraction of tangential speed lost at each contact"),
            plane=group(dict(
                position=vector(None, None, 3, "point on the plane", "m"),
                normal=vector(None, None, 3, "direction towards the permitted half-space, of any length but 0"),
            ), "oriented contact plane in particle simulation space (relative to emitter if attached)", optional=True),
        ), "contact with y=0 unless a plane is specified", optional=True),
        turbulence=group(dict(
            strength=number(0, None, "acceleration", "m/s2"),
            scale=number(0.001, None, "size of the swirls", "m"),
        ), "divergence free swirling air", optional=True),
        vortex=group(dict(
            spin=number(None, None, "orbital speed at 1 m", "m/s"),
            pull=number(None, None, "acceleration towards the axis", "m/s2"),
        ), "whirl around the layer's vertical axis", optional=True),
        wind=vector(None, None, 3, "steady acceleration", "m/s2", optional=True),
        carriedBy=ref("layer", LAYER_ID, "volume layer whose simulated fluid carries the particles: `drag` brings them to its speed where they are, a high one at once, a low one hardly. Outside its box, and without this field, `drag` works against still air", optional=True),
        attached=flag("true moves living particles with the layer, false leaves them behind"),
        trail=group(dict(
            length=number(0.001, None, "how long the trail remembers", "s"),
            width=curve(0, None, "width relative to the particle, from the particle at 0 to the end of the trail at 1; a single number narrows to 0.15 of it at the end"),
        ), "ribbon behind each particle, drawn with the same look", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "ribbon": dict(
        path=variant(PATHS, "centre line or two independently animated edges. edges supplies the width and direction itself: facing flat, no width or heldBy. wake ends where the layer is now and follows its motion and the game moving it"),
        heldBy=ref("held", "list of 1..2 names of design.points", most=2, optional=True, help=(
            "design.points that hold the ribbon. A wake held by one point is the way that point has come, held by two it is the surface "
            "the line between them has swept. edges cannot be held. Holding another path needs two: its first and last point are carried to them and the rest keeps "
            "its shape between them. `position` is then an offset from the points; for a path other than wake its x lies across the line, "
            "y up and z along it, `rotation` may only roll it around the line, and ring or scatter copies stand around the line")),
        width=curve(0, None, "width along the ribbon, from the start of its path at 0 to its end at 1. Required except for edges and a wake held by two points, whose width is the distance between the sides. For a wake 0 is the oldest place and 1 where it is now", "m", optional=True),
        tile=number(0.001, None, "length of ribbon one picture covers before it repeats; without it one picture is stretched over the whole ribbon. Not for a wake without heldBy: a player knows how far one of the design.points has come, and not how far the effect has", "m", optional=True),
        facing=choice(("camera", "flat"), "camera always turns its width to the viewer, flat lies in the plane of the path, or for a wake stands along the layer's own X axis; flat for a wake held by one point lies level, and one held by two is always flat"),
        look=group(LOOK, "appearance. The pattern runs along the ribbon, and so does `colorBy` along, from the same start. A texture lies on it unrolled: its left border "
                         "where the path starts, its right border where it ends, its upper border on the outer side of a flat arc, at the second point of a wake "
                         "held by two, on the +X side of a flat wake, and otherwise on the left of the way. The path bends it, so the texture itself is straight"),
    ),
    "surface": dict(
        source=SOURCE,
        size=vector(0, None, 2, "width and depth before the scale track", "m"),
        stretch=track(0, None, 2, "width and depth change by these factors, each by itself, on top of `scale`", optional=True),
        relief=curve(None, None, "height of the brightest part of the mask above the surface, which is a net of 96 by 96 cells", "m", optional=True),
        look=group(LOOK, "appearance"),
    ),
    "mesh": dict(
        source=SOURCE,
        shape=variant(GEOMETRY, "solid shape", called="SHAPE", more={"body": dict(
            name=ref("body", BODY_NAME, (
                "the layer is drawn on the surface of this model and moves as it moves. `position`, `rotation`, `scale` and `stretch` move, turn and "
                "enlarge the layer about the place of the model, along the axes of the effect. Without follow and source, because only the game knows where the model is")),
            offset=OFF_SURFACE,
        )}),
        stretch=track(0, None, 3, "its own x, y and z change by these factors, each by itself, on top of `scale`", optional=True),
        look=group(LOOK, "appearance, the picture wraps around the axis and runs from bottom to top. On a body it is laid on from every side, once over the "
                         "longest side of the body, and `along` and `reveal` run from its lowest point to its highest, as it stands without a motion"),
    ),
    "volume": dict(
        source=SOURCE,
        size=vector(0.001, None, 3, "size of the box the gas fills. Of a simulated one the longest side is at most 16 times the shortest: a graphics card takes 256 cells along a side, and the short one needs some", "m"),
        stretch=track(0, None, 3, "the box and what is in it change by these factors along its own x, y and z, each by itself, on top of `scale`", optional=True),
        field=variant({
            "simulated": SIMULATED,
            "ellipsoid": dict(hollow=number(0, 1, "radius of the empty middle, 0 filled, towards 1 a shell. The box is read in 24 to 72 steps: a shell thinner than one of them shows in patches")),
            "column": dict(top=number(0, None, "width at the top relative to the bottom, which is 0.8 of the box: from 1.25 the sides of the box cut it")),
            "slab": dict(falloff=number(0.001, None, "share of the height that thins out, from the top down; above 1 the bottom is thin as well")),
            "torus": dict(thickness=number(0.001, 2, "how far the ring reaches from its rim to its middle: at 1 its hole closes, at 2 it is filled")),
        }, "where there is gas: a simulated fluid run from numbers, or a shape broken up by noise, in which nothing moves but `drift`"),
        detail=number(0, 1, "fine structure carved by noise: 0 none, 1 all that the noise can take away"),
        detailScale=number(0.001, None, "size of that structure, higher is finer"),
        drift=vector(None, None, 3, "how the fine structure moves", "m/s"),
        emission=group(dict(
            color=gradient("colours from thin gas at 0 to full gas at 1; in a simulation from used up to fresh out of the source"),
            glow=curve(0, 60, "brightness of full gas, 1 is a white sheet of paper; more burns out towards white. Beyond 60 the 256 steps show in which a recording keeps the gas"),
            tint=gradient("over the layer's life `color` is multiplied by this: white leaves it as it is, any other colour takes from it what that one lacks", optional=True),
            density=curve(0, None, "opacity per metre of full gas"),
        ), "gas that emits light", optional=True),
        scattering=group(dict(
            color=gradient("colour over the layer's life"),
            density=curve(0, None, "opacity per metre of full fluid: at 1 a third of what is behind comes through one metre, at 10 through ten centimetres"),
            roughness=number(0.001, 1, "gives the fluid a closed surface that mirrors lamps and surroundings and bends what is seen through it, 0.05 sharply, 0.5 dull; `density` alone says how much is seen through it. Without it the fluid has no surface", optional=True),
        ), "gas that catches light", optional=True),
    ),
    "light": dict(
        source=SOURCE,
        color=gradient("colour over the layer's life"),
        intensity=curve(0, None, "candela; divided by the square of the distance in metres. A white sheet of paper one metre from a lamp of 3.14 is as bright as a `glow` of 1"),
        range=number(0.001, None, "distance at which it has faded out", "m"),
        flicker=number(0, 1, "share of the intensity that varies irregularly"),
        flickerRate=number(0, None, "variations per second. There is a value for every frame, 30 a second: from 15 on they jump from one to the next"),
        shadows=flag("cast shadows. The scene is drawn six more times for every such lamp"),
    ),
    "shake": dict(
        strength=curve(0, None, "how far the camera is thrown", "m"),
        roll=curve(0, None, "how far it tilts", "deg"),
        rate=number(0, None, "shakes per second. There is a value for every frame, 30 a second: from 15 on they jump from one to the next"),
        range=number(0.001, None, "distance at which it is no longer felt", "m"),
    ),
}
COMMON = dict(
    phase=ref("phase", "id of a phase", "the phase this layer belongs to"),
    marker=ref("marker", "marker name | null", nullable=True, help="marker that `start` counts from, null counts from the first frame of the phase"),
    start=integer(lambda: -longest(), longest, "first frame, relative to the marker", "frames"),
    length=integer(1, longest, "frames the layer lives; curves run from 0 to 1 over it", "frames"),
    position=track(None, None, 3, "place of the layer, fixed or moving", "m"),
    rotation=track(None, None, 3, "pitch, yaw, roll", "deg", optional=True),
    scale=track(0, None, 1, "uniform scale", optional=True),
    follow=ref("layer", LAYER_ID, "moves along with this layer, on top of its own position", optional=True),
    pin=group(dict(
        asset=text(None, "exact asset id of the mesh layer named by follow"),
        vertex=integer(0, None, "vertex index in the full embedded mesh, from zero, before material splitting"),
        copy=integer(0, None, "copy index from zero, required only if the followed layer has repeat", optional=True),
    ), "follow this vertex including the layer's translation, rotation, scale, stretch and shape.pose. position is added in effect axes. "
       "The first and last pose extend before and after the mesh's lifetime. Event-driven instances have no persistent copy index. "
       "vfx prototype probes report vertex indices and positions", optional=True),
    repeat=group(dict(
        count=integer(2, None, "copies"),
        layout=choice(("ring", "line", "scatter"), "arrangement"),
        extent=number(0, None, "ring radius, line length or scatter radius", "m"),
        stagger=integer(0, longest, "frames between one copy and the next", "frames"),
        vary=number(0, 1, "random difference in size and turn: at 1 sizes from 0.55 to 1.45 of its own"),
        outward=flag("turn each copy to face away from the centre"),
    ), "several copies; of particles each releases its own", optional=True),
)
LISTS = ("phases", "markers", "points", "bodies")  # what a design names for its layers and for the game
SWITCHES = {"visible": True, "locked": False}
PHASE = dict(
    frames=integer(1, longest, "length", "frames"),
    loop=flag("true repeats seamlessly until the game moves on, false plays once"),
    repeats=integer(1, longest, "how often the preview plays it, 1 unless it loops"),
    fade=integer(0, longest, "loop only: how long its steady layers take to appear and to go, 0 when it does not loop", "frames"),
    travel=vector(None, None, 3, "speed at which the game carries the effect in this phase, [0, 0, 0] when it stays", "m/s"),
)
# A place outside the effect: a bone, a target, the tip of something. The game moves it; the preview uses what is written here.
POINT = dict(
    phase=ref("phase", "id of a phase", "phase in which it moves in the preview, again with every turn of a loop"),
    start=integer(0, longest, "first frame of that movement in the phase; until then it waits where the movement begins", "frames"),
    length=integer(1, longest, "how long it moves, afterwards it stays where the movement ends", "frames"),
    position=track(None, None, 3, "where it is, measured from the place of the effect; `travel` does not carry it along", "m"),
    turn=group(dict(
        rotation=track(None, None, 3, "pitch, yaw, roll", "deg"),
        arm=vector(None, None, 3, "from `position` to the point before it is turned", "m"),
    ), "the point sits at the end of an arm that turns about `position`, for swings and orbits", optional=True),
)
# A model outside the effect, whose surface layers lie on or leave. The game gives and moves it; the preview uses what is written here.
BODY = dict(
    shape=variant(STATIC_GEOMETRY, "what stands there in the preview. In the game it is any model", called="SHAPE", more={"figure": dict(
        height=number(0.001, None, "of an upright person, with the feet on the place of the body", "m"))}),
    **{key: POINT[key] for key in ("phase", "start", "length", "position")},
    turn={**POINT["turn"], "help": "it stands at the end of an arm that turns about `position`, and turns with the arm; an `arm` of [0, 0, 0] turns it on its place"},
)
DESIGN = dict(
    radius=number(0.001, None, "gameplay radius; games scale the effect through it", "m"),
    color=dict(type="color", help="its main colour; when another one is picked for a use of it, every colour turns by the same step"),
    seed=integer(0, 65535, "random seed"),
)


# ------------------------------------------------------------------------------------------------ validation
def texture_inputs(mask):
    """Explicit references, including disabled operations: turning them back on must still use the same source."""
    if not isinstance(mask, dict):
        return
    if mask.get("type") == "image":
        yield mask
    if mask.get("type") == "stack":
        base = mask.get("base")
        if isinstance(base, dict) and base.get("type") == "pixels":
            yield base
    if mask.get("type") in ("image", "stack"):
        for row in mask.get("operations") or ():
            apply = row.get("apply")
            if isinstance(apply, dict) and apply.get("type") in ("blend", "displace"):
                source = apply.get("mask")
                if isinstance(source, dict) and source.get("type") == "pixels":
                    yield source


def texture_names(layer):
    return {source["texture"] for source in texture_inputs((layer.get("look") or {}).get("mask"))}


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
    keys_of(graph, ("version", "design", "layers", "textures", "meshes"), ("version", "design", "layers"), "graph")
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
            if layer.get("phase") not in names:
                fail(f"{path}.phase", f"没有阶段 {layer.get('phase')}；已有 {', '.join(names)}")
            mates = [l["id"] for l in layers if l.get("phase") == layer["phase"]]
            ctx = dict(refs=REFS, null=True, layers=mates, id=layer["id"], phases=names, textures=textures, points=points, bodies=bodies, found=found,
                       markers=[k for k, m in markers.items() if m["phase"] == layer["phase"]])
            _layer(layer, layers, fields, path, ctx, design)
    if len(found or ()) == before:
        _cycles(layers)
        from . import meshes
        meshes.check(graph)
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
    for key, shape in (("shape", layer.get("shape")), ("draw.shape", (layer.get("draw") or {}).get("shape"))):
        if shape:
            with noting(found):
                check_shape(shape, f"{path}.{key}")
    look = layer.get("look") or {}
    mask = look.get("mask") or {}
    for index, row in enumerate(mask.get("operations") or ()):
        op = row["apply"]
        if op["type"] in ("bend", "straighten"):
            where = f"{path}.look.mask.operations[{index}].apply"
            for j, (a, b) in enumerate(zip(op["path"], op["path"][1:]), 1):
                if a == b:
                    with noting(found):
                        fail(f"{where}.path[{j}]", "相邻路径点重合，无法确定横向取样方向")
            width = op["width"]
            if width == 0 or isinstance(width, list) and any(k[1] == 0 for k in width):
                with noting(found):
                    fail(where + ".width", "宽度必须大于零才能将横向距离换算为 U 坐标")
    if mask.get("type") == "image" and max(mask["grid"]) * 2 > const("size.effect_texture"):
        fail(f"{path}.look.mask.grid", grid_limit())
    if mask.get("type") == "albedo":
        from . import albedo
        source = albedo.shape_of(layer)
        if not source or source["type"] != "asset" or layer.get("trail"):
            fail(f"{path}.look.mask", "模型底色需要使用素材库网格的形体，或不带拖尾的实体粒子")
    needed = [(k, "受光的图层（lit）") for k in ("roughness", "metallic") if look.get("blend") == "lit" and mask.get("type") != "albedo"]
    needed += [("edge", "用了 erode 或 reveal 的图层")] if look.get("erode") is not None or look.get("reveal") is not None else []
    if look.get("blend") != "lit":
        for key in ("clear", "bump", "response"):
            if look.get(key):
                with noting(found):
                    fail(f"{path}.look.{key}", "只有受光的图层（lit）有这一项")
    elif (response := look.get("response")):
        if not any(response.get(key) is not None for key in ("height", "roughness", "metallic", "glow")):
            fail(f"{path}.look.response", "需要写明取样通道控制的曲线（height、roughness、metallic 或 glow）")
        if response.get("height") is not None and not look.get("bump"):
            fail(f"{path}.look.bump", "使用 response.height 时需要非零的凹凸高度")
        rgba = mask["type"] == "image" and ctx["textures"][mask["texture"]].get("rgba")
        if response["channel"] != "value" and not (rgba or mask["type"] == "albedo"):
            fail(f"{path}.look.response.channel", "只有 RGBA 彩色贴图或模型底色（albedo）有颜色通道，其他图案可用 value")
    for key, who in needed:
        if look.get(key) is None:
            with noting(found):
                fail(f"{path}.look.{key}", f"{who}需要写明这一项")
    begin, frames = start_of(layer, design), phase_of(design, layer["phase"])["frames"]
    if not 0 <= begin < frames:
        fail(f"{path}.start", f"开始帧是 {begin}，需要在 0 到 {frames - 1} 之间")
    _source(layer, layers, path)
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


def grid_limit():
    return f"每格至少要 2 像素，行和列最多各 {const('size.effect_texture') // 2} 格。可在「设置 → 运行限制」修改「{shown('size.effect_texture')}」"


def _on_body(layer, layers, path):
    """Where a model of the game is, only the game knows: nothing can be worked out before that needs it."""
    if body_of(layer) is not None:
        for key in ("follow", "source", "collide", "vortex", "carriedBy", "trail", *(["repeat"] if layer["kind"] == "particles" else [])):
            if layer.get(key) is not None:
                fail(f"{path}.{key}", "在外部模型表面上的图层不能写这一项：模型在哪里只有游戏知道")
    for key, other in (("follow", layer.get("follow")), ("source.layer", (layer.get("source") or {}).get("layer"))):
        if other is not None and body_of(next(l for l in layers if l["id"] == other)) is not None:
            fail(f"{path}.{key}", f"图层 {other} 在外部模型的表面上，它的位置只有游戏知道")


def check_shape(shape, path):
    """What the numbers of a shape need besides their bounds."""
    if shape["type"] == "asset":
        units = [key for key in ("size", "fileScale") if shape.get(key) is not None]
        if len(units) != 1:
            fail(path, "size（居中并指定最长边）与 fileScale（保留源文件原点并缩放）需要且只能填一项")
        if shape[units[0]] <= 0:
            fail(f"{path}.{units[0]}", "缩放后至少要有一条边大于 0，否则网格退化成一个点")
    if shape["type"] == "sweep":
        for field in ("path", "profile"):
            line = shape[field]
            if any(a == b for a, b in zip(line, line[1:])):
                fail(f"{path}.{field}", "相邻点重合，无法计算这一段的方向")
        if shape["closed"]:
            section = shape["profile"]
            if len(set(map(tuple, section))) < 3 or section[0] == section[-1]:
                fail(f"{path}.profile", "闭合截面需要至少三个不同的点，末点自动接回起点，不要重复起点")
    if shape["type"] == "revolve":
        for i, (radius, _) in enumerate(shape["profile"]):
            if radius < 0:
                fail(f"{path}.profile[{i}][0]", "半径不能小于 0")
    if shape["type"] == "plate":
        from .geometry import outlines

        if not outlines(shape["outline"]):
            fail(f"{path}.outline", "这些点围不出面积")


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
        fail(f"{path[:-6]}.size", "模拟的盒子最长边不能超过最短边的 16 倍：显卡一边最多算 256 格，再细长，短边就只剩不到 16 格")
    if field["steady"] and field["open"] != 1:
        fail(f"{path}.open", "steady 为 true 时源头一直开着，写 1")
    if field.get("pictures") is not None:
        from .gas import TALLEST, cells

        rows_, kept = cells(size)[1][1] // 2, field["pictures"] + field["steady"]
        if rows_ * kept > TALLEST:
            fail(f"{path}.pictures", f"录像的画面上下排在一张图里，游戏引擎里最高 {TALLEST} 像素，这个盒子一张高 {rows_}，最多 {TALLEST // rows_ - field['steady']} 张")
    second = field.get("second")
    if second and not layer.get("scattering"):
        fail(f"{path}.second", "由 scattering 画出来，这个图层没有写它")
    if field["cohesion"]:  # Blender's solver throws it, and has none of these
        for key, value in (("swell", field["swell"]), ("drag", field["drag"]), ("turbulence.strength", field["turbulence"]["strength"]),
                           ("second.lift", second["lift"] if second else 0)):
            if value:
                fail(f"{path}.{key}", "有 cohesion 的流体由 Blender 的求解器算，它没有这一项，写 0")


def _ribbon(layer, path):
    held, wake = layer.get("heldBy"), layer["path"]["type"] == "wake"
    if layer["path"]["type"] == "edges":
        if layer.get("width") is not None:
            fail(f"{path}.width", "两条边的位置已经决定宽度，不能再写 width")
        if layer["facing"] != "flat":
            fail(f"{path}.facing", "两条边的位置已经决定朝向，facing 只能是 flat")
        if held:
            fail(f"{path}.heldBy", "两条边的轨迹已经决定各点的位置，不能再绑定外部点")
        return
    between = wake and held is not None and len(held) == 2
    if between and layer.get("width") is not None:
        fail(f"{path}.width", "两个外部点扫过的面以两点的距离为宽度，不能再写 width")
    if between and layer["facing"] != "flat":
        fail(f"{path}.facing", "两个外部点扫过的面只能是 flat")
    if not between and layer.get("width") is None:
        fail(f"{path}.width", "需要写明这一项")
    if layer.get("tile") is not None and wake and not held:
        fail(f"{path}.tile", "没有 heldBy 的 wake 不能平铺图案：播放器只记得外部点走过多远，不记得特效自己走过多远，图案会在游戏移动它时滑动")
    if not held:
        return
    for key in ("follow", *(("rotation", "scale", "repeat") if wake else ())):
        if layer.get(key) is not None:
            fail(f"{path}.{key}", "由外部点带动的条带不能写这一项：它在哪里、有多长由外部点决定")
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
    if layer["look"]["blend"] == "lit" and layer["draw"]["type"] != "solid":
        fail(f"{path}.look.blend", "只有 solid 粒子能受光：朝向镜头的粒子在游戏引擎的播放器里会投下影子，预览里没有，两边会不一样")
    phase = phase_of(design, layer["phase"])
    if phase["loop"] and body_of(layer) is not None:
        top = layer["life"][1] if isinstance(layer["life"], list) else layer["life"]
        if top * FPS > phase["frames"]:
            fail(f"{path}.life", f"从外部模型表面出发的粒子，在循环阶段里寿命不能超过一圈（{phase['frames'] / FPS:.2f} 秒）：播放器为每个粒子只记一个出发的位置，下一圈它又从那里出发")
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


def _source(layer, layers, path):
    source = layer.get("source")
    if source:
        if layer.get("follow") or layer.get("repeat") or layer.get("attached") or (layer["kind"] != "particles" and layer.get("marker")):
            fail(f"{path}.source", "事件位置不能同时跟随、重复或附着，整体触发也不能使用 marker")
        parent = next(l for l in layers if l["id"] == source["layer"])
        if parent["kind"] != "particles":
            fail(f"{path}.source.layer", "只能来自粒子图层")
        if source["on"] == "land" and not parent.get("collide"):
            fail(f"{path}.source.on", f"图层 {parent['id']} 没有开启 collide，不会落地")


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
            else f"  {key}{'?' if spec.get('optional') else ''}: SOURCE" if spec is SOURCE
            else f"  {key}{'?' if spec.get('optional') else ''}: {words(spec, 1)}" for key, spec in fields.items())
        for name, fields in KINDS.items())
    return f"""Values
number, integer: a JSON number inside the range, which ends where a formula, a file, a graphics card or memory ends it; 0.001 stands where 0 cannot be divided by.
curve: a number, or [time, value] pairs with rising times 0..1 over the life, as many as wanted. It runs straight from one pair to the next.
span: a number, or [low, high] for a random value between them.
track, track2, track3: a value, or [time, value, ease] entries over the life; ease is optional: {', '.join(EASES)}.
vector2, vector3: a list of that many numbers. points2, points3: a list of such lists.
gradient: [time, "#RRGGBB"] pairs.
A field marked ? may be left out or null. Every other field is needed. Unknown fields are refused.
All lengths are metres, +Y is up, the ground is y = 0, the effect sits at the origin. {FPS} frames are one second.
One flipbook shares a texture of at most {const("size.effect_texture")} pixels per side in the player. Each cell needs two pixels along each axis for sampling.

Design
{{"version": {VERSION}, "design": DESIGN, "layers": [LAYER, ... drawn in this order], "textures": {{name: TEXTURE, used by image masks or pixels operands}}}}
DESIGN
{fields_in_words(DESIGN, 1)}
  phases: list of 1 or more, one after another {{
    id: lower case letters, digits and _, a letter first, unique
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
  id: lower case letters, digits and _, a letter first, unique
  name: what people read, in the language of the request
  kind: one of the kinds below
{fields_in_words(COMMON, 1)}
{kinds}

SOURCE {words(SOURCE, 0)}

LOOK
{fields_in_words(LOOK, 1)}
TEXTURE
{fields_in_words(TEXTURE, 1)}
MASK, object with type
{options_in_words(MASKS, 1)}
STAMP, a MASK other than stack, image or albedo, or one of these objects with type
{options_in_words(_SAMPLES, 1)}
OPERATION, object with type
{options_in_words(_APPLY["options"], 1)}
SHAPE, object with type
{options_in_words(GEOMETRY, 1)}"""


# A still establishes spatial constraints only. No motion, guessed crop, threshold, camera or target.
STILL_CHECKS = rows(dict(type=choice(("style", "match"), "style: nothing is measured, the picture is only looked at; match: a frame of the effect is measured against it"),
                         picture=integer(1, None, "REFERENCE number of a still")), None,
                    "What each still is for, every one of them named once or more. A picture shows one moment: nothing in it says how something moves.",
                    kinds={"style": {}, "match": dict(
                        target=variant({"composite": {}, "layer": dict(id=text(None, "exact visible layer id"))}, "what to render"),
                        frame=integer(0, None, "absolute frame of the preview at 30 fps"),
                        required=flag("must pass for delivery"),
                        part=vector(0, 1, 4, "left, top, right, bottom fractions of the reference from the top left"),
                        mask=choice(("none", "alpha"), "whether to weight pixels by reference alpha"),
                        down=number(-90, 90, "camera pitch down, degrees; 90 looks straight down, negative from below"),
                        aim=number(None, None, "camera target height at origin in metres"),
                        width=number(0.001, None, "width of the crop at the target in metres"),
                        daylight=number(0, 1, "stage illumination"),
                        limits=group(dict(
                            brightness=number(0, 1, "maximum mean absolute luminance error", optional=True),
                            colour=number(0, 1, "maximum mean absolute RGB error", optional=True),
                            position=number(0, 1, "maximum luminance centroid shift as a fraction of the diagonal", optional=True),
                            shape=number(0, 1, "maximum spatial variation distance between normalized luminance maps", optional=True),
                        ), "one or more of these. 0 is the same picture, 1 as different as two pictures can be; a frame beyond any of them does not pass"))})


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
            if key == "bodies" and len(found or ()) == before:
                check_shape(one["shape"], f"{path}.shape")
            if len(found or ()) == before and one["start"] >= phase_of(design, one["phase"])["frames"]:
                fail(f"{path}.start", f"需要在 0 到 {phase_of(design, one['phase'])['frames'] - 1} 之间")
    locks = design.get("locks") or []
    if not isinstance(locks, list) or any(k not in (*DESIGN, *LISTS) for k in locks):
        fail("design.locks", f"只能锁定 {', '.join((*DESIGN, *LISTS))}")
    return names


MODEL_WORKFLOW = "model_3d.standard"
ASSEMBLY = ("{title, category, design: DESIGN, components: [{id, goal, references: [ids from componentSources], "
            "after: [direct prerequisite component ids], locked: boolean, optional layers: [fixed layer ids in drawing order], "
            f"optional workflow: \"{MODEL_WORKFLOW}\", optional concept: selected still id for that workflow" + "}], "
            "outputs: [{id, components: [component ids]}], referenceChecks for supplied stills if not fixed, "
            "view and closer for supplied videos}")
TASKS = ("All ids unique lower-case identifiers. "
            "Each task gets the request, shared DESIGN verbatim (metres, +Y up, 30fps), its own goal, "
            "only the selected references and the results named by after. [] means none. "
            "after is a data dependency. The task waits for those actual results and receives their designs and previews "
            "or approved model assets. Changing a prerequisite invalidates its dependants. "
            "Playback order, shared timing, points and markers are defined in DESIGN and do not require such a wait. "
            "Tasks with available inputs "
            "run independently and each is rendered and reviewed alone, then the composition is rendered and reviewed. "
            "An effect task has the same tools as the whole effect, including direct Blender construction and existing assets. "
            f"Setting workflow to {MODEL_WORKFLOW} instead produces an independent library model, no layers. "
            "The selected concept is the projection used to measure the model's silhouette and camera. "
            "Other selected pictures are visual references only. Without concept the 3D workshop creates one. "
            "It prepares four views for each distinct component, builds, "
            "renders and checks the parts and the assembled model, then archives the high-poly master. "
            "It does not create a separate low-poly or engine package. This work takes additional sessions. "
            "Name that task in after of the effect tasks that use its actual geometry. "
            "Each effect task owns its layers, textures and their links. "
            "With layers omitted the task decides the layer list. When a reference check names a layer, declare the owning "
            "task's layers. Components draw in declaration order. locked locks the component's layers in the composition. "
            "outputs are additional separately playable files, [] delivers the full composition alone.")


def assembly(value, *, stills, films, checks, category, color, sources):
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

    layers, waits, models = [], {}, set()
    existing = {key for key, source in sources.items() if "model" in source}
    used_models = set()
    for i, part in enumerate(value["components"]):
        path = f"assembly.components[{i}]"
        required = ("id", "goal", "after", "locked", "references")
        model = isinstance(part, dict) and "workflow" in part
        keys_of(part, (*required, "workflow", "concept") if model else (*required, "layers"), required, path)
        check(part["goal"], text(None, ""), path + ".goal", dict(null=False))
        check(part["locked"], flag(""), path + ".locked", dict(null=False))
        if "layers" in part:
            layers.extend(ids(part["layers"], path + ".layers"))
        ids([part["id"]], path + ".id")
        if part["id"] in waits:
            fail(path + ".id", f"重复的组件编号 {part['id']}")
        if absent := set(ids(part["references"], path + ".references", True)).difference(sources):
            fail(path + ".references", f"找不到 {sorted(absent)}，可用 {sorted(sources)}")
        supplied = existing.intersection(part["references"])
        if model and supplied:
            fail(path + ".references", f"已选网格 {sorted(supplied)} 需要交给使用它的特效组件")
        used_models.update(supplied)
        if model:
            if part["workflow"] != MODEL_WORKFLOW:
                fail(path + ".workflow", f"可用 {MODEL_WORKFLOW}")
            models.add(part["id"])
            if "concept" in part:
                concept = part["concept"]
                if concept not in part["references"] or "picture" not in sources[concept]:
                    fail(path + ".concept", "需要 references 中的一张静态图的编号")
        waits[part["id"]] = ids(part["after"], path + ".after", True)
    if unused_models := existing - used_models:
        fail("assembly.components", f"已选网格 {sorted(unused_models)} 需要在使用它们的特效组件的 references 中列出")
    ids(layers, "assembly.components.layers", True)
    try:
        dependencies.validate(waits)
    except ValueError as exc:
        fail("assembly.components.after", str(exc))
    consumers = {source for key, needs in waits.items() if key not in models for source in needs}
    if unused := models - consumers:
        fail("assembly.components.after", f"模型任务 {sorted(unused)} 需要在使用其网格的特效任务的 after 中列出")
    names = []
    for i, output in enumerate(value["outputs"]):
        path = f"assembly.outputs[{i}]"
        keys_of(output, ("id", "components"), ("id", "components"), path)
        names.append(output["id"])
        ids(names, path + ".id")
        if unknown := set(ids(output["components"], path + ".components")) - (waits.keys() - models):
            fail(path + ".components", f"没有特效组件 {sorted(unknown)}")
    if stills:
        rows_ = checks or value["referenceChecks"]
        still_checks(rows_, stills)
        for row in rows_:
            if row["type"] == "match" and row["target"]["type"] == "layer" and row["target"]["id"] not in layers:
                fail("referenceChecks.target.id", f"可用 {layers}")


PROFILE = group(dict(
    counts=rows(dict(instances=integer(1, None, "synchronized instances at the same origin")), None,
                "one run per count with the same design seed and camera", once="instances"),
    budgetMs=number(0, None, "maximum P95 GPU frame time in milliseconds", optional=True),
), "Opt-in playback measurement on the preview machine at 640x360 over the preview key frames. "
   "No budget judgement without an explicit budget and a complete set of GPU timings.")
