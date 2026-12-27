"""What a body seems to be made of: relief, how much of what is behind it comes through, lit ribbons. The pictures need Edge or Chrome and Node."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import schema, stage
from core_daemon.vfx.compile import compile_design

SIZE = (300, 300)


def body(name, at=(0, 1.2, 0), scale=0.8, **look):
    return dict(id=name, name=name, kind="mesh", phase="on", marker=None, start=0, length=30, position=list(at), scale=scale,
                shape=dict(type="chunk", detail=3, rough=0, stretch=[1, 1, 1], taper=0), look={**LIT, **look})


def ribbon(**look):
    return dict(id="line", name="line", kind="ribbon", phase="on", marker=None, start=0, length=30, position=[0, 1.2, 0], width=0.6, facing="camera",
                path=dict(type="points", points=[[-1.5, 0, 0], [0, 0, 0], [1.5, 0, 0]], smooth=True), look={**LIT, **look})


LIT = dict(blend="lit", color=[[0, "#c8c8c8"]], colorBy="life", glow=0, opacity=1, mask=dict(type="full"), roughness=0.5, metallic=0)
FLAT = {**{key: value for key, value in LIT.items() if key not in ("roughness", "metallic")}, "blend": "mix", "glow": 1}
RELIEF = dict(noise=dict(type="cells", scale=[4, 4], flow=[0, 0], amount=0.8, warp=0))


def design(*layers, **more):
    return {"version": schema.VERSION, "layers": list(layers), "design": dict(
        radius=2, color="#ffffff", seed=1, markers={}, phases=[dict(id="on", frames=30, loop=False, repeats=1, fade=0, travel=[0, 0, 0])], **more)}


def drawing(layer):
    return next(draw for phase in compile_design(design(layer)).header["phases"] for draw in phase["draws"] if draw["layer"] == layer["id"])


def sheet(name="sheet", **look):
    return dict(id=name, name=name, kind="surface", phase="on", marker=None, start=0, length=30, position=[0, 1.2, 0], rotation=[90, 0, 0], size=[2, 2], look=look)


def drawn(*layers, points=None, daylight=0.6, **options):
    """The picture of these layers, from the front, in linear steps of what the screen shows."""
    graph = design(*layers, **({"points": points} if points else {}))
    assert schema.problems(graph) == []
    with stage.stage(effects=[stage.Effect(compile_design(graph).pack())], eye=(0, 1.2, 4), target=(0, 1.2, 0), daylight=daylight, **options) as shot:
        return np.asarray(Image.open(io.BytesIO(shot(10, *SIZE))).convert("RGB"), float)


@pytest.mark.parametrize("field, value", [("clear", 0.5), ("bump", 0.02), ("bump", -0.02)])
def test_only_a_lit_body_has_a_relief_and_lets_light_through(field, value):
    for look in (FLAT, {**FLAT, "blend": "add"}):
        layer = body("one")
        layer["look"] = {**look, field: value}
        assert [one.path for one in schema.problems(design(layer))] == [f"layers[0].look.{field}"]
        layer["look"][field] = 0
        assert schema.problems(design(layer)) == [], "0 is what a layer without the field has"
    assert schema.problems(design(body("one", **{field: value}))) == []
    entry = drawing(body("one", **{field: value}))
    other = drawing(body("one"))
    assert (entry["look"]["clear"], entry["look"]["bump"]) == (value if field == "clear" else 0, value if field == "bump" else 0)
    assert (other["look"]["clear"], other["look"]["bump"]) == (0, 0)


def test_what_is_behind_a_clear_body_comes_through_in_its_colour(page_browser):
    behind = [body("left", (-0.6, 1.2, -2), color=[[0, "#ff2010"]], glow=1), body("right", (0.6, 1.2, -2), color=[[0, "#1030ff"]], glow=1)]
    alone = drawn(body("front"))
    solid, glass, green = (drawn(*behind, body("front", **look)) for look in ({}, dict(clear=1, roughness=0.05), dict(clear=1, roughness=0.05, color=[[0, "#20ff20"]])))
    left, right = (slice(140, 160), slice(125, 135)), (slice(140, 160), slice(165, 175))
    red = lambda one, at: (one[at][..., 0] - one[at][..., 2]).mean()
    assert np.abs(solid - alone)[140:160, 120:180].max() < 3, "nothing comes through a solid one"
    assert red(glass, left) > 60 and red(glass, right) < -60
    assert red(green, left) < 0.5 * red(glass, left), "red light does not come through a green body"
    outside = np.ones(SIZE[::-1], bool)
    outside[100:200, 100:200] = False
    outside[230:280, 150:270] = False  # its shadow is thinner
    assert np.abs(solid - glass)[outside].max() < 12, "the picture beside it stays"


def test_a_relief_changes_the_light_on_a_body_and_not_its_outline(page_browser):
    even, high, deep = (drawn(body("one", **RELIEF, bump=bump)) for bump in (0, 0.05, -0.05))
    inside = slice(110, 190), slice(110, 190)
    grain = lambda one: np.abs(np.diff(one[inside].mean(2), axis=1)).mean()
    assert grain(high) > 1.5 * grain(even) and grain(deep) > 1.5 * grain(even)
    assert np.abs(high - deep)[inside].mean() > 4, "what stands out in one lies deep in the other"
    across, down = np.meshgrid(*map(np.arange, SIZE))
    assert np.abs(high - even)[(across - 150) ** 2 + (down - 150) ** 2 > 95 ** 2].max() < 12, "the outline stays"


def test_a_ribbon_is_lit_as_a_round_body(page_browser):
    """The key light stands above: the upper half is brighter than the lower one, and both change bit by bit."""
    line = drawn(ribbon()).mean(2)[:, 140:160].mean(1)
    empty = drawn(ribbon(opacity=0)).mean(2)[:, 140:160].mean(1)
    there = np.abs(line - empty)[:200] > 12  # its shadow on the ground lies below
    top, bottom = np.flatnonzero(there)[[0, -1]]
    assert 40 < bottom - top < 90
    upper, lower = line[top + 4: (top + bottom) // 2].mean(), line[(top + bottom) // 2: bottom - 4].mean()
    assert upper > 1.15 * lower and np.abs(np.diff(line[top + 4: bottom - 4])).max() < 25


@pytest.mark.parametrize("held", [False, True], ids=["risen", "swept"])
def test_the_way_of_a_flat_ribbon_is_lit_on_the_side_one_sees(page_browser, held):
    """Lit from its back it would only have the light from around."""
    rising = lambda x: [[0, [x, 0, 0]], [0.4, [x, 2.4, 0]], [1, [x, 6, 0]]]
    line = {**ribbon(), "facing": "flat", "path": dict(type="wake", seconds=1), "width": 0.8, "position": rising(0)}
    if held:
        line = {**{key: value for key, value in line.items() if key != "width"}, "position": [0, 0, 0], "heldBy": ["near", "far"]}
    points = {name: dict(phase="on", start=0, length=30, position=rising(x)) for name, x in (("near", -0.4), ("far", 0.4))} if held else None
    middle = slice(135, 165), slice(135, 165)
    assert drawn(line, points=points)[middle].mean() > 0.8 * drawn(body("one"))[middle].mean()


@pytest.mark.parametrize("make", [sheet, lambda **look: body("sheet", **look)], ids=["sheet", "body"])
def test_a_lit_layer_that_is_half_there_is_smooth(page_browser, make):
    behind, whole, half = drawn(make(**{**LIT, "opacity": 0})), drawn(make(**LIT)), drawn(make(**{**LIT, "opacity": 0.5}))
    middle = slice(130, 170), slice(130, 170)
    step = lambda one: np.abs(np.diff(one[middle].mean(2), axis=1)).max()
    assert step(half) < step(whole) + 3, "no pattern of dots"
    dim, bright = sorted((behind[middle].mean(), whole[middle].mean()))
    assert dim + 0.2 * (bright - dim) < half[middle].mean() < bright - 0.2 * (bright - dim)


@pytest.mark.parametrize("opacity", [0.95, 0.5])
def test_a_whole_body_that_comes_or_goes_is_smooth_as_well(page_browser, opacity):
    going = body("sheet", **{**LIT, "opacity": [[0, 1], [0.1, opacity], [0.9, opacity], [1, 1]]})
    behind, whole, half = drawn(body("sheet", **{**LIT, "opacity": 0})), drawn(body("sheet", **LIT)), drawn(going)
    middle = slice(130, 170), slice(130, 170)
    step = lambda one: np.abs(np.diff(one[middle].astype(float).mean(2), axis=1)).max()
    assert step(half) < step(whole) + 3, "no pattern of dots"
    wanted = behind[middle].mean() + opacity * (whole[middle].mean() - behind[middle].mean())
    assert abs(half[middle].mean() - wanted) < 0.25 * abs(whole[middle].mean() - behind[middle].mean())


def test_every_line_is_drawn_whatever_was_drawn_before_it(page_browser):
    """One that bends the picture, one that covers it and one that shines, in this order, share what draws them."""
    line = lambda name, up, **look: {**ribbon(), "id": name, "name": name, "position": [0, 1.2 + up, 0], "width": 0.3, "look": {**FLAT, **look}}
    bends, covers, shines = line("bends", 0.6, blend="refract"), line("covers", 0), line("shines", -0.6, blend="add", glow=2)
    together, alone = drawn(shines, covers, bends), drawn(shines)
    there = slice(190, 206), slice(80, 220)
    assert alone[there].mean() > 150 and np.abs(together - alone)[there].max() < 6
    assert np.abs(drawn(bends, covers, shines) - alone)[there].max() < 6


CORNERS = (250, 170), (90, 0)  # upper left, upper right; lower left, lower right


def quarters():
    picture = np.kron(np.array(CORNERS, "u1"), np.ones((64, 64), "u1"))
    data = io.BytesIO()
    Image.fromarray(picture).save(data, "PNG")
    return {"quarters": {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}}


HELD = dict(a=dict(phase="on", start=0, length=20, position=[[0, [-0.9, 0.8, 0]], [1, [0.9, 0.8, 0]]]), b=dict(phase="on", start=0, length=20, position=[[0, [-0.9, 1.6, 0]], [1, [0.9, 1.6, 0]]]))
UPRIGHT = dict(type="points", points=[[-0.9, 0, 0], [0, 0.001, 0], [0.9, 0, 0]], smooth=False)
WAYS = {
    "to the viewer": (dict(facing="camera", path=UPRIGHT), {}),
    "flat and upright": (dict(facing="flat", path=UPRIGHT), {}),
    "on the ground": (dict(facing="flat", path=dict(type="points", points=[[-0.9, 0, 0], [0, 0, 0.001], [0.9, 0, 0]], smooth=False)), dict(above=True)),
    "outside of a bow to the right": (dict(facing="flat", path=dict(type="arc", radius=8, start=186.5, sweep=-13, rise=0, shrink=0), position=[0, 1.2, 8]), dict(above=True)),
    "outside of a bow to the left": (dict(facing="flat", path=dict(type="arc", radius=8, start=173.5, sweep=13, rise=0, shrink=0), position=[0, 1.2, 8]), dict(above=True, mirrored=True)),
    "between two places": (dict(facing="flat", path=dict(type="wake", seconds=1), heldBy=["a", "b"]), dict(points=HELD)),
}


@pytest.mark.parametrize("line, way", WAYS.values(), ids=WAYS)
def test_a_drawn_picture_lies_along_a_ribbon_as_it_is_seen(page_browser, line, way):
    """Its left border where the path starts, its upper border where the format says it is."""
    layer = {**ribbon(), "width": 0.8, "look": {**FLAT, "blend": "add", "mask": dict(type="image", texture="quarters", grid=[1, 1], cycles=0)}, **line}
    if layer.get("heldBy"):
        del layer["width"], layer["position"]
        layer["position"] = [0, 0, 0]
    graph = {**design(layer, **({"points": way["points"]} if "points" in way else {})), "textures": quarters()}
    assert schema.problems(graph) == []
    eye = (0, 5.2, 0.001) if way.get("above") else (0, 1.2, 4)
    with stage.stage(effects=[stage.Effect(compile_design(graph).pack())], eye=eye, target=(0, 1.2, 0), daylight=0) as shot:
        seen, empty = (np.asarray(Image.open(io.BytesIO(shot(frame, *SIZE))).convert("L"), float) for frame in (20, -1))
    told = np.clip(seen - empty, 0, None)
    across, up = (np.flatnonzero(told.max(axis) > 20) for axis in (0, 1))
    left, right, top, bottom = across[0], across[-1], up[0], up[-1]
    if way.get("mirrored"):
        told = told[:, ::-1]
        left, right = SIZE[0] - 1 - right, SIZE[0] - 1 - left
    corner = lambda x, y: np.median(told[int(top + (bottom - top) * y) - 4:int(top + (bottom - top) * y) + 5, int(left + (right - left) * x) - 4:int(left + (right - left) * x) + 5])
    first, second, third, last = corner(0.25, 0.28), corner(0.75, 0.28), corner(0.25, 0.72), corner(0.75, 0.72)
    assert first > second + 15 > third + 30 and third > last + 15
