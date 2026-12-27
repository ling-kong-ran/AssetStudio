"""What the format takes beyond the round numbers it once stopped at works to the picture: shapes and lines of many points, outlines that
fold back, cards in the light, flashes shorter than a step of the curve table, particles that outlive a loop. The pictures need Edge or
Chrome and Node."""
import copy
import io
import json
import math

import numpy as np
import pytest
from limits_fixture import changed
from PIL import Image
from vfx_designs import synthetic

from core_daemon import formats
from core_daemon.vfx import curves, gas, geometry, images, schema, stage
from core_daemon.vfx.compile import compile_design

SIZE = (480, 300)
LIT = dict(blend="lit", color=[[0, "#c08040"]], colorBy="life", glow=0, opacity=1, mask={"type": "full"}, roughness=.6, metallic=0)
ADD = dict(blend="add", color=[[0, "#ffffff"]], colorBy="life", glow=2, opacity=1, mask={"type": "disc", "inner": 0, "softness": .5})


def effect(*layers, frames=60, loop=False, **design):
    return {"version": 2, "design": {"radius": 2, "color": "#c08040", "seed": 7, "phases": [
        {"id": "main", "frames": frames, "loop": loop, "repeats": 2 if loop else 1, "fade": 0, "travel": [0, 0, 0]}], "markers": {}, **design},
        "layers": [{"id": f"layer_{i}", "name": f"layer {i}", "phase": "main", "marker": None, "start": 0, "length": frames, "position": [0, 0, 0], **layer}
                   for i, layer in enumerate(layers)]}


def particles(**fields):
    return {"kind": "particles", "count": 1, "release": [0, 0], "area": {"type": "point"}, "direction": "axis", "spread": 0, "speed": 0, "life": 1, "gravity": 0,
            "drag": 0, "size": .5, "grow": 1, "draw": {"type": "sprite", "turn": 0}, "attached": False, "look": ADD, **fields}


def solid(shape, **fields):
    return {"kind": "mesh", "position": [0, 1, 0], "shape": shape, "look": LIT, **fields}


def spiral(turns=3, points=60):
    return [[(.2 + 1.3 * i / points) * math.cos(a), 0, (.2 + 1.3 * i / points) * math.sin(a)] for i, a in enumerate(np.linspace(0, 2 * math.pi * turns, points).tolist())]


GEAR = [[r * math.cos(2 * math.pi * i / 60), r * math.sin(2 * math.pi * i / 60)] for i in range(60) for r in [1 if i % 4 < 2 else .8]]
CRESCENT = [[math.cos(a), math.sin(a)] for a in np.linspace(.5, 2 * math.pi - .5, 30).tolist()] + [
    [.45 + .65 * math.cos(a), .65 * math.sin(a)] for a in np.linspace(2 * math.pi - .8, .8, 24).tolist()]


def plate(outline, bevel=.5):
    return {"type": "plate", "outline": outline, "thickness": .3, "bevel": bevel}


def rows_of(compiled, draw=0):
    d = compiled.header["phases"][0]["draws"][draw]
    return d, np.frombuffer(compiled.data, "<f4", d["frames"] * d["count"] * 12, d["rows"] * 16).reshape(d["frames"], d["count"], 12)


def curve_at(compiled, look, channel, age):
    """What a player reads of a look at the ages of rows: straight lines between 64 numbers."""
    table = np.frombuffer(compiled.data, "<f4", 2 * 64 * 4, look["lut"] * 16).reshape(2, 64, 4)
    return np.interp(age, np.linspace(0, 1, 64), table[1, :, channel])


def looked_at(shot, frame, **more):
    return np.asarray(Image.open(io.BytesIO(shot(frame, *SIZE, **more))).convert("RGB"), float).mean(2)


# ------------------------------------------------------------------------------------------------ the format
def test_no_number_of_a_field_ends_where_nothing_needs_it():
    far = effect(solid({"type": "revolve", "profile": [[0, -3], [140, 0], [0, 3]], "sweep": 360, "twist": 9000, "sides": 200, "smooth": False}, position=[900, 0, 0]),
                 particles(count=4500, speed=[-400, 400], size=80, life=[21, 24]),
                 {"kind": "light", "color": [[0, "#ffffff"]], "intensity": 300000, "range": 900, "flicker": 0, "flickerRate": 0, "shadows": False})
    assert not [str(one) for one in schema.problems(far)]
    made = compile_design(far)
    assert rows_of(made, 1)[1][..., 0].size and np.isfinite(np.frombuffer(made.data[:len(made.data) // 4 * 4], "<f4")[:1000]).all()


@pytest.mark.parametrize("change, said", [
    (lambda layer: layer["look"].update(glow=61), "glow"), (lambda layer: layer["shape"].update(thickness=0), "thickness"),
    (lambda layer: layer["shape"].update(outline=[[0, 0], [1, 1], [2, 2]]), "outline"), (lambda layer: layer.update(position=[1e12, 0, 0]), "position")])
def test_what_a_formula_or_a_file_cannot_take_is_still_refused(change, said):
    graph = effect(solid(plate(copy.deepcopy(GEAR)), look=dict(LIT)))
    assert not schema.problems(graph)
    change(graph["layers"][0])
    assert [one for one in schema.problems(graph) if said in one.path]


def test_a_radius_below_nothing_is_refused_and_a_height_below_is_not():
    shape = {"type": "revolve", "profile": [[.1, -1], [1, 0], [.1, 1]], "sweep": 360, "twist": 0, "sides": 24, "smooth": True}
    assert not schema.problems(effect(solid(shape)))
    shape["profile"][1][0] = -.1
    assert [one.path for one in schema.problems(effect(solid(shape)))] == ["layers[0].shape.profile[1][0]"]


def test_a_flipbook_has_whole_columns_and_rows():
    graph = synthetic("shield")["graph"]
    layer = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask"))
    layer["look"]["mask"] = {"type": "image", "texture": "sheet", "grid": [2.0, 2.0], "cycles": 1}
    graph["textures"] = {"sheet": {"url": "data:image/png;base64,AAAA", "prompt": "x"}}
    path = f"layers[{graph['layers'].index(layer)}].look.mask.grid[0]"
    with pytest.raises(formats.SpecError):
        formats.check([2.0, 2.0], schema.MASKS["image"]["grid"], path, dict(null=True))
    formats.check([2, 2], schema.MASKS["image"]["grid"], path, dict(null=True))


def test_the_panel_is_sent_no_bound_where_there_is_none():
    sent = json.loads(json.dumps(formats.plain(schema.KINDS), allow_nan=False))
    speed, count, outline = sent["particles"]["speed"], sent["particles"]["count"], sent["mesh"]["shape"]["options"]["plate"]["outline"]
    assert "min" not in speed and "max" not in speed and count["min"] == 1 and "max" not in count and outline["most"] is None
    assert "inf" not in schema.contract().lower().replace("inflow", "").split()


# ------------------------------------------------------------------------------------------------ shapes and lines
def volume(mesh):
    """Of a closed skin, and how many of its edges have no other side."""
    p, _, _, faces = mesh
    a, b, c = (p[faces.reshape(-1, 3)[:, i]].astype(float) for i in range(3))
    places = np.unique(np.round(p, 5), axis=0, return_inverse=True)[1].reshape(-1)[faces].reshape(-1, 3)
    edges = {}
    for one in places:
        for i in range(3):
            key = one[i], one[(i + 1) % 3]
            edges[key] = edges.get(key, 0) + 1
    return float((a * np.cross(b, c)).sum() / 6), sum(count != edges.get(key[::-1], 0) for key, count in edges.items())


def area(outline):
    x, y = np.array(outline).T
    return abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())) / 2


@pytest.mark.parametrize("outline", [GEAR, CRESCENT, CRESCENT[::-1], [[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]]], ids=["gear", "crescent", "turned", "corner"])
@pytest.mark.parametrize("bevel", [0, .5, 1])
def test_a_plate_fills_its_outline_and_nothing_beside_it(outline, bevel):
    filled, holes = volume(geometry.build(plate(outline, bevel), 1))
    assert holes == 0
    assert filled == pytest.approx(area(outline) * .3, rel=1e-3) if bevel == 0 else 0 < filled < area(outline) * .3


def test_every_given_point_of_a_long_line_is_on_it():
    points = spiral()
    places, share = geometry.spline(points, True, 49)
    assert np.abs(places[:, None] - np.array(points)[None]).max(2).min(0).max() < 1e-9 and (np.diff(share) > 0).all()
    corner = geometry.spline([[0, 0, 0], [1, 0, 0], [1, 0, .3]], False, 12)[0]
    assert np.abs(corner - [1, 0, 0]).sum(1).min() < 1e-9, "a straight line keeps its corners"


def test_a_shape_too_fine_for_an_effect_is_refused_before_it_is_built():
    graph = effect(solid({"type": "chunk", "detail": 30, "rough": 0, "stretch": [1, 1, 1], "taper": 0}))
    assert not schema.problems(graph)
    with pytest.raises(formats.SpecError) as refused:
        compile_design(graph)
    assert refused.value.path == "layers.layer_0.shape"


def test_more_rays_and_cells_than_before_are_all_there():
    ring = np.asarray(Image.open(io.BytesIO(images.mask_png({"type": "rays", "count": 90, "width": .3, "variation": 0, "core": 0}, 1, {}))))[..., 0].astype(float)
    a = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    around = ring[(255.5 - 200 * np.sin(a)).round().astype(int), (255.5 + 200 * np.cos(a)).round().astype(int)]
    above = around > around.max() / 2
    assert (above & ~np.roll(above, 1)).sum() == 90


# ------------------------------------------------------------------------------------------------ time
FLASH = [[0, 0], [.5, 0], [.5017, 40], [.505, 0], [1, 0]]


def test_a_flash_of_two_frames_in_a_long_layer_is_as_bright_as_designed():
    made = compile_design(effect({"kind": "surface", "size": [1, 1], "look": {**ADD, "glow": FLASH}}, frames=600))
    draw, rows = rows_of(made)
    seen = curve_at(made, draw["look"], 0, rows[:, 0, 3])
    assert seen[301] == pytest.approx(curves.curve(FLASH, 301 / 600), rel=.02) and seen[301] > 35 and not made.header["notes"]
    assert (seen > .5).sum() <= 3, "it is no longer than that either"


def test_curves_without_a_short_flash_stay_as_they_were():
    slow = [[0, 0], [.5, 8], [1, 0]]
    made = compile_design(effect({"kind": "surface", "size": [1, 1], "look": {**ADD, "glow": slow}}, frames=600))
    draw, rows = rows_of(made)
    assert np.abs(curve_at(made, draw["look"], 0, rows[:, 0, 3]) - curves.curve(slow, np.arange(len(rows)) / 600)).max() < .02


def test_a_flash_of_a_particle_is_not_lost():
    made = compile_design(effect(particles(life=20, look={**ADD, "glow": FLASH}), frames=600))
    assert curve_at(made, rows_of(made)[0]["look"], 0, np.linspace(0, 1, 6001)).max() == pytest.approx(40, rel=.02)


# ------------------------------------------------------------------------------------------------ loops and copies
def test_particles_that_live_longer_than_a_loop_go_on_through_it():
    made = compile_design(effect(particles(life=2.5, speed=1), frames=30, loop=True))
    _, rows = rows_of(made)
    ages = np.sort(np.where(rows[..., 3] >= 0, rows[..., 3], np.nan) * 75, axis=1)
    for frame in range(30):
        there = ages[frame][~np.isnan(ages[frame])]
        assert there.tolist() == pytest.approx([frame + 30 * k for k in range(3) if frame + 30 * k <= 75])
        assert np.sort(rows[frame][rows[frame][:, 3] >= 0][:, 1]).tolist() == pytest.approx((there / 30).tolist(), abs=1e-4), "each is as far as its age takes it"


def test_a_life_that_ends_within_the_loop_takes_one_row():
    assert rows_of(compile_design(effect(particles(life=.5, count=9, speed=1), frames=30, loop=True)))[0]["count"] == 9


def test_what_lands_in_a_loop_sets_off_another_layer_in_every_turn():
    drop = particles(position=[1, 2, 0], life=1.5, gravity=9.8, count=3, collide={"bounce": 0, "friction": 1})
    ring = {"kind": "surface", "size": [1, 1], "length": 12, "source": {"layer": "layer_0", "on": "land"}, "look": ADD}
    draw, rows = rows_of(compile_design(effect(drop, ring, frames=30, loop=True)), 1)
    alive = rows[..., 3] >= 0
    assert (draw["frames"], draw["count"]) == (30, 3) and alive.sum(0).tolist() == [12] * 3
    assert np.allclose(rows[alive][:, 0], 1) and np.abs(rows[alive][:, 1]).max() < 1e-3
    assert alive[29].all() and alive[0].all(), "it lands in frame 19 and runs on into the next turn"


def test_copies_of_a_particle_layer_stand_around_it_and_start_one_after_the_other():
    repeat = {"count": 4, "layout": "ring", "extent": 2, "stagger": 5, "vary": 0, "outward": True}
    _, rows = rows_of(compile_design(effect(particles(count=2, life=2, repeat=repeat), frames=60)))
    there = rows[..., 3] >= 0
    assert [int(there[f].sum()) for f in (0, 5, 10, 15)] == [2, 4, 6, 8]
    assert np.unique(np.round(rows[20][there[20]][:, [0, 2]], 3) + 0., axis=0).tolist() == [[-2, 0], [0, -2], [0, 2], [2, 0]]


def test_a_trail_has_as_many_points_as_its_way_needs():
    def points(**fields):
        made = compile_design(effect(particles(speed=3, life=2, size=.1, trail={"length": 1.5, "width": .5}, **fields)))
        return next(d for d in made.header["phases"][0]["draws"] if d["type"] == "strips")["points"]
    assert points() == 12 and points(direction="outward", area={"type": "disc", "radius": .5, "inner": .4}, vortex={"spin": 12, "pull": 0}) > 24


# ------------------------------------------------------------------------------------------------ recordings
BOX = [1, 1, 1]


def fluid():
    return dict(play=1, seconds=2, cohesion=0, steady=False, source={"type": "sphere", "radius": .1, "inner": 0}, height=.2, open=.5, patches=0, grain=.1,
                velocity=[0, 2, 0], outward=0, swell=0, life=1, lift=0, drag=0, turbulence={"strength": 0, "size": .1}, seed=1)


def test_a_recording_keeps_as_many_pictures_as_the_design_says_up_to_what_the_settings_allow(tmp_path):
    field = fluid()
    assert gas.job(BOX, field)["physics"]["frames"] == 28 and gas.job(BOX, {**field, "pictures": 90})["physics"]["frames"] == 90
    spec, at = schema.SIMULATED["pictures"], dict(null=True)
    formats.check(120, spec, "pictures", at)
    with pytest.raises(formats.SpecError):
        formats.check(121, spec, "pictures", at)
    with changed(tmp_path, size__recording=200):
        formats.check(200, spec, "pictures", at)


def test_grain_finer_than_a_cell_of_the_box_is_one_cell():
    field = fluid()
    cell = 2 / gas.cells(BOX)[0]
    assert gas.job(BOX, {**field, "grain": .001})["physics"]["source"]["noiseScale"] == pytest.approx(cell)
    assert gas.job(BOX, field)["physics"]["source"]["noiseScale"] == .1


# ------------------------------------------------------------------------------------------------ the pictures
FRONT, ABOVE = dict(eye=(0, 1.2, 4), target=(0, 1, 0)), dict(eye=(0, 5, .1), target=(0, 0, 0))


def spinning_ribbon():
    return effect({"kind": "ribbon", "position": [0, .1, 0], "path": {"type": "points", "points": spiral(), "smooth": True}, "width": .1, "facing": "flat",
                   "look": {**ADD, "mask": {"type": "full"}}})


def test_a_gear_and_a_crescent_look_like_their_outlines(page_browser):
    for outline, inside, outside in ((GEAR, [0, 0], [1.2, 0]), (CRESCENT, [-.6, 0], [.45, 0])):
        graph = effect(solid(plate(outline), look={**LIT, "glow": 1}))
        with stage.stage(effects=[stage.Effect(compile_design(graph).pack(), {})], **FRONT) as shot:
            change = np.abs(looked_at(shot, 10) - looked_at(shot, 10, without="layer_0"))
        far, half = 4, math.tan(math.radians(stage.FOV / 2))
        x, y = ([round(SIZE[0] / 2 + p[0] / (far * half) * SIZE[1] / 2), round(SIZE[1] / 2 - (p[1]) / (far * half) * SIZE[1] / 2)] for p in (inside, outside))
        assert change[x[1], x[0]] > 15 and change[y[1], y[0]] < 3


def test_a_spiral_of_sixty_points_is_drawn_round(page_browser):
    with stage.stage(effects=[stage.Effect(compile_design(spinning_ribbon()).pack(), {})], **ABOVE) as shot:
        change = np.abs(looked_at(shot, 10) - looked_at(shot, 10, without="layer_0"))
    metre = SIZE[1] / 2 / ((ABOVE["eye"][1] - .1) * math.tan(math.radians(stage.FOV / 2)))
    on = [(1 if turn % 2 == 0 else -1) * (.2 + 1.3 * (turn / 6 * 59) / 60) for turn in range(7)]  # where it crosses the middle, both ends included
    places = sorted(round(SIZE[0] / 2 + x * metre) for x in on)
    row = change[SIZE[1] // 2 - 2:SIZE[1] // 2 + 3].max(0)
    assert all(row[x - 3:x + 4].max() > 20 for x in places), "on every one of its three turns"
    assert all(row[(a + b) // 2] < 10 for a, b in zip(places, places[1:])), "and between them there is nothing"


def test_among_particles_only_bodies_take_light():
    """The players in the games let what faces the camera throw a shadow, the preview does not."""
    with pytest.raises(formats.SpecError) as refused:
        compile_design(effect(particles(look=LIT)))
    assert refused.value.path.endswith("look.blend")
