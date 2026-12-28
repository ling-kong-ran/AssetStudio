"""Layers on the surface of a model that the game gives: what is accepted, what the tables say about that model, and that the pictures follow it.
The pictures at the end need Playwright Chromium and Node."""

import copy
import io

import cv2
import numpy as np
import pytest
from PIL import Image
from scene_fixtures import box, walker
from vfx_designs import synthetic

from core_daemon.store import Problem
from core_daemon.vfx import curves, design as planning, native, particles, schema, stage
from core_daemon.vfx.compile import compile_design
from core_daemon.vfx.schema import SpecError

FLAT = dict(blend="add", color=[[0, "#ffffff"], [1, "#ffffff"]], colorBy="life", glow=1, opacity=1, mask=dict(type="full"))
DOT = dict(FLAT, mask=dict(type="disc", inner=0.8, softness=0.05))
CUBE = dict(type="revolve", profile=[[0, 0], [0.5, 0], [0.5, 1], [0, 1]], sweep=360, twist=0, sides=4, smooth=False)
STILL = dict(phase="on", start=0, length=30, position=[1, 2, 3], shape=CUBE)
BASE = dict(phase="on", marker=None, start=0, length=30, position=[0, 0, 0])


def cover(on="a", **more):
    return {**BASE, **dict(id="cover", name="cover", kind="mesh", shape=dict(type="body", name=on, offset=0), look=FLAT), **more}


def leaving(on="a", **more):
    return {**BASE, **dict(id="bits", name="bits", kind="particles", area=dict(type="body", name=on, offset=0), direction="outward", spread=0, speed=1,
                           gravity=0, drag=0, life=1, size=0.05, grow=1, attached=False, count=200, release=[0, 0], draw=dict(type="sprite", turn=0), look=DOT), **more}


def free(ident="free", **more):
    return {**BASE, **dict(id=ident, name=ident, kind="mesh", shape=CUBE, look=FLAT), **more}


def sparks(**more):
    return leaving(id="sparks", area=dict(type="point"), **more)


def design(bodies, *layers, frames=30):
    phase = dict(id="on", frames=frames, loop=False, repeats=1, fade=0, travel=[0, 0, 0])
    return copy.deepcopy(dict(version=schema.VERSION, design=dict(radius=1, color="#ffffff", seed=1, phases=[phase], markers={}, bodies=bodies), layers=list(layers)))


ONE = dict(a=STILL)
TWO = dict(a=STILL, b=dict(STILL, position=[-2, 0, 0]))


def draws(compiled):
    return {d["layer"]: d for p in compiled.header["phases"] for d in p["draws"]}


def table(compiled, texel, rows, wide):
    return np.frombuffer(compiled.data, "<f4", rows * wide, texel * 16).reshape(rows, wide)


# ---------------------------------------------------------------------------------------------- what is accepted
@pytest.mark.parametrize("bodies,layers,says", [
    (ONE, [cover("b")], r"shape.*没有外部模型 b；已有 a"),
    ({}, [leaving("a")], r"area.*没有外部模型 a；已有 无"),
    (ONE, [free(), cover(follow="free")], "follow.*在外部模型表面上的图层不能写这一项"),
    (ONE, [sparks(), cover(source=dict(layer="sparks", on="death"))], "source.*在外部模型表面上的图层不能写这一项"),
    (ONE, [leaving(collide=dict(bounce=0, friction=0))], "collide.*在外部模型表面上的图层不能写这一项"),
    (ONE, [leaving(vortex=dict(spin=1, pull=0))], "vortex.*在外部模型表面上的图层不能写这一项"),
    (ONE, [free(), leaving(carriedBy="free")], "carriedBy.*在外部模型表面上的图层不能写这一项"),
    (ONE, [leaving(trail=dict(length=0.1, width=0.1))], "trail.*在外部模型表面上的图层不能写这一项"),
    (ONE, [cover(), free(follow="cover")], "follow.*图层 cover 在外部模型的表面上"),
    (ONE, [leaving(), free(source=dict(layer="bits", on="death"))], "source.layer.*图层 bits 在外部模型的表面上"),
    (dict(a=dict(STILL, start=30)), [cover()], r"bodies\.a\.start"),
    (dict(a=dict(STILL, phase="off")), [cover()], r"bodies\.a\.phase"),
    (dict(a={k: v for k, v in STILL.items() if k != "shape"}), [cover()], r"bodies\.a.*shape"),
    (dict(A=STILL), [free()], r"bodies\.A.*小写字母"),
])
def test_what_does_not_fit_together_is_named(bodies, layers, says):
    with pytest.raises(SpecError, match=says):
        schema.validate(design(bodies, *layers))


@pytest.mark.parametrize("more", [dict(wind=[1, 0, 0]), dict(turbulence=dict(strength=1, scale=1)), dict(attached=True), dict(drag=2)])
def test_what_does_not_ask_where_the_model_is_can_be_used(more):
    schema.validate(design(ONE, leaving(**more), sparks()))


def test_an_ordinary_layer_has_no_body():
    assert schema.body_of(free()) is None and schema.body_of(sparks()) is None and schema.body_of(cover("b")) == "b" and schema.body_of(leaving("a")) == "a"


# ---------------------------------------------------------------------------------------------- what the tables say
def test_a_name_decides_nothing():
    """Renaming the models changes the names in the header and nothing else."""
    one = compile_design(design(TWO, cover("a"), leaving("b")))
    other = compile_design(design(dict(ground=TWO["a"], w1=TWO["b"]), cover("ground"), leaving("w1")))
    assert one.data == other.data and [b["name"] for b in other.header["bodies"]] == ["ground", "w1"]
    assert {**one.header, "bodies": None} == {**other.header, "bodies": None}


@pytest.mark.parametrize("bodies", [TWO, dict(reversed(TWO.items()))])
@pytest.mark.parametrize("layers", [(cover("a"), leaving("b")), (leaving("b"), cover("a"))])
def test_no_order_changes_which_model_a_layer_is_on(bodies, layers):
    compiled = compile_design(design(bodies, *layers))
    on = {ident: compiled.header["bodies"][d["on"]]["name"] for ident, d in draws(compiled).items()}
    assert on == dict(cover="a", bits="b")


def test_only_models_in_use_have_to_be_given():
    hidden = cover("b", id="unseen", visible=False)
    assert [b["name"] for b in compile_design(design(TWO, cover("a"), hidden)).header["bodies"]] == ["a"]


def test_an_effect_without_such_layers_stays_as_it_was():
    graph = synthetic("shield")["graph"]
    plain = compile_design(graph)
    assert "bodies" not in plain.header and not any({"on", "births"} & set(d) for d in draws(plain).values())
    named = copy.deepcopy(graph)
    named["design"]["bodies"] = dict(a=dict(STILL, phase=graph["design"]["phases"][0]["id"], start=0, length=1))
    assert compile_design(named).pack() == plain.pack(), "a model that no layer uses changes nothing"


def test_the_preview_of_a_model_moves_waits_and_turns():
    moving = dict(STILL, start=10, length=10, position=[[0, [0, 0, 0]], [1, [1, 0, 0]]], turn=dict(rotation=[[0, [0, 0, 0]], [1, [0, 90, 0]]], arm=[0, 0, 0]))
    compiled = compile_design(design(dict(a=moving), cover()))
    body = compiled.header["bodies"][0]
    rows = table(compiled, body["rows"], body["frames"], 8)
    assert body["frames"] == 31
    assert np.allclose(rows[:11, :3], 0) and np.allclose(rows[15, :3], [0.5, 0, 0]) and np.allclose(rows[20:, :3], [1, 0, 0])
    ahead = curves.rotate(rows[:, 4:8].astype(float), np.tile([0.0, 0, 1], (31, 1)))
    assert np.allclose(ahead[0], [0, 0, 1]) and np.allclose(ahead[-1], [1, 0, 0], atol=1e-6)


def test_the_picture_of_the_effect_covers_the_stand_in():
    wide = lambda at: compile_design(design(dict(a=dict(STILL, position=at)), cover())).header["extent"]
    assert wide([0, 0, 0])[0] < 2 and wide([6, 3, 0])[0] > 6 and wide([6, 3, 0])[1] > 3.5


def test_particles_start_all_over_the_stand_in_and_leave_it_straight():
    geometry = (np.array([[0, 0, 0], [3, 0, 0], [0, 0, -1], [0, 5, 0], [1, 5, 0], [0, 5, -1.0]]), np.tile([0.0, 1, 0], (6, 1)), None, np.arange(6))
    sown = particles.Sown(geometry, 0.25, 4000, np.random.default_rng(1))
    assert np.allclose(np.isclose(sown.places[:, 1], 0.25).mean(), 0.75, atol=0.01), "three quarters of the surface, three quarters of them"
    assert set(np.round(sown.places[:, 1], 6)) == {0.25, 5.25}
    assert np.allclose(sown.outward(np.tile([0.0, 1, 0], (4000, 1))), [0, 1, 0])
    sown.move(np.tile([0.0, 0, 9], (4000, 1)), np.tile(curves.quat_euler(np.array([[0, 0, 90.0]])), (4000, 1)))
    assert np.allclose(sown.outward(np.tile([0.0, 1, 0], (4000, 1))), [-1, 0, 0], atol=1e-6), "they turn with the model"


def test_the_table_leaves_out_what_only_the_game_knows():
    """Where a particle started and how far it has come in its start direction are apart from everything else that moves it."""
    straight, falling = (compile_design(design(ONE, leaving(gravity=g))) for g in (0, 9.8))
    for compiled, down in ((straight, 0), (falling, 9.8)):
        d = draws(compiled)["bits"]
        rows = np.frombuffer(compiled.data, "<f4", d["frames"] * d["count"] * 16, d["rows"] * 16).reshape(d["frames"], d["count"], 16)
        alive = rows[15][rows[15][:, 3] >= 0]
        assert np.allclose(alive[:, 12], 0.5, atol=1e-3) and np.allclose(alive[:, [0, 2]], 0, atol=1e-5)
        assert np.allclose(alive[:, 1], -down * 0.25 / 2, atol=0.05)
        births = table(compiled, d["births"], d["born"], 8)
        assert d["born"] == 200 and (births[:, 0] == 0).all() and ((births[:, 2:5] >= 0) & (births[:, 2:5] <= 1)).all()
        assert np.allclose(births[:, 5:], [0, 1, 0], atol=1e-6)


def test_an_export_to_an_engine_stops_and_names_the_layer():
    """Until the players in the engines have them."""
    with pytest.raises(Problem, match="第一层、第二层") as refused:
        native.check_ported(design(ONE, cover(name="第一层"), leaving(name="第二层"), free()))
    assert refused.value.code == "VFX_ON_BODY"
    item = dict(name="x", color="#ffffff", graph=design(ONE, cover(name="第一层")))
    for target in native.TARGETS:
        with pytest.raises(Problem, match="第一层"):
            native.package(item, target)
    native.check_ported(design(ONE, free(), cover(visible=False)))


@pytest.mark.parametrize("engines, right", [(["unity"], False), ([], True)])
def test_a_design_for_an_engine_is_sent_back_at_once_for_what_its_player_cannot_show(engines, right):
    graph = design(ONE, cover(id="skin", name="第一层"), free())
    raw = dict(title="x", category=schema.CATEGORIES[0], graph=graph, beats=[dict(phase=graph["design"]["phases"][0]["id"], frame=0, shows="x")])
    got, wrong = planning._answer(raw, None, None, None, (), (), (), False, 0.0, None, False, None, {"gameEngines": engines})
    assert (got is not None) == right and [one.path for one in wrong] == ([] if right else ["layers.skin"])


# ---------------------------------------------------------------------------------------------- pictures
SIZE = 480, 360


def seen(shot, frame, **more):
    return np.asarray(Image.open(io.BytesIO(shot(frame, *SIZE, **more))).convert("L"), float)


def lit(shot, frame, only, **more):
    """Where a layer adds light."""
    return seen(shot, frame, only=only, **more) - seen(shot, frame, only="none", **more) > 25


def bound(**names):
    return dict(bodyBindings=[dict(body=body, actorId=f"actor-{i}") for body, i in names.items()])


def middle(mask):
    return np.argwhere(mask).mean(0)[1]


def test_a_layer_covers_the_moving_body_and_its_pattern_stays_on_it(page_browser):
    cells = dict(FLAT, color=[[0, "#000000"], [1, "#ffffff"]], colorBy="value", noise=dict(type="cells", scale=[12, 12], flow=[0, 0], amount=1, warp=0))
    layers = cover(id="plain", length=120), cover(id="cells", length=120, look=cells), leaving(id="stuck", length=120, attached=True, speed=0, life=4, count=400, release=[0, 0])
    effect = stage.Effect(compile_design(design(dict(a=dict(STILL, length=120)), *layers, frames=120)).pack(), bound(a=0))
    # It goes 1 m along z in a second and turns one arm. The camera goes with it. At night nothing else is bright.
    with stage.stage(effects=[effect], actors=[stage.Actor(walker(), dict(loop=False))], fov=20, daylight=0) as shot:
        beside = lambda frame: dict(eye=(6, 1.2, frame / 30), target=(0, 0.9, frame / 30))
        early, late = (seen(shot, f, only="cells", **beside(f)) - seen(shot, f, only="none", **beside(f)) for f in (15, 60))
        whole = lit(shot, 15, "plain", **beside(15))
        assert whole.sum() > 4000, "the body is to be seen"
        # The arm on this side is somewhere else now; the legs only went along with everything.
        assert np.abs(early - late).max() > 60
        rows = np.flatnonzero(whole.any(1))
        legs = slice(rows[-1] - 100, rows[-1])
        apart = lambda pixels: np.abs(early[legs] - np.roll(late[legs], pixels, 1)).mean()
        assert early[legs].std() > 10, "there is a pattern"
        assert apart(0) < 0.2 * apart(3), "and it is where it was on the body"
        radius = 0.025 * SIZE[1] / (2 * 6 * np.tan(np.radians(10)))
        for frame in (15, 60):
            dots = lit(shot, frame, "stuck", **beside(frame))
            around = cv2.dilate(lit(shot, frame, "plain", **beside(frame)).astype("u1"), np.ones((3, 3), "u1"), iterations=round(radius) + 1) > 0
            assert dots.sum() > 300 and not (dots & ~around).any(), "what is attached stays on the surface"


def test_a_layer_covers_the_whole_body_whatever_its_size(page_browser):
    effect = stage.Effect(compile_design(design(ONE, cover())).pack(), bound(a=0))
    for size, scale in (((1, 1, 1), 1), ((0.4, 1.5, 0.8), 1.6)):
        with stage.stage(effects=[effect], actors=[stage.Actor(box(size, grey=0), dict(scale=scale, x=-0.3, rotation=30))], eye=(0, 1, 12), target=(0, 1, 0), fov=20) as shot:
            mask = lit(shot, 10, "cover")
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        metre = SIZE[1] / (2 * 12 * np.tan(np.radians(10)))
        turned = size[0] * np.cos(np.radians(30)) + size[2] * np.sin(np.radians(30))
        assert np.ptp(rows) + 1 == pytest.approx(size[1] * scale * metre, rel=0.12)
        assert np.ptp(columns) + 1 == pytest.approx(turned * scale * metre, rel=0.12)
        assert mask[rows[0]:rows[-1], columns[0]:columns[-1]].mean() > 0.9, "without a hole"


def test_particles_start_on_the_surface_and_leave_it_at_a_right_angle(page_browser):
    effect = stage.Effect(compile_design(design(ONE, leaving(count=600))).pack(), bound(a=0))
    with stage.stage(effects=[effect], actors=[stage.Actor(box((1, 1, 1), grey=0))], eye=(0, 0.5, 40), target=(0, 0.5, 0), fov=6) as shot:
        metre = SIZE[1] / (2 * 40 * np.tan(np.radians(3)))
        for frame in (6, 15):
            gone = frame / 30
            at = (np.argwhere(lit(shot, frame, "bits")) - [SIZE[1] / 2, SIZE[0] / 2]) / metre
            beside = np.abs(at[:, 1]) > 0.5 + 0.06
            level = np.abs(at[:, 0]) < 0.5
            away = np.abs(at[beside & level][:, 1]) - 0.5
            assert len(away) > 60 and np.abs(away - gone).max() < 0.06, "all of them are as far from their side as they have flown"
            above = -at[(at[:, 0] < -0.56) & (np.abs(at[:, 1]) < 0.5)][:, 0] - 0.5
            assert len(above) > 60 and np.abs(above - gone).max() < 0.06
            assert not ((np.abs(at) > 0.56).all(1)).any(), "none goes off at a corner"


def test_each_layer_is_on_its_own_model_and_without_one_on_the_stand_in(page_browser):
    data = compile_design(design(dict(a=dict(STILL, position=[0, 0, 0]), b=dict(STILL, position=[0, 0, 0])), cover("a"), cover("b", id="other"))).pack()
    left, right = stage.Actor(box((1, 1, 1), grey=0), dict(x=-2)), stage.Actor(box((1, 1, 1), grey=0), dict(x=2))
    rows = [bound(a=0, b=1), bound(a=1, b=0), bound(b=1), {}]
    sides = []
    for row in rows:
        with stage.stage(effects=[stage.Effect(data, row)], actors=[left, right], eye=(0, 1, 14), target=(0, 0.5, 0), fov=25) as shot:
            masks = lit(shot, 10, "cover"), lit(shot, 10, "other")
            assert all(m.sum() > 500 for m in masks)
            sides.append([round((middle(m) - SIZE[0] / 2) / 40) for m in masks])
    (a, b), swapped, half, none = sides
    assert a < 0 < b and swapped == [b, a]
    assert half == [0, b] and none == [0, 0]
