"""Ribbons held by places outside the effect: what is accepted, and that the tables put them where the places are.
The pictures at the end need ASSET_STUDIO_BROWSER, the path of a Chromium."""

import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import curves, schema, stage
from core_daemon.vfx.compile import compile_design, upright
from core_daemon.vfx.schema import SpecError

LOOK = dict(blend="add", color=[[0, "#ffffff"], [1, "#ffffff"]], colorBy="life", glow=1, opacity=1, mask=dict(type="full"))
STILL = dict(phase="on", start=0, length=30, position=[1, 2, 3])


def ribbon(path, **more):
    return {**dict(id="held", name="held", kind="ribbon", phase="on", marker=None, start=0, length=30, position=[0, 0, 0], path=path,
                   facing="flat", look=LOOK), **more}


def design(points, *layers, loop=False):
    phase = dict(id="on", frames=30, loop=loop, repeats=2 if loop else 1, fade=0, travel=[0, 0, 0])
    return copy.deepcopy(dict(version=2, design=dict(radius=1, color="#ffffff", seed=1, phases=[phase], markers={}, points=points), layers=list(layers)))


WAKE = dict(type="wake", seconds=0.5)
LINE = dict(type="points", points=[[1, 0, 0], [1, 1, 1], [1, 0, 2]], smooth=False)
ONE, TWO = dict(a=STILL), dict(a=STILL, b=dict(STILL, position=[0, 0, 0]))


def strip(compiled, ident="held"):
    draw = next(d for p in compiled.header["phases"] for d in p["draws"] if d["layer"] == ident)
    size = draw["texels"] * 4
    return draw, np.frombuffer(compiled.data, "<f4", draw["sets"] * draw["strips"] * draw["points"] * size, draw["lines"] * 16).reshape(
        draw["sets"], draw["strips"], draw["points"], size)


def way(compiled, name):
    point = next(p for p in compiled.header["points"] if p["name"] == name)
    return point, np.frombuffer(compiled.data, "<f4", point["frames"] * 4, point["rows"] * 16).reshape(-1, 4)


@pytest.mark.parametrize("points,layer,says", [
    (ONE, ribbon(WAKE, heldBy=["b"], width=1), r"heldBy\[0\].*没有外部点 b；已有 a"),
    ({}, ribbon(WAKE, heldBy=["a"], width=1), "没有外部点 a；已有 无"),
    (TWO, ribbon(WAKE, heldBy=["a", "a"]), "不同的外部点"),
    (TWO, ribbon(WAKE, heldBy=[]), "1 到 2 个"),
    (TWO, ribbon(WAKE, heldBy=["a", "b"], width=1), "width.*两点的距离"),
    (TWO, ribbon(WAKE, heldBy=["a", "b"], facing="camera"), "facing.*flat"),
    (ONE, ribbon(WAKE, heldBy=["a"]), "width.*需要写明"),
    (ONE, ribbon(LINE, heldBy=["a"], width=1), "heldBy.*需要两个外部点"),
    (ONE, ribbon(WAKE, heldBy=["a"], width=1, scale=2), "scale.*不能写"),
    (TWO, ribbon(LINE, heldBy=["a", "b"], width=1, rotation=[0, 90, 0]), "rotation.*绕这条线"),
    (TWO, ribbon(dict(type="arc", radius=1, start=0, sweep=360, rise=0, shrink=0), heldBy=["a", "b"], width=1), "path.*同一个点"),
    ({}, ribbon(WAKE, width=1, tile=1), "tile.*没有 heldBy"),
    ({}, ribbon(LINE), "width.*需要写明"),
    (dict(a=dict(STILL, start=30)), ribbon(WAKE, heldBy=["a"], width=1), r"points\.a\.start"),
    (dict(a=dict(STILL, phase="off")), ribbon(WAKE, heldBy=["a"], width=1), r"points\.a\.phase"),
    (dict(a={k: v for k, v in STILL.items() if k != "position"}), ribbon(WAKE, heldBy=["a"], width=1), "points.a.*position"),
])
def test_what_does_not_fit_together_is_named(points, layer, says):
    with pytest.raises(SpecError, match=says):
        schema.validate(design(points, layer))


def test_a_layer_of_another_kind_cannot_be_held():
    light = dict(id="lamp", name="lamp", kind="light", phase="on", marker=None, start=0, length=30, position=[0, 0, 0], color=[[0, "#ffffff"]],
                 intensity=1, range=1, flicker=0, flickerRate=0, shadows=False, heldBy=["a"])
    with pytest.raises(SpecError, match="heldBy"):
        schema.validate(design(ONE, light))


def test_the_preview_of_a_place_moves_waits_and_turns():
    moving = dict(phase="on", start=10, length=10, position=[[0, [0, 0, 0]], [1, [1, 0, 0]]])
    turning = dict(phase="on", start=0, length=30, position=[0, 1, 0], turn=dict(rotation=[[0, [0, 0, 0]], [1, [0, 90, 0]]], arm=[0, 0, 2]))
    compiled = compile_design(design(dict(a=moving, b=turning), ribbon(LINE, heldBy=["a", "b"], width=1)))
    point, at = way(compiled, "a")
    assert point["frames"] == 31
    assert np.allclose(at[:11, :3], 0) and np.allclose(at[15, :3], [0.5, 0, 0]) and np.allclose(at[20:, :3], [1, 0, 0])
    assert np.allclose(at[:, 3], at[:, 0], atol=1e-6), "the way come so far grows with the movement"
    _, at = way(compiled, "b")
    assert np.allclose(at[0, :3], [0, 1, 2]) and np.allclose(at[-1, :3], [2, 1, 0], atol=1e-6)
    assert np.allclose(np.linalg.norm(at[:, :3] - [0, 1, 0], axis=1), 2, atol=1e-5), "an arm keeps its length"


def test_a_loop_repeats_the_preview_of_a_place():
    moving = dict(phase="on", start=0, length=30, position=[[0, [0, 0, 0]], [0.5, [1, 0, 0]], [1, [0, 0, 0]]])
    _, at = way(compile_design(design(dict(a=moving), ribbon(WAKE, heldBy=["a"], width=1), loop=True)), "a")
    assert len(at) == 61 and np.allclose(at[:30, :3], at[30:60, :3]) and at[60, 3] == pytest.approx(2 * at[30, 3])


def test_a_swept_surface_takes_everything_but_its_age_from_the_places():
    compiled = compile_design(design(TWO, ribbon(WAKE, heldBy=["b", "a"], position=[0, 0.1, 0])))
    draw, lines = strip(compiled)
    names = [p["name"] for p in compiled.header["points"]]
    assert [names[i] for i in draw["held"]] == ["b", "a"], "the order is that of the design"
    assert draw["texels"] == 2 and np.allclose(lines[..., :3], [0, 0.1, 0])
    assert lines[20, 0, 0, 7] == pytest.approx(0.5) and lines[20, 0, -1, 7] == 0
    assert [p["memory"] for p in compiled.header["points"]] == pytest.approx([0.5, 0.5])


def test_a_held_line_is_told_between_its_own_ends():
    """Carried to the two places it was designed between, it is exactly the line of the design."""
    for path in (LINE, dict(type="bolt", end=[1, -2, 0.5], jitter=0.3, branches=2, hold=2), dict(type="arc", radius=2, start=20, sweep=130, rise=1, shrink=0.2)):
        free, plain = strip(compile_design(design({}, ribbon(path, width=0.5))))
        draw, held = strip(compile_design(design(TWO, ribbon(path, width=0.5, heldBy=["a", "b"]))))
        first, last = np.array(schema.ends_of(path), float)
        assert draw["chord"] == pytest.approx(np.linalg.norm(last - first), rel=1e-5)
        assert np.allclose(held[:, 0, 0, :3], 0, atol=1e-5) and np.allclose(held[:, 0, -1, :3], [0, 0, draw["chord"]], atol=1e-5)
        axes = upright((last - first) / draw["chord"])
        assert np.allclose(held[..., :3] @ axes + first, plain[..., :3], atol=1e-4)
        assert np.allclose(held[..., 3:], plain[..., 3:]) and draw["metres"] == pytest.approx(free["metres"])
        assert np.allclose(np.asarray(draw["normal"]) @ axes, free["normal"], atol=1e-4)


def test_copies_of_a_held_line_stand_around_it():
    ring = dict(count=4, layout="ring", extent=0.5, stagger=0, vary=0, outward=True)
    draw, _ = strip(compile := compile_design(design(TWO, ribbon(LINE, width=1, heldBy=["a", "b"], repeat=ring))))
    rows = np.frombuffer(compile.data, "<f4", draw["frames"] * 4 * 12, draw["rows"] * 16).reshape(-1, 4, 12)[0]
    assert np.allclose(rows[:, 2], 0) and np.allclose(np.linalg.norm(rows[:, :2], axis=1), 0.5)
    outward = curves.rotate(rows[:, 4:8].astype(float), np.tile([0.0, 1, 0], (4, 1)))
    assert np.allclose(outward[:, :2] * 0.5, rows[:, :2], atol=1e-6)


def test_only_places_in_use_have_to_be_bound():
    hidden = ribbon(WAKE, id="unseen", heldBy=["b"], width=1, visible=False)
    assert [p["name"] for p in compile_design(design(TWO, ribbon(WAKE, heldBy=["a"], width=1), hidden)).header["points"]] == ["a"]
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/vfx/shield.json").read_text(encoding="utf-8"))
    compiled = compile_design(fixture["graph"])
    assert compiled.header["points"] == []


def test_the_picture_of_the_effect_covers_the_places():
    far = dict(phase="on", start=0, length=30, position=[[0, [0, 0, 0]], [1, [9, 4, 0]]])
    wide, high = compile_design(design(dict(a=far), ribbon(WAKE, heldBy=["a"], width=1))).header["extent"]
    assert wide > 6 and high > 3


def test_a_name_decides_nothing():
    """Renaming the places changes the names in the header and nothing else."""
    a = compile_design(design(TWO, ribbon(WAKE, heldBy=["a", "b"])))
    b = compile_design(design(dict(hilt=TWO["a"], w1=TWO["b"]), ribbon(WAKE, heldBy=["hilt", "w1"])))
    assert a.data == b.data and [p["name"] for p in b.header["points"]] == ["hilt", "w1"]
    a.header["points"] = b.header["points"] = None
    assert a.header == b.header


# ---------------------------------------------------------------------------------------------- pictures
BAND = dict(LOOK, mask=dict(type="band", softness=0.3, ends=0))
DOTS = dict(LOOK, mask=dict(type="disc", inner=0.8, softness=0.05))


def runs(row):
    """How many bright stretches a line of pixels has."""
    bright = row > 90
    return int(bright[0]) + int((bright[1:] & ~bright[:-1]).sum())


@pytest.mark.skipif(not os.environ.get("ASSET_STUDIO_BROWSER"), reason="ASSET_STUDIO_BROWSER is not set")
def test_what_the_places_do_to_the_picture():
    bolt = dict(type="bolt", end=[1, 0.5, 0.5], jitter=0.3, branches=2, hold=30)
    ends = dict(a=dict(STILL, position=[0, 0, 0]), b=dict(STILL, position=[1, 0.5, 0.5]))
    apart = lambda metres: dict(a=dict(STILL, position=[-metres / 2, 0, 0]), b=dict(STILL, position=[metres / 2, 0, 0]))
    straight = dict(type="points", points=[[0, 0, 0], [0, 0, 1]], smooth=False)
    turning = lambda tilt: dict(phase="on", start=0, length=30, position=[0, 0, 0], turn=dict(rotation=[[0, [0, 0, tilt]], [1, [0, 0, tilt + 360]]], arm=[1, 0, 0]))
    hub = dict(STILL, position=[0, 0, 0])
    effects = [
        design({}, ribbon(bolt, id="free", width=0.08, facing="camera", look=BAND)),
        design(ends, ribbon(bolt, id="held", width=0.08, facing="camera", look=BAND, heldBy=["a", "b"])),
        design(apart(1), ribbon(straight, id="near", width=0.2, tile=0.25, facing="camera", look=DOTS, heldBy=["a", "b"])),
        design(apart(2), ribbon(straight, id="wide", width=0.2, tile=0.25, facing="camera", look=DOTS, heldBy=["a", "b"])),
        design(dict(hub=hub, tip=turning(0)), ribbon(dict(type="wake", seconds=0.25), id="swept", heldBy=["hub", "tip"]), loop=True),
        design(dict(hub=hub, tip=turning(90)), ribbon(dict(type="wake", seconds=0.25), id="other", heldBy=["hub", "tip"]), loop=True),
    ]
    with stage.stage(effects=[stage.Effect(compile_design(e).pack()) for e in effects], eye=(0, 0, 5), target=(0, 0, 0)) as shot:
        see = lambda only, frame=15: np.asarray(Image.open(io.BytesIO(shot(frame, 480, 270, only=only))).convert("L"), float)
        empty = see("held", 2000) * 0 + see("none")
        free, held = see("free"), see("held")
        assert np.abs(free - empty).max() > 100, "the line is to be seen"
        assert np.abs(free - held).mean() < 0.15, "held at the ends it was designed with, it is the same line"
        assert (runs(see("near")[135]), runs(see("wide")[135])) == (4, 8), "a picture keeps its size however far the ends are apart"
        lit = lambda only, frame: see(only, frame) - empty > 60
        a, b = lit("swept", 40), lit("other", 40)
        assert a.sum() > 500 and abs(int(a.sum()) - int(b.sum())) < 0.03 * a.sum(), "a quarter of a turn, whatever way it starts"
        assert (a & b).sum() < 0.1 * a.sum(), "another movement sweeps another surface"
        assert (lit("swept", 40) ^ lit("swept", 100)).sum() < 0.01 * a.sum(), "a loop goes on after the preview"
        # A quarter of a second of one turn a second is a quarter of the disc of one metre, and its rim is round.
        metre = 270 / (2 * np.tan(np.radians(stage.FOV / 2)) * 5)
        assert a.sum() == pytest.approx(np.pi / 4 * metre ** 2, rel=0.04)
