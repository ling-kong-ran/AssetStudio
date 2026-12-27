"""Particles that a simulated fluid carries: they take on its speed where they are in its box, as fast as their drag says."""

import copy

import numpy as np
import pytest
from recordings import recorded
from test_vfx_core import rows
from test_vfx_gas import FLAME, LIT, STEAM, design, own_folder  # noqa: F401  (gas is kept in a folder of the test)

from core_daemon.store import Problem
from core_daemon.vfx import gas, schema
from core_daemon.vfx.compile import compile_design

GRAIN = dict(id="grain", name="grain", kind="particles", phase="all", marker=None, start=0, length=60, position=[0, 1.5, 0], count=40, release=[0, 0],
             area=dict(type="sphere", radius=0.2, shell=False), direction="axis", spread=0, speed=0, life=0.5, gravity=0, drag=20, size=0.02, grow=1,
             draw=dict(type="sprite", turn=0), attached=False, carriedBy="gas",
             look=dict(blend="add", color=[[0, "#ffffff"]], colorBy="life", glow=1, opacity=1, mask=dict(type="disc", inner=0, softness=1)))


@pytest.fixture
def blows(monkeypatch):
    """A fluid that moves with one speed everywhere, m/s along x, y and z."""
    way = [0.0, 0.0, 0.0]

    def simulate(run):
        x, y, z = run["grid"]
        return recorded(run, np.full((z, y, x), 9000), flow=way)

    monkeypatch.setattr(gas, "simulate", simulate)
    monkeypatch.setattr(gas, "CELLS", 40_000)
    return way


def graph(field, grain=None, fluid=None):
    out = copy.deepcopy(design({**field, "seconds": 2}, **LIT))
    out["layers"][0] |= fluid or {}
    out["layers"].append(copy.deepcopy({**GRAIN, **(grain or {})}))
    return out


def went(made, seconds=0.4):
    """How far the particles got on average in that time."""
    _, table = rows(compile_design(made), "grain", 12)
    at = table[[0, round(seconds * 30)], :, :3]
    assert (table[round(seconds * 30), :, 3] >= 0).all()
    return (at[1] - at[0]).mean(0)


STILL = {**STEAM, "play": [[0, 0], [1, 1]]}


def test_a_high_drag_takes_the_speed_of_the_fluid_and_a_low_one_hardly(blows):
    blows[:] = 2, 0, -1
    fast, slow = went(graph(STILL)), went(graph(STILL, dict(drag=0.2)))
    # After t seconds a particle that started at rest is behind the fluid by its speed over its drag.
    assert fast == pytest.approx([2 * (0.4 - 1 / 20), 0, -(0.4 - 1 / 20)], abs=0.03)
    assert slow == pytest.approx([2 * (0.4 - (1 - np.exp(-0.08)) / 0.2), 0, -(0.4 - (1 - np.exp(-0.08)) / 0.2)], abs=0.03)
    alone = graph(STILL)
    del alone["layers"][1]["carriedBy"]
    assert went(alone) == pytest.approx([0, 0, 0], abs=1e-6)


def test_the_speed_is_that_which_is_seen(blows):
    """The box may be turned, be larger, and play its recording faster, slower or not at all."""
    blows[:] = 0, 2, 0
    way = 2 * (0.4 - 1 / 20)
    assert went(graph(STILL, fluid=dict(rotation=[0, 0, 90]))) == pytest.approx([-way, 0, 0], abs=0.03)
    assert went(graph(STILL, fluid=dict(scale=1.5))) == pytest.approx([0, 1.5 * way, 0], abs=0.03)
    assert went(graph({**STILL, "play": [[0, 0], [1, 0.5]]})) == pytest.approx([0, 0.5 * way, 0], abs=0.02)
    assert went(graph({**STILL, "play": 0.5})) == pytest.approx([0, 0, 0], abs=1e-6), "a picture that is held does not move"
    assert went(graph({**STILL, "play": [[0, 1], [1, 0]]})) == pytest.approx([0, -way, 0], abs=0.03), "backwards"


def test_outside_the_box_and_after_its_time_the_air_stands_still(blows):
    blows[:] = 0, 2, 0
    beside = went(graph(STILL, dict(position=[3, 1.5, 0])))
    assert beside == pytest.approx([0, 0, 0], abs=1e-6)
    gone = went(graph(STILL, dict(start=30), dict(length=20)))
    assert gone == pytest.approx([0, 0, 0], abs=1e-6)
    # Copies carry as well, each where it stands.
    ring = dict(repeat=dict(count=2, layout="line", extent=6, stagger=0, vary=0, outward=False))
    assert went(graph(STILL, dict(position=[3, 1.5, 0]), ring))[1] > 0.5 and went(graph(STILL, None, ring))[1] == pytest.approx(0, abs=1e-6)


def test_a_loop_carries_all_the_way_round(blows):
    blows[:] = 0, 1, 0
    made = graph({**FLAME, "play": [[0, 0], [1, 1]]}, dict(release=[0, 1], life=1))
    made["design"]["phases"][0].update(loop=True, frames=60)
    assert schema.problems(made) == []
    _, table = rows(compile_design(made), "grain", 12)
    step = np.diff(table[:, :, 1], axis=0)
    alive = (table[1:, :, 3] > table[:-1, :, 3]) & (table[:-1, :, 3] > 0.3)
    assert step[alive].mean() * 30 == pytest.approx(1, abs=0.02) and step[alive].min() * 30 > 0.9
    assert alive.any(axis=1).all(), "also where the loop starts again"


@pytest.mark.parametrize("grain, fluid, place", [
    (dict(drag=0), {}, "drag"), (dict(attached=True), {}, "attached"), (dict(carriedBy="grain"), {}, "carriedBy"), (dict(carriedBy="air"), {}, "carriedBy"),
    ({}, dict(field=dict(type="ellipsoid", hollow=0)), "carriedBy"),
])
def test_what_cannot_carry_is_named(grain, fluid, place):
    found = schema.problems(graph(STILL, grain, fluid))
    assert found and found[0].path.endswith(place), [p.path for p in found]


def test_layers_that_wait_for_each_other_are_refused():
    made = graph(STILL)
    made["layers"][0].update(source=dict(layer="grain", on="death"))
    assert any("grain" in p.message and "gas" in p.message for p in schema.problems(made))


def test_without_a_graphics_card_nothing_stands_in_for_the_flow(monkeypatch):
    monkeypatch.setattr(gas, "simulate", lambda run: (_ for _ in ()).throw(Problem(503, "no card", code="VFX_GAS_NO_CARD")))
    with pytest.raises(Problem, match="no card"):
        compile_design(graph(STILL))
