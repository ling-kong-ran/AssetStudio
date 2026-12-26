"""Matter heavier than the air, which the simulation of a volume layer throws when the design says so: the run behind it, and
what the real solver makes of it. That needs ASSET_STUDIO_BROWSER and xvfb-run, as in test_vfx_gas.py."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from places import ROOT
from scipy import ndimage

from core_daemon.vfx import gas, schema

THROWN = dict(type="simulated", play=1, seconds=1.2, steady=False, source=dict(type="sphere", radius=0.3, inner=0), height=0.5, open=0.02, patches=0,
              grain=0.6, velocity=[0.8, 4, 0], outward=0, swell=0, life=20, lift=-9.8, drag=0, turbulence=dict(strength=0, size=0.2), seed=1, heavy=dict(cohesion=1))
BOX = [3, 2, 1.5]


def test_only_what_is_heavy_has_matter_and_a_gas_stays_what_it_was():
    light = gas.job(BOX, {k: v for k, v in THROWN.items() if k != "heavy"})
    heavy = gas.job(BOX, THROWN)
    assert "heavy" not in light["physics"], "the name of a gas is made of its run and has to stay the same"
    told = heavy["physics"].pop("heavy")
    assert told["cohesion"] == 1 and heavy["physics"] == light["physics"]
    assert told["volume"] == pytest.approx(4 / 3 * np.pi * 0.3 ** 3 + np.pi * 0.3 ** 2 * np.hypot(0.8, 4) * 0.024)


def test_the_more_matter_there_is_the_fewer_cells_it_gets():
    size = [4, 4, 4]
    drops, pool = (gas.job(size, {**THROWN, **more}) for more in ({}, dict(source=dict(type="disc", radius=1.8, inner=0, thickness=1))))
    share = pool["physics"]["heavy"]["volume"] / 64
    assert pool["cells"] < drops["cells"] <= gas.LONGEST
    assert np.prod(pool["grid"]) * 8 * (0.75 + 11 * share) <= gas.CELLS * 1.35
    endless = gas.job(size, {**THROWN, "steady": True, "open": 1, "seconds": 4, "velocity": [0, 60, 0]})
    assert endless["physics"]["heavy"]["volume"] == 64, "never more than the box holds"


def test_cohesion_belongs_to_matter_and_is_asked_for():
    row = dict(id="a", name="a", kind="volume", phase="all", marker=None, start=0, length=30, position=[0, 1, 0], size=BOX, field=THROWN, detail=0, detailScale=1,
               drift=[0, 0, 0], scattering=dict(color=[[0, "#808890"]], density=40))
    phase = dict(id="all", frames=30, loop=False, repeats=1, fade=0, travel=[0, 0, 0])

    def places(field):
        graph = {"version": schema.VERSION, "design": dict(radius=2, color="#808890", seed=1, markers={}, phases=[phase]), "layers": [{**row, "field": field}]}
        return [p.path.split("].", 1)[-1] for p in schema.problems(graph)]

    assert places(THROWN) == []
    assert places({**THROWN, "heavy": {}}) == ["field.heavy"] and places({**THROWN, "heavy": dict(cohesion=-1)}) == ["field.heavy.cohesion"]
    assert places({**{k: v for k, v in THROWN.items() if k != "heavy"}, "cohesion": 1}) == ["field"]


REAL = """
import json, sys, numpy as np
from core_daemon.vfx import gas, stage
gas.CELLS, gas.PICTURES, gas.EMULATED = 14000, (8, 8), True
stage.COMPUTE = dict(headless=False, args=["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"])
size, fields = json.load(sys.stdin)
np.savez(sys.argv[1], **{name: np.stack(gas.simulate(gas.job(size, field))) for name, field in fields.items()})
"""


def real(tmp_path, size, fields):
    """Raw pictures [picture, z, y, x] of every field, 1 for a full voxel, from the solver in the page."""
    done = subprocess.run(["xvfb-run", "-a", sys.executable, "-c", REAL, str(tmp_path / "runs.npz")], input=json.dumps([size, fields]),
                          cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    return {name: a / 65535 for name, a in np.load(tmp_path / "runs.npz").items()}


def pieces(picture):
    found, count = ndimage.label(picture > 0.1)
    return sorted(ndimage.sum(picture, found, range(1, count + 1)), reverse=True) if count else []


needs_card = pytest.mark.skipif(not (os.environ.get("ASSET_STUDIO_BROWSER") and shutil.which("xvfb-run")), reason="needs ASSET_STUDIO_BROWSER and xvfb-run")


@needs_card
def test_thrown_matter_flies_its_parabola_whole_and_lands_on_the_floor(tmp_path):
    got = real(tmp_path, BOX, dict(once=THROWN, again=THROWN))
    assert np.array_equal(got["once"], got["again"]), "the same numbers give the same recording"
    pictures = got["once"]
    _, _, y, x = pictures.shape
    voxel = BOX[0] / x
    amount = pictures.sum(axis=(1, 2, 3))
    along, up = ((pictures * place).sum(axis=(1, 2, 3)) / amount * voxel for place in (np.arange(x), np.arange(y)[None, :, None]))
    t = 0.15 * np.arange(1, 9)
    flying = slice(0, 5)  # its lower side lands after 0.85 seconds
    assert abs(along[flying] - along[0] - 0.8 * (t[flying] - t[0])).max() < voxel
    assert abs(up[flying] - up[0] - (4 * (t[flying] - t[0]) - 4.9 * (t[flying] ** 2 - t[0] ** 2))).max() < voxel
    assert amount[flying].min() > 0.75 * amount[flying].max(), "none is lost on the way"
    assert up[-1] < 2 * voxel and amount[-1] > 0.75 * amount[flying].max(), "it lies on the floor and is all still there"


@needs_card
def test_cohesion_keeps_what_is_torn_apart_in_fewer_and_larger_pieces(tmp_path):
    burst = {**THROWN, "seconds": 0.32, "source": dict(type="sphere", radius=0.35, inner=0), "height": 1, "velocity": [0, 0, 0], "outward": 4, "lift": 0, "grain": 0.2}
    got = real(tmp_path, [2, 2, 2], dict(loose=burst, held={**burst, "heavy": dict(cohesion=12)}))
    loose, held = got["loose"][-1], got["held"][-1]
    assert pieces(held)[0] > 3 * max(pieces(loose), default=0) and pieces(held)[0] > 0.5 * held.sum()


@needs_card
def test_a_round_stream_spreads_round_on_the_floor(tmp_path):
    stream = {**THROWN, "seconds": 0.64, "source": dict(type="disc", radius=0.15, inner=0, thickness=0.1), "grain": 10, "height": 0.25, "open": 0.64, "velocity": [0, -4, 0]}
    low = real(tmp_path, [2, 0.4, 2], dict(stream=stream))["stream"][-1][:, 0]
    z, x = np.indices(low.shape) - (np.array(low.shape)[:, None, None] - 1) / 2
    turn = np.abs((np.degrees(np.arctan2(z, x)) + 45) % 90 - 45)

    def reach(part):
        """Radius with 85 percent of what lies in that part of the floor."""
        order = np.argsort(np.hypot(x, z)[part])
        inside = np.cumsum(low[part][order])
        return np.hypot(x, z)[part][order][np.searchsorted(inside, 0.85 * inside[-1])]

    along, across = reach(turn < 15), reach(turn > 30)
    assert along > 5 and along == pytest.approx(across, rel=0.15), "no further along the grid than across it"
