"""Matter heavier than the air, which the simulation of a volume layer throws when the design says so: the run behind it, and
what Blender's solver makes of it."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from blender_env import has_blender
from PIL import Image

from core_daemon import blender
from core_daemon.store import Problem
from core_daemon.vfx import gas, schema

THROWN = dict(type="simulated", play=1, seconds=0.8, steady=False, source=dict(type="sphere", radius=0.3, inner=0), height=0.5, open=0.02, patches=0,
              grain=0.6, velocity=[0.8, 4, 0], outward=0, swell=0, life=20, lift=-9.8, drag=0, turbulence=dict(strength=0, size=0.2), seed=1, cohesion=0.03)
BOX = [3, 2, 1.5]


@pytest.fixture(autouse=True)
def own_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(gas, "_library", [])
    gas.attach(SimpleNamespace(root=tmp_path))


def places(**more):
    """Where the format finds something wrong with a layer that throws this."""
    row = dict(id="a", name="a", kind="volume", phase="all", marker=None, start=0, length=30, position=[0, 1, 0], size=BOX, detail=0, detailScale=1,
               drift=[0, 0, 0], scattering=dict(color=[[0, "#808890"]], density=40), field={k: v for k, v in {**THROWN, **more}.items() if v is not None})
    phase = dict(id="all", frames=30, loop=False, repeats=1, fade=0, travel=[0, 0, 0])
    graph = {"version": schema.VERSION, "design": dict(radius=2, color="#808890", seed=1, markers={}, phases=[phase]), "layers": [row]}
    return [p.path.split("].", 1)[-1] for p in schema.problems(graph)]


def test_only_what_holds_together_is_thrown_by_blender():
    light, heavy = gas.job(BOX, {**THROWN, "cohesion": 0}), gas.job(BOX, THROWN)
    assert "thrown" not in light and heavy["grid"] == light["grid"]
    assert {key: light["physics"][key] for key in heavy["physics"]} == heavy["physics"], "both are played the same way"
    told = heavy["thrown"]
    assert told["cohesion"] == 0.03 and told["pictures"] == heavy["physics"]["frames"] and told["cell"] * max(told["grid"]) == pytest.approx(max(BOX))
    stream = gas.job(BOX, {**THROWN, "steady": True, "open": 1})
    assert stream["thrown"]["open"] == -1 and stream["thrown"]["first"] > 0 and stream["thrown"]["pictures"] == stream["physics"]["frames"] + gas.OVERLAP


def test_cohesion_is_always_asked_for_and_leaves_no_number_without_an_effect():
    assert places() == places(cohesion=0, swell=3, drag=1, turbulence=dict(strength=9, size=1)) == []
    assert places(cohesion=-1) == places(cohesion=1.5) == ["field.cohesion"]
    assert places(cohesion=None) == ["field"], "nobody chooses it silently"
    assert places(swell=3) == ["field.swell"] and places(drag=1) == ["field.drag"]
    assert places(turbulence=dict(strength=9, size=1)) == ["field.turbulence.strength"]


def test_without_blender_matter_stops_and_a_gas_does_not(monkeypatch):
    def missing(store=None):
        raise blender.NotInstalled("没有找到 Blender")

    monkeypatch.setattr(blender, "executable", missing)
    monkeypatch.setattr(gas, "_no_card", lambda again: None)
    heavy, light = (gas.remember(BOX, field)[0] for field in (THROWN, {**THROWN, "cohesion": 0}))
    assert gas.obstacle([light]) is None
    problem = gas.obstacle([light, heavy])
    assert (problem.status, problem.code) == (503, "EDITOR_NOT_FOUND") and "没有找到 Blender" in str(problem)
    monkeypatch.setattr(blender, "executable", lambda store=None: "blender")
    monkeypatch.setattr(gas, "_no_card", lambda again: Problem(503, "no card", code="VFX_GAS_NO_CARD"))
    assert gas.obstacle([heavy]) is None, "matter needs no graphics card"
    assert gas.obstacle([heavy, light]).code == "VFX_GAS_NO_CARD"


def test_what_blender_says_reaches_the_user(monkeypatch):
    def broken(script, args, **options):
        assert script.is_file() and options["writes"] == [args[1]]
        raise blender.BlenderError("用 Blender 模拟流体失败：out of memory")

    monkeypatch.setattr(blender, "run", broken)
    with pytest.raises(Problem, match="out of memory") as told:
        gas.simulate(gas.job(BOX, THROWN))
    assert (told.value.status, told.value.code) == (502, "VFX_GAS") and not list(gas.folder().iterdir()), "nothing is left behind"


@pytest.fixture
def real(monkeypatch):
    """Pictures [picture, z, y, x] of a field, 1 for a full voxel, from Blender itself in a box of few cells."""
    monkeypatch.setattr(gas, "PICTURES", (8, 8))

    def made(size, field, cells=100_000):
        monkeypatch.setattr(gas, "CELLS", cells)
        return gas.simulate(gas.job(size, {**THROWN, **field}))

    return made


@pytest.mark.blender
@pytest.mark.skipif(not has_blender(), reason="needs Blender")
class TestInBlender:
    def test_what_is_thrown_flies_its_parabola_whole(self, real):
        got = real(BOX, {})
        pictures = got.value / 65535
        _, z, y, x = pictures.shape
        voxel = BOX[0] / x
        amount = pictures.sum(axis=(1, 2, 3))
        along, up = ((pictures * place).sum(axis=(1, 2, 3)) / amount * voxel for place in (np.arange(x) + 0.5, np.arange(y)[None, :, None] + 0.5))
        t = 0.1 * np.arange(1, 9)
        assert abs(along - 1.5 - 0.8 * t).max() < voxel and abs(up - 0.5 - 4 * t + 4.9 * t ** 2).max() < 2.5 * voxel
        assert amount.min() > 0.9 * amount.max(), "none is lost on the way"
        assert 0.9 < amount[0] * voxel ** 3 / (4 / 3 * np.pi * 0.3 ** 3) < 1.7, "as much as the source holds, and what still leaves it"
        there = np.abs(got.flow[0]).sum(-1) > 0
        assert np.allclose(got.flow[0][there].mean(0), [0.8, 4 - 0.98, 0], atol=0.4), "the speeds are those of the throw"

    def test_it_runs_out_on_the_floor_and_the_same_numbers_give_the_same(self, real):
        stream = dict(steady=True, seconds=0.2, source=dict(type="disc", radius=0.2, inner=0, thickness=0.1), height=0.4, open=1, velocity=[0, -4, 0])
        one, two = (real([2, 0.6, 2], stream).value / 65535 for _ in range(2))
        assert np.array_equal(one, two)
        low = one[-1][:, 0]
        z, x = np.indices(low.shape) - (np.array(low.shape)[:, None, None] - 1) / 2
        voxel = 2 / low.shape[1]
        assert low[np.hypot(x, z) * voxel < 0.2].mean() > 0.5, "it stands on the floor, not above it"
        wide = [np.hypot(x, z)[part & (low > 0.1)].max() for part in (x > abs(z), -x > abs(z), z > abs(x), -z > abs(x))]
        assert min(wide) * voxel > 0.5 and max(wide) < 1.35 * min(wide), "it spreads to every side"

    def test_patches_split_it_and_what_it_is_worth_follows_its_age(self, real):
        burst = dict(seconds=0.3, source=dict(type="sphere", radius=0.45, inner=0), height=0.8, velocity=[0, 0, 0], outward=2, lift=0, grain=0.3, life=0.4,
                     second=dict(life=0.6, amount=[[0, 0], [1, 1]], lift=0))
        whole, split = (real([3, 2, 3], {**burst, "patches": patches}) for patches in (0, 1))
        filled = []
        for got in (whole, split):
            z, y, x = np.nonzero(got.value[-1] > 6000)
            far = np.sqrt((x - 11.5) ** 2 + (y + 0.5 - 0.8 / 0.125) ** 2 + (z - 11.5) ** 2)
            filled.append(len(far) / (4 / 3 * np.pi * far.max() ** 3))
        assert got.value.shape[1:] == (24, 16, 24) and filled[1] < 0.8 * filled[0], "some of it is ahead of the rest"
        first, second = (split.value.max(axis=(1, 2, 3)) / 65535, split.second.max(axis=(1, 2, 3)) / 65535)
        assert first[0] > 0.7 and first[-1] < 0.4 and second[0] < 0.2 < second[-1], "the first fades with its life, the second comes with its own"


@pytest.mark.blender
@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_the_recording_is_kept_like_any_other(real):
    field = {**THROWN, "seconds": 0.2}
    name, entry = gas.remember(BOX, field)
    with Image.open(io.BytesIO(gas.png(name))) as im:
        x, y, z = entry["size"]
        assert im.size == (z * x, y * entry["frames"]) and np.asarray(im)[..., 1].max() == 255
    assert gas.flow(name).shape == (entry["frames"], y // 2, z // 2, x // 2, 3) and gas.missing([name]) == []
