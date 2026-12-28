"""Gas that a design describes by numbers: the run behind it, its recording, and that nothing stands in for it when it
cannot be simulated. The run of the real solver needs ASSET_STUDIO_BROWSER and xvfb-run, as Chromium offers its imitation
of a graphics card only with a display."""

import base64
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from places import ROOT
from recordings import recorded

from core_daemon import const
from core_daemon.api import create_app
from core_daemon.store import Problem, Store
from core_daemon.vfx import compile as compiling, gas, native, schema
from core_daemon.vfx.compile import compile_design

FLAME = dict(
    type="simulated", play=[[0, 0], [1, 2]], seconds=0.6, cohesion=0, steady=True, source=dict(type="disc", radius=0.4, inner=0.1, thickness=0.1),
    height=0.1, open=1, patches=0.5, grain=0.1, velocity=[0, 4, 0], outward=0, swell=0, life=0.3, lift=60, drag=0,
    turbulence=dict(strength=20, size=0.2), seed=1)
STEAM = {**FLAME, "steady": False, "play": 1, "seconds": 1, "open": 0.4, "source": dict(type="sphere", radius=0.3, inner=0), "height": 0.4,
         "life": 2, "lift": 3, "swell": 6}
# The same thrown by Blender's solver, which has no air around it.
HELD = {**FLAME, "cohesion": 0.3, "drag": 0, "swell": 0, "turbulence": dict(strength=0, size=0.2)}
SECOND = dict(life=1, amount=[[0, 0], [0.5, 1], [1, 0]], lift=0)
LIT = dict(scattering=dict(color=[[0, "#dfe8ee"]], density=2))


def design(field, *, size=(2, 3, 2), name="gas", **more):
    looks = LIT if field["steady"] is False else dict(
        emission=dict(color=[[0, "#02040c"], [0.5, "#2b6bff"], [1, "#e6f4ff"]], glow=3, density=4))
    row = dict(id="gas", name=name, kind="volume", phase="all", marker=None, start=0, length=60, position=[0, 1.5, 0], size=list(size), field=field,
               detail=0, detailScale=1, drift=[0, 0, 0], **looks)
    return {"version": schema.VERSION, "design": dict(radius=2, color="#2b6bff", seed=1, markers={}, phases=[dict(id="all", frames=60, loop=False, repeats=1, fade=0, travel=[0, 0, 0])]),
            "layers": [{**row, **more}]}


def drawn(graph):
    return next(d for p in compile_design(graph).header["phases"] for d in p["draws"])


@pytest.fixture(autouse=True)
def own_folder(tmp_path):
    kept = list(gas._library)
    gas.attach(SimpleNamespace(root=tmp_path))
    compiling._compile.cache_clear()  # a table made for another number of cells names another recording
    yield tmp_path / "vfx_gas"
    gas._library[:] = kept


@pytest.fixture
def runs(monkeypatch):
    """Stands in for the graphics card: a grey ball in every picture. Collects what was asked for."""
    asked = []

    def simulate(run):
        asked.append(run)
        x, y, z = run["grid"]
        ball = np.zeros((z, y, x), "<u2")
        ball[z // 4:-z // 4, y // 4:-y // 4, x // 4:-x // 4] = 20000
        return recorded(run, [ball * (i % 3 + 1) for i in range(run["physics"]["frames"] + run["physics"]["overlap"])])

    monkeypatch.setattr(gas, "simulate", simulate)
    monkeypatch.setattr(gas, "CELLS", 40_000)
    return asked


def test_pictures_have_the_proportions_of_the_box_and_fit_every_player(subtests):
    for size in [(2, 3, 2), (9, 2.6, 9), (4, 9, 4), (0.5, 0.5, 0.5), (16, 1, 1), (1, 16, 1)]:
        with subtests.test(size=size):
            longest, sides = gas.cells(size)
            assert max(sides) == longest <= gas.LONGEST and np.prod(sides) <= gas.CELLS * 1.35
            x, y, z = (n // 2 for n in sides)
            assert x * z <= 16384 and all(4 <= n <= 256 for n in (x, y, z))
            big = max(range(3), key=lambda i: size[i])
            for i in range(3):
                assert sides[i] == pytest.approx(max(8, longest * size[i] / size[big]), abs=4)


def test_the_run_has_the_numbers_of_the_design():
    run = gas.job([2, 3, 2], FLAME)["physics"]
    assert run["domain"] == [2, 3, 2] and run["source"]["centre"] == [1, 0.1, 1] and run["loop"] and run["warmup"] > 0
    assert (run["source"]["shape"], run["source"]["radius"], run["source"]["inner"], run["source"]["patches"]) == ("disc", 0.4, 0.1, 0.5)
    assert run["frames"] / run["fps"] == pytest.approx(0.6) and run["source"]["end"] == -1
    puff = gas.job([2, 3, 2], STEAM)["physics"]
    assert not puff["loop"] and puff["warmup"] == 0 and puff["overlap"] == 0 and puff["source"]["end"] == pytest.approx(0.4)
    assert (puff["air"]["life"], puff["air"]["lift"], puff["source"]["expansion"]) == (2, 3, 6)


def test_every_number_of_the_gas_gives_another_recording_and_nothing_else_does():
    base = drawn(design(FLAME))
    assert base["gas"].startswith("simulated_") and base["field"] == "recorded"
    changes = [dict(seconds=0.5), dict(height=0.2), dict(patches=0.4), dict(grain=0.2), dict(velocity=[0, 4, 1]), dict(outward=1), dict(swell=1),
               dict(life=0.4), dict(lift=-30), dict(drag=1), dict(seed=2),
               dict(turbulence=dict(strength=21, size=0.2)), dict(turbulence=dict(strength=20, size=0.3)),
               dict(source=dict(type="disc", radius=0.5, inner=0.1, thickness=0.1)), dict(source=dict(type="sphere", radius=0.4, inner=0.1)),
               dict(steady=False), dict(pictures=12),
               *(dict(second={**SECOND, **more}) for more in ({}, dict(life=2), dict(amount=1), dict(lift=1)))]
    names = [drawn(design({**FLAME, **c}, emission=dict(color=[[0, "#ffffff"]], glow=1, density=1), **LIT))["gas"] for c in changes]
    assert len({base["gas"], *names}) == len(changes) + 1
    touched = {k for c in changes for k in c} | {"type", "play", "open", "cohesion"}
    assert touched == {"type", *schema.SIMULATED}, "a new number needs a line above"
    changes = [dict(seconds=0.5), dict(height=0.2), dict(patches=0.4), dict(grain=0.2), dict(velocity=[0, 4, 1]), dict(outward=1), dict(life=0.4),
               dict(lift=-30), dict(seed=2), dict(source=dict(type="disc", radius=0.5, inner=0.1, thickness=0.1)), dict(cohesion=0.4), dict(steady=False)]
    held = [drawn(design({**HELD, **c}, **LIT))["gas"] for c in ({}, *changes, *(dict(second={**SECOND, **m}) for m in ({}, dict(life=2), dict(amount=1))))]
    assert len({base["gas"], *names, *held}) == len(names) + 1 + len(held), "so does every number of matter"
    same = design({**FLAME, "play": 0.5}, name="冰焰", start=10, length=30, position=[4, 2, 0], scale=2)
    assert drawn(same)["gas"] == base["gas"]
    assert drawn(design({**STEAM, "open": 0.5}))["gas"] != drawn(design(STEAM))["gas"]


def test_a_whole_number_names_the_same_gas_however_it_is_written():
    """JSON written by a browser has 1 where Python wrote 1.0: the gas would be simulated a second time."""
    def rewritten(value, kind):
        if isinstance(value, dict):
            return {k: rewritten(v, kind) for k, v in value.items()}
        if isinstance(value, list):
            return [rewritten(v, kind) for v in value]
        return kind(value) if type(value) in (int, float) and value == int(value) else value

    whole = {**FLAME, "seconds": 1, "height": 1, "life": 1, "source": dict(type="disc", radius=1, inner=0, thickness=1)}
    names = {gas.name_of(rewritten(gas.job(size, rewritten(whole, kind)), kind)) for kind, size in ((int, (2, 3, 2)), (float, (2.0, 3.0, 2.0)))}
    assert len(names) == 1
    assert gas.name_of(gas.job((2, 3, 2), {**whole, "height": 1.5})) not in names


def test_a_steady_gas_goes_round_and_another_one_ends():
    from test_vfx_core import rows

    _, moving = rows(compile_design(design(FLAME)), "gas", 28)
    at, last = moving[:60, 0, 12], gas.job([2, 3, 2], FLAME)["physics"]["frames"]
    assert at.max() < last and np.sum(np.diff(at) < 0) == 1, "two rounds have one place where they start again"
    _, held = rows(compile_design(design({**STEAM, "play": [[0, 0], [1, 3]]})), "gas", 28)
    assert np.all(np.diff(held[:60, 0, 12]) >= 0) and held[59, 0, 12] == gas.job([2, 3, 2], STEAM)["physics"]["frames"] - 1


def test_what_cannot_be_simulated_is_named(subtests):
    for change, size, place in [
        (dict(source=dict(type="disc", radius=0.4, inner=0.4, thickness=0.1)), (2, 3, 2), "field.source.inner"),
        (dict(source=dict(type="sphere", radius=1.1, inner=0)), (2, 3, 2), "field.source.radius"),
        (dict(height=3), (2, 3, 2), "field.height"),
        (dict(open=0.5), (2, 3, 2), "field.open"),
        ({}, (40, 2, 40), "size"),
    ]:
        with subtests.test(place):
            found = schema.problems(design({**FLAME, **change}, size=size))
            assert [p.path.split("].", 1)[-1] for p in found] == [place]


def test_one_gas_is_drawn_shining_or_lit_or_both():
    """What a gas looks like is the matter of the layer: the simulation knows neither fire nor smoke."""
    shining, both = design(FLAME), design(FLAME, **LIT)
    lit = design(FLAME, **LIT)
    del lit["layers"][0]["emission"]
    assert not any(schema.problems(g) for g in (shining, both, lit)) and len({drawn(g)["gas"] for g in (shining, both, lit)}) == 1
    del shining["layers"][0]["emission"]
    assert [p.path for p in schema.problems(shining)] == ["layers[0]"], "one of the two is needed"
    for word in ("fire", "smoke", "fuel", "burn", "cooling", "heat"):
        assert schema.problems(design({**FLAME, word: 1})) and schema.problems(design(FLAME, **{word: 1})), f"{word} is no part of the format"


def test_a_recording_is_made_once_and_kept(runs, own_folder):
    name = drawn(design(FLAME))["gas"]
    entry, png = gas.known(name), gas.png(name)
    x, y, z = entry["size"]
    with Image.open(io.BytesIO(png)) as im:
        assert (im.mode, im.size) == ("RGB", (x * z, entry["frames"] * y))
    assert gas.png(drawn(design(FLAME, name="another"))["gas"]) == png and len(runs) == 1
    assert gas.flow(name).shape == (entry["frames"], y // 2, z // 2, x // 2, 3) and len(runs) == 1, "one run gives both"
    assert {p.name for p in own_folder.iterdir()} == {f"{name}.png", f"{name}.flow.png"}


def test_a_loop_closes_and_no_gas_touches_the_sides_or_the_top(runs):
    run = gas.job([2, 3, 2], FLAME)
    x, y, z = run["grid"]
    full = [np.full((z, y, x), 40000 + 700 * i, "<u2") for i in range(run["physics"]["frames"] + run["physics"]["overlap"])]
    atlas = gas.pictures(run, recorded(run, full))
    frames = atlas.reshape(-1, y, z, x, 3)
    assert len(frames) == run["physics"]["frames"] + 1 and np.array_equal(frames[0], frames[-1])
    assert not frames[:, -1, :, :, :2].any(), "a picture starts with the floor"
    assert not frames[:, :, 0, :, :2].any() and not frames[:, :, -1, :, :2].any() and not frames[:, :, :, 0, :2].any() and not frames[:, :, :, -1, :2].any()
    assert frames[:, 0, z // 2, x // 2, 0].min() > 100, "the floor is solid and stays"
    jump = np.abs(np.diff(frames[:, y // 2, z // 2, x // 2, 0].astype(int)))
    assert jump.max() <= 3 * max(1, np.median(jump)) + 25


def test_what_shines_and_what_is_lit_are_two_substances_when_the_fluid_has_both():
    field = {**STEAM, "second": SECOND}
    run = gas.job([2, 3, 2], field)
    told = run["physics"]["second"]
    assert (told["life"], told["lift"], len(told["course"])) == (1, 0, gas.COURSE)
    assert told["course"][0] == told["course"][-1] == 0 and max(told["course"]) > 0.98
    x, y, z = run["grid"]
    below, above = np.zeros((2, z, y, x), "<u2")
    below[:, : y // 4], above[:, y // 2: 3 * y // 4] = 50000, 30000
    got = gas.pictures(run, recorded(run, below, above)).reshape(-1, y, z, x, 3)[0, :, z // 2, x // 2]
    assert got[2, 0] > 190 and got[2, 1] == 0 and got[y * 5 // 8, 0] == 0 and got[y * 5 // 8, 1] > 110
    assert got[y // 2, 2] < got[3 * y // 4 - 1, 2] > 0, "the light is taken by what is lit"
    one = gas.pictures(run, recorded(run, below)).reshape(-1, y, z, x, 3)
    assert (one[..., 0] == one[..., 1]).all(), "a fluid without a second substance shows the first in both"


@pytest.mark.parametrize("more, looks, place", [
    ({}, LIT, None), ({}, {}, "field.second"), ({**HELD, "second": {**SECOND, "lift": 5}}, LIT, "field.second.lift"), (HELD, LIT, None),
    (dict(second={**SECOND, "amount": 1.5}), LIT, "field.second.amount"), (dict(second=dict(life=1, amount=1)), LIT, "field.second"),
])
def test_a_second_substance_needs_a_look_and_numbers_of_its_own(more, looks, place):
    found = schema.problems(design({**FLAME, "second": SECOND, **more}, **looks))
    assert [p.path.split("].", 1)[-1] for p in found] == ([place] if place else [])


def test_the_speeds_of_a_fluid_are_kept_beside_its_pictures(runs, monkeypatch):
    run = gas.job([2, 3, 2], FLAME)
    x, y, z = (n // 2 for n in run["grid"])
    gen = np.random.default_rng(1)
    count = run["physics"]["frames"] + run["physics"]["overlap"]
    way = np.repeat(gen.uniform(-1, 1, (1, z, y, x, 3)) ** 3 * 60, count, 0)
    ball = np.zeros((2 * z, 2 * y, 2 * x), "<u2")
    monkeypatch.setattr(gas, "simulate", lambda run: recorded(run, ball, flow=way))
    name, entry = gas.remember([2, 3, 2], FLAME)
    got = gas.flow(name)
    assert got.shape == (entry["frames"], y, z, x, 3)
    true = way[0].transpose(1, 0, 2, 3)
    assert np.abs(got[3] - true).max() < 0.5 and np.abs(got[3] - true)[np.abs(true) < 1].max() < 0.07, "slow ones are kept more finely"
    assert np.array_equal(got[0], got[-1])
    # In the middle of a voxel its own speed, half way to the next the mean of both.
    middle = (np.array([3, 4, 2]) + 0.5) / (x, y, z)
    between = gas.speed_at(got, np.array([1.0, 2.5]), np.stack([middle, middle + [0.5 / x, 0, 0]]))
    assert np.allclose(between[0], got[1, 4, 2, 3]) and np.allclose(between[1], (got[1, 4, 2, 3] + got[1, 4, 2, 4]) / 2, atol=1e-4)
    assert np.isfinite(gas.speed_at(got, np.array([0.0, entry["frames"] - 1]), np.array([[0.0, 0, 0], [1, 1, 1]]))).all()


def test_a_failure_reaches_the_user_and_leaves_no_recording(monkeypatch, tmp_path, own_folder):
    def no_card(run):
        raise Problem(503, "no card", code="VFX_GAS_NO_CARD")

    monkeypatch.setattr(gas, "simulate", no_card)
    name = drawn(design(FLAME))["gas"]
    client = TestClient(create_app(Store(tmp_path / "data"), "t"), headers={"Authorization": "Bearer t"})
    gas.attach(SimpleNamespace(root=tmp_path))
    assert client.get(f"/production/vfx/gas/{name}").json()["entry"] == gas.known(name)
    reply = client.get(f"/production/vfx/gas/{name}/png")
    assert (reply.status_code, reply.json()["code"]) == (503, "VFX_GAS_NO_CARD")
    assert not own_folder.exists() or not list(own_folder.iterdir())
    assert client.get("/production/vfx/gas/simulated_unheard_of").status_code == 404
    with pytest.raises(Problem):
        native.package({"name": "Blue flame", "color": "#ffffff", "graph": design(FLAME)}, "godot")


def test_a_browser_that_did_not_start_is_tried_again_and_an_answer_is_kept(monkeypatch):
    from core_daemon.installed_browser import BrowserMissing
    from core_daemon.vfx import stage

    answers = [RuntimeError("closed\nlog"), BrowserMissing(), "software only", AssertionError("asked again")]

    class Page:
        def evaluate(self, code, argument):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    monkeypatch.setattr(stage, "computing", lambda work, seconds: work(Page()))
    monkeypatch.setattr(gas, "_card", [])
    name, _ = gas.remember([2, 3, 2], FLAME)
    first, missing, card, kept = (gas.obstacle([name]) for _ in range(4))
    assert first.code == missing.code == "VFX_GAS" and "closed" in str(first) and "log" not in str(first) and "Chromium" in str(missing)
    assert card.code == kept.code == "VFX_GAS_NO_CARD" and "software only" in str(card) and str(card) == str(kept)
    answers[:] = ["", AssertionError("asked again")]
    with gas._running:  # another run is simulating
        assert [gas.obstacle([name], again=True) for _ in range(2)] == [None, None], "a no is looked at again, a yes is not"


@pytest.mark.parametrize("field", [STEAM, {**STEAM, "cohesion": 1, "swell": 0, "turbulence": HELD["turbulence"]}], ids=["loose", "held together"])
@pytest.mark.parametrize("target", native.TARGETS)
def test_engine_packages_carry_the_recording_like_any_other(runs, target, field):
    pack = zipfile.ZipFile(io.BytesIO(native.package({"name": "Steam", "color": "#ffffff", "graph": design(field)}, target)))
    name = drawn(design(field))["gas"]
    with Image.open(io.BytesIO(gas.png(name))) as im:
        size = im.size

    def pictures(raw):
        raw += b"".join(base64.b64decode(data) for data in re.findall(rb'PackedByteArray\("([^"]+)"\)', raw))
        at = raw.find(b"\x89PNG")
        while at >= 0:
            with Image.open(io.BytesIO(raw[at:])) as im:
                yield im.size
            at = raw.find(b"\x89PNG", at + 1)

    assert size in [found for n in pack.namelist() for found in pictures(pack.read(n))]
    assert len(runs) == 1


@pytest.mark.parametrize("field, looks, lit", [(FLAME, {}, False), (STEAM, {}, True), (FLAME, LIT, True)])
def test_a_package_leaves_out_the_shade_that_no_layer_shows(runs, field, looks, lit):
    graph = design(field, **looks)
    name = drawn(graph)["gas"]
    # The same gas once more in a layer that only shines does not take the shade away from the layer that shows it.
    graph["layers"].append({k: v for k, v in graph["layers"][0].items() if k != "scattering"} | dict(id="again", emission=dict(color=[[0, "#ffffff"]], glow=1, density=1)))
    pack = zipfile.ZipFile(io.BytesIO(native.package({"name": "Gas", "color": "#ffffff", "graph": graph}, "unity")))
    raw = pack.read(next(n for n in pack.namelist() if n.endswith(".studioeffect")))
    head = compiling.packed_header(raw)
    row = next(r for r in head["recordings"] if r["name"] == name)
    start = 8 + int.from_bytes(raw[4:8], "little") + row["at"]
    sent, kept = (np.asarray(Image.open(io.BytesIO(png))) for png in (raw[start:start + row["length"]], gas.png(name)))
    sent, far = sent[..., :3], sent[..., 3]
    x, y, z = row["size"]
    assert (far == native.room(sent[..., 0].reshape(-1, y, z, x)).reshape(far.shape)).all(), "how far the gas is stands beside it"
    assert (sent[..., 0] == kept[..., 0]).all() and kept[..., 1].any()
    assert (sent == kept).all() if lit else not sent[..., 1:].any()


@pytest.mark.parametrize("sides", [(9, 24, 14), (30, 8, 8), (16, 16, 40)])
def test_what_a_player_leaps_over_holds_no_gas(sides):
    """The one promise of `room`: from any place, read between voxels as a graphics card does, there is no gas nearer."""
    gen, sides = np.random.default_rng(sum(sides)), np.array(sides)
    gas_in = np.zeros((3, *sides), "u1")
    for f in range(3):
        for at in gen.integers(0, sides, (f + 1, 3)):
            gas_in[(f, *at)] = 9
    far = native.room(gas_in).astype(float) / 255

    def read(field, at):
        cell = np.clip(at * sides - 0.5, 0, sides - 1)
        low = np.minimum(cell.astype(int), sides - 2)
        part, out = cell - low, 0.0
        for corner in np.ndindex(2, 2, 2):
            out = out + field[tuple((low + corner).T)] * np.prod(np.where(corner, part, 1 - part), axis=1)
        return out

    for f in range(3):
        at = gen.random((60_000, 3))
        leap = read(far[f], at)
        way = gen.normal(size=at.shape)
        there = at + way / np.linalg.norm(way, axis=1)[:, None] * (leap * gen.random(len(at)))[:, None]
        inside = ((there >= 0) & (there <= 1)).all(1) & (leap > 0)
        assert inside.mean() > 0.2 and not read(gas_in[f], there[inside]).any()
    assert (native.room(np.zeros((1, *sides), "u1")) > 0).all()


def test_the_recordings_used_longest_ago_make_room(runs, own_folder, monkeypatch):
    names = [drawn(design({**FLAME, "seed": n}))["gas"] for n in range(4)]
    sizes = []
    for i, name in enumerate(names[:3]):
        gas.png(name)
        files = [own_folder / f"{name}{end}" for end in (gas.PNG, gas.FLOW)]
        sizes.append(sum(path.stat().st_size for path in files))
        for path in files:
            os.utime(path, (1000 + i, 1000 + i))
    gas.png(names[0])
    monkeypatch.setitem(const.ENTRIES["disk.gas"], "value", sum(sizes) * 1.05 / 2**30)
    gas.png(names[3])
    kept = {p.name for p in own_folder.iterdir()}
    assert {names[0] + gas.PNG, names[2] + gas.PNG, names[3] + gas.PNG, names[3] + gas.FLOW} <= kept and names[1] + gas.PNG not in kept


REAL = """
import json, sys, numpy as np
from core_daemon.vfx import gas, stage
gas.CELLS, gas.PICTURES, gas.EMULATED = 14000, (8, 8), True
stage.COMPUTE = dict(headless=False, args=["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"])
run = gas.job(*json.load(sys.stdin))
np.savez(sys.argv[1], **{key: part for key, part in gas.simulate(run)._asdict().items() if part is not None})
"""


def test_the_header_of_a_packed_effect_names_its_gas():
    compiled = compile_design(design(FLAME))
    head = compiling.packed_header(compiled.pack())
    assert set(head.pop("pictures")) == set(compiled.images) and head == {k: v for k, v in compiled.header.items() if k != "pictures"}
    assert head["gases"] == [gas.remember((2, 3, 2), FLAME)[0]]


def test_a_stage_makes_the_missing_gas_before_it_opens_and_a_failure_stops_it(monkeypatch, own_folder):
    from core_daemon.vfx import stage

    class Opened(Exception):
        pass

    def script(page):
        raise Opened

    monkeypatch.setattr(gas, "CELLS", 40_000)
    monkeypatch.setattr(stage.headless, "script", script)
    effect = stage.Effect(compile_design(design(FLAME)).pack())
    monkeypatch.setattr(gas, "simulate", lambda run: (_ for _ in ()).throw(Problem(503, "no card", code="VFX_GAS_NO_CARD")))
    with pytest.raises(Problem, match="no card"), stage.stage(effects=[effect], eye=(0, 1, 5), target=(0, 1, 0)):
        pass
    name = gas.remember((2, 3, 2), FLAME)[0]
    own_folder.mkdir(exist_ok=True)
    (own_folder / f"{name}.png").write_bytes(b"there")
    with pytest.raises(Opened), stage.stage(effects=[effect], eye=(0, 1, 5), target=(0, 1, 0)):
        pass


def test_a_stage_shows_the_gas_where_the_simulation_put_it(runs, monkeypatch, page_browser):
    from core_daemon.vfx import stage

    monkeypatch.setattr(gas, "CELLS", 600_000)
    with stage.stage(effects=[stage.Effect(compile_design(design(FLAME)).pack())], eye=(0, 1.5, 7), target=(0, 1.5, 0)) as shot:
        see = lambda only: np.asarray(Image.open(io.BytesIO(shot(20, 320, 320, only=only))).convert("L"), float)
        change = see("gas") - see("none")
        work = np.asarray(Image.open(io.BytesIO(shot(20, 320, 320, counting=True))).convert("L"), float)
    assert len(runs) == 1
    middle, rim = change[140:180, 140:180], np.concatenate([change[:, :60].ravel(), change[:, -60:].ravel()])
    assert middle.mean() > 40 and np.abs(rim).max() < 3
    assert work[150:170, 150:170].mean() > 2 * work[70:85, 150:170].mean() > 0 == work[:40].max(), "empty space is leapt over, and nothing else is counted"


def test_a_stage_shows_shining_gas_in_the_colour_it_has_at_that_time(runs, monkeypatch, page_browser):
    """White gas that dims is grey. With a tint it ends in another colour, and until then it is as white."""
    from core_daemon.vfx import stage

    monkeypatch.setattr(gas, "CELLS", 600_000)
    white = {"color": [[0, "#ffffff"], [1, "#ffffff"]], "glow": [[0, 3], [1, 0.6]], "density": 8}
    seen = []
    for tint in ({}, {"tint": [[0, "#ffffff"], [0.3, "#ffffff"], [0.8, "#ff0000"], [1, "#ff0000"]]}):
        g = design(FLAME, emission={**white, **tint})
        total = compile_design(g).header["total"]
        with stage.stage(effects=[stage.Effect(compile_design(g).pack())], eye=(0, 1.5, 7), target=(0, 1.5, 0)) as shot:
            see = lambda frame, only: np.asarray(Image.open(io.BytesIO(shot(frame, 320, 320, only=only))).convert("RGB"), float)
            seen.append([(see(frame, "gas") - see(frame, "none"))[140:180, 140:180].mean((0, 1)) for frame in (round(total * 0.2), round(total * 0.85))])
    (early, late), (early_tinted, late_tinted) = seen
    assert np.allclose(early, early_tinted, atol=1.5) and early.min() > 40
    assert late.min() > 0.8 * late.max() > 10, "without one it is grey"
    assert late_tinted[0] > 10 and late_tinted[1:].max() < 0.2 * late_tinted[0]


def carried(one, way, following):
    """How far a picture [z, y, x] is from the following one when every voxel has gone `way`: x, y and z in voxels, for each two of them."""
    places = np.stack(np.meshgrid(*map(np.arange, one.shape), indexing="ij"), -1) - way.repeat(2, 0).repeat(2, 1).repeat(2, 2)[..., ::-1]
    low = np.clip(np.floor(places).astype(int), 0, np.array(one.shape) - 2)
    part = np.clip(places - low, 0, 1)
    there = sum(np.prod(np.where(corner, part, 1 - part), -1) * one[tuple(np.moveaxis(low + corner, -1, 0))] for corner in np.ndindex(2, 2, 2))
    return np.sqrt(np.mean((there - following) ** 2))


@pytest.mark.skipif(not (os.environ.get("ASSET_STUDIO_BROWSER") and shutil.which("xvfb-run")), reason="needs ASSET_STUDIO_BROWSER and xvfb-run")
def test_the_solver_in_the_page_answers_with_rising_gas(tmp_path):
    field = {**copy.deepcopy(STEAM), "seconds": 0.2, "life": 0.5, "lift": 60, "velocity": [0, 5, 0], "second": dict(life=1, amount=[[0, 0], [0.15, 1], [1, 1]], lift=0)}
    done = subprocess.run(["xvfb-run", "-a", sys.executable, "-c", REAL, str(tmp_path / "gas.npz")], input=json.dumps([[2, 2, 2], field]),
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    got = {key: part.astype(float) for key, part in np.load(tmp_path / "gas.npz").items()}
    pictures = got["value"]
    assert pictures.shape == (8, 12, 12, 12)
    gas_in = pictures.sum(axis=(1, 3))
    height = (gas_in * np.arange(12)).sum(1) / gas_in.sum(1)
    assert gas_in[-1].sum() > 0 and height[-1] > height[0] + 0.5, "y grows upwards and gas with lift rises"
    assert pictures.max() <= 65535 and pictures[:3].max() > 40000, "fresh gas is worth 1 and never more"
    # The source closes after 0.08 of 0.2 seconds: from then on every picture is worth less than the one before.
    worth = pictures.sum(axis=(1, 2, 3))
    assert (np.diff(worth[5:]) < 0).all()
    # The other substance is not there at the source, appears on the way and stays when the first is used up.
    other = got["second"]
    assert other.shape == pictures.shape and other.max() <= 65535
    assert other[0].sum() < 0.2 * pictures[0].sum() and other[-1].sum() > 1.5 * pictures[-1].sum(), "each has its own course"
    # The recorded speeds carry a picture into the next one: better than none, than twice as fast ones, and than those of two directions swapped.
    way = got["flow"]
    assert way.shape == (8, 6, 6, 6, 3)
    pairs = [(k, k + 1) for k in range(4, 7)]  # the source is closed
    steps = way * 6 * 0.025  # voxels from one picture to the next
    right, still, twice, swapped = (np.mean([carried(other[a], step[a], other[b]) for a, b in pairs]) for step in (steps, 0 * steps, 2 * steps, steps[..., [0, 2, 1]]))
    assert right < 0.85 * still and right < 0.85 * swapped and right < 0.95 * twice, (right, still, twice, swapped)  # half a voxel a picture: small, but clear
