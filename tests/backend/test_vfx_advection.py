"""Exercise the actual generator, three engine payloads and GLB animation."""

import io
import itertools
import json
import math
import zipfile
from copy import deepcopy

import pytest

from core_daemon import vfx_export, vfx_native
from core_daemon import vfx_advection as sim
from core_daemon import vfx_design as design
from core_daemon.vfx_raster import review


def source(settings, count=24, loop=True):
    return design.assemble(
        {
            "version": 1,
            "seed": 131,
            "surface": "flow",
            "frames": 36,
            "radius": 3,
            "loop": loop,
            "event": 12,
        },
        [design.part("comet", "scatter", "advect", count, 0.14, emitter=settings)],
    )


def sample(g):
    return next(design.sample(g, [1, 0.36, 0.12]))


@pytest.mark.parametrize("cap", [0, 1, 4, 16])
def test_only_authored_bounce_count_is_used(cap):
    settings = {"mode": "burst", "bounce": .8, "maxBounces": cap}
    graph = source(settings, loop=False)
    assert graph["layers"][0]["emitter"] == settings
    assert graph["design"]["loop"] is False


@pytest.mark.parametrize(
    "invalid",
    [
        {"path": []},
        {"path": [[0, 0]]},
        {"path": [[0, 0, 0]] * 9},
        {"velocity": [0, 0, math.nan]},
        {"acceleration": [0, 0, False]},
        {"turbulence": math.inf},
        {"mode": "unknown"},
        {"life": 0},
        {"contain": "yes"},
        {"maxBounces": True},
        {"maxBounces": -1},
        {"maxBounces": 0.5},
        {"maxBounces": 17},
        {"drag": -1},
        {"python": "x"},
    ],
)
def test_bounded_source(invalid):
    with pytest.raises(ValueError):
        source(invalid)


def test_ballistic_drag_rotation_and_floor_response():
    field = dict(sim.DEFAULTS, drag=0, turbulence=0, acceleration=[0, -4, 0])
    position, velocity = (0, 1, 0), (1, 0, 0)
    assert sim.integrate(position, velocity, field, 0.5, 17) == pytest.approx(
        (0.5, 0.5, 0, 1, -2, 0)
    )
    lost = sim.integrate(position, velocity, dict(field, drag=2), 0.5, 17)
    assert lost[3] == pytest.approx(math.exp(-1))
    twist = sim.integrate(position, velocity, dict(field, swirl=math.pi), 0.5, 17)
    assert twist[3] == pytest.approx(0, abs=1e-6)
    assert twist[5] == pytest.approx(1)
    bounced = sim.integrate(position, velocity, dict(field, bounce=0.75), 0.85, 17)
    settled = sim.integrate(position, velocity, field, 0.85, 17)
    assert bounced[1] > 0 and bounced[4] > 0 and settled[1] == 0


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_impacts_are_time_resolved_and_rest_does_not_chatter(cap):
    field = dict(
        sim.DEFAULTS,
        drag=0,
        turbulence=0,
        acceleration=[0, -8, 0],
        maxBounces=cap,
        bounce=0.5,
    )

    def at(t):
        return sim.integrate((0, 1, 0), (4, 0, 0), field, t, 11)

    # Analytic free fall from y=1. The initial drop takes .5s and the
    # rebound flights take .5 and .25s respectively.
    for t in (0.5, 1, 1.25):
        assert at(t)[1] == pytest.approx(0, abs=1e-10)
    assert at(0.75)[1] == pytest.approx(0.25 if cap else 0, abs=1e-9)
    assert at(1.125)[1] == pytest.approx(0.0625 if cap == 2 else 0, abs=1e-9)
    times = [i / 240 for i in range(600)]
    velocities = [at(t)[4] for t in times]
    assert sum(a < 0 < b for a, b in itertools.pairwise(velocities)) == cap
    assert all(at(t)[1] == 0 and at(t)[4] == 0 for t in times if t >= 1.26)


def test_containment_preserves_contact_and_lateral_expansion_independently():
    params = {
        "path": [[0.18, 1, 0]],
        "velocity": [4, 0, 1],
        "acceleration": [0, -8, 0],
        "turbulence": 0,
        "drag": 0,
        "radius": 0,
        "spread": 0,
        "life": 2,
        "bounce": 0.5,
        "maxBounces": 1,
    }
    g = source(params, count=1)
    g["design"]["seed"] = 0
    layer = g["layers"][0]

    def at(t, contain):
        layer["emitter"]["contain"] = contain
        return sim.pose(layer, g["design"], 0, 1, t / 2, t / 2, 0, 0.12, 0.015, 0)

    for t in (0.45, 0.499, 0.5, 0.501, 0.6, 0.75, 1, 1.2, 1.5):
        original, bounded = at(t, False), at(t, True)
        assert math.hypot(*bounded[0:3:2]) <= 1.000001
        assert bounded[1] == pytest.approx(original[1], abs=1e-10)
    assert at(0.5, True)[1] == pytest.approx(0.015)
    assert at(0.75, True)[1] == pytest.approx(0.265)
    assert at(1.2, True)[1] == pytest.approx(0.015)
    # Height compression affects only the upward excursion; a high arc must
    # still touch the same plane on the way down.
    layer["emitter"]["velocity"] = [0.2, 4, 0]
    assert at(0.5, True)[1] < 1.8 < at(0.5, False)[1]
    assert at(0.5, True)[0] == pytest.approx(at(0.5, False)[0])
    hit = (4 + math.sqrt(32)) / 8
    assert at(hit, True)[1] == pytest.approx(0.015, abs=1e-10)


def test_fractional_seek_uses_the_same_step_history():
    field = dict(
        sim.DEFAULTS, acceleration=[0, -5.9, 0], bounce=0.63, swirl=3.7, turbulence=1.4
    )

    def at(t):
        return sim.integrate((0.2, 1, 0), (1.7, 0, 0.1), field, t, 23)

    for step in range(1, 60):
        t = step / 30
        assert at(t - 1e-8)[:3] == pytest.approx(at(t + 1e-8)[:3], abs=2e-7)


def test_curve_head_and_tail_follow_authored_path_without_unwanted_lift():
    path = [[-0.8, 0.12, 0], [0, 0.65, 0.47], [0.86, 0.28, -0.5]]
    g = source({"mode": "trail", "path": path, "lag": 0.5}, count=5, loop=False)
    track = sample(g)
    head, _, middle, *_ = track["frames"][18]
    assert head[:3] == pytest.approx((0, 0.665, 0.47))
    prev = sim.guide(path, 0.25, False)
    assert middle[:3] == pytest.approx((prev[0], prev[1] + 0.015, prev[2]))
    assert head[-1] < 0.5
    assert track["azimuth"][18 * 5] == pytest.approx(math.atan2(0.5, 1.66), abs=0.005)
    assert track["frames"][0][0][-1] == 0


def test_no_cross_frame_state_and_event_phase_follows_actual_speed_curve():
    g = source({"mode": "burst", "bounce": 0.65, "swirl": 2.3}, loop=False)
    node = g["layers"][0]["nodes"][0]
    node["keys"] = {
        "speed": [{"frame": 0, "value": 0.3}, {"frame": 14, "value": 1.4}],
        "count": [{"frame": 0, "value": 8}, {"frame": 22, "value": 24}],
    }
    first = sample(g)
    assert all(not p[4] for row in first["frames"][:13] for p in row)
    assert any(p[4] > 0 for p in first["frames"][14])
    saved = deepcopy(g)
    g["design"]["seed"] += 1
    assert sample(g)["frames"] != first["frames"]
    assert sample(saved) == first
    assert len(first["azimuth"]) == (36 + 1) * 24
    assert abs(first["azimuth"][16 * 24]) > 0.01


def test_compiler_does_not_silently_compress_an_authored_emitter():
    path = [[-0.82, 0.15, -0.1], [0, 0.55, 0.37], [0.84, 0.66, -0.12]]
    wide = {
        "mode": "trail",
        "path": path,
        "velocity": [0, 2, 5],
        "life": 2,
        "lag": 0.65,
    }
    manual = source(wide, loop=False)
    old = deepcopy(manual)
    assert review(manual)["components"][0]["extent"]["radius"] > 3
    assert manual == old
    layer = manual["layers"][0]
    assert layer["emitter"] == wide
    assert "fit" not in layer["emitter"]
    assert layer["emitter"]["path"] == path


def test_generative_controls_roundtrip_to_all_native_tracks_and_glb(tmp_path):
    emitter = dict(acceleration=[1, -2, 0], velocity=[.25, 1.8, .1], turbulence=3, bounce=.6)
    g = design.assemble(source(emitter)["design"], [
        design.part("glow"), design.part("comet", "scatter", "advect", 24, .14, emitter=emitter),
    ])
    item = dict(name="track", kind="sparks", category="战斗特效", color="#00bbff", graph=g)
    layer = next(part for part in g["layers"] if part["motion"] == "advect")
    settings = layer["emitter"]
    assert (
        settings["acceleration"][0] > 0
        and settings["turbulence"] > 2
        and settings["bounce"] > 0.4
    )
    previous = deepcopy(g)
    changed = deepcopy(g)
    changed["layers"][1]["emitter"]["acceleration"][0] = -1
    assert design.validate(changed)["layers"][1]["emitter"]["acceleration"][0] < 0
    assert g == previous
    native = vfx_native.scene(item)
    ref = native["layers"][1]
    assert ref["samples"][: ref["count"] * 6] == ref["samples"][-ref["count"] * 6 :]
    assert len(ref["azimuth"]) == ref["count"] * (native["frames"] + 1)
    assert len(set(ref["azimuth"][:: ref["count"]])) > 5
    for engine in ("godot", "unity", "unreal"):
        with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, engine))) as z:

            def get(name):
                return z.read(next(f for f in z.namelist() if f.endswith("/" + name)))

            payload = (
                get("effect.gd").decode().split("const CLIP = ")[1].splitlines()[0]
                if engine == "godot"
                else get("motion.json")
            )
            simulation = json.loads(payload)["layers"][1]
            for k in ("azimuth", "samples", "count", "alpha", "motion"):
                assert simulation[k] == ref[k]
            assert json.loads(get("source.json"))["graph"] == previous
    glb = vfx_export.compile_vfx([item], tmp_path / "fx.glb").read_bytes()
    doc = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
    index = doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"]
    assert doc["accessors"][index]["count"] == 18 * ref["count"]
    assert doc["scenes"][0]["extras"]["assetStudioVfx"]["items"][0]["graph"] == previous
