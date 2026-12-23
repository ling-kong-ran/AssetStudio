"""The effect format and its compiler: what is accepted, and that the tables say what the design says."""

import copy
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon.vfx import curves, schema
from core_daemon.vfx.compile import compile_design
from core_daemon.vfx.schema import SpecError

DESIGNS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(__file__).parents[1] / "fixtures/vfx").glob("*.json"))}


def graph(name):
    return copy.deepcopy(DESIGNS[name]["graph"])


def layer(g, ident):
    return next(x for x in g["layers"] if x["id"] == ident)


def rows(compiled, ident, size=12, phase=None):
    for p in compiled.header["phases"]:
        for d in p["draws"]:
            if d["layer"] == ident and phase in (None, p["id"]):
                a = np.frombuffer(compiled.data, "<f4", d["frames"] * d["count"] * size, d["rows"] * 16)
                return d, a.reshape(d["frames"], d["count"], size)
    raise AssertionError(ident)


@pytest.mark.parametrize("name", DESIGNS)
def test_every_family_compiles_the_same_way_twice(name):
    g = graph(name)
    first = compile_design(g)
    assert first.pack() == compile_design(copy.deepcopy(g)).pack()
    raw = first.pack()
    assert raw[:4] == b"AVX2"
    size = struct.unpack("<I", raw[4:8])[0]
    head = json.loads(raw[8 : 8 + size])
    assert np.isfinite(np.frombuffer(first.data, "<f4")[: 1000]).all()
    for at, length in head["pictures"].values():
        assert raw[8 + size + at : 8 + size + at + 4] == b"\x89PNG" and length > 60


@pytest.mark.parametrize(
    "path,value,says",
    [
        (("layers", 0, "kind"), "fire", "kind"),
        (("layers", 0, "phase"), "flight", "flight"),
        (("layers", 0, "colour"), "#ffffff", "colour"),
        (("layers", 0, "start"), 900, "start"),
        (("design", "phases", 0, "loop"), "yes", "loop"),
        (("design", "seed"), 1.5, "seed"),
    ],
)
def test_values_outside_the_contract_name_their_place(path, value, says):
    g = graph("melee_slash")
    at = g
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = value
    with pytest.raises(schema.SpecError) as error:
        schema.validate(g)
    assert says in str(error.value)


def test_a_missing_field_is_an_error_and_not_a_default():
    for key in ("path", "width", "facing", "look"):
        g = graph("melee_slash")
        del layer(g, "edge")[key]
        with pytest.raises(schema.SpecError, match=key):
            schema.validate(g)
    g = graph("melee_slash")
    del layer(g, "edge")["look"]["glow"]
    with pytest.raises(schema.SpecError, match="glow"):
        schema.validate(g)


@pytest.mark.parametrize("name, ident, key", [
    ("area_burst", "shards", "roughness"), ("area_burst", "shards", "metallic"), ("travelling_shot", "dent", "edge"),
])
def test_what_only_shows_in_some_looks_has_to_be_said_there(name, ident, key):
    g = graph(name)
    layer(g, ident)["look"][key] = None
    with pytest.raises(schema.SpecError, match=key):
        schema.validate(g)
    # The same field may stay out where nothing would show it.
    g = graph("shield")
    assert not {"roughness", "metallic", "edge"} & {k for k, v in layer(g, "dome")["look"].items() if v is not None}
    schema.validate(g)


def test_names_and_wording_do_not_change_the_picture():
    g = graph("projectile_impact")
    before = compile_design(g)
    for i, x in enumerate(g["layers"]):
        x["name"] = f"雪花 without fire {i}"
    assert compile_design(g).data == before.data


def test_gravity_and_ground_contact():
    g = graph("projectile_impact")
    d, table = rows(compile_design(g), "rocks")
    alive = table[..., 3] >= 0
    assert table[..., 1][alive].min() > 0, "stones never sink into the ground"
    layer(g, "rocks")["gravity"] = 0
    layer(g, "rocks")["collide"] = None
    d2, free = rows(compile_design(g), "rocks")
    assert free[..., 1][free[..., 3] >= 0].max() > table[..., 1][alive].max() * 1.5


def test_a_loop_joins_and_its_particles_live_across_the_seam():
    g = graph("lasting_aura")
    d, table = rows(compile_design(g), "motes")
    step = np.linalg.norm(np.diff(table[..., :3], axis=0), axis=-1)
    same = (table[1:, :, 3] > table[:-1, :, 3]) & (table[:-1, :, 3] >= 0)
    seam = np.linalg.norm(table[0, :, :3] - table[-1, :, :3], axis=-1)
    across = (table[0, :, 3] > table[-1, :, 3]) & (table[-1, :, 3] >= 0)
    assert across.sum() > 5
    assert seam[across].max() <= step[same].max() * 1.05


def test_particles_may_outlive_a_phase_that_plays_once():
    g = graph("projectile_impact")
    head = compile_design(g).header
    cast = head["phases"][0]
    d = next(x for x in cast["draws"] if x["layer"] == "rise_embers")
    assert cast["tail"] >= d["first"] + d["frames"] - 1 - cast["frames"] > 0
    assert head["total"] == sum(p["frames"] * p["repeats"] for p in head["phases"]) + head["phases"][-1]["tail"]


def test_events_release_particles_where_and_when_they_happen():
    g = graph("projectile_impact")
    child = copy.deepcopy(layer(g, "grit"))
    child.update(id="chips", name="chips", count=3, start=0, source={"layer": "rocks", "on": "land"}, length=4)
    child["area"] = {"type": "point"}
    child["position"] = [0, 0, 0]
    g["layers"].append(child)
    compiled = compile_design(g)
    parent, stones = rows(compiled, "rocks")
    d, chips = rows(compiled, "chips")
    born = np.argwhere((chips[1:, :, 3] >= 0) & (chips[:-1, :, 3] < 0))
    assert len(born) > 30
    heights = [chips[f + 1, i, 1] for f, i in born]
    assert max(heights) < 1.0, "they start on the ground, not where the stones were thrown"
    without = graph("projectile_impact")
    child = copy.deepcopy(child)
    child["source"]["layer"] = "cracks"
    without["layers"].append(child)
    with pytest.raises(schema.SpecError, match="source"):
        compile_design(without)


def test_hiding_a_layer_leaves_the_others_alone_and_order_does_not_rebind():
    g = graph("projectile_impact")
    _, before = rows(compile_design(g), "sparks")
    layer(g, "rocks")["visible"] = False
    g["layers"].reverse()
    compiled = compile_design(g)
    _, after = rows(compiled, "sparks")
    assert np.array_equal(before, after)
    assert "rocks" not in {d["layer"] for p in compiled.header["phases"] for d in p["draws"]}


def test_smoke_takes_its_light_from_the_lights_of_the_design():
    g = graph("area_burst")
    _, lit = rows(compile_design(g), "mist", 28)
    layer(g, "light")["color"] = [[0, "#ff2000"], [1, "#ff2000"]]
    _, red = rows(compile_design(g), "mist", 28)
    f = 5
    assert lit[f, 0, 26] > lit[f, 0, 24] and red[f, 0, 24] > 5 * red[f, 0, 26]
    layer(g, "light")["visible"] = False
    _, dark = rows(compile_design(g), "mist", 28)
    assert not dark[..., 24:27].any()


def test_recolouring_turns_every_colour_with_the_key_colour():
    g = graph("melee_slash")
    blue = compile_design(g, color="#4aa8ff")
    red = compile_design(g, color="#ff4a4a")
    d, a = rows(blue, "light", 8)
    _, b = rows(red, "light", 8)
    f = d["frames"] // 3
    assert a[f, 0, 6] > a[f, 0, 4] and b[f, 0, 4] > b[f, 0, 6]


def test_layers_that_share_a_path_share_its_course():
    g = graph("lightning")
    compiled = compile_design(g)
    draws = {d["layer"]: d for p in compiled.header["phases"] for d in p["draws"]}

    def line(d):
        n = d["sets"] * d["strips"] * d["points"] * 8
        return np.frombuffer(compiled.data, "<f4", n, d["lines"] * 16).reshape(d["sets"], d["strips"], d["points"], 8)[:, 0, :, :3]

    assert np.array_equal(line(draws["main"]), line(draws["aura"]))
    assert not np.array_equal(line(draws["main"])[0], line(draws["main"])[1]), "the bolt strikes anew"


def test_a_loop_must_hold_its_layers_and_lives():
    g = graph("lasting_aura")
    layer(g, "sigil")["start"] = 5
    with pytest.raises(schema.SpecError, match="sigil"):
        compile_design(g)
    g = graph("lasting_aura")
    layer(g, "motes")["life"] = [1, 9]
    with pytest.raises(schema.SpecError, match="life"):
        compile_design(g)


def lines(compiled, ident):
    """Header and points of a layer's line table: [frame, strip, point, value]."""
    for p in compiled.header["phases"]:
        for d in p["draws"]:
            if d["layer"] == ident and d["type"] == "strips":
                size = d["texels"] * 4
                a = np.frombuffer(compiled.data, "<f4", d["sets"] * d["strips"] * d["points"] * size, d["lines"] * 16)
                return d, a.reshape(d["sets"], d["strips"], d["points"], size)
    raise AssertionError(ident)


def wake(phase, length, position, facing="camera", seconds=0.5):
    look = dict(blend="add", color=[[0, "#ffffff"], [1, "#ffffff"]], colorBy="life", glow=1, opacity=1, mask=dict(type="full"))
    return dict(id="way", name="way", kind="ribbon", phase=phase, marker=None, start=0, length=length, position=position,
                path=dict(type="wake", seconds=seconds), width=[[0, 0], [1, 1]], facing=facing, look=look)


def test_what_stands_keeps_its_underside_where_it_is():
    """However it is scaled or turned. A layer that does not stand keeps its centre there."""
    g = graph("area_burst")
    solid = next(x for x in g["layers"] if x["kind"] == "mesh")
    solid = {k: v for k, v in solid.items() if k not in ("repeat", "follow")}
    gas = {**{k: solid[k] for k in ("id", "name", "phase", "marker", "start", "length")}, "kind": "volume", "size": [2, 5, 3], "detail": 0, "detailScale": 1,
           "drift": [0, 0, 0], "field": {"type": "column", "top": 1}, "fire": {"color": [[0, "#ffffff"]], "glow": 1, "density": 1, "heat": 1}}
    at = dict(position=[1, 0.5, -2], scale=[[0, 0.1], [1, 3]], rotation=[[0, [0, 0, 0]], [1, [40, 70, 20]]])
    for body, size in ((solid, 12), (gas, 28)):
        for stands in (True, False):
            compiled = compile_design({**g, "layers": [{**body, **at, "stands": stands}]})
            draw, table = rows(compiled, body["id"], size)
            table = table[table[..., 3] >= 0]
            foot = 0.5 * table[:, 9]
            if body is solid:
                shape = compiled.header["geometries"][draw["geometry"]]
                points = np.frombuffer(compiled.data, "<f4", shape["vertices"] * 3, shape["positions"] * 4).reshape(-1, 3)
                foot = -points[:, 1].min() * table[:, 9]
            assert foot.max() > 5 * foot.min() > 0
            below = curves.rotate(table[:, 4:8], np.stack([0 * foot, -foot, 0 * foot], 1))
            assert np.allclose(table[:, :3] + (below if stands else 0), at["position"], atol=1e-3)


def test_a_wake_ends_where_the_layer_is_and_remembers_when_it_was_elsewhere():
    g = graph("melee_slash")
    length = g["design"]["phases"][0]["frames"]
    g["layers"] = [wake("hit", length, [[0, [0, 0, 0]], [1, [length / 10, 0, 0]]])]
    compiled = compile_design(g)
    d, a = lines(compiled, "way")
    # A tenth of a metre per frame, half a second is fifteen frames; before it appeared there is no way.
    assert np.allclose(a[20, 0, -1, :3], [2, 0, 0], atol=1e-5) and np.allclose(a[20, 0, 0, :3], [0.5, 0, 0], atol=1e-5)
    assert np.isclose(a[20, 0, 0, 7], 0.5) and a[20, 0, -1, 7] == 0
    assert np.allclose(a[5, 0, 0, :3], 0) and np.isclose(a[5, 0, 0, 7], 5 / 30)
    assert a[20, 0, 0, 3] == 0 and a[20, 0, -1, 3] == 1
    assert not d["attached"] and d["body"] and compiled.header["memory"] == pytest.approx(0.5)


def test_a_flat_wake_keeps_its_width_along_the_layer():
    g = graph("melee_slash")
    length = g["design"]["phases"][0]["frames"]
    g["layers"] = [dict(wake("hit", length, [0, 1, 0], "flat"), rotation=[[0, [0, 0, 0]], [1, [0, 90, 0]]])]
    d, a = lines(compile_design(g), "way")
    assert d["texels"] == 3
    assert np.allclose(np.linalg.norm(a[..., 8:11], axis=-1), 1, atol=1e-5)
    assert np.allclose(a[0, 0, -1, 8:11], [1, 0, 0], atol=1e-5) and np.allclose(a[length, 0, -1, 8:11], [0, 0, -1], atol=1e-5)


def test_a_wake_in_a_loop_closes():
    g = graph("lasting_aura")
    length = g["design"]["phases"][0]["frames"]
    round_ = [[0, [1, 0, 0]], [0.25, [0, 0, 1]], [0.5, [-1, 0, 0]], [0.75, [0, 0, -1]], [1, [1, 0, 0]]]
    g["layers"] = [wake("hold", length, round_)]
    _, a = lines(compile_design(g), "way")
    # The first frame continues the last one: the way behind it is already there.
    assert np.allclose(a[:, 0, 0, 7], 0.5)
    step = np.linalg.norm(np.diff(a[0, 0, :, :3], axis=0), axis=1)
    assert step.max() < 0.1 and np.linalg.norm(a[0, 0, 0, :3] - a[-1, 0, 0, :3]) < 0.1


def test_trails_know_which_place_of_the_effect_they_belong_to():
    g = graph("travelling_shot")
    _, left = lines(compile_design(g), "wake")
    alive = left[..., 5] >= 0
    assert np.allclose((left[..., 5] * left[..., 6])[alive], left[..., 7][alive], atol=1e-5)
    layer(g, "wake")["attached"] = True
    _, along = lines(compile_design(g), "wake")
    alive = along[..., 5] >= 0
    # The newest point is where the effect is now, the oldest at most the trail's length ago.
    assert not along[:, :, 0, 7][alive[:, :, 0]].any()
    assert 0 < along[..., 7][alive].max() <= layer(g, "wake")["trail"]["length"] + 1e-5


def test_the_main_colour_is_part_of_the_design():
    g = graph("shield")
    del g["design"]["color"]
    with pytest.raises(SpecError, match="color"):
        compile_design(g)


def test_a_faint_rim_stays_smooth_under_a_strong_glow():
    from core_daemon.vfx import images

    root = Path(__file__).parents[2]
    mask = {"type": "disc", "inner": 0, "softness": 1}
    with Image.open(io.BytesIO(images.mask_png(mask, 1, {}))) as im:
        rgba = np.asarray(im, float) / 255
    drawn = np.maximum(rgba[..., 0], rgba[..., 3] / images.FAINT)  # as both players read it
    exact = images._pattern(mask, None)[0]
    assert np.abs(drawn - exact).max() <= 1 / 255
    faint = exact < 0.05
    assert faint.any() and np.abs(drawn - exact)[faint].max() * 60 < 0.02, "no visible step at the brightest glow"
    for player in ("src/vfx/shaders.ts", "bridges/vfx/godot/effect_surface.gdshaderinc"):
        assert "max(m.r, m.a / 16." in (root / player).read_text(encoding="utf-8") and images.FAINT == 16
