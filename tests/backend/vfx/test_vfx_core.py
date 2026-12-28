"""The effect format and its compiler: what is accepted, and that the tables say what the design says."""

import copy
import io
import json
import struct

import numpy as np
import pytest
from PIL import Image
from places import ROOT, TESTS

from core_daemon.i18n import use_locale
from core_daemon.vfx import geometry, images, schema
from core_daemon.vfx.compile import compile_design
from core_daemon.vfx.schema import SpecError

DESIGNS = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((TESTS / "fixtures/vfx").glob("*.json"))}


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


def test_values_outside_the_contract_name_their_place(subtests):
    for path, value, says in [
            (("layers", 0, "kind"), "fire", "kind"),
            (("layers", 0, "kind"), ["sprite"], "kind"),
            (("layers", 0, "phase"), "flight", "flight"),
            (("layers", 0, "colour"), "#ffffff", "colour"),
            (("layers", 0, "start"), 900, "start"),
            (("design", "phases", 0, "loop"), "yes", "loop"),
            (("design", "seed"), 1.5, "seed"),
        ]:
        with subtests.test(path=path, value=value):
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


def test_repeated_event_and_texture_fields_share_one_complete_description():
    from core_daemon.formats import options_in_words, words

    text = schema.contract()
    assert text.count("source?: SOURCE") == sum("source" in row for row in schema.KINDS.values())
    assert text.count(words(schema.SOURCE, 0)) == 1
    assert text.count("apply: OPERATION") == 2
    assert text.count(options_in_words(schema._APPLY["options"], 1)) == 1
    assert text.count(options_in_words(schema._SAMPLES, 1)) == 1
    assert "base: STAMP" in text and "mask: STAMP" in text
    assert set(schema._STAMP["options"]) == (schema.MASKS.keys() - {"image", "albedo", "stack"}) | {"pixels"}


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


def test_a_loop_must_hold_its_layers_and_not_the_lives_of_its_particles():
    g = graph("lasting_aura")
    layer(g, "sigil")["start"] = 5
    with pytest.raises(schema.SpecError, match="sigil"):
        compile_design(g)
    g = graph("lasting_aura")
    count, turn = layer(g, "motes")["count"], next(p for p in g["design"]["phases"] if p["id"] == layer(g, "motes")["phase"])["frames"]
    layer(g, "motes")["life"] = 9
    _, table = rows(compile_design(g), "motes")
    assert abs((table[..., 3] >= 0).sum(1) - count * 270 / turn).max() <= count, "as many of them are there at any moment as nine seconds hold"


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


def test_both_edges_move_independently_in_layer_space_and_tile_tracks_the_changing_length():
    g = graph("melee_slash")
    surface = wake("hit", 20, [1, 2, 3], "flat")
    del surface["width"]
    g["layers"] = [surface]
    surface.update(path={"type": "edges", "smooth": True, "sections": [
        {"sideA": [0, 0, 0], "sideB": [0, 0, 0]},
        {"sideA": [[0, [1, 0, 0]], [1, [3, 0, 0]]], "sideB": [[0, [1, 2, 0]], [1, [3, 0, 2], "in"]]},
        {"sideA": [4, 0, 0], "sideB": [4, 0, 0]},
    ]}, scale=2, tile=0.4)
    d, a = lines(compile_design(g), "way")
    assert d["texels"] == 3 and d["tile"] == 0.4 and np.isfinite(a).all()
    middle = a[10, 0, d["points"] // 2]
    assert np.allclose(middle[:3] - middle[8:11] * middle[3] / 2, [5, 2, 3])
    assert np.allclose(middle[:3] + middle[8:11] * middle[3] / 2, [4, 5, 4])
    assert np.allclose(a[..., 7], 0) and np.allclose(a[:, :, [0, -1], 3], 0)
    assert np.allclose(np.diff(a[..., 11], axis=2), np.linalg.norm(np.diff(a[..., :3], axis=2), axis=-1), atol=2e-6)
    surface["name"] = "not a path at 0.34 or 2s"
    assert np.array_equal(lines(compile_design(g), "way")[1], a)
    for extra in ({"width": 1}, {"facing": "camera"}, {"path": {**surface["path"], "sections": surface["path"]["sections"][:1]}}):
        with pytest.raises(SpecError):
            compile_design({**g, "layers": [{**surface, **extra}]})


def test_sweep_transports_an_open_or_closed_profile_and_keeps_its_turns_and_pinch():
    spec = dict(type="sweep", path=[[0, 0, 0], [0, 0, 2]], profile=[[-1, 0], [0, 1], [1, 0]],
                closed=False, width=2, height=[[0, 1], [.25, .25], [1, 1]], roll=[[0, 0], [1, 360]])
    p, n, uv, idx = geometry.build(spec, 1)
    assert np.isfinite(n).all() and idx.max() < len(p)
    assert np.allclose(p[:3], [[-2, 0, 0], [0, 1, 0], [2, 0, 0]])
    assert np.allclose(p[np.isclose(uv[:, 1], .25)], [[0, -2, .5], [-.25, 0, .5], [0, 2, .5]], atol=1e-6)
    spec["closed"] = True
    p, n, uv, idx = geometry.build(spec, 17)
    assert np.allclose(p[::4], p[3::4]) and np.allclose(n[::4], n[3::4])
    assert np.all(uv[::4, 0] == 0) and np.all(uv[3::4, 0] == 1)
    with pytest.raises(SpecError, match="profile"):
        schema.check_shape({**spec, "profile": spec["profile"][:2]}, "shape")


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
    mask = {"type": "disc", "inner": 0, "softness": 1}
    with Image.open(io.BytesIO(images.mask_png(mask, 1, {}))) as im:
        rgba = np.asarray(im, float) / 255
    drawn = np.maximum(rgba[..., 0], rgba[..., 3] / images.FAINT)  # as both players read it
    exact = images._pattern(mask, None)[0]
    assert np.abs(drawn - exact).max() <= 1 / 255
    faint = exact < 0.05
    assert faint.any() and np.abs(drawn - exact)[faint].max() * 60 < 0.02, "no visible step at the brightest glow"
    for player in ("src/vfx/shaders.ts", "bridges/vfx/godot/effect_surface.gdshaderinc"):
        assert "max(m.r, m.a / 16." in (ROOT / player).read_text(encoding="utf-8") and images.FAINT == 16


def test_a_note_comes_in_the_language_of_whoever_asks():
    g = graph("lasting_aura")
    noisy = next(x for x in g["layers"] if (x.get("look") or {}).get("noise"))
    noisy["name"], noisy["look"]["noise"]["flow"] = "Halo", [0.01, 0]
    told = {}
    for locale in ("zh-CN", "en", "zh-CN"):
        with use_locale(locale):
            told.setdefault(locale, []).append([n for n in compile_design(g).header["notes"] if n.startswith("Halo")])
    assert told["zh-CN"][0] == told["zh-CN"][1] and "接不上" in told["zh-CN"][0][0] and "[0.01, 0]" in told["zh-CN"][0][0]
    assert "does not close" in told["en"][0][0] and "[0.01, 0]" in told["en"][0][0]


def drop(normal, point, rotation):
    g = graph("projectile_impact")
    source = layer(g, "grit")
    source.update(count=1, area={"type": "point"}, speed=3, gravity=0, drag=0, life=1, rotation=rotation,
                  spread=0, position=[0, 1, 0], draw={"type": "sprite", "turn": 0}, size=0.1)
    source["look"] = layer(g, "cracks")["look"]
    source["collide"] = {"bounce": 1, "friction": 0, "plane": {"normal": normal, "position": point}}
    g["layers"] = [source]
    return g


@pytest.mark.parametrize("normal,point,rotation,expected", [
    ([0, 1, 0], [0, 0, 0], [180, 0, 0], [0, 0, 0]),
    ([0, 1, 1], [0, 0.46, 0], [180, 0, 0], [0, 0.46, 0]),  # falling drop against a ramp
    ([-1, 0, 0], [0.54, 0, 0], [0, 0, -90], [0.54, 1, 0]),  # ball hitting a vertical cushion
])
def test_first_contact_controls_only_explicit_responses(normal, point, rotation, expected):
    g = drop(normal, point, rotation)
    baseline = copy.deepcopy(g)
    del baseline["layers"][0]["collide"]["plane"]
    flat = compile_design(baseline).contacts
    if normal != [0, 1, 0]:
        assert not flat or not np.allclose(flat[0]["position"], expected)
    alone = compile_design(g)
    assert len(alone.header["phases"][1]["draws"]) == 1
    hit, = alone.contacts
    assert hit["position"] == pytest.approx(expected, abs=1e-6)
    assert hit["normal"] == pytest.approx(np.asarray(normal) / np.linalg.norm(normal))
    assert hit["frame"] == pytest.approx(np.linalg.norm(np.subtract(expected, [0, 1, 0])) * 10)
    response = layer(graph("projectile_impact"), "cracks")
    response.update(source={"layer": "grit", "on": "land"}, start=2, length=8)
    other = {**copy.deepcopy(g["layers"][0]), "id": "other", "position": [0, 3, 1]}
    g["layers"] = [other, response, {**g["layers"][0], "name": "changed", "visible": False}]
    d, data = rows(compile_design(g), "cracks")
    assert d["first"] == int(hit["frame"]) + 2
    assert data[data[..., 3] >= 0][0, :3] == pytest.approx(expected, abs=1e-6)
    g["layers"].pop()
    with pytest.raises(SpecError, match="source.layer"):
        compile_design(g)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("attached", [False, True])
def test_releases_count_from_each_moving_source_event_including_delay_and_marker(loop, attached):
    g = drop([0, 1, 0], [0, 0, 0], [180, 0, 0])
    parent, = g["layers"]
    phase = g["design"]["phases"][1]
    phase.update(frames=24, loop=loop, repeats=2 if loop else 1)
    g["design"]["markers"] = {"offset": dict(phase=phase["id"], frame=4)}
    parent.update(start=2, length=16, attached=attached, life=0.5,
                  position=[[0, [0, 1, 0]], [1, [8, 1, 0]]],
                  repeat=dict(count=2, layout="line", extent=2, stagger=5, vary=0, outward=False))
    if attached:
        parent["collide"]["plane"]["position"][1] = -1  # plane is relative to the emitter
    # Two contacts at frames 12 and 17. Delay by 4 - 1 and release halfway through 10.
    child = {**parent, "id": "next", "name": "unrelated", "start": -1, "marker": "offset",
             "length": 10, "release": [0.5, 0.5], "life": 0.1, "attached": False,
             "position": [[0, [0, 0, 0]], [1, [0, 2, 0]]], "scale": [[0, 1], [1, 3]],
             "rotation": [[0, [0, 0, 0]], [1, [0, 0, -180]]], "grow": 1,
             "source": {"layer": "grit", "on": "land"}}
    del child["repeat"], child["collide"]
    g["layers"] = [child, {**parent, "visible": False}]
    c = compile_design(g)
    d, all_rows = rows(c, "next")
    for f, x in ((20, -1), (25, 1)):
        here = (f % 24 if loop else f) - d["first"]
        born = all_rows[here]
        i, = np.flatnonzero(np.isclose(born[:, 3], 0, atol=1e-6))
        x += 5 if attached else 0
        assert born[i, :3] == pytest.approx([x, 1, 0], abs=1e-6)
        assert born[i, 8] == pytest.approx(0.2)
        assert all_rows[here + 1, i, :3] == pytest.approx([x + 0.1, 1, 0], abs=1e-6)
    g["layers"].reverse()
    layer(g, "grit")["name"] = "renamed"
    assert np.array_equal(all_rows, rows(compile_design(g), "next")[1])


def test_no_contact_causes_no_response_and_no_silent_ground_replacement():
    g = drop([0, 1, 0], [0, 0, 0], [0, 0, 0])
    g["layers"].append({**layer(graph("projectile_impact"), "cracks"), "source": {"layer": "grit", "on": "land"}})
    made = compile_design(g)
    assert not made.contacts and made.header["notes"] and len(made.header["phases"][1]["draws"]) == 1
    g["layers"][0]["collide"]["plane"]["normal"] = [0, 0, 0]
    with pytest.raises(SpecError, match="plane.normal"):
        compile_design(g)


def test_coplanar_surfaces_keep_geometry_with_unrelated_particles_and_when_split():
    g = graph("projectile_impact")
    a, p = layer(g, "cracks"), layer(g, "grit")
    b = {**a, "id": "second"}
    for layers in ([a, b], [a, p, b], [b]):
        c = compile_design({**g, "layers": layers})
        assert (rows(c, "second")[1][..., 1] == 0).all()


def test_width_height_and_depth_change_each_by_itself():
    """Every player scales the three axes by themselves already: the tables only have to say it."""
    g = graph("area_burst")
    flat, body, gas = (next(l for l in g["layers"] if l["kind"] == kind and not l.get("source")) for kind in ("surface", "mesh", "volume"))
    plain = {one["id"]: rows(compile_design(g), one["id"], 28 if one is gas else 12)[1] for one in (flat, body, gas)}
    flat["stretch"] = [[0, [1, 1]], [1, [3, 0.5]]]
    body["stretch"] = [2, 1, 0.25]
    gas["stretch"] = [[0, [1, 1, 1]], [1, [1, 4, 1]]]
    out = compile_design(g)

    def factors(one):
        now = rows(out, one["id"], 28 if one is gas else 12)[1]
        there = plain[one["id"]][..., 8] > 1e-6
        head = rows(out, one["id"], 28 if one is gas else 12)[0]
        # Of its life in frames: the ages of rows say where its colours are read, and those move so that every key of them is met.
        life = (head["first"] + np.arange(len(now)) - one["start"]) / one["length"]
        age = np.where(now[..., 3] >= 0, life[:, None], -1)[there]
        assert np.array_equal(now[..., :8], plain[one["id"]][..., :8]), "where it is and how it is turned stays"
        return age, np.divide(now[..., 8:11][there], plain[one["id"]][..., 8:11][there], where=plain[one["id"]][..., 8:11][there] > 0, out=np.ones((there.sum(), 3)))

    age, by = factors(flat)
    alive = age >= 0
    assert np.allclose(by[alive], np.stack([1 + 2 * age[alive], np.ones(alive.sum()), 1 - 0.5 * age[alive]], 1), atol=1e-4)
    assert np.allclose(factors(body)[1], [2, 1, 0.25], atol=1e-5)
    age, by = factors(gas)
    assert np.allclose(by[age >= 0], np.stack([np.ones((age >= 0).sum()), 1 + 3 * age[age >= 0], np.ones((age >= 0).sum())], 1), atol=1e-4)
    for wrong in ([1, 1, 1], 2, [[0, [1, -1]]]):
        with pytest.raises(SpecError, match="stretch"):
            compile_design({**g, "layers": [{**flat, "stretch": wrong}]})


def test_a_soft_disc_falls_off_as_the_format_says():
    """Whoever sizes a glow has only these words to go by."""
    told = schema.MASKS["disc"]["softness"]["help"]
    assert "a quarter of the brightness is left a quarter of the way to the rim and a twentieth half way" in told
    for inner in (0, 0.4):
        drawn = images._pattern({"type": "disc", "inner": inner, "softness": 1}, None)[0]
        middle, half = drawn.shape[0] // 2, drawn.shape[1] / 2
        at = lambda share: drawn[middle, round(half + half * (inner + (1 - inner) * share)) - 1]
        assert at(0) > 0.95 and at(0.25) == pytest.approx(0.28, abs=0.04) and at(0.5) == pytest.approx(0.05, abs=0.01)


def test_gas_that_shines_changes_its_colour_over_its_life():
    g = graph("area_burst")
    gas = next(one for one in g["layers"] if one["kind"] == "volume")
    gas["emission"] = {"color": [[0, "#804020"], [1, "#ffffff"]], "glow": [[0, 8], [1, 2]], "density": 3}
    gas["scattering"] = {"color": [[0, "#405060"], [1, "#102030"]], "density": 2}
    shine = [13, 19, 27]
    _, plain = rows(compile_design(g), gas["id"], 28)
    age = np.maximum(plain[..., 3], 0)
    assert np.allclose(plain[..., shine], (8 - 6 * age)[..., None], atol=1e-4), "without a tint all three colours are as bright"
    gas["emission"]["tint"] = [[0, "#ffffff"], [1, "#ff0000"]]
    _, now = rows(compile_design(g), gas["id"], 28)
    assert np.allclose(now[..., 13], plain[..., 13], atol=1e-4) and np.allclose(now[..., [19, 27]], ((8 - 6 * age) * (1 - age))[..., None], atol=1e-4)
    assert np.array_equal(np.delete(now, shine, -1), np.delete(plain, shine, -1)), "what the gas catches from lights is as it was"
    _, turned = rows(compile_design({**g, "design": {**g["design"], "color": "#ff0000"}}, color="#0000ff"), gas["id"], 28)
    late = age > 0.9
    assert late.any() and (turned[late][:, 27] > 4 * turned[late][:, 13]).all(), "it is turned with the other colours of a design"


def test_a_sprite_gets_wider_or_higher_over_its_life():
    g = drop([0, 1, 0], [0, 0, 0], [180, 0, 0])
    one = g["layers"][0]
    del one["collide"]
    _, plain = rows(compile_design(g), one["id"])
    one["draw"]["aspect"] = [[0, 4], [1, 0.5]]
    _, now = rows(compile_design(g), one["id"])
    seen = now[..., 3] >= 0
    assert np.allclose(now[..., 9][seen], plain[..., 9][seen] * (4 - 3.5 * now[..., 3][seen]), atol=1e-5)
    assert np.array_equal(np.delete(now, 9, -1), np.delete(plain, 9, -1))
