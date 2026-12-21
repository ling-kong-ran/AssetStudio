"""Design capabilities added for the preset batches: neutral tone, bolt structure, layer
placement and solid bodies."""

import copy
import math

import pytest

from core_daemon import vfx_design, vfx_forms, vfx_volume


def _graph(parts, frames=60, loop=True, event=None):
    design = dict(version=1, frames=frames, loop=loop, radius=2.0, seed=17, surface="flow", spatial=True)
    if event is not None:
        design["event"] = event
    return vfx_design.assemble(design, parts)


def test_neutral_tone_ignores_the_item_colour():
    graph = _graph([
        vfx_design.part("mist", "radial", "updraft", count=3, size=0.8, opacity=0.5, tone="neutral", volume="rise"),
        vfx_design.part("glow", tone="neutral"),
    ])
    red, blue = [1.0, 0.1, 0.02], [0.05, 0.2, 1.0]
    for a, b in zip(vfx_design.sample(graph, red), vfx_design.sample(copy.deepcopy(graph), blue)):
        assert a["color"] == b["color"] == vfx_design.NEUTRAL
    tint = {tuple(t["tint"]) for color in (red, blue) for t in vfx_volume.tracks(graph, color)}
    assert tint == {tuple(vfx_design.NEUTRAL)}
    # Grey in smoke: the volume shader mixes its cool base 46% with the tint.
    base = [0.46 * c + 0.54 * t for c, t in zip((0.23, 0.285, 0.41), vfx_design.NEUTRAL)]
    assert max(base) - min(base) < 0.035


def test_char_tone_is_a_soot_darker_than_any_ground():
    graph = _graph([vfx_design.part("mist", tone="char"),
                    vfx_design.part("mist", "radial", "updraft", count=3, size=0.8, opacity=0.5, tone="char", volume="rise")])
    for color in ([1.0, 0.1, 0.02], [0.05, 0.2, 1.0]):
        parts = list(vfx_design.sample(copy.deepcopy(graph), color))
        assert parts[0]["color"] == vfx_design.CHAR
        assert {tuple(t["tint"]) for t in vfx_volume.tracks(graph, color)} == {tuple(vfx_design.CHAR)}
    # The workshop's ground (58, 63, 68 sRGB) is about 0.045 linear.
    assert max(vfx_design.CHAR) < 0.02
    assert vfx_design.tone_color("char", [1, 1, 1]) == vfx_design.CHAR


def test_bolt_structure_sets_branches_length_and_start():
    plain = vfx_forms.bolt((0, 0.5, 0), (0, 1, 0), 1.0, 0.05, 17, 0, 3)
    shaped = vfx_forms.bolt((0, 0.5, 0), (0, 1, 0), 1.0, 0.05, 17, 0, 3,
                            {"branches": 6, "reach": 0.5, "top": 2.0, "width": 0.5})
    assert len(shaped) == 7 and 3 <= len(plain) <= 4
    # The bottom stays, the top rises by `top`, the width scales.
    assert shaped[0][0][0][1] == pytest.approx(plain[0][0][0][1] + 2.0)
    assert shaped[0][0][-1] == pytest.approx(plain[0][0][-1])
    assert max(shaped[0][1]) == pytest.approx(0.5 * max(plain[0][1]))
    branch = shaped[1][0]
    assert math.dist(branch[0], branch[-1]) > 0.5 * 3.0 * 0.75 * 0.8
    # Defaults are the old bolt.
    assert vfx_forms.bolt((0, 0.5, 0), (0, 1, 0), 1.0, 0.05, 17, 0, 3, {}) == plain
    graph = _graph([vfx_design.part("bolt", motion="strike", bolt={"branches": 3, "top": 1})], loop=False, event=10)
    assert graph["layers"][0]["bolt"] == {"branches": 3, "top": 1}
    for bad in ({"branches": 1.5}, {"reach": 2}, {"spikes": 1}, {}):
        with pytest.raises(ValueError):
            _graph([vfx_design.part("bolt", motion="strike", bolt=bad)], loop=False, event=10)
    with pytest.raises(ValueError):
        _graph([vfx_design.part("ring", bolt={"top": 1})])


def test_layer_placement_turns_and_lifts_everything_the_layer_draws(tmp_path):
    from core_daemon import vfx_export, vfx_native

    # Ry(yaw) Rx(pitch) Rz(roll): a pitch of 90 turns +Y to +Z, a yaw of 90 turns +Z to +X.
    assert vfx_design.place_point({"pitch": 90}, (0, 1, 0)) == pytest.approx((0, 0, 1))
    assert vfx_design.place_point({"yaw": 90, "lift": 0.5}, (0, 0, 1)) == pytest.approx((1, 0.5, 0))
    assert vfx_design.place_point({"yaw": 90, "pitch": 90}, (0, 1, 0)) == pytest.approx((1, 0, 0))
    place = {"pitch": 25, "roll": -10, "lift": 0.6}
    graph = _graph([
        vfx_design.part("coil", motion="orbit", size=1.0, spin=-1, tone="deep", place=place),
        vfx_design.part("wake", motion="orbit", size=1.5, spin=1, place=place),
        vfx_design.part("flame", motion="burn", size=0.8, place={"lift": 0.4}, volume="rise"),
        vfx_design.part("star", "scatter", "wisp", count=12, size=0.06),
    ])
    item = {"id": "placed", "name": "placed", "kind": "vortex", "color": "#7b35d9", "graph": graph}
    data = vfx_native.scene(item, "godot")
    turn = [round(v, 6) for v in vfx_design.place_quaternion(place)]
    placed = {l["id"]: l.get("place") for l in data["layers"]}
    assert placed["form0"] == placed["form1"] == turn + [0.6]
    # Derived layers (ambient particles, art particle sets) follow their source.
    for l in data["layers"]:
        if l.get("artOf") in ("form0", "form1"):
            assert l["place"] == turn + [0.6]
    assert data["volumes"][0]["place"] == [0, 0, 0, 1, 0.4]
    assert placed["form3"] is None
    # GLB: one node per placed layer carries the turn and the lift (metres).
    path = vfx_export.compile_vfx([item], tmp_path / "placed.glb")
    from core_daemon.motion_edit import _load_glb

    nodes = {n["name"]: n for n in _load_glb(path).gltf["nodes"]}
    assert nodes["form0_place"]["rotation"] == pytest.approx(turn)
    assert nodes["form0_place"]["translation"] == pytest.approx([0, 0.6 * 2.0, 0])
    for bad in ({"pitch": 120}, {"tilt": 3}, {}):
        with pytest.raises(ValueError):
            _graph([vfx_design.part("ring", place=bad)])
    with pytest.raises(ValueError):
        _graph([vfx_design.part("drop", "scatter", "fall", count=4, place={"lift": 1})])


def test_solid_bodies_draw_rocks_and_blades_as_meshes(tmp_path):
    from core_daemon import vfx_art, vfx_export, vfx_native
    from core_daemon.motion_edit import _load_glb

    graph = _graph([
        vfx_design.part("shard", motion="hail", size=0.4, solid="rock"),
        vfx_design.part("shard", "scatter", "flare", count=8, size=0.5, tone="neutral", solid="rock"),
        vfx_design.part("streak", "radial", "orbit", count=4, size=0.6, solid="blade"),
        vfx_design.part("shard", "scatter", "flare", count=8, size=0.5),
    ], loop=False, event=20)
    roles = [vfx_art.role(l, graph) for l in graph["layers"]]
    assert roles[:3] == ["rock", "rock", "blade"] and roles[3] != "rock"
    for name in ("rock", "blade"):
        surface = vfx_art.GEOMETRY[name]()
        assert len(surface.position) % 3 == 0 and len(surface.position) >= 60
        assert all(-0.5 - 1e-9 <= p[1] <= 0.5 + 1e-9 for p in surface.position)
    # A rock is as big as its quad's area (uneven per piece); a blade spans the quad.
    pose = (0.1, 0.5, 0.0, 0.3, 0.2, 0.8)
    offset = (17 * 0.175) % 1
    size = 1.2 * math.sqrt(0.2 * 0.8) * (0.75 + 0.5 * offset)
    _pos, _q, scale = vfx_art.instance("rock", graph["design"], 0, pose, False)
    assert scale == pytest.approx((0.8 * size, 0.8 * size, 1.2 * size))
    assert vfx_art.instance("blade", graph["design"], 0, pose, False)[2] == pytest.approx((0.2, 0.8, 0.2))
    item = {"id": "solid", "name": "solid", "kind": "meteor", "color": "#ff5a1f", "graph": graph}
    data = vfx_native.scene(item, "godot")
    materials = {p["material"] for l in data["layers"] for p in l.get("mesh", [])}
    assert {"rock", "blade"} <= materials
    # The GLB carries the real meshes too.
    path = vfx_export.compile_vfx([item], tmp_path / "solid.glb")
    names = {m["name"] for m in _load_glb(path).gltf["meshes"]}
    assert {"form0_rock", "form1_rock", "form2_blade"} <= names
    for bad in (dict(solid="glass"), dict(layout="scatter", motion="fall", count=4, solid="rock")):
        with pytest.raises(ValueError):
            _graph([vfx_design.part("shard", **bad)])


def test_a_wave_layer_is_a_plain_shock_ring_that_expands_at_its_speed():
    from core_daemon import vfx_atmosphere, vfx_native

    graph = _graph([
        vfx_design.part("wave", motion="wave", size=1.5),
        vfx_design.part("wave", motion="wave", size=1.5, speed=2),
        vfx_design.part("mist", motion="wave", size=1.2, tone="neutral", atmosphere="dust"),
        vfx_design.part("flame", motion="billow", volume="blast"),
    ], frames=60, loop=False, event=10)
    roles = [vfx_atmosphere.role(l, graph) for l in graph["layers"]]
    # Only the mist layer asks for the dust particles; the wave shape stays a ring.
    assert roles[:3] == [None, None, "dust"]
    item = {"id": "ring", "name": "ring", "kind": "shockwave", "color": "#f5cb77", "graph": graph}
    layers = {l["id"]: l for l in vfx_native.scene(item, "godot")["layers"]}
    assert "form0_dust" not in layers and "form2_dust" in layers
    parts = {p["id"]: p["frames"] for p in vfx_design.sample(graph, [1, 0.8, 0.4])}
    # Twice the speed: the ring is wider at every moment until both are spent.
    for f in (14, 20, 26):
        assert parts["form1"][f][0][4] > parts["form0"][f][0][4] + 0.1


def test_flying_blades_point_along_their_travel_in_the_engine_export():
    # Godot drew the swords of an advect layer turned only by their heading: the workshop also
    # turns each quad about world Y by its travel azimuth (src/vfxDesign.ts), and so must the
    # exported art transforms.
    from core_daemon import vfx_art, vfx_native

    ring = [[round(math.cos(a), 3), 0.8, round(math.sin(a), 3)] for a in (k * math.tau / 8 for k in range(8))]
    graph = _graph([vfx_design.part("comet", motion="advect", count=6, size=0.14, solid="blade",
                                    emitter=dict(mode="trail", path=ring, lag=1.0, stretch=0.035, life=1))])
    item = {"id": "blades", "name": "blades", "kind": "trail", "color": "#4df0ff", "graph": graph}
    layer = next(l for l in vfx_native.scene(item, "godot")["layers"] if l["id"] == "form0")
    blade = next(p for p in layer["mesh"] if p["name"] == "blade")
    t = blade["transforms"]
    sampled = next(p for p in vfx_design.sample(graph, [0.3, 0.9, 1]) if p["id"] == "form0")
    turned = 0.0
    for f, i in ((5, 0), (20, 3), (40, 5)):
        k = (f * 6 + i) * 10
        want = vfx_art.instance("blade", graph["design"], i, sampled["frames"][f][i], True,
                                direction=sampled["azimuth"][f * 6 + i])
        assert t[k + 3:k + 7] == pytest.approx(list(want[1]), abs=1e-4)
        plain = vfx_art.instance("blade", graph["design"], i, sampled["frames"][f][i], True)
        turned = max(turned, max(abs(a - b) for a, b in zip(want[1], plain[1])))
    assert turned > 0.2


def test_art_on_a_volumetric_motion_keeps_the_workshop_fan():
    # Quads of a volumetric motion are fanned about world Y per instance (src/vfxDesign.ts,
    # vfx_flow.orientations), except camera-facing sprites; an art pass that uses the quad's
    # rotation follows the fan.
    from core_daemon import vfx_art, vfx_flow, vfx_native

    graph = _graph([vfx_design.part("comet", "radial", "eruption", count=5, size=0.6, solid="blade"),
                    vfx_design.part("shard", "radial", "eruption", count=5, size=0.6, solid="blade")],
                   loop=False, event=20)
    item = {"id": "fan", "name": "fan", "kind": "frost", "color": "#72d2ff", "graph": graph}
    layers = {l["id"]: l for l in vfx_native.scene(item, "godot")["layers"]}
    fan = vfx_flow.orientations(graph["layers"][0], 0, 5)["azimuth"]
    sampled = {p["id"]: p for p in vfx_design.sample(graph, [0.3, 0.9, 1])}
    for form, turned in (("form0", True), ("form1", False)):
        t = next(p for p in layers[form]["mesh"] if p["name"] == "blade")["transforms"]
        part = sampled[form]
        vertical = part["vertical"] and part["kind"] != "sprite"
        assert (part["kind"] != "sprite") == turned
        for f, i in ((30, 1), (40, 3)):
            k = (f * 5 + i) * 10
            want = vfx_art.instance("blade", graph["design"], i, part["frames"][f][i], vertical,
                                    direction=fan[i] if turned else None)
            assert t[k + 3:k + 7] == pytest.approx(list(want[1]), abs=1e-4)
