"""Material assignments follow triangle ranges, including nonconsecutive and repeated ones."""
import copy
import hashlib
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from blender_env import has_blender
from glb_fixture import GlbBuilder
from PIL import Image
from vfx_designs import synthetic

from core_daemon import vfx_textures
from core_daemon.formats import SpecError
from core_daemon.store import Store
from core_daemon.vfx import curves, meshes, prototype, stage
from core_daemon.vfx.compile import LUT, compile_design, mesh_probes


def source(*, mode="MASK", wrap=10497, uv=0, finish=None, detail=None):
    file = GlbBuilder()
    mesh = dict(pos=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], faces=[[0, 1, 2]],
                uvs=[[0., 0.], [1., 0.], [0., 1.]])
    parts = [file.primitive(mesh, material=i) for i in (0, 1, 0)]
    nodes = [{"mesh": i, "translation": [2*i, 0., 0.]} for i in range(3)]
    output = io.BytesIO()
    image = Image.new("RGBA", (4, 4), (20, 255, 20, 255))
    image.paste((255, 0, 0, 63), (0, 0, 2, 4))
    image.save(output, format="PNG")
    change = {"offset": [0.1, 0.2], "scale": [2., 3.], "rotation": math.pi / 2}
    texture = {"index": 0, "texCoord": uv, "extensions": {"KHR_texture_transform": change}}
    return file.pack(nodes, parts, images=[{"bufferView": file.view(output.getvalue()), "mimeType": "image/png"}],
                     textures=[{"source": 0, "sampler": 0}], samplers=[{"wrapS": wrap, "wrapT": wrap}],
                     materials=[
                         {"name": "same", "alphaMode": "BLEND", "pbrMetallicRoughness": {
                             "baseColorFactor": [.02, .5, .4, .35], "metallicFactor": .3, "roughnessFactor": .8}},
                         {"name": "same", "alphaMode": mode, **(detail or {}), "pbrMetallicRoughness": {
                             **({"metallicRoughnessTexture": finish} if finish is not None else {}),
                             "baseColorTexture": texture, "baseColorFactor": [.5, 1., .25, .6]}}])


def graph():
    g = synthetic("shield")["graph"]
    layer = next(l for l in g["layers"] if l["kind"] == "mesh")
    g["layers"] = [layer]
    layer["shape"] = {"type": "asset", "asset": "model", "size": 10}
    layer["look"] = dict(blend="lit", color=[[0, "#ffffff"], [1, "#ffffff"]], colorBy="life",
                         glow=[[0, 0.1], [.2001, 2], [.2002, .1], [1, 0]], opacity=1, mask=dict(type="albedo"))
    return g


def library(**kw):
    return SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **k: source(**kw))


def test_colour_reaches_the_actual_player_and_keeps_the_placement():
    saved = json.loads(json.dumps(meshes.attached(library(), graph())))
    frozen = meshes.attached(None, saved)
    compiled = compile_design(frozen)
    draws = compiled.header["phases"][0]["draws"]
    assert len(draws) == 2 and draws[0]["layer"] == draws[1]["layer"]
    assert draws[0]["rows"] == draws[1]["rows"]
    geo = [compiled.header["geometries"][d["geometry"]] for d in draws]
    assert [m["count"] for m in geo] == [6, 3]
    data = np.frombuffer(compiled.data, "<f4")

    def positions(m):
        return data[m["positions"]:m["positions"] + m["vertices"] * 3].reshape(-1, 3)

    np.testing.assert_allclose(positions(geo[0])[:, 0], [-5, -3, -5, 3, 5, 3])
    np.testing.assert_allclose(positions(geo[1])[:, 0], [-1, 1, -1])
    tex = geo[1]["uvs"]
    np.testing.assert_allclose(data[tex:tex + 6], [.1, .8, .1, -1.2, -2.9, .8], atol=1e-6)
    a, b = (d["look"] for d in draws)
    assert a["rgba"] and a["metallic"] == .3 and a["roughness"] == .8
    assert b["rgba"] and b["mapping"] == 1
    np.testing.assert_allclose(data[a["lut"]*4:a["lut"]*4 + 3], [.02, .5, .4])
    assert data[(a["lut"] + LUT) * 4 + 1] == pytest.approx(.35)
    image = np.asarray(Image.open(io.BytesIO(compiled.images[b["mask"]])))
    assert not image[10, 10].any() and image[10, -10].tolist()[1::2] == [255, 255]
    assert compiled.pack() == compile_design(saved).pack()


def test_upgrade_cannot_replace_an_existing_mesh_or_silently_omit_a_surface():
    g = graph()
    layer = g["layers"][0]
    layer["look"]["mask"] = dict(type="full")
    old = meshes.attached(library(), g)
    assert "surfaces" not in old["meshes"]["model"]
    layer["look"]["mask"] = dict(type="albedo")
    new = meshes.attached(library(), old)
    assert "surfaces" not in old["meshes"]["model"]
    assert new["meshes"]["model"]["data"] == old["meshes"]["model"]["data"]
    with pytest.raises(SpecError, match="surfaces"):
        meshes.check(old)
    old["meshes"]["model"]["data"] = "wrong"
    with pytest.raises(SpecError, match="内嵌网格不同"):
        meshes.attached(library(), old)
    for invalid in ({"spans": [[0, 6]]}, {"spans": [[3, 3]]}, {"spans": [[0, -3]]},
                    {"alpha": -1}, {"roughness": None}, {"color": [0, float("nan"), 1]}, {"repeat": False}):
        bad = copy.deepcopy(new)
        bad["meshes"]["model"]["surfaces"][0].update(invalid)
        with pytest.raises(SpecError, match="surfaces"):
            meshes.check(bad)


def test_stored_version_shares_mesh_bytes_across_tasks_and_reopens_only_verified_files(tmp_path):
    from core_daemon.store import Problem
    from core_daemon.workflow.vfx_steps import steps

    ctx = SimpleNamespace(run_dir=tmp_path)
    g = meshes.attached(library(finish={"index": 0}), graph())
    one = steps._hold(ctx, {}, g, {})
    assert "meshes" not in one["graph"]
    assert "meshFiles" in steps.VERSION
    assert steps._design(one) == g and "meshes" in g
    second = copy.deepcopy(g)
    second["layers"][0]["name"] = "other"
    two = steps._hold(ctx, {}, second, {})
    assert steps._design(two) == second
    assert one["meshFiles"] == two["meshFiles"]
    saved, = (tmp_path / "meshes").iterdir()
    assert compile_design(steps._design(one)).header == compile_design(g).header
    old = {"graph": g, "effect": {}, "textures": {}, "preview": {"version": 1}}
    assert steps.version({**old, **one}) == steps.version(old)
    commissioned = {"model": {"id": "kept"}}
    previous = {**old, "components": {"a": {**old, "role": "a"}, "b": commissioned}}
    state = {**previous, "best": previous, "before": old, "screened": {**old, "graph": second}}
    saved_state = {**state, **steps._compact_checkpoint(ctx, state)}
    assert steps._design(saved_state) == steps._design(saved_state["best"]) == steps._design(saved_state["before"]) == g
    assert steps._design(saved_state["screened"]) == second
    assert steps._design(saved_state["best"]["components"]["a"]) == g
    assert saved_state["components"]["a"]["role"] == "a" and saved_state["components"]["b"] == commissioned
    assert "meshes" not in saved_state["components"]["a"]["graph"] and "meshes" in old["graph"]
    assert not steps._compact_checkpoint(ctx, saved_state)
    assert not steps._compact_checkpoint(ctx, {**previous, "sealed": "paid"})
    assert not steps._compact_checkpoint(ctx, {**previous, "effect": {"originPreset": "paid"}})
    assert list((tmp_path / "meshes").iterdir()) == [saved]
    bare = synthetic("shield")["graph"]
    assert steps._design({**one, **steps._hold(ctx, {}, bare, {})}) == bare
    component = steps.component_output({**one, "textures": {}, "effect": {}, "passed": True,
                                        "plan": {"beats": [], "notices": []}, "preview": {
                                            "heroPath": "a", "sheetPath": "b", "screenPath": "c"}})
    assembled, *_ = steps._assemble({"design": g["design"], "components": [{"id": "p", "locked": False}]},
                                   {"p": component})
    assert assembled["meshes"] == g["meshes"]
    saved.write_bytes(b"{}")
    with pytest.raises(Problem, match="model"):
        steps._design(two)
    with pytest.raises(Problem, match="model"):
        steps._hold(ctx, {}, g, {})
    saved.unlink()
    with pytest.raises(Problem, match="model"):
        steps._design(one)


def test_components_can_share_one_snapshot_with_independently_requested_base_colours():
    full = meshes.attached(library(), graph())["meshes"]
    bare = copy.deepcopy(full)
    del bare["model"]["surfaces"]
    assert meshes.merged(full, bare) == meshes.merged(bare, full) == full
    assert "surfaces" not in bare["model"]
    bad = copy.deepcopy(full)
    bad["model"]["surfaces"].reverse()
    with pytest.raises(SpecError, match="surfaces"):
        meshes.merged(full, bad)
    bare["model"]["data"] += "diff"
    with pytest.raises(SpecError, match="data"):
        meshes.merged(bare, full)


def test_albedo_is_an_explicit_option_for_models_only():
    g = graph()
    with pytest.raises(SpecError, match="TEXCOORD_2"):
        meshes.attached(library(uv=2), g)
    with pytest.raises(SpecError, match="alphaMode"):
        meshes.attached(library(mode="NOT_A_MODE"), g)
    layer = g["layers"][0]
    layer["shape"] = synthetic("shield")["graph"]["layers"][0]["shape"]
    with pytest.raises(SpecError, match="look.mask"):
        compile_design(g)


@pytest.mark.parametrize("mode,alpha", [("OPAQUE", 1), ("BLEND", .6), ("MASK", 1)])
def test_alpha_and_mirrored_period_are_baked_when_the_layer_asks(mode, alpha):
    frozen = meshes.attached(library(mode=mode, wrap=33648), graph())
    s = frozen["meshes"]["model"]["surfaces"][1]
    assert s["alpha"] == alpha and s["repeat"]
    np.testing.assert_allclose(s["matrix"], [0, -1.5, .05, 1, 0, .1], atol=1e-7)
    layer = frozen["layers"][0]
    layer["look"].update(roughness=.25, metallic=.2)
    draws = compile_design(frozen).header["phases"][0]["draws"]
    assert all(d["look"]["roughness"] == .25 and d["look"]["metallic"] == .2 for d in draws)


@pytest.mark.parametrize("mapping,wrap", [
    ({"index": 0}, 33071),
    ({"index": 0, "extensions": {"KHR_texture_transform": {"offset": [.1, .2], "scale": [2., 3.], "rotation": math.pi / 2}}}, 10497),
    ({"index": 0, "extensions": {"KHR_texture_transform": {"offset": [.3, .2], "scale": [1., 1.2]}}}, 33648),
])
def test_pbr_map_uses_its_own_transform_even_when_the_base_is_baked_into_uv(mapping, wrap):
    frozen = meshes.attached(library(finish=mapping, wrap=wrap), graph())
    surfaces = frozen["meshes"]["model"]["surfaces"]
    # Independent round trip through persistence, without access to the asset store.
    compiled = compile_design(meshes.attached(None, json.loads(json.dumps(frozen))))
    a, b = [draw["look"] for draw in compiled.header["phases"][0]["draws"]]
    assert "metalRough" not in a and b["metalRough"] in compiled.images
    rows = np.array([b["metalRoughU"], b["metalRoughV"]])
    np.testing.assert_array_equal(rows[:, 3], [1, wrap != 33071])
    base = np.vstack([np.asarray(surfaces[1]["matrix"]).reshape(2, 3), [0, 0, 1]])
    wanted = np.asarray(surfaces[1]["metalRough"]["matrix"]).reshape(2, 3)
    np.testing.assert_allclose(rows[:, :3] @ base, wanted, atol=1e-7)
    assert compile_design(frozen).pack() == compiled.pack()


@pytest.mark.parametrize("override,expected", [
    ({}, ([0, 0], [255, 20])),
    ({"roughness": .35}, ([255, 0], [255, 20])),
    ({"metallic": 0.}, ([0, 255], [255, 255])),
    ({"metallic": .1, "roughness": .45}, None),
])
def test_glb_linear_data_map_ignores_alpha_and_only_explicit_properties_override_it(override, expected):
    frozen = meshes.attached(library(finish={"index": 0}), graph())
    # A map without a base texture needs UVs too.
    first, second = frozen["meshes"]["model"]["surfaces"]
    first["metalRough"] = second.pop("metalRough")
    frozen["layers"][0]["look"].update(override)
    compiled = compile_design(frozen)
    look, plain = [draw["look"] for draw in compiled.header["phases"][0]["draws"]]
    keys = {"metalRough", "metalRoughU", "metalRoughV"}
    assert not keys.intersection(plain)
    assert look["roughness"] == override.get("roughness", .8)
    assert look["metallic"] == override.get("metallic", .3)
    if expected is None:
        assert not keys.intersection(look)
    else:
        assert keys <= look.keys()
        data = np.asarray(Image.open(io.BytesIO(compiled.images[look["metalRough"]])))
        np.testing.assert_array_equal(data[0, [0, -1], 1:3], expected)
        assert np.all(data[:, :, 3] == 255)


@pytest.mark.parametrize("use", [{"index": -1}, {"index": 1}, {"index": False}, {"index": 0, "texCoord": 1}, {}])
def test_invalid_glb_material_map_never_picks_another_image(use):
    with pytest.raises(SpecError, match="metallicRoughnessTexture"):
        meshes.attached(library(finish=use), graph())


def test_a_singular_mapping_can_be_shared_but_cannot_be_inverted():
    frozen = meshes.attached(library(finish={"index": 0}), graph())
    s = frozen["meshes"]["model"]["surfaces"][1]
    s["matrix"] = [0, 0, .5, 0, 1, 0]
    with pytest.raises(SpecError, match="UV"):
        compile_design(frozen)
    s["metalRough"]["matrix"] = s["matrix"]
    draw = compile_design(frozen).header["phases"][0]["draws"][1]
    assert draw["look"]["metalRoughU"] == [1, 0, 0, 1]
    s["metalRough"]["matrix"] = [1, 2, 3]
    with pytest.raises(SpecError, match="metalRough"):
        compile_design(frozen)


@pytest.mark.parametrize("wrap", [33071, 10497, 33648])
def test_linear_normal_and_indirect_coverage_follow_each_assigned_material_and_transform(wrap):
    detail = {"normalTexture": {"index": 0, "scale": -.75},
              "occlusionTexture": {"index": 0, "strength": .4, "extensions": {
                  "KHR_texture_transform": {"scale": [.4, .7], "rotation": .4, "offset": [.2, .9]}}}}
    frozen = meshes.attached(library(detail=detail, finish={"index": 0}, wrap=wrap), graph())
    frozen["layers"][0]["look"].update(roughness=.3, metallic=.2)
    saved = json.loads(json.dumps(frozen))
    compiled = compile_design(meshes.attached(None, saved))
    a, b = [d["look"] for d in compiled.header["phases"][0]["draws"]]
    assert "metalRough" not in b
    surface = saved["meshes"]["model"]["surfaces"][1]
    base = np.vstack([np.asarray(surface["matrix"]).reshape(2, 3), [0, 0, 1]])
    for key, gain in (("detailNormal", -.75), ("occlusion", .4)):
        assert key not in a
        uv = np.array([b[key+"U"], b[key+"V"]])
        np.testing.assert_array_equal(uv[:, 3], [gain, wrap != 33071])
        np.testing.assert_allclose(uv[:, :3] @ base, np.asarray(surface[key]["matrix"]).reshape(2, 3), atol=1e-7)
        pixels = np.asarray(Image.open(io.BytesIO(compiled.images[b[key]])))
        assert pixels[0, 0].tolist() == ([255, 0, 0, 255] if key == "detailNormal" else [255, 255, 255, 255])
        assert pixels[1, 3].tolist() == ([20, 255, 20, 255] if key == "detailNormal" else [20, 255, 255, 255])
    assert compiled.pack() == compile_design(frozen).pack()


@pytest.mark.parametrize("slot", ["normalTexture", "occlusionTexture"])
@pytest.mark.parametrize("invalid", [{"index": 1}, {"index": 0, "texCoord": 1}, None])
def test_invalid_surface_references_stop_before_render(slot, invalid):
    with pytest.raises(SpecError, match=slot):
        meshes.attached(library(detail={slot: invalid}), graph())


@pytest.mark.parametrize("key,field,value", [
    ("detailNormal", "scale", False), ("detailNormal", "scale", 1e40),
    ("occlusion", "strength", -1), ("occlusion", "strength", 1.5), ("occlusion", "strength", 1e-90),
    ("occlusion", "matrix", [1, 0]), ("detailNormal", "repeat", "true"),
    ("detailNormal", "matrix", [1, 0, 0, 0, 1e50, 0]),
])
def test_edited_material_maps_are_validated_after_loading(key, field, value):
    g = meshes.attached(library(detail={"normalTexture": {"index": 0}, "occlusionTexture": {"index": 0}}), graph())
    surface = g["meshes"]["model"]["surfaces"][1]
    assert surface["detailNormal"]["scale"] == 1 and surface["occlusion"]["strength"] == 1
    surface[key][field] = value
    with pytest.raises(SpecError, match=key):
        compile_design(g)


def test_zero_gain_and_non_lit_blends_omit_surface_images():
    g = meshes.attached(library(detail={"normalTexture": {"index": 0, "scale": 0},
                                        "occlusionTexture": {"index": 0, "strength": 0}}), graph())
    for blend in ("lit", "mix"):
        g["layers"][0]["look"]["blend"] = blend
        look = compile_design(g).header["phases"][0]["draws"][1]["look"]
        assert set(look).isdisjoint({k+s for k in ("detailNormal", "occlusion") for s in ("", "U", "V")})
        g["meshes"]["model"]["surfaces"][1]["detailNormal"]["scale"] = 1
        g["meshes"]["model"]["surfaces"][1]["occlusion"]["strength"] = 1


def test_normal_direction_and_occlusion_change_indirect_light_but_not_emission(page_browser):
    def patch(normal, *, ao=None, scale=1, flip=False, glow=0, by_angle=False):
        file = GlbBuilder()
        mesh = dict(pos=[[-.75, -.75, 0.], [.75, -.75, 0.], [.75, .75, 0.], [-.75, .75, 0.]],
                    normals=[[0., 0., 1.]] * 4, faces=[[0, 1, 2], [2, 3, 0]],
                    uvs=[[float(1-x if flip else x), float(y)] for x, y in [(0, 1), (1, 1), (1, 0), (0, 0)]])
        shape = file.primitive(mesh, material=0)
        images = []
        for rgb in [normal, (0, 255, 255)]:
            output = io.BytesIO()
            Image.new("RGB", (8, 8), rgb).save(output, format="PNG")
            images.append({"bufferView": file.view(output.getvalue()), "mimeType": "image/png"})
        material = dict(pbrMetallicRoughness={"metallicFactor": 0., "roughnessFactor": 1., "baseColorFactor": [.42, .42, .42, 1.]},
                        normalTexture={"index": 0, "scale": scale})
        if ao is not None:
            material["occlusionTexture"] = {"index": 1, "strength": ao}
        data = file.pack([{"mesh": 0}], [shape], textures=[{"source": 0}, {"source": 1}], images=images, materials=[material])
        store = SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **k: data)
        g = graph()
        g["design"]["phases"][0].update(loop=False, repeats=1, fade=0, frames=24)
        g["layers"] = [dict(id="part", name="test", kind="mesh", phase=g["design"]["phases"][0]["id"],
                            marker=None, start=0, length=24, position=[0, 1, 0], scale=1,
                            shape=dict(type="asset", asset="same", fileScale=1),
                            look=dict(blend="lit", mask={"type": "albedo"}, colorBy="life",
                                      color=[[0, "#ffffff"]], opacity=1, glow=glow))]
        if by_angle:
            g["layers"][0]["look"].update(colorBy="grazing", color=[[0, "#000000"], [.3, "#ffffff"]])
        return stage.Effect(compile_design(meshes.attached(store, g)).pack())

    # The stage key is above and to the left. glTF green points up and red points right.
    flat = (128, 128, 255)
    with stage.stage(effects=[patch(flat)], eye=(0, 1, 3), target=(0, 1, 0), daylight=1) as shot:
        def value(rgb, *, daylight=1, **kw):
            shot.change(patch(rgb, **kw))
            frame = Image.open(io.BytesIO(shot(12, 160, 160, daylight=daylight))).convert("L")
            return np.asarray(frame)[74:86, 74:86].mean()

        assert value((128, 220, 220)) > value((128, 35, 220)) + 15
        right = (220, 128, 220)
        assert value(right, flip=True) > value(right) + 10
        assert value(right, scale=-1) == pytest.approx(value(right, flip=True), abs=2)
        open_light, partial, covered = (value(flat, ao=gain) for gain in (None, .5, 1))
        assert open_light > partial > covered > 0
        assert value(flat, glow=.5, daylight=-1) == pytest.approx(value(flat, glow=.5, ao=1, daylight=-1), abs=1)
        # The geometry remains stationary. Only the material normal turns away from the eye.
        angle = dict(glow=1, daylight=-1, by_angle=True)
        assert value(right, **angle) > value(right, scale=0, **angle) + 90
        assert value(right, scale=0, **angle) == pytest.approx(value(flat, **angle), abs=2)


def morph_source():
    file = GlbBuilder()
    base = dict(pos=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], normals=[[0., 0., 1.]] * 3,
                faces=[[0, 1, 2]], uvs=[[0., 0.], [1., 0.], [0., 1.]])
    # A normal-only key must not shift the index of the next position target.
    targets = [dict(NORMAL=file.accessor([[0., 1., -1.]] * 3)),
               dict(POSITION=file.accessor([[0., 0., 0.], [0., 0., 0.], [0., 0., 2.]]))]
    parts = [file.primitive(base, targets=targets, material=0), file.primitive(base, material=1)]
    return file.pack([{"mesh": 0, "scale": [1., 1., 2.]}, {"mesh": 1, "translation": [4., 0., 0.]}],
                     parts, materials=[{}, {}])


def deforming_graph():
    g = graph()
    layer = g["layers"][0]
    g["design"]["phases"][0].update(frames=20, loop=False, repeats=1, fade=0)
    layer.update(id="fold", length=10, position=[2, 3, 4])
    layer["shape"]["pose"] = [[0, 0], [.4, 1], [.6, 2], [1, .25]]
    store = SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **k: morph_source())
    return meshes.attached(store, g)


def with_pin(g, pin):
    child = copy.deepcopy(g["layers"][0])
    child.update(id="moving", follow="fold", pin=pin, length=19, position=[1, -2, 3])
    for key in ("repeat", "rotation", "stretch"):
        child.pop(key, None)
    del child["shape"]["pose"]
    g["layers"].insert(0, child)  # dependency comes after its follower
    return g


def pinned_rows(g):
    compiled = compile_design(g)
    draw = next(d for d in compiled.header["phases"][0]["draws"] if d["layer"] == "moving")
    start = draw["rows"]
    return np.frombuffer(compiled.data, "<f4").reshape(-1, 4)[start:start + 3 * draw["frames"]:3, :3]


def test_probe_the_whole_mesh_and_bind_the_same_moving_vertex_across_pose_keys():
    frozen = deforming_graph()
    original = copy.deepcopy(frozen)
    probes = mesh_probes(frozen, [dict(layer="fold", frame=f, vertex=2) for f in (4, 5, 6)]
                         + [dict(layer="fold", frame=5, near=[-3, 4, 7.5]), dict(layer="fold", frame=5, vertex=5)])
    assert frozen == original and probes[3] == probes[1]
    pin = probes[3]["matches"][0]["pin"]
    assert pin == dict(asset="model", vertex=2)
    assert probes[4]["matches"][0]["pin"]["vertex"] == 5
    xyz = [result["matches"][0]["position"] for result in probes]
    np.testing.assert_allclose(xyz, [[-3, 4, 4], [-3, 4, 8], [-3, 4, 12], [-3, 4, 8], [5, 4, 4]], atol=2e-6)
    with_pin(frozen, pin)
    positions = pinned_rows(frozen)
    np.testing.assert_allclose(positions[4:7], [[-2, 2, 7], [-2, 2, 11], [-2, 2, 15]], atol=2e-6)
    frozen["layers"].reverse()
    np.testing.assert_array_equal(positions, pinned_rows(frozen))
    frozen["layers"][0]["visible"] = False
    np.testing.assert_array_equal(positions, pinned_rows(frozen))


def test_draft_probes_work_on_an_unpublished_embedded_mesh_and_need_no_render(tmp_path):
    store = Store(tmp_path)
    folder = tmp_path / "workflow_runs" / "a" / "design" / "_" / "1"
    folder.mkdir(parents=True)
    desk = prototype.Workshop(store, deforming_graph())
    caller = {"scope": desk.scope, "appRun": True, "workDir": str(folder)}
    with desk.open(folder, lambda: None):
        got = prototype.call(store, caller, dict(frames=[], probes=[dict(layer="fold", frame=5, near=[-3, 4, 8])]))
        assert not got["pictures"]
        query, = got["probes"]
        hit, = query["matches"]
        assert hit["pin"] == dict(vertex=2, asset="model")
        again = prototype.call(store, caller, dict(draft=got["draft"], frames=[], probes=[dict(layer="fold", frame=6, vertex=2)]))
        np.testing.assert_allclose(again["probes"][0]["matches"][0]["position"], [-3, 4, 12], atol=2e-6)


def test_probe_gap_uses_only_the_declared_posed_surface_at_the_same_instant():
    g = deforming_graph()
    original = g["layers"][0]
    plane = copy.deepcopy(original)
    plane.update(id="surface", position=[1.5, 4, 5], visible=False)
    del plane["shape"]["pose"]
    g["layers"].extend([copy.deepcopy(dict(original, id="coincident")), plane])
    q = dict(layer="fold", vertex=2, gapTo={"layer": "surface"})
    args = [dict(q, frame=f) for f in (4, 5, 6, 11)]
    found = mesh_probes(g, args)
    # (-3, 4) is in the interior of the first triangle. The nearest vertex would be farther.
    np.testing.assert_allclose([r["matches"][0]["gap"] for r in found[:3]], [1, 3, 7], atol=2e-6)
    assert found[0]["gapTo"] == {"layer": "surface", "inLifetime": True}
    assert found[0]["inLifetime"] and not found[-1]["inLifetime"]
    assert not found[-1]["gapTo"]["inLifetime"]
    g["layers"].reverse()
    assert mesh_probes(g, args) == found
    assert mesh_probes(g, [dict(args[1], gapTo={"layer": "coincident"})])[0]["matches"][0]["gap"] == pytest.approx(0)
    del g["layers"][0]
    with pytest.raises(SpecError, match="gapTo.layer"):
        mesh_probes(g, args)


def test_gap_probe_requires_an_explicit_instance_in_the_same_phase_with_real_faces():
    g = deforming_graph()
    layer = copy.deepcopy(g["layers"][0])
    layer.update(id="other", repeat=dict(count=2, layout="line", extent=4, outward=False, vary=0, stagger=3))
    g["layers"].append(layer)
    def measure(target):
        return mesh_probes(g, [dict(layer="fold", near=[-3, 4, 4], frame=2, gapTo=target)])[0]
    for bad in (None, {}, {"layer": "other"}, {"layer": "other", "copy": True}, {"layer": "other", "copy": 2}):
        with pytest.raises(SpecError, match="gapTo"):
            measure(bad)
    target = dict(layer="other", copy=1)
    assert not measure(target)["gapTo"]["inLifetime"]
    layer["phase"] = "other"
    with pytest.raises(SpecError, match="gapTo.layer"):
        measure(target)
    layer.update(phase=g["layers"][0]["phase"], scale=0)
    with pytest.raises(SpecError, match="gapTo"):
        measure(target)


def test_probe_respects_rotation_stretch_copy_delay_and_inherited_motion():
    g = deforming_graph()
    anchor = copy.deepcopy(g["layers"][0])
    anchor.update(id="anchor", position=[[0, [0, 0, 0]], [1, [10, 0, 0]]])
    g["layers"].append(anchor)
    parent = g["layers"][0]
    parent.update(follow="anchor", rotation=[0, 0, 90], scale=2, stretch=[.5, 2, 1],
                  repeat=dict(count=2, layout="line", extent=4, outward=False, vary=0, stagger=3))
    query = dict(layer="fold", frame=8, vertex=2)
    for invalid in (query, {**query, "copy": 2}, {**query, "copy": False}):
        with pytest.raises(SpecError, match="copy"):
            mesh_probes(g, [invalid])
    found, = mesh_probes(g, [dict(query, copy=1)])
    hit, = found["matches"]
    # At local age 5: origin (2+5, 3, 4), plus rotated copy offset (0,2,0)
    # and rotated vertex (-4,-5,8). The copy's delay also delays its inherited motion.
    np.testing.assert_allclose(hit["position"], [3, 0, 12], atol=2e-6)
    assert hit["pin"] == dict(asset="model", copy=1, vertex=2)
    with_pin(g, hit["pin"])
    np.testing.assert_allclose(pinned_rows(g)[8], [4, -2, 15], atol=2e-6)
    del g["layers"][0]["pin"]["copy"]
    with pytest.raises(SpecError, match="copy"):
        compile_design(g)


def test_probe_at_collapsed_mesh_returns_every_tie_and_never_chooses_a_vertex():
    g = deforming_graph()
    g["layers"][0]["scale"] = 0
    result, = mesh_probes(g, [dict(layer="fold", frame=4, near=[2, 3, 4])])
    assert [p["pin"]["vertex"] for p in result["matches"]] == list(range(6))


@pytest.mark.parametrize("change", [dict(vertex=6), dict(vertex=True), dict(vertex=-1), dict(asset="other"),
                                    dict(copy=0), dict(asset=None)])
def test_pin_cannot_rebind_to_a_different_mesh_or_another_copy(change):
    g = with_pin(deforming_graph(), {**dict(asset="model", vertex=2), **change})
    with pytest.raises(SpecError, match="pin"):
        compile_design(g)


def test_pin_needs_an_explicit_follow_and_probes_validate_indices():
    g = deforming_graph()
    for spec in (dict(frame=-1), dict(frame=1.5), dict(frame=20), dict(near=[0, 0, 0]),
                 dict(vertex=-1), dict(vertex=True), dict(vertex=6), dict(layer=["fold"])):
        with pytest.raises(SpecError, match="probes"):
            mesh_probes(g, [{**dict(layer="fold", vertex=1, frame=6), **spec}])
    with_pin(g, dict(asset="model", vertex=2))
    del g["layers"][0]["follow"]
    with pytest.raises(SpecError, match="follow"):
        compile_design(g)


def test_morph_poses_retain_the_rest_pivot_and_material_ranges_without_a_library():
    store = SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **k: morph_source())
    g = graph()
    g["layers"][0]["shape"]["pose"] = [[0, 0], [.4, 1], [.6, 2], [1, .25]]
    frozen = meshes.attached(store, g)
    saved = json.loads(json.dumps(frozen))
    assert meshes.attached(None, saved) == saved
    compiled = compile_design(saved)
    geom, still = compiled.header["geometries"]
    assert geom["poseCount"] == 2 and geom["vertices"] == 3
    array = np.frombuffer(compiled.data, "<f4").reshape(-1, 4)
    at = geom["poseBase"]
    np.testing.assert_allclose(array[at:at + 6:2, :3], [[-5, -1, 0], [-3, -1, 0], [-5, 1, 0]])
    np.testing.assert_allclose(array[at + 1:at + 6:2, :3], [[0, 1, 0]] * 3)
    np.testing.assert_allclose(array[at + 10, :3], [-5, 1, 8])
    np.testing.assert_allclose(array[at + 11, :3], np.array([0, -4, 1]) / np.sqrt(17))
    np.testing.assert_allclose(array[still["poseBase"] + 10, :3], [3, 1, 0])
    draw = compiled.header["phases"][0]["draws"][0]
    lut = draw["look"]["lut"] + LUT * 3
    assert {0, .25, 1, 2} <= set(array[lut:lut + LUT, 3])
    for field, value in (("count", 0), ("count", True), ("count", 3), ("data", "corrupt")):
        damaged = copy.deepcopy(saved)
        damaged["meshes"]["model"]["poses"][field] = value
        with pytest.raises(SpecError, match="poses"):
            compile_design(damaged)
    saved["layers"][0]["shape"]["pose"] = 2.001
    with pytest.raises(SpecError, match="pose"):
        compile_design(saved)
    with pytest.raises(SpecError, match="形态键"):
        meshes.attached(library(), g)
    del saved["meshes"]["model"]["poses"]
    with pytest.raises(SpecError, match="pose"):
        compile_design(saved)


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_asset_samples_evaluated_vertices_and_restores_scene_time(tmp_path):
    store = Store(tmp_path)
    g = prototype._build(store, """
bpy.ops.mesh.primitive_cube_add(size=2)
part = bpy.context.object
scene = bpy.context.scene
for frame, height in [(2, 1), (6, 4), (10, -1)]:
    part.location.z = height
    part.keyframe_insert(data_path="location", frame=frame)
scene.frame_set(3, subframe=.5)
key = asset(part, frames=[2, 6, 10])
assert scene.frame_current == 3 and scene.frame_subframe == .5
graph["layers"][0]["shape"] = dict(type="asset", asset=key, fileScale=1, pose=[[0,0],[.5,1],[1,2]])
""", graph())
    saved = meshes.attached(store, g)
    one, = saved["meshes"].values()
    poses = meshes.unpack_poses(one, "mesh")
    p = meshes.unpack(one, "mesh")[0]
    # Between the listed frames the object eases, so every frame from 2 to 10 is there and the listed ones keep their numbers.
    assert one["poses"]["at"] == [.25, .5, .75, 1, 1.25, 1.5, 1.75, 2]
    assert poses.shape == (8, 2, len(p), 3)
    np.testing.assert_allclose(poses[3, 0, :, 1], p[:, 1] + 3, atol=1e-5)
    np.testing.assert_allclose(poses[7, 0, :, 1], p[:, 1] - 2, atol=1e-5)
    assert compile_design(saved).header["geometries"][0]["poseCount"] == 8


def recorded(store, script):
    """The mesh a script records, as (its description, stored shapes with the file pose first)."""
    g = prototype._build(store, script + """
graph["layers"][0]["shape"] = dict(type="asset", asset=key, fileScale=1, projection="cylindrical", pose=[[0, 0], [1, 1]])
""", graph())
    one, = meshes.attached(store, g)["meshes"].values()
    return one, np.concatenate([meshes.unpack(one, "mesh")[0][None], meshes.unpack_poses(one, "mesh")[:, 0]])


FALL = """
bpy.ops.rigidbody.world_add()
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 20))
part = bpy.context.object
bpy.ops.rigidbody.object_add()
"""
HANG = """
bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=4, size=1)
part = bpy.context.object
pinned = part.vertex_groups.new(name="pinned")
pinned.add([v.index for v in part.data.vertices if v.co.x < -.49], 1, "REPLACE")
part.modifiers.new("Cloth", "CLOTH").settings.vertex_group_mass = "pinned"
"""


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
@pytest.mark.parametrize("scene", [FALL, HANG], ids=["bodies", "sheets"])
def test_a_recorded_simulation_runs_and_plays_through_every_frame(tmp_path, scene):
    one, sparse = recorded(Store(tmp_path / "a"), scene + "key = asset(part, frames=[1, 25])")
    _, every = recorded(Store(tmp_path / "b"), scene + "key = asset(part, frames=list(range(1, 26)))")
    np.testing.assert_allclose(sparse, every, atol=1e-6)
    np.testing.assert_allclose(one["poses"]["at"], np.arange(1, 25) / 24)
    fallen = sparse[0, :, 1].min() - sparse[:, :, 1].min(1)
    # It moves, and not evenly: the halfway frame is off the straight line between the first and the last.
    assert fallen[24] > .5 and abs(fallen[12] - fallen[24] / 2) > .05


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_only_what_is_not_straight_is_kept_between_listed_frames(tmp_path):
    one, shapes = recorded(Store(tmp_path), """
import math
bpy.ops.mesh.primitive_cube_add(size=1)
part = bpy.context.object
for frame, x, turn in [(1, 0, 0), (9, 4, 0), (13, 4, math.pi)]:
    part.location.x, part.rotation_euler.z = x, turn
    part.keyframe_insert(data_path="location", frame=frame)
    part.keyframe_insert(data_path="rotation_euler", frame=frame)
for layer in part.animation_data.action.layers:
    for strip in layer.strips:
        for bag in strip.channelbags:
            for line in bag.fcurves:
                for key in line.keyframe_points:
                    key.interpolation = "LINEAR"
key = asset(part, frames=[1, 9, 13, 9])
""")
    assert one["poses"]["at"] == [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]
    size = np.linalg.norm(shapes - shapes.mean(1, keepdims=True), axis=-1)
    np.testing.assert_allclose(size, np.sqrt(.75), atol=1e-5)
    np.testing.assert_allclose(shapes[1], shapes[9], atol=1e-5)


def test_a_pose_is_counted_in_listed_frames_and_played_in_recorded_ones():
    g = {"meshes": {"m": {"poses": {"count": 5, "at": [1, 1.25, 1.5, 2, 3]}}, "plain": {"poses": {"count": 3}}}, "layers": [
        {"id": "a", "shape": {"type": "asset", "asset": "m", "pose": [[0, 0], [1, 3]]}},
        {"id": "b", "draw": {"type": "solid", "shape": {"type": "asset", "asset": "m", "pose": 1.75}}},
        {"id": "c", "shape": {"type": "asset", "asset": "m", "pose": [[0, 3], [.5, 0], [1, 0]]}},
        {"id": "d", "shape": {"type": "asset", "asset": "plain", "pose": [[0, 0], [1, 3]]}},
        {"id": "e", "shape": {"type": "asset", "asset": "still"}}, {"id": "f", "draw": {"type": "sprite"}}]}
    before = copy.deepcopy(g)
    a, b, c, d, e, f = meshes.paced(g)["layers"]
    assert g == before and d == before["layers"][3] and e == before["layers"][4] and f == before["layers"][5]
    assert b["draw"]["shape"]["pose"] == 3.5
    listed, stored = np.array([0, 1, 1.25, 1.5, 2, 3]), np.arange(6)
    t = np.linspace(0, 1, 301)
    for layer, own in ((a, 3 * t), (c, np.maximum(3 - 6 * t, 0))):
        assert [k[0] for k in layer["shape"]["pose"]] == sorted(k[0] for k in layer["shape"]["pose"])
        np.testing.assert_allclose(curves.curve(layer["shape"]["pose"], t), np.interp(own, listed, stored), atol=1e-9)


@pytest.mark.parametrize("at", [[1], [0, 1], [2, 1], [1, 1], [1, float("nan")], [1, "2"], 1])
def test_the_places_of_recorded_shapes_rise_from_the_file_pose(at):
    with pytest.raises(SpecError, match="poses.at"):
        meshes.unpack_poses({"vertices": 3, "poses": {"count": 2, "at": at, "data": ""}}, "meshes.m")


def test_the_player_interpolates_between_file_pose_and_targets_per_draw(page_browser):
    file = GlbBuilder()
    mesh = dict(pos=[[-.2, -.2, 0.], [.2, -.2, 0.], [-.2, .2, 0.]], faces=[[0, 1, 2]],
                uvs=[[0., 0.], [1., 0.], [0., 1.]])
    shape = file.primitive(mesh, targets=[{"POSITION": file.accessor([[dx, 0., 0.]] * 3)} for dx in (.5, 1.)])
    source = file.pack([{"mesh": 0}], [shape])
    store = SimpleNamespace(asset=lambda _: {}, read_asset_bytes=lambda *a, **k: source)
    g = graph()
    g["design"]["phases"][0].update(loop=False, repeats=1, fade=0, frames=24)
    g["layers"] = [dict(id="part", name="body", kind="mesh", phase=g["design"]["phases"][0]["id"],
                        marker=None, start=0, length=24, position=[-.5, 1, 0], scale=1,
                        shape=dict(type="asset", asset="same", fileScale=1, pose=[[0, 0], [.5, 2], [1, 0]]),
                        look=dict(blend="mix", mask={"type": "full"}, colorBy="life", color=[[0, "#ffffff"]], opacity=1, glow=1))]
    fixed = copy.deepcopy(g["layers"][0])
    fixed.update(id="held", position=[-.5, 1.6, 0])
    fixed["shape"]["pose"] = 1
    g["layers"].append(fixed)
    compiled = compile_design(meshes.attached(store, g))
    assert len(compiled.header["geometries"]) == 1
    with stage.stage(effects=[stage.Effect(compiled.pack())], eye=(0, 1.3, 4), target=(0, 1.3, 0), daylight=0) as shot:
        def centres(frame):
            image = np.asarray(Image.open(io.BytesIO(shot(frame, 320, 320))).convert("L"))
            top, bottom = np.vsplit(image, 2)
            assert top.max() > 150 and bottom.max() > 150
            return [np.where(half > 150)[1].mean() for half in (top, bottom)]

        top, bottom = np.asarray([centres(f) for f in (0, 3, 6, 9, 12, 18)]).T
        assert np.ptp(top) < 1
        assert min(np.diff(bottom[:5])) > 8
        assert abs(bottom[2] - top[2]) < 1 and abs(bottom[-1] - bottom[2]) < 1


def test_unreferenced_intermediate_models_do_not_get_imported(tmp_path):
    raw = source()
    first = "glb-" + hashlib.sha256(raw).hexdigest()
    path = tmp_path / f"{first}.glb"
    path.write_bytes(raw)
    store = Store(tmp_path / "library")
    prototype._collect(store, tmp_path, graph())
    with store.connect() as db:
        assert not db.execute("SELECT id FROM assets").fetchall()
    g = graph()
    g["layers"][0]["shape"]["asset"] = first
    path.write_bytes(b"changed")
    with pytest.raises(SpecError, match="网格内容"):
        prototype._collect(store, tmp_path, g)


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_multiple_explicit_meshes_share_one_blender_session(tmp_path):
    store = Store(tmp_path)
    g = prototype._build(store, """
import math
bpy.ops.mesh.primitive_cube_add(size=20, location=(70, 80, 90))
other = bpy.context.object
bpy.ops.mesh.primitive_cube_add(size=2, location=(1, 2, 4))
part = bpy.context.object
a = asset(part)
part.location.x = -3
part.scale.x = -1
bevel = part.modifiers.new("Modifier", "BEVEL")
bevel.width = 0.1
bevel.segments = 2
b = asset([part])
assert bpy.context.object == part
graph["layers"][0]["shape"] = {"type": "asset", "asset": a, "fileScale": 1}
graph["layers"].append(dict(graph["layers"][0], id="other", shape={"type": "asset", "asset": b, "fileScale": 1}))
""", graph())
    ready = meshes.attached(store, g)
    assert len(ready["meshes"]) == 2 and not store.list_assets()
    (a, b) = (meshes.unpack(ready["meshes"][layer["shape"]["asset"]], "model") for layer in g["layers"])
    np.testing.assert_allclose(a[0].min(0), [0, 3, -3])
    np.testing.assert_allclose(b[0].max(0), [-2, 5, -1], atol=1e-5)
    assert len(b[3]) > len(a[3]) and len(compile_design(ready).header["phases"][0]["draws"]) == 2


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_the_cells_of_a_rendered_simulation_follow_it_in_any_order(tmp_path):
    entry = vfx_textures.blender_texture(Store(tmp_path), prompt="a white square", grid=[4, 1], frames=[21, 1, 21, 11], script="""
import math
bpy.ops.rigidbody.world_add()
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 2))
bpy.ops.rigidbody.object_add()
white = bpy.data.materials.new("white")
white.use_nodes = True
nodes = white.node_tree.nodes
nodes.clear()
glow = nodes.new("ShaderNodeEmission")
white.node_tree.links.new(glow.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
bpy.context.object.data.materials.append(white)
bpy.ops.object.camera_add(location=(0, -10, 0), rotation=(math.pi / 2, 0, 0))
scene = bpy.context.scene
scene.camera = bpy.context.object
scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 6
""")
    picture = (vfx_textures.texture_directory(Store(tmp_path)) / f"{entry['textureId']}.png").read_bytes()
    cells = np.split(np.asarray(Image.open(io.BytesIO(picture)).convert("L"), float), 4, axis=1)
    rows = np.arange(len(cells[0]))
    late, first, again, half = ((cell.sum(1) * rows).sum() / cell.sum() / len(rows) for cell in cells)
    np.testing.assert_array_equal(cells[0], cells[2])
    assert first < half < late and late - half > 1.5 * (half - first), "it falls faster and faster, as it does in Blender"
