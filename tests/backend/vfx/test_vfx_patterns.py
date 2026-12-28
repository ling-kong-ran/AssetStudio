"""Channel math and the ordinary save/compile path of editable procedural masks."""

import copy
import io
import json

import numpy as np
import pytest
from PIL import Image
from vfx_designs import synthetic

from core_daemon.formats import SpecError
from core_daemon.vfx import images
from core_daemon.vfx.compile import compile_design, packed_header


def ramp():
    return dict(type="axes", u=[[0, 0], [1, 1]], v=1)


def stack(*operations, base=None):
    return dict(type="stack", base=ramp() if base is None else base, operations=list(operations))


def graph(mask):
    design = synthetic("shield")["graph"]
    row = next(row for row in design["layers"] if row.get("look"))
    row["look"]["mask"] = mask
    return design, row


def step(kind, write="value", **values):
    return dict(apply=dict(type=kind, **values), write=write)


@pytest.mark.parametrize("mode,want", [
    ("replace", .4), ("add", 1), ("subtract", .35), ("multiply", .3),
    ("screen", .85), ("min", .4), ("max", .75), ("difference", .35),
])
def test_blend_applies_opacity_only_to_the_chosen_channel(mode, want):
    field = stack(step("blend", mask=dict(type="full"), mode=mode, levels=.4, opacity=.5),
                  base=dict(type="axes", u=.75, v=1))
    v, order, relief = images._stack(field, 3)
    np.testing.assert_allclose(v, (.75 + want) * .5)
    np.testing.assert_allclose(relief, .75)
    np.testing.assert_allclose(order[:, 0], 1 - (np.arange(images.SIZE) + .5) / images.SIZE)


def test_order_and_bypass_do_not_reseed_other_patterns():
    detail = dict(type="valueNoise", grid=[8, 32], seed=911)
    multiply = step("blend", "value", mask=detail, mode="multiply")
    reverse = step("remap", "value", levels=[[0, 1], [1, 0]])
    a, b = stack(multiply, reverse), stack(reverse, multiply)
    first, second = images._stack(a, 9), images._stack(b, 9)
    assert not np.array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[2], second[2])
    reverse["bypass"] = True
    np.testing.assert_array_equal(images._stack(a, 19)[0], images._stack(b, 2)[0])
    assert images.mask_png(a, 19, {}) == images.mask_png(stack(multiply), 2, {})
    del detail["seed"]
    assert images.mask_png(a, 19, {}) != images.mask_png(a, 2, {})


def test_uv_transforms_use_player_axes_and_do_not_accidentally_wrap_clipped_values():
    turn = step("transform", "value", tiles=[1, 1], offset=[0, 0], rotation=90, wrap="repeat")
    masked = step("blend", "reveal", mode="replace", mask=ramp(),
                  mapping=dict(tiles=[1, 1], offset=[.25, 0], rotation=0, wrap="clip"))
    slide = step("displace", "relief", mask={"type": "full"}, distance=[.5, 0], wrap="repeat")
    value, reveal, relief = images._stack(stack(turn, masked, slide), 0)
    x = (np.arange(images.SIZE) + .5) / images.SIZE
    np.testing.assert_allclose(value[:, 0], 1 - x)
    np.testing.assert_allclose(reveal[0], np.maximum(x - .25, 0))
    np.testing.assert_allclose(relief[0], (x - .25) % 1)
    a = images._stack(stack({**turn, "write": "all"}), 0)
    np.testing.assert_allclose(a[0], a[2])


def test_tileable_noise_stays_continuous_at_the_border_and_handles_subpixel_lattices():
    data = images.value_noise(np.random.default_rng(5), 512, 17, 11)
    assert np.max(np.abs(data[:, 0] - data[:, -1])) < 1e-4
    assert np.max(np.abs(data[0] - data[-1])) < 1e-4
    # Memory proportional to sampled pixels, never allocate this whole lattice.
    big = images.value_noise(np.random.default_rng(6), 24, 9_000_000, 7_000_000)
    assert big.shape == (24, 24) and np.all(np.isfinite(big)) and 0 <= big.min() < big.max() <= 1


def test_saved_design_and_native_package_use_the_same_single_baked_picture():
    noise = dict(type="valueNoise", grid=[40, 4], seed=19)
    field = stack(step("blend", "relief", mode="replace", mask=noise),
                  step("displace", "all", mask=noise, distance=[.3, -.2], wrap="repeat"),
                  step("remap", "reveal", levels=[[0, 1], [1, 0]]))
    g, row = graph(field)
    layer = row["id"]
    row["look"].update(mapping=dict(tiles=[2, 3], rotation=0, offset=[[0, [0, 0]], [1, [0, .5]]], wrap="repeat"))
    old = copy.deepcopy(g)
    compiled = compile_design(json.loads(json.dumps(g)))
    assert g == old
    draw = next(d for phase in compiled.header["phases"] for d in phase["draws"] if d["layer"] == layer)
    name = draw["look"]["mask"]
    assert compiled.images[name] == images.mask_png(field, g["design"]["seed"], {})
    assert packed_header(compiled.pack())["phases"] == compiled.header["phases"]
    with Image.open(io.BytesIO(compiled.images[name])) as png:
        raw = np.array(png)
    assert raw.shape == (images.SIZE, images.SIZE, 4)
    assert all(np.ptp(raw[..., c]) > 0 for c in range(4))


@pytest.mark.parametrize("change", [dict(type="image"), dict(type="albedo"), dict(type="stack"),
                                     dict(type="valueNoise", grid=[0, 1]), dict(type="valueNoise", grid=[1.5, 9])])
def test_bad_or_recursive_operands_report_their_location(change):
    g, _ = graph(stack(step("blend", "all", mode="multiply", mask=change)))
    with pytest.raises(SpecError, match=r"operations\[0\]\.apply\.mask"):
        compile_design(g)


def test_report_preserves_native_seams_and_subbyte_coverage():
    # A jump contained entirely in the fine coverage channel would be lost by resizing to the contact sheet.
    v = np.zeros((3, 1301))
    v[1, -1] = 1 / (images.FAINT * 255)
    png = images._pattern_png(v, np.full_like(v, 1), np.zeros_like(v))
    report, sheet = images._pattern_report(png, False, 1, 1, 0)
    assert report["columns"] == ["value", "reveal", "relief"]
    assert report["size"] == [1301, 3]
    jump = report["seams"]["value"]["u"]
    assert jump == pytest.approx({"mean": v[1, -1] / 3, "peak": v[1, -1]})
    assert report["seams"]["reveal"]["u"]["peak"] == 0
    assert report["seams"]["value"]["v"]["peak"] == 0
    with Image.open(io.BytesIO(sheet)) as view:
        assert view.size == (images.SIZE * 3, images.SIZE * 2)
        assert view.getpixel((images.SIZE + 2, 0)) == (255, 255, 255, 255)


def test_explicit_flipbook_cell_uses_premultiplied_channels_and_shows_straight_srgb():
    g, row = graph(dict(type="image", texture="page", grid=[2, 2], cycles=1))
    from core_daemon.vfx_textures import data_url
    pixels = np.zeros((8, 8, 4))
    pixels[4:, :4] = [1, 0, 0, .5]
    pixels[4:, 4:] = [0, 1, 0, 1]
    g["textures"] = {"page": dict(rgba=True, prompt="sheet", url=data_url(images._png(pixels)))}
    compiled = compile_design(g)
    query = dict(layer=row["id"])
    for bad in [query, dict(query, cell=-1), dict(query, cell=4), dict(query, cell=True)]:
        with pytest.raises(SpecError, match=r"patterns\[0\]\.cell"):
            list(images.patterns(compiled, [bad], graph=g))
    (facts, sheet, paths), = images.patterns(compiled, [dict(query, cell=2)], graph=g)
    assert list(paths) == []
    assert facts["columns"] == ["rgb", "value"]
    assert facts["cell"] == 2 and facts["layer"] == row["id"]
    assert facts["seams"]["rgb"]["u"]["peak"] == 0
    with Image.open(io.BytesIO(sheet)) as view:
        assert view.getpixel((images.SIZE // 2, images.SIZE // 2)) == (255, 0, 0, 128)
        assert view.getpixel((images.SIZE + 1, images.SIZE + 1)) == (128, 128, 128, 255)


@pytest.mark.parametrize("bad", [None, {}, [False], [{}], [{"layer": "absent"}], [{"layer": []}]])
def test_pattern_queries_fail_closed(bad):
    g, _ = graph(ramp())
    with pytest.raises(SpecError, match="patterns"):
        list(images.patterns(compile_design(g), bad, graph=g))


def source(channel, key="source"):
    return dict(type="pixels", texture=key, channel=channel)


@pytest.mark.parametrize("channel, index", [("red", 0), ("green", 1), ("blue", 2), ("alpha", 3), ("value", None)])
def test_stack_reads_the_explicit_plane_and_changes_with_the_source(channel, index):
    from core_daemon.vfx_textures import data_url

    m = stack(step("remap", "all", levels=[[0, 0], [1, 1]]), base=source(channel))
    rgba = np.array([32, 67, 146, 92], dtype=np.uint8)
    a = np.broadcast_to(rgba, (images.SIZE, images.SIZE, 4)).copy()
    a[:64, :64, :] = [180, 54, 12, 0]
    def bake(data):
        url = data_url(images._png(data / 255))
        png = images.mask_png(m, 11, dict(source=dict(url=url, rgba=True)))
        with Image.open(io.BytesIO(png)) as pic:
            return np.asarray(pic)
    v = bake(a)
    assert np.max(np.abs(v[..., 0].astype(int) - v[..., 2])) <= 1
    target = a[..., index] if index is not None else (a[..., :3] @ [.2126, .7152, .0722]) * (a[..., 3] / 255)
    np.testing.assert_allclose(v[..., 2], target, rtol=0, atol=.5001)
    assert not np.array_equal(bake(255 - a)[..., 2], v[..., 2])


def test_stack_uses_the_same_ribbon_axes_as_a_single_picture_and_keeps_source_identity():
    from vfx_designs import ramp as grey
    picture = dict(source={"url": grey()})
    img = dict(type="image", texture="source", grid=[1, 1], cycles=1)
    m = stack(step("blend", "all", mask=source("value"), mode="replace", opacity=0), base=source("value"))
    for orientation in [None, 0, 1]:
        a, b = [np.asarray(Image.open(io.BytesIO(images.mask_png(field, 1, picture, along=orientation)))) for field in (img, m)]
        np.testing.assert_array_equal(a[..., 2], b[..., 2])


def test_disabled_and_shared_texture_references_survive_component_isolation_and_assembly():
    from core_daemon import vfx_textures
    from core_daemon.vfx import design, schema
    from core_daemon.workflow.vfx_steps.steps import _scoped
    from vfx_designs import ramp as grey

    operation = step("blend", "relief", mode="multiply", mask=source("alpha", "second"))
    g, row = graph(stack({**operation, "bypass": True}, base=source("red")))
    g["textures"] = {name: {"url": grey(), "prompt": name} for name in ["source", "second"]}
    compile_design(g)
    assert schema.texture_names(row) == {"source", "second"}
    for name in g["textures"]:
        assert vfx_textures.asked_of(g["layers"], name)[0] == [1, 1]
    same = copy.deepcopy(g)
    beside = next(r for r in same["layers"] if r["id"] == "foot")
    beside["look"]["mask"] = copy.deepcopy(row["look"]["mask"])
    same["textures"]["source"]["prompt"] = "shared change"
    before = copy.deepcopy(same)
    before["textures"]["source"]["prompt"] = "kept"
    assert design.strayed(before, same, {row["id"]})
    output = design.alone(g, {l["id"]: "first" for l in g["layers"]}, [{"id": "isolated", "components": ["first"]}])
    assert output["isolated"]["textures"] == g["textures"]
    moved, entries, ids = _scoped(dict(id="part", locked=False), dict(graph=g, textures=g["textures"]), set())
    other = next(layer for layer in moved["layers"] if layer["id"] == ids[row["id"]])
    assert schema.texture_names(other) == set(entries) == set(moved["textures"])
    assert set(entries).isdisjoint(g["textures"])
    compile_design(moved)
    assert schema.texture_names(row) == {"source", "second"}
    del moved["textures"][other["look"]["mask"]["base"]["texture"]]
    with pytest.raises(SpecError, match=r"base\.texture"):
        compile_design(moved)


def test_rgba_filters_keep_colour_and_the_resolution_of_the_original_picture():
    from core_daemon.vfx_textures import data_url
    field = dict(type="image", texture="ink", grid=[1, 1], cycles=1, operations=[
        step("blend", "alpha", mask=source("green"), mode="multiply"),
        step("remap", "red", levels=[[0, 1], [1, 0]]),
    ])
    g, row = graph(field)
    paint = np.broadcast_to([0., .5, 1., 1.], (701, 701, 4))
    ramp = np.broadcast_to([0., .25, 0., 1.], (8, 8, 4))
    g["textures"] = {name: {"url": data_url(images._png(arr)), "rgba": True} for name, arr in zip(("ink", "source"), (paint, ramp))}
    from core_daemon.vfx import schema
    assert schema.texture_names(row) == {"ink", "source"}
    compiled = compile_design(g)
    draw = next(d for phase in compiled.header["phases"] for d in phase["draws"] if d["layer"] == row["id"])
    assert draw["look"]["rgba"]
    actual = np.asarray(Image.open(io.BytesIO(compiled.images[draw["look"]["mask"]])))
    assert actual.shape == (701, 701, 4)
    assert (actual == [64, 14, 64, 64]).all()
    for item in field["operations"]:
        item["bypass"] = True
    unprocessed = images.mask_png(field, 1, g["textures"])
    field.pop("operations")
    assert unprocessed == images.mask_png(field, 1, g["textures"])


def test_each_atlas_cell_wraps_independently_even_on_a_partial_strip():
    from core_daemon.vfx_textures import data_url
    # An odd-sized page has cells with different widths. Every last strip is shorter.
    image = np.zeros((1023, 1023, 4))
    image[..., 3] = 1
    image[:, :512, 0] = 1
    image[:, 512:, 1] = 1
    image[:, :512, 2] = 1
    textures = dict(page=dict(url=data_url(images._png(image)), rgba=True))
    mask = dict(type="image", texture="page", grid=[2, 1], cycles=1)
    before = images.mask_png(mask, 2, textures)
    mask["operations"] = [step("transform", "all", tiles=[2, -3], offset=[.17, .23], rotation=31, wrap="repeat"),
                          step("displace", "rgb", mask=ramp(), distance=[.22, -.1], wrap="repeat")]
    assert images.mask_png(mask, 2, textures) == before
    portrait = dict(page=dict(url=data_url(images._png(image.transpose(1, 0, 2))), rgba=True))
    single_column = {**mask, "grid": [1, 2]}
    assert images.mask_png(single_column, 2, portrait) == images.mask_png({k: v for k, v in single_column.items() if k != "operations"}, 2, portrait)
    mask["operations"] = [step("blend", "alpha", mask=ramp(), mode="replace")]
    actual = np.asarray(Image.open(io.BytesIO(images.mask_png(mask, 2, textures))))
    assert (actual[:, 0, 3] == 0).all() and (actual[:, 511, 3] == 255).all()
    assert (actual[:, 512, 3] == 0).all() and (actual[:, -1, 3] == 255).all()


def test_independent_writes_when_base_shares_all_planes_and_transform_spans_strips():
    tile = dict(type="valueNoise", grid=[17, 11], seed=181)
    field = stack(step("remap", "value", levels=0), base=tile)
    a, b, c = images._stack(field, 1)
    assert not np.any(a) and np.any(b)
    np.testing.assert_array_equal(b, c)
    h, w = 770, 1201
    original = np.broadcast_to(np.arange(h, dtype=float)[:, None] / h, (h, w)).copy()
    values = {"red": original.copy()}
    images._operate(values, [step("transform", "red", tiles=[1, -1], offset=[0, 0], rotation=0, wrap="clip")], 1, {}, None)
    np.testing.assert_allclose(values["red"], original[::-1], atol=1e-12, rtol=0)


@pytest.mark.parametrize("kind,more", [("bend", {}), ("straighten", {"wrap": "clip"})])
def test_arc_length_uses_cell_aspect_and_preserves_every_plane_on_a_straight_path(kind, more):
    # The right-hand cell is wider by a pixel. Test both exact identity and an independent flip.
    h, w = 321, 941
    src = np.arange(h * w, dtype=float).reshape(h, w) / (h * w)
    for area in (src[:, :470], src[:, 470:]):
        op = step(kind, "all", path=[[.5, 0], [.5, .1], [.5, 1]], width=area.shape[1]/h, smooth=False, **more)
        values = {"red": area.copy(), "alpha": 1 - area}
        images._operate(values, [op], 0, {}, None)
        np.testing.assert_allclose(values["red"], area, atol=1e-12, rtol=0)
        np.testing.assert_allclose(values["alpha"], 1 - area, atol=1e-12, rtol=0)
        op["apply"]["path"].reverse()
        images._operate(values, [op], 0, {}, None)
        np.testing.assert_allclose(values["red"], area[::-1, ::-1], atol=1e-12, rtol=0)


def test_arc_length_mapping_of_an_atlas_stays_inside_each_frame_and_respects_flat_caps():
    # A horizontal path, narrower than each cell. A point beyond either end lies outside.
    src = np.zeros((90, 321))
    src[:, :160] = .3
    src[:, 160:] = .8
    values = {"alpha": src.copy(), "red": src.copy()}
    op = step("bend", "alpha", path=[[.25, .5], [.75, .5]], width=.5, smooth=False)
    images._operate(values, [op], 0, {}, None, grid=(2, 1))
    np.testing.assert_array_equal(values["red"], src)
    for block, value in ((values["alpha"][:, :160], .3), (values["alpha"][:, 160:], .8)):
        assert np.all(block[:, 0] == 0) and np.all(block[:, -1] == 0)
        assert np.all(block[:22] == 0) and np.all(block[68:] == 0)
        np.testing.assert_allclose(block[23:67, 42:118], value, atol=1e-12, rtol=0)


def test_distance_tracks_unequal_lengths_corner_width_and_straightened_pixels():
    line = [[.25, .125], [.25, .625], [.5, .625]]
    strip = images._PathUV({"path": line, "width": [[0, .125], [1, .375]], "smooth": False}, 2.)
    # Physical lengths are equal, as even on a 2:1 surface each section spans half the image height.
    np.testing.assert_allclose(strip.distance, [0, .5, 1])
    points = np.meshgrid([.5, .75], [.75, .25])
    xy = strip.straighten(points)
    np.testing.assert_allclose(xy[0], [[.375, .375], [.25, .2734375]])
    np.testing.assert_allclose(xy[1], [[.625, .546875], [.375, .375]])
    uv = np.meshgrid([.25, .2734375, .375], [.625, .546875, .375])
    across, along = strip.bend(uv)
    np.testing.assert_allclose(across[[0, 1, 2], [0, 2, 1]], [.5, .75, .75])
    np.testing.assert_allclose(along[[0, 1, 2], [0, 2, 1]], [.5, .75, .25])


def test_crossing_at_the_same_distance_obeys_path_direction():
    strip = images._PathUV(dict(path=[[.25, .25], [.75, .75], [.25, .75], [.75, .25]],
                                width=.1, smooth=False), 1)
    u, v = strip.bend(np.meshgrid([.5], [.5]))
    assert u.item() == pytest.approx(.5) and v.item() == pytest.approx(strip.distance[1]/2)


def test_curved_pattern_round_trip_ships_the_baked_bytes_and_keeps_the_source_design():
    fields = dict(path=[[.42, .08], [.54, .3], [.45, .65], [.55, .92]],
                  width=[[0, .12], [.5, .24], [1, .08]], smooth=True)
    mask = stack(step("bend", "all", **fields), step("straighten", "value", **fields, wrap="clip"))
    g, row = graph(mask)
    original = copy.deepcopy(g)
    compiled = compile_design(json.loads(json.dumps(g)))
    draw = next(d for p in compiled.header["phases"] for d in p["draws"] if d["layer"] == row["id"])
    made = compiled.images[draw["look"]["mask"]]
    assert made == images.mask_png(mask, g["design"]["seed"], {}) and original == g
    values = np.asarray(Image.open(io.BytesIO(made)))[:, :, 0] / 255
    expected = (np.arange(images.SIZE) + .5) / images.SIZE
    error = np.abs(values - expected[None, :])
    assert np.quantile(error[8:-8, 32:-32], .99) < .01


@pytest.mark.parametrize("change,field", [
    (dict(path=[[.2, .2]]), ".path"), (dict(path=[[.3, .5], [.3, .5]]), ".path[1]"),
    (dict(width=0), ".width"), (dict(width=[[0, .1], [1, 0]]), ".width"),
    (dict(smooth="yes"), ".smooth"),
])
def test_degenerate_mapping_reports_the_exact_operation(change, field):
    op = step("bend", "all", path=[[.5, .2], [.4, 1]], width=.5, smooth=False)
    op["apply"].update(change)
    g, row = graph(stack(op))
    with pytest.raises(SpecError) as err:
        compile_design(g)
    assert ".look.mask.operations[0].apply" + field in str(err.value)


@pytest.mark.parametrize("dimension", [0, 1])
def test_narrow_bend_integrates_stripes_in_length_and_width(dimension):
    src = np.indices((192, 192))[dimension].astype(float) % 2
    values = {"red": src.copy()}
    narrow = dict(path=[[.5, .25], [.5, .75]], width=1/6, smooth=False)
    images._operate(values, [step("bend", "red", **narrow)], 0, {}, None)
    np.testing.assert_allclose(values["red"][48:144, 80:112], .5, atol=1e-10, rtol=0)
    assert values["red"][:, :80].max() == 0


@pytest.mark.parametrize("op", [
    step("bend", "all", path=[[.5, 0], [.5, 1]], width=.5, smooth=False),
    step("straighten", "all", path=[[.5, 0], [.5, 1]], width=.5, smooth=False, wrap="clip"),
    step("transform", "all", tiles=[1, 1], offset=[.5/128, 0], rotation=0, wrap="clip"),
])
def test_combined_resampling_has_no_fringe_from_invisible_colours(op):
    alpha = np.indices((128, 128))[1].astype(np.float32) % 2
    values = {"red": 1 - alpha, "green": alpha * .7, "blue": alpha * .1, "alpha": alpha}
    images._operate(values, [op], 0, {}, None)
    visible = values["alpha"] > .01
    assert np.any(visible & (values["alpha"] < .9))
    np.testing.assert_allclose(values["red"][visible], 0, atol=1e-6)
    np.testing.assert_allclose(values["green"][visible], .7, atol=1e-6)
    np.testing.assert_allclose(values["blue"][visible], .1, atol=1e-6)


def test_path_exposure_is_in_the_space_of_each_step_and_skips_bypassed_maps():
    plain = dict(path=[[.5, .125], [.5, .5], [.5, .875]], width=.5, smooth=True)
    crossing = dict(path=[[.1, .1], [.9, .9], [.1, .9], [.9, .1]], width=.1, smooth=False)
    op = step("bend", "all", **crossing)
    g, row = graph(stack(dict(op, bypass=True), step("straighten", "value", **plain, wrap="clip"), op))
    (facts, _, paths), = images.patterns(compile_design(g), [dict(layer=row["id"])], graph=g)
    (straight, _), (turn, png) = paths
    assert facts["size"] == [512, 512]
    assert straight == dict(index=1, covered=256 * 384, overlaps=0)
    assert turn["index"] == 2 and 0 < turn["overlaps"] < turn["covered"]
    view = np.asarray(Image.open(io.BytesIO(png)))
    assert view[256, 256] == 2 and view[0, 0] == 0 and view[128, 128] == 1
    assert (view == 2).sum() == turn["overlaps"]
    assert (view >= 1).sum() == turn["covered"]
