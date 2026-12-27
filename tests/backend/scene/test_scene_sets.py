"""Built sets: the light of the sky against what is measured outdoors, the ground as a mesh, copies, files and routes."""
import copy
import io
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from glb_fixture import GlbBuilder, read_accessor, rotation, unpack_glb
from PIL import Image
from scene_fixtures import FIGURE, PLAIN, box
from worn_model import placed_glb

from core_daemon.api import create_app
from core_daemon.i18n import use_locale
from core_daemon.materials_apart import lies, picture, shown
from core_daemon.scene_design import cells, grain, obstacles, pictures, relief, sets, sky, spread
from core_daemon.scene_design.color import LUMINANCE, XYZ_TO_RGB, linear, written
from core_daemon.store import Problem, Store
from core_daemon.workflow.edits import read_glb_bytes, write_glb_bytes

EARTH = np.array([.2, .18, .15])
STONE = (.6, .35, .5)


def grains(**more):
    return {"scale": .1, "contrast": .5, "bump": .5, "fine": .4, "lumps": 0, "seed": 3, **more}


def material(color="#8a8078", rough=.8, **more):
    return {"color": color, "rough": rough, "metal": 0, **more}


def a_set(**parts):
    """A plain set with other parts."""
    return {**copy.deepcopy(PLAIN), **parts}


def air(height, side=150, haze=.3, **more):
    return {"type": "air", "sun": {"height": height, "side": side}, "haze": haze, "strength": 1, **more}


def png(pixels, kind="PNG"):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, kind)
    return out.getvalue()


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return Store(tmp_path_factory.mktemp("sets"))


@pytest.fixture(scope="module")
def models(store):
    return {"stone": store.import_bytes(box(STONE), "stone")["id"], "figure": store.import_bytes(FIGURE.read_bytes(), "figure")["id"]}


@pytest.fixture(scope="module")
def valley(store, models):
    """The largest ground there is, with hills, haze, clouds and two rows of copies."""
    return a_set(
        sky=air(30, clouds={"cover": .4, "size": 1800, "height": 1200, "depth": 800, "seed": 1}), lights=[],
        ground={"material": material("#6b5a3f", grain=grains(lumps=.7, fill={"share": .4, "color": "#4c5a26", "rough": .9, "bump": 1})), "size": 2000,
                "relief": {"flat": 12, "height": 60, "scale": 150, "sharp": .7, "seed": 11}},
        haze={"color": "sky", "density": .001, "falloff": .01},
        spread=[{"asset": models["stone"], "count": 150, "area": [14, 90], "gather": .5, "size": [.5, 3], "sink": .2, "align": True, "seed": 3},
                {"asset": models["figure"], "count": 5, "area": [4, 9], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 4}])


@pytest.fixture(scope="module")
def studio():
    """A smooth floor that rises into a wall, lit by lamps."""
    return a_set(ground={"material": material("#e9e9ea", .4), "size": 12}, back={"radius": 6, "height": 4, "bend": 1.5, "material": material("#e9e9ea", .6)},
                 lights=[{"id": "soft", "type": "area", "kelvin": 5200, "strength": 900, "at": [-3, 3, 2], "to": [0, 1, 0], "size": 1.5, "shadow": True}])


def mesh(raw, name):
    """Every primitive of a node: material, points, normals, colours, triangles."""
    gltf, data = unpack_glb(raw)
    node = next(n for n in gltf["nodes"] if n["name"] == name)
    for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
        rows = {k: read_accessor(gltf, data, v).astype(float) for k, v in primitive["attributes"].items()}
        yield gltf["materials"][primitive["material"]], rows, read_accessor(gltf, data, primitive["indices"]).astype(int).reshape(-1, 3)


# ---------------------------------------------------------------------------------------------- the light of the sky
@pytest.mark.parametrize("height, sun, whole", [(60, 100_000, 15_200), (20, 69_000, 9_900), (5, 14_600, 5_400), (0, 0, 800), (-6, 0, 3.4), (-12, 0, .008)])
def test_a_clear_sky_gives_the_light_that_is_measured(height, sun, whole):
    """Lux of sun and sky by the clear sky of the IES handbook, and of twilight by published tables."""
    made = sky.open_air(air(height), EARTH, None)
    seen = sky.light_on_ground(made.picture) @ LUMINANCE
    assert seen == pytest.approx(whole, rel=.45 if height > -3 else 1.6)
    assert (made.sun["light"] @ LUMINANCE if made.sun and height > 0 else 0) == pytest.approx(sun, rel=.3)


def warmth(rgb):
    x, y, z = np.linalg.solve(XYZ_TO_RGB, rgb)
    return x / (x + y + z)


def test_the_sky_is_blue_overhead_and_warm_around_a_low_sun():
    towards = round((90 - 150) / 360 * sky.WIDTH + sky.WIDTH / 2) % sky.WIDTH
    low, high = (sky.open_air(air(h), EARTH, None).picture for h in (3, 50))
    for picture in (low, high):
        assert warmth(picture[0].mean(0)) < .29 < warmth(sky.horizon(picture).mean(0))
        assert picture[0].mean(0) @ LUMINANCE < sky.horizon(picture).mean(0) @ LUMINANCE
    assert warmth(sky.horizon(low)[towards]) > .42 > .36 > warmth(sky.horizon(high)[towards])


@pytest.mark.parametrize("about", [air(60), air(4), air(-8), a_set()["sky"]], ids=["day", "evening", "night", "colours"])
def test_the_written_sky_has_no_bands(about):
    made = sky.make(about, EARTH, None).picture
    read = cv2.imdecode(np.frombuffer(sets.radiance(made / 1000), "u1"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1] * 1000
    assert read.shape == (1024, 2048, 3)
    true, written = (np.log(p[:sky.HALF - 3] @ LUMINANCE) for p in (made, read))
    assert np.abs(written - true).max() < .02  # what the eye tells apart in the best case
    # Between neighbours nothing changes suddenly, and it closes all round.
    assert np.abs(np.diff(true, 3, axis=0)).max() < .012 and np.abs(np.diff(true, 2, axis=1)).max() < .002
    assert np.abs(true[:, 0] - true[:, -1]).max() < .002


def seen_in(built):
    """The picture of the sky in cd/m2, [row, column, rgb]."""
    return cv2.imdecode(np.frombuffer(built.file("sky.hdr").read_bytes(), "u1"), cv2.IMREAD_UNCHANGED)[..., ::-1] * built.about["scale"]


def panorama(store, height, side, lux):
    """A picture of the sky with a sun in it."""
    made = sky.open_air(air(height, side), EARTH, None).picture
    ways = np.stack([np.cos(sky.UP)[:, None] * np.cos(sky.ROUND), np.repeat(np.sin(sky.UP)[:, None], sky.WIDTH, 1), np.cos(sky.UP)[:, None] * np.sin(sky.ROUND)], -1)
    disc = ways @ sky.direction(height, side) > np.cos(np.radians(.6))
    pixel = np.repeat((np.cos(sky.UP) * (np.pi / sky.HEIGHT) * (2 * np.pi / sky.WIDTH))[:, None], sky.WIDTH, 1)
    made[disc] += lux / pixel[disc].sum()
    return pictures.keep(store, sets.radiance(made / 1000))["id"]


@pytest.mark.parametrize("height, side, turn", [(35, 40, 90), (12, -100, 200)])
def test_the_sun_of_a_picture_becomes_a_lamp_where_it_stands(store, height, side, turn):
    name = panorama(store, height, side, 80_000)
    built = sets.build(store, a_set(sky={"type": "picture", "asset": name, "turn": turn, "strength": 1000}, lights=[]))
    (lamp,) = built.about["lights"]
    assert (lamp["id"], lamp["type"], lamp["shadow"], built.about["notes"]) == ("sky-sun", "sun", True, [])
    assert np.array(lamp["at"]) / 1000 == pytest.approx(sky.direction(height, side + turn - 90), abs=.005)
    assert lamp["strength"] == pytest.approx(80_000, rel=.05)
    left = cv2.imdecode(np.frombuffer(built.file("sky.hdr").read_bytes(), "u1"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR) * built.about["scale"]
    assert left.max() < 1e6  # the disc has over 200 million


def test_a_picture_without_a_sun_says_so(store):
    grey = pictures.keep(store, png(np.tile(np.linspace(60, 200, 256, dtype="u1")[:, None, None], (1, 512, 3))))["id"]
    built = sets.build(store, a_set(sky={"type": "picture", "asset": grey, "turn": 0, "strength": 4000}, lights=[]))
    assert built.about["lights"] == [] and len(built.about["notes"]) == 1
    with use_locale("en"):
        assert "panorama" in sets.find(store, built.digest).about["notes"][0].lower()
        with pytest.raises(Problem, match="[a-z ]{8}"):  # also what goes wrong in another thread
            sets.build(store, a_set(sky={"type": "picture", "asset": "0123456789abcdef.png", "turn": 0, "strength": 1}))
    dark = sets.build(store, a_set(sky={"type": "picture", "asset": grey, "turn": 0, "strength": 0}, lights=[]))
    assert dark.about["lights"] == [] and not seen_in(dark).any()


def test_clouds_leave_the_sun_a_gap_until_they_close():
    layer = {"cover": .5, "size": 2000, "height": 1500, "depth": 700, "seed": 2}
    clear, open_, closed = (sky.open_air(air(40, **more), EARTH, None) for more in ({}, {"clouds": layer}, {"clouds": {**layer, "cover": 1}}))
    assert .5 < open_.sun["light"] @ LUMINANCE / (clear.sun["light"] @ LUMINANCE) <= 1 and closed.sun is None
    light = [sky.light_on_ground(s.picture) @ LUMINANCE for s in (clear, open_, closed)]
    assert light[1] > 1.5 * light[0]  # white clouds in the sun light more than blue air
    assert 5_000 < light[2] < 40_000  # an overcast day
    rough = [np.abs(np.diff(s.picture[200:400] @ LUMINANCE, axis=1)).mean() for s in (clear, open_)]
    assert rough[1] > 5 * rough[0]


# ---------------------------------------------------------------------------------------------- surfaces
@pytest.mark.parametrize("made_of, off", [(material("#c39a68", grain=grains(stretch=3)), .08), (material("#77746f", .6, grain=grains(scale=.2, lumps=1, fill={"share": .3, "color": "#33302c", "rough": .1, "bump": 0})), .08),
                                          (material(grain=grains(pieces={"size": [.7, .3], "gap": .02, "shift": .37, "uneven": 1})), .2)],  # a joint lies on the border
                         ids=["spots", "bodies", "pieces"])
def test_cells_fit_wherever_their_corners_agree(made_of, off):
    """Along a border, all cells that share its two corners show the same."""
    surface, _ = grain.surface(made_of)
    layout = cells.LAYOUT
    kinds = cells.kind(layout, np.roll(layout, -1, 1), np.roll(layout, -1, 0), np.roll(layout, -1, (0, 1)))
    assert sorted(kinds.ravel()) == list(range(16))
    for field in (surface.color @ LUMINANCE, surface.rough, surface.slope[..., 0], surface.open):
        block = field.reshape(cells.ACROSS, grain.CELL, cells.ACROSS, grain.CELL).swapaxes(1, 2)
        block = block[cells.places()[:, 0], cells.places()[:, 1]]  # [kind, row, column]
        for corners, line in ((lambda k: k >> 2, block[:, 0]), (lambda k: (k >> 3, k >> 1 & 1), block[:, :, 0])):
            for first in range(16):
                for other in range(first):
                    if corners(first) == corners(other):
                        assert np.abs(line[first] - line[other]).mean() < off * field.std()


def pictures_in(raw, made):
    """Colour, slopes and roughness of a glTF material, from 0 to 1."""
    gltf, data = unpack_glb(raw)
    for texture in (made["pbrMetallicRoughness"]["baseColorTexture"], made["normalTexture"], made["pbrMetallicRoughness"]["metallicRoughnessTexture"]):
        view = gltf["bufferViews"][gltf["images"][gltf["textures"][texture["index"]]["source"]]["bufferView"]]
        yield np.asarray(Image.open(io.BytesIO(data[view["byteOffset"]:][:view["byteLength"]]))) / 255


def test_near_and_far_send_back_what_the_material_says(store, valley):
    """As much light on the whole, whatever the distance: neither the grain nor what fills it makes a ring where one picture ends."""
    grain_, raw = valley["ground"]["material"]["grain"], sets.build(store, valley).file("set.glb").read_bytes()
    asked, pictured = written(valley["ground"]["material"]["color"]) * .6 + written(grain_["fill"]["color"]) * .4, []
    for made, rows, faces in mesh(raw, "ground"):
        if made["name"] in ("ground-0", "ground-1"):
            pictured.append(linear(next(pictures_in(raw, made))).mean((0, 1)))
            area = np.cross(*(rows["POSITION"][faces[:, i]] - rows["POSITION"][faces[:, 0]] for i in (1, 2)))[:, 1]
            tone = rows["COLOR_0"][faces].mean(1)[:, :3] / 255
            assert pictured[-1] * (tone * area[:, None]).sum(0) / area.sum() == pytest.approx(asked, rel=.3)
    assert pictured[0] == pytest.approx(pictured[1], rel=.04)


def test_the_picture_of_the_far_ground_shows_the_slopes_of_the_hills(store):
    """Turned as the mesh is, it points where the ground does, also between its vertices."""
    about = {"flat": 20, "height": 90, "scale": 300, "sharp": .5, "seed": 5}
    raw = sets.build(store, a_set(ground={"material": material(), "size": 1500, "relief": about})).file("set.glb").read_bytes()
    made, rows, faces = next(m for m in mesh(raw, "ground") if m[0]["name"] == "ground-2")
    _, slopes, _ = pictures_in(raw, made)
    at, turned, uv = (rows[k][faces].mean(1) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
    row, column = (np.minimum((uv[:, i] / 65535 * len(slopes)).astype(int), len(slopes) - 1) for i in (1, 0))
    way = slopes[row, column] * 2 - 1
    right = np.cross(np.cross(turned, [1, 0, 0]), turned)  # along the picture, on the face
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    seen = right * way[:, :1] + np.cross(turned, right) * way[:, 1:2] + turned * way[:, 2:]
    rise = relief.Relief(about, 750).slopes(at[:, [0, 2]], 1.5)
    true = np.column_stack([-rise[:, 0], np.ones(len(rise)), -rise[:, 1]]) / np.sqrt(1 + (rise**2).sum(1))[:, None]
    off = np.degrees(np.arccos(np.clip((seen * true).sum(1) / np.linalg.norm(seen, axis=1), -1, 1)))
    assert np.median(off) < 4 and np.quantile(off, .95) < 14
    level = np.degrees(np.arccos(np.clip(true[:, 1], -1, 1)))
    assert np.median(level) > 10


def test_pictures_as_material_repeat_at_their_size(store):
    checks = np.kron([[230, 60], [60, 230]], np.ones((32, 32))).astype("u1")
    name = pictures.keep(store, png(np.dstack([checks] * 3)))["id"]
    built = sets.build(store, a_set(ground={"material": material("#ff8000", .5, maps={"color": name, "rough": name, "tile": 1.5}), "size": 20}))
    made, rows, _ = next(mesh(built.file("set.glb").read_bytes(), "ground"))
    assert rows["TEXCOORD_0"] * 1.5 == pytest.approx(rows["POSITION"][:, [0, 2]], abs=1e-4)
    seen = next(pictures_in(built.file("set.glb").read_bytes(), made)) * 255
    assert [*map(int, seen[200, 200])] == pytest.approx([230, 118, 0], abs=12) and [*map(int, seen[200, 1500])] == pytest.approx([60, 30, 0], abs=12)


# ---------------------------------------------------------------------------------------------- the ground and what stands on it
@pytest.mark.parametrize("name", ["valley", "studio"])
def test_the_ground_has_no_hole_no_step_and_no_hard_edge(request, store, name):
    made = request.getfixturevalue(name)
    built = sets.build(store, made)
    raw, about = built.file("set.glb").read_bytes(), built.about
    points, faces, alpha, start = [], [], [], 0
    for material_, rows, triangles in mesh(raw, "ground"):
        fades = material_.get("alphaMode") == "BLEND"
        assert fades or (rows["COLOR_0"][:, 3] == 255).all()
        assert (rows["COLOR_0"][triangles, 3] > 0).any(1).all()  # none is there for nothing, and a normal map finds its direction on each
        sides = np.diff(rows["TEXCOORD_0"][triangles], axis=1)
        assert (sides[:, 0, 0] * sides[:, 1, 1] != sides[:, 0, 1] * sides[:, 1, 0]).all()
        points.append(rows["POSITION"])
        alpha.append(rows["COLOR_0"][:, 3])
        faces.append(triangles + start)
        start += len(points[-1])
        assert np.linalg.norm(rows["NORMAL"], axis=1) == pytest.approx(1, abs=1e-3)
    points, faces, alpha = map(np.concatenate, (points, faces, alpha))
    corners = points[faces]
    up = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1]
    assert (up > 0).all()
    far = np.hypot(points[:, 0], points[:, 2])
    half = made["ground"]["size"] / 2
    assert (alpha[far > 1.05 * max(half, 6 / .7)] == 0).all() and (alpha[far < .7 * half] == 255).all()
    # It covers the whole disc, seen from above, exactly once.
    inside = np.hypot(*corners.mean(1)[:, [0, 2]].T) < half * .6
    assert up.sum() / 2 == pytest.approx(np.ptp(points[:, 0]) * np.ptp(points[:, 2]), rel=.3)
    # Where two cells meet, no vertex stands off the edge of its neighbour.
    kept, whose = np.unique(np.round(points[:, [0, 2]], 3), axis=0, return_inverse=True)
    high = np.full(len(kept), -np.inf)
    low = -high
    np.maximum.at(high, whose.ravel(), points[:, 1])
    np.minimum.at(low, whose.ravel(), points[:, 1])
    assert (high - low).max() < .01
    ends = whose.ravel()[faces[inside]]
    edges = np.sort(np.concatenate([ends[:, [0, 1]], ends[:, [1, 2]], ends[:, [2, 0]]]), 1)
    pairs, count = np.unique(edges, axis=0, return_counts=True)
    single = pairs[count == 1]
    middles = {tuple(m) for m in np.round((kept[single[:, 0]] + kept[single[:, 1]]) / 2, 2)}
    level = (high + low) / 2
    for i in np.unique(single):
        if tuple(np.round(kept[i], 2)) in middles:
            across = single[(np.abs((kept[single[:, 0]] + kept[single[:, 1]]) / 2 - kept[i]) < .02).all(1)]
            assert level[across].mean(1) == pytest.approx(level[i], abs=.02)
    if relief := made["ground"].get("relief"):
        assert (points[far < relief["flat"], 1] == 0).all()
        assert points[:, 1].max() == pytest.approx(relief["height"], rel=.05)
    assert about["bounds"][1][1] >= points[:, 1].max() - .01


def test_the_back_rises_all_round_and_looks_inwards(store, studio):
    built = sets.build(store, studio)
    ((_, rows, faces),) = mesh(built.file("set.glb").read_bytes(), "back")
    at, normal = rows["POSITION"], rows["NORMAL"]
    corners = at[faces]
    turned = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert ((turned * (np.array([0, 2.5, 0]) - corners.mean(1))).sum(1) > 0).all() and ((normal * turned[0]).sum(1).size == len(at))
    assert np.hypot(at[:, 0], at[:, 2]).max() == pytest.approx(6, rel=.01) and at[:, 1].max() == pytest.approx(4, abs=.01)
    foot = at[:, 1] < .001
    assert np.hypot(at[foot, 0], at[foot, 2]) == pytest.approx(4.5, abs=.05) and normal[foot, 1] == pytest.approx(1, abs=.05)
    assert {n["name"]: n["shadow"] for n in built.about["nodes"]} == {"ground": True, "back": False}
    wall = sets.build(store, {**studio, "back": {**studio["back"], "bend": 0}})
    ((_, rows, _),) = mesh(wall.file("set.glb").read_bytes(), "back")
    assert np.hypot(rows["POSITION"][:, 0], rows["POSITION"][:, 2]) == pytest.approx(6, rel=.01)


@pytest.mark.parametrize("wrong", [{"flat": 30, "scale": 20}, {"flat": 5, "scale": .1}], ids=["no room", "too small"])
def test_hills_that_cannot_be_seen_are_said_and_leave_the_ground_level(store, wrong):
    built = sets.build(store, a_set(ground={"material": material(), "size": 60 if wrong["flat"] == 30 else 2000, "relief": {"height": 3, "sharp": .5, "seed": 1, **wrong}}))
    assert len(built.about["notes"]) == 1 and built.about["bounds"][1][1] == 0


def test_the_largest_ground_stays_small_enough_to_load(store, valley):
    built = sets.build(store, valley)
    assert sum(built.file(name).stat().st_size for name in sets.FILES) < 12e6


def test_ground_smaller_than_a_cell_of_its_material_is_a_disc_too(store):
    built, covered = sets.build(store, a_set(ground={"material": material(grain=grains(scale=.3)), "size": 1})), 0
    for _, rows, faces in mesh(built.file("set.glb").read_bytes(), "ground"):
        corners, alpha = rows["POSITION"][faces], rows["COLOR_0"][faces, 3] / 255
        covered += (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] / 2 * alpha.mean(1)).sum()
    assert covered == pytest.approx(np.pi * (.5 * .86) ** 2, rel=.02)  # half gone in the middle between where it begins to dissolve and its edge


def test_a_very_high_wall_does_not_run_out_of_room(store):
    fine = material(grain=grains(scale=.01))
    built = sets.build(store, a_set(back={"radius": 1.5, "height": 500, "bend": 1, "material": fine}))
    ((_, rows, _),) = mesh(built.file("set.glb").read_bytes(), "back")
    assert len(rows["POSITION"]) <= sets.backdrop.VERTICES and rows["POSITION"][:, 1].max() == pytest.approx(500, abs=.01)


def copies(raw):
    """Name of the node -> [place, turn, scale] of its copies, from the instancing of the file."""
    gltf, data = unpack_glb(raw)
    return {n["name"]: [read_accessor(gltf, data, n["extensions"][spread.INSTANCES]["attributes"][k]).astype(float) for k in ("TRANSLATION", "ROTATION", "SCALE")]
            for n in gltf["nodes"] if "extensions" in n}


def test_copies_stand_on_the_ground_clear_of_one_another(store, valley):
    raw = sets.build(store, valley).file("set.glb").read_bytes()
    dealt = copies(raw)
    stones, figures = dealt["spread-0-0-0"], dealt["spread-1-0-0"]
    assert len(stones[0]) == 150 and len(figures[0]) == 5
    far = np.hypot(stones[0][:, 0], stones[0][:, 2])
    assert 14 <= far.min() < 30 and 60 < far.max() <= 90
    assert .5 <= stones[2].min() < .8 and 2 < stones[2].max() <= 3
    reach = stones[2][:, 0] * STONE[0] / 2
    apart = np.linalg.norm(stones[0][:, None, [0, 2]] - stones[0][None, :, [0, 2]], axis=-1) + np.eye(150) * 1e3
    assert (apart > reach[:, None] + reach[None]).all()
    assert np.abs(figures[0][:, 1]).max() < 1e-6  # the middle is level
    ((_, rows, _),) = mesh(raw, "spread-0-0-0")
    assert rows["POSITION"][:, 1].min() == pytest.approx(-.2 * STONE[1]) and np.ptp(rows["POSITION"], axis=0) == pytest.approx(STONE)
    leans = [rotation(q)[1, 1] for q in stones[1]]
    assert min(leans) < .98 and [rotation(q)[1, 1] for q in figures[1]] == pytest.approx([1] * 5)
    shape = relief.Relief(valley["ground"]["relief"], valley["ground"]["size"] / 2)
    assert stones[0][:, 1] == pytest.approx(shape.height(stones[0][:, [0, 2]]), abs=1e-4)


def test_real_copies_for_engines_stand_where_the_instances_do(store, valley):
    raw = sets.build(store, valley).file("set.glb").read_bytes()
    gltf, _ = unpack_glb(spread.with_copies(raw))
    assert "extensionsUsed" not in gltf and not any("extensions" in n for n in gltf["nodes"])
    for name, (place, turn, scale) in copies(raw).items():
        nodes = [n for n in gltf["nodes"] if n["name"].rsplit("-", 1)[0] == name]
        assert len({n["mesh"] for n in nodes}) == 1
        for key, rows in (("translation", place), ("rotation", turn), ("scale", scale)):
            assert np.array([n[key] for n in nodes]) == pytest.approx(rows)
    assert sorted(gltf["scenes"][0]["nodes"]) == list(range(len(gltf["nodes"])))
    plain = sets.build(store, a_set()).file("set.glb").read_bytes()
    assert spread.with_copies(plain) == plain


def test_a_dealt_out_model_keeps_its_own_glow_and_says_what_it_loses(store, models):
    glb = GlbBuilder()
    shape = glb.primitive({"pos": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), "faces": [[0, 1, 2]]}, material=0)
    shining = {"KHR_materials_emissive_strength": {"emissiveStrength": 4}}
    raw = glb.pack([{"name": "sign", "mesh": 0}], [shape], materials=[{"emissiveFactor": [1, .5, 0], "extensions": {**shining, "KHR_materials_clearcoat": {"clearcoatFactor": 1}}}])
    row = {"count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}
    built = sets.build(store, a_set(spread=[{**row, "asset": store.import_bytes(raw, "sign")["id"]}, {**row, "asset": models["stone"]}]))
    (made, _, _), = mesh(built.file("set.glb").read_bytes(), "spread-0-0-0")
    assert made["emissiveFactor"] == [1, .5, 0] and made["extensions"] == shining
    # Its number is not in cd/m2, so whoever draws the set is told.
    assert {n["name"]: n.get("model", False) for n in built.about["nodes"]} == {"ground": False, "spread-0-0-0": True, "spread-1-0-0": True}
    note, = built.about["notes"]
    assert "KHR_materials_clearcoat" in note and "emissive" not in note


def test_the_pictures_of_a_dealt_out_model_lie_as_on_the_model_itself(store):
    """Turned, scaled, moved, and on the UV set that only the extension names."""
    model = read_glb_bytes(placed_glb(worked_in=False))
    model.gltf["materials"][2]["normalTexture"] = {"index": 2, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}
    given = write_glb_bytes(model)
    row = {"count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1, "asset": store.import_bytes(given, "panes")["id"]}
    built = sets.build(store, a_set(spread=[row]))
    made = read_glb_bytes(built.file("set.glb").read_bytes())

    def pictures_of(doc, material):
        return {name: (lies(use), picture(doc, doc.gltf["textures"][use["index"]]["source"], "")) for name, use in shown(material)}

    there = {material.get("name"): pictures_of(made, material) for material in made.gltf["materials"]}
    for material in model.gltf["materials"]:
        assert there[material["name"]] == pictures_of(model, material)
    assert "KHR_texture_transform" in made.gltf["extensionsUsed"] and not built.about["notes"]


def bent(mode: int, order) -> bytes:
    """A strip of five triangles that goes up and forward, or a fan or a list of the same ones; `mode` 0 to 3 are its points and lines."""
    glb = GlbBuilder()
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 2, 1], [1, 2, 1], [0, 3, 1]], float)
    return glb.pack([{"name": "cloth", "mesh": 0}], [{**glb.primitive({"pos": points, "faces": order}), "mode": mode}])


@pytest.mark.parametrize("mode,order,triangles", [
    (5, [0, 1, 2, 3, 4, 5, 6], [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [4, 5, 6]]),
    (6, [0, 1, 3, 2], [[1, 3, 0], [3, 2, 0]])], ids=["strip", "fan"])
def test_a_model_of_strips_or_fans_is_dealt_out_like_its_triangles(store, mode, order, triangles):
    """The same corners, wound as the format says, so that the same side is seen and lit; the camera meets the same body."""
    row = {"count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}
    made = []
    for given in (bent(mode, order), bent(4, triangles)):
        set_ = a_set(spread=[{**row, "asset": store.import_bytes(given, "cloth")["id"]}])
        built = sets.build(store, set_)
        (_, rows, faces), = mesh(built.file("set.glb").read_bytes(), "spread-0-0-0")
        assert faces.tolist() == triangles and not built.about["notes"]
        made.append((rows["POSITION"], rows["NORMAL"], next(iter(obstacles.of(store, set_).rows))[0].triangles))
    for ours, theirs in zip(*made):
        assert ours == pytest.approx(theirs)


def test_a_dealt_out_model_that_was_deleted_is_named(store):
    gone = store.import_bytes(bent(4, [0, 1, 2]), "bush")["id"]
    store.delete_asset(gone)
    made = a_set(spread=[{"count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1, "asset": gone}])
    for look in (sets.build, obstacles.of):
        with pytest.raises(Problem, match=gone) as refused:
            look(store, made)
        assert refused.value.code == "SCENE_SET"


def test_lines_and_points_of_a_dealt_out_model_are_named_and_a_model_of_nothing_else_is_refused(store):
    glb = GlbBuilder()
    shape = {"pos": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), "faces": [[0, 1, 2]]}
    parts = [glb.primitive(shape), {**glb.primitive({**shape, "faces": [0, 1, 1, 2]}), "mode": 1}]
    fence = store.import_bytes(glb.pack([{"name": "fence", "mesh": 0}, {"name": "wire", "mesh": 1}], parts), "fence")["id"]
    row = {"count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}
    note, = sets.build(store, a_set(spread=[{**row, "asset": fence}])).about["notes"]
    assert "fence" in note
    dots = a_set(spread=[{**row, "asset": store.import_bytes(bent(0, [0, 1, 2]), "dots")["id"]}])
    for look in (sets.build, obstacles.of):
        with pytest.raises(Problem, match="dots") as refused:
            look(store, dots)
        assert refused.value.code == "SCENE_SET"


def test_the_camera_knows_the_bodies_as_the_file_has_them(store, valley):
    """Their shapes are made without their pictures; where they stand and how large they are must not depend on that."""
    rock = {"shape": "ball", "size": [.9, .7, .8], "edge": 0, "uneven": .8, "material": material(grain=grains(fill={"share": .3, "color": "#4c5a26", "rough": .9, "bump": 1})), "seed": 4}
    post = {"shape": "cylinder", "size": [.4, 3, .4], "edge": .05, "uneven": 0, "material": material(), "seed": 1}
    made = a_set(ground=valley["ground"], spread=[*valley["spread"][1:], {"solid": rock, "count": 40, "area": [13, 40], "gather": .5, "size": [.5, 3], "sink": .2, "align": True, "seed": 3}],
                 solids=[{"solid": post, "places": [{"at": [20, 0, 5], "turn": [10, 20, 30]}, {"at": [-3, .5, 2]}]}])
    raw = sets.build(store, made).file("set.glb").read_bytes()
    known, rows = copies(raw), iter(obstacles.of(store, made).rows)
    names = list(dict.fromkeys(name.rsplit("-", 1)[0] for name in known))
    for name in names:
        rays, _, _, place, turn, size = next(rows)
        for ours, theirs in zip((place, turn.as_quat(), size), (known[f"{name}-0"][0], known[f"{name}-0"][1], known[f"{name}-0"][2][:, 0])):
            assert ours == pytest.approx(theirs, abs=1e-4)
        corners = np.concatenate([part["POSITION"][faces] for part in (f"{name}-{i}" for i in range(9)) if part in known for _, part, faces in mesh(raw, part)])
        assert len(corners) == len(rays.triangles) and corners == pytest.approx(rays.triangles, abs=1e-4)
    assert next(rows, None) is None and len(names) == 7


def test_a_protected_model_is_not_copied_into_a_file(store):
    ident = store.add_protected_preset_ref("paid-stone", box((1, 2, 3)), "paid stone")["id"]
    row = {"asset": ident, "count": 3, "area": [2, 9], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}
    with pytest.raises(Problem) as refused:
        sets.build(store, a_set(spread=[row]))
    assert refused.value.code == "PROTECTED_ASSET"


# ---------------------------------------------------------------------------------------------- lamps, haze and files
def test_lamps_and_haze_come_out_in_one_unit(store):
    lamps = [{"id": "a", "type": "sun", "color": "#ff0000", "strength": 500, "at": [0, 4, 3], "to": [0, 0, 0], "size": 1, "shadow": False},
             {"id": "b", "type": "spot", "kelvin": 3000, "strength": 80, "at": [1, 2, 0], "to": [0, 0, 0], "angle": 40, "range": 9, "shadow": True}]
    about = sets.build(store, a_set(lights=lamps, haze={"color": "#808080", "density": .5, "falloff": .2})).about
    red, warm = about["lights"]
    for lamp in (red, warm):
        assert np.array(lamp["color"]) @ LUMINANCE == pytest.approx(1, abs=1e-3)
    assert red["color"][1:] == [0, 0] and warm["color"][0] > warm["color"][1] > warm["color"][2]
    assert {k: warm[k] for k in ("strength", "at", "to", "angle", "range", "shadow")} == {k: lamps[1][k] for k in ("strength", "at", "to", "angle", "range", "shadow")}
    assert "size" not in warm and "kelvin" not in warm
    assert np.exp(-about["haze"]["density"]) == pytest.approx(.5) and about["haze"]["falloff"] == .2 and not about["haze"]["sky"]
    assert np.log10(about["scale"]) == round(np.log10(about["scale"]))


def test_the_same_set_gives_the_same_bytes_once(tmp_path, store, models, valley):
    built = sets.build(store, valley)
    before = {name: built.file(name).stat().st_mtime_ns for name in sets.FILES}
    again = sets.build(store, dict(reversed(valley.items())))
    assert again == built and {name: again.file(name).stat().st_mtime_ns for name in sets.FILES} == before
    for cached in sets.KEPT_PARTS:
        cached.cache_clear()
    other = Store(tmp_path)
    for raw in (box(STONE), FIGURE.read_bytes()):
        other.import_bytes(raw, "another name")
    fresh = sets.build(other, valley)
    assert fresh.digest == built.digest
    assert all(fresh.file(name).read_bytes() == built.file(name).read_bytes() for name in sets.FILES)
    assert sum(built.file(name).stat().st_size for name in sets.FILES) < 12e6
    darker = sets.build(store, {**valley, "finish": {"exposure": 3}})
    assert darker.digest != built.digest and darker.file("set.glb").read_bytes() == built.file("set.glb").read_bytes()


def test_a_seed_is_another_pattern_of_the_same_kind(store, studio):
    grown = [{**studio, "back": None, "ground": {"size": 12, "material": material(grain=grains(seed=seed))}} for seed in (1, 2)]
    for one in grown:
        del one["back"]
    first, second = ([np.asarray(made["pbrMetallicRoughness"]["baseColorTexture"]["index"]) for made, _, _ in mesh(sets.build(store, one).file("set.glb").read_bytes(), "ground")] for one in grown)
    assert first == second
    assert sets.build(store, grown[0]).file("set.glb").read_bytes() != sets.build(store, grown[1]).file("set.glb").read_bytes()


@pytest.mark.parametrize("change, place", [
    ({"sky": {"type": "air", "sun": {"height": 95, "side": 0}, "haze": .3, "strength": 1}}, "set.sky.sun.height"),
    ({"sky": {"type": "sunset"}}, "set.sky"),
    ({"ground": {"material": material(tile=2), "size": 60}}, "set.ground.material"),
    ({"lights": [{"id": "sky-sun", "type": "point", "color": "#ffffff", "strength": 1, "at": [0, 1, 0], "shadow": False}]}, "set.lights[0].id"),
    ({"lights": [{"id": f"lamp-{i}", "type": "point", "color": "#ffffff", "strength": 1, "at": [i, 1, 0], "shadow": True} for i in range(8)]}, "set.lights"),
    # Without a direction, without a surface to shine from, and with a field that another kind of lamp has.
    ({"lights": [{"id": "a", "type": "sun", "kelvin": 5000, "strength": 1, "at": [0, 2, 0], "to": [0, 2, 0], "shadow": True}]}, "set.lights[0].to"),
    ({"lights": [{"id": "a", "type": "area", "kelvin": 5000, "strength": 1, "at": [0, 2, 0], "to": [0, 0, 0], "size": 0, "shadow": True}]}, "set.lights[0].size"),
    ({"lights": [{"id": "a", "type": "point", "kelvin": 5000, "strength": 1, "at": [0, 2, 0], "angle": 40, "shadow": True}]}, "set.lights[0]"),
    ({"finish": {}}, "set.finish"),
    ({"spread": [{"count": 3, "area": [2, 9], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}]}, "set.spread[0]"),
])
def test_a_wrong_set_is_refused_with_its_place(store, change, place):
    with pytest.raises(Problem) as refused:
        sets.build(store, a_set(**change))
    assert refused.value.code == "SCENE_FORMAT" and any(p["path"].startswith(place) for p in refused.value.extra["problems"])


def test_the_routes_of_sets_and_their_pictures(tmp_path):
    client = TestClient(create_app(Store(tmp_path), token="t"), headers={"Authorization": "Bearer t"})
    about = client.post("/production/scene/set/build", json={"set": a_set()}).json()
    assert about["scale"] > 0 and client.get(about["sky"]).content[:2] == b"#?" and client.get(about["glb"]).content[:4] == b"glTF"
    assert json.loads(client.get(f"/production/scene/set/file/{about['digest']}/built.json").content)["lights"] == about["lights"]
    for path in (f"{'0' * 32}/set.glb", f"{about['digest']}/other.bin", "..%2F..%2Fcatalog/set.glb"):
        assert client.get(f"/production/scene/set/file/{path}").status_code == 404
    assert client.post("/production/scene/set/build", json={"set": a_set(finish={})}).status_code == 422
    raw = png(np.zeros((4, 8, 3), "u1"))
    kept = client.post("/production/scene/pictures", content=raw).json()
    assert (kept["width"], kept["height"], client.get(f"/production/scene/pictures/{kept['id']}").content) == (8, 4, raw)
    assert client.post("/production/scene/pictures", content=b"no picture").status_code == 422
    assert client.get("/production/scene/pictures/0123456789abcdef.png").status_code == 404
    missing = client.post("/production/scene/set/build", json={"set": a_set(sky={"type": "picture", "asset": "0123456789abcdef.hdr", "turn": 0, "strength": 1})})
    assert missing.status_code == 404
