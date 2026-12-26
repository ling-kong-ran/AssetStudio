"""Pictures of whole scenes: the set around them, the camera of the shot, and the interfaces over them."""
import base64
import io
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scene_fixtures import CORNERS, actor, box, effect, projected, scene, shot
from ui_documents import ALL
from vfx_designs import synthetic

from core_daemon import ui_vector
from core_daemon.api import create_app
from core_daemon.scene_design import camera, look, schema, sets, sky
from core_daemon.scene_design.color import encoded
from core_daemon.store import Problem, Store
from core_daemon.ui_design import look as interface
from core_daemon.vfx.compile import compile_design

SIZE = (.6, 1.4, .4)
CRATE = box(SIZE, grey=.2)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return Store(tmp_path_factory.mktemp("look"))


@pytest.fixture(scope="module")
def crate(store):
    return store.import_bytes(CRATE, "crate")["id"]


def drawn(store, made, frames=(0,), files=None, **more):
    """Pictures as numbers, one for each frame."""
    track = camera.bake(store, made)
    files = {row["id"]: CRATE for row in made["actors"]} if files is None else files
    got = look.stills(store, made, track, files, list(frames), **more)
    return track, [np.asarray(Image.open(io.BytesIO(got[f])).convert("RGB"), float) for f in frames]


@pytest.mark.parametrize("frame, framing", [((1280, 720), {"side": 35, "tilt": 12}), ((900, 1200), {"side": -70, "tilt": -4, "mm": 85})])
def test_the_picture_is_what_the_shot_computed(store, crate, frame, framing, page_browser):
    made = scene([actor("crate", crate, x=2, y=.3, z=-1, rotation=20, scale=1.5, pivot=[.1, 0, 0])], [shot(**framing)], frame=dict(zip(("width", "height"), frame)))
    # The same light from everywhere and no floor in the way: only the box changes the picture, and it is darker all over.
    made["set"].update(sky={"type": "colors", "top": "#ffffff", "horizon": "#ffffff", "ground": "#ffffff", "strength": 250}, lights=[],
                       ground={"material": {"color": "#ffffff", "rough": 1, "metal": 0}, "size": 1})
    track, (full,) = drawn(store, made, width=320)
    _, (empty,) = drawn(store, made, files={}, width=320)
    high, wide = full.shape[:2]
    assert (wide, high) == (320, round(320 * frame[1] / frame[0]))
    turn, where = np.radians(20), (CORNERS * SIZE - [SIZE[0] / 2, 0, SIZE[2] / 2] - [.1, 0, 0]) * 1.5
    x, y, z = where.T
    corners = np.stack([x * np.cos(turn) + z * np.sin(turn) + 2, y + .3, z * np.cos(turn) - x * np.sin(turn) - 1], 1)
    seen = (projected(track, 0, corners) * [1, -1] + 1) / 2 * [wide, high]
    rows, columns = np.nonzero(np.abs(full - empty).max(2) > 5)
    assert [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1] == pytest.approx([*seen.min(0), *seen.max(0)], abs=2)


def test_interfaces_lie_over_the_picture_as_in_a_game(store, crate, page_browser):
    doc = ui_vector.save_document(store, ALL["settings"]())
    row = {"id": "menu", "projectId": doc["projectId"], "artboardId": "settings", "from": 10, "to": 20, "order": 0}
    made = scene([actor("crate", crate)], [shot()], frame={"width": 1000, "height": 1000}, ui=[row])
    _, (before, over, after) = drawn(store, made, (9, 10, 20), width=480)
    assert np.abs(before - after).max() < 3
    # An artboard of 1920 x 1080 is laid out anew for 1920 x 1920, and what it measures there is a quarter as large here.
    with interface.view(store, doc) as view:
        rects = {node["id"]: node["rect"] for node in view.measure("settings", size=(1920, 1920))["nodes"]}
    for name, color in (("card", (255, 255, 255)), ("speech-switch", (15, 107, 92))):
        left, top, wide, high = (v / 4 for v in rects[name])
        assert over[round(top + high / 2), round(left + (4 if name == "speech-switch" else wide - 3))] == pytest.approx(color, abs=3), name
    made["ui"][0]["artboardId"] = "gone"
    with pytest.raises(Problem, match="gone") as err:
        drawn(store, made)
    assert err.value.status == 404


def test_what_an_interface_is_drawn_without_is_said(store):
    gone = "0123456789abcdef.png"
    doc = ALL["recipes"]()
    rows = [{"id": "menu", "projectId": ui_vector.save_document(store, doc)["projectId"], "artboardId": doc["artboards"][0]["id"], "from": 1, "to": 2, "order": 0}]
    assert look.lacking(store, rows) == look.lacking(store, []) == []
    doc = json.loads(json.dumps(doc).replace('"id": "photo"', f'"id": "photo", "asset": "{gone}"'))
    rows[0]["projectId"] = ui_vector.save_document(store, doc)["projectId"]
    said, = look.lacking(store, rows)
    assert gone in said


def test_a_picture_of_the_view_gets_its_interfaces_as_a_still_has_them(store, crate, page_browser):
    doc = ALL["settings"]()
    # What lies behind a screen in the interface workshop is no part of it. What shows through it is the scene, blurred.
    doc["artboards"][0].update(backdrop="#FF0000")
    doc["artboards"][0]["root"].update(fill="#20304080", blur=30)
    row = {"id": "menu", "projectId": ui_vector.save_document(store, doc)["projectId"], "artboardId": "settings", "from": 1, "to": 2, "order": 0}
    made = scene([actor("crate", crate)], [shot()], ui=[row])
    _, (bare, still) = drawn(store, made, (0, 1), width=400)
    sent = io.BytesIO()
    Image.fromarray(bare.astype(np.uint8)).save(sent, "PNG")
    client = TestClient(create_app(store, token="t"), headers={"Authorization": "Bearer t"})
    body = {"ui": made["ui"], "frame": 1, "picture": "data:image/png;base64," + base64.b64encode(sent.getvalue()).decode()}
    answer = client.post("/production/scene/interfaces", json=body)
    assert answer.status_code == 200, answer.text
    assert np.abs(np.asarray(Image.open(io.BytesIO(answer.content)).convert("RGB"), float) - still).max() < 4
    assert np.abs(still - bare).mean() > 10
    wrong = client.post("/production/scene/interfaces", json={**body, "ui": [{**row, "artboardId": 3}]})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "SCENE_FORMAT")


def test_rows_without_a_file_are_left_out_with_what_they_hold(store, crate, page_browser):
    held = effect("held", "shield", socketBinding={"actorId": "crate", "boneName": schema.WHOLE, "mode": "follow"})
    made = scene([actor("crate", crate)], [shot(tilt=10)], items=[held, effect("free", "projectile_impact", x=.8)], frames=60)
    packed = {name: compile_design(synthetic(design)["graph"]).pack() for name, design in (("held", "shield"), ("free", "projectile_impact"))}
    alone, both, orphan = (drawn(store, made, (20,), files, width=240)[1][0] for files in (
        {"free": packed["free"]}, {"crate": CRATE, **packed}, packed))
    assert np.abs(orphan - alone).max() < 3 and np.abs(both - alone).max() > 40


@pytest.mark.parametrize("rough, height, side", [(.85, 3, 0), (.85, 3, 180), (.4, 30, 90)])
def test_the_ground_goes_on_behind_its_rim(store, page_browser, rough, height, side):
    """Where the ground of a set ends, the picture of the sky goes on with it: no step, whatever it mirrors."""
    made = scene([], [shot(pose={"position": [0, 1.7, 0], "target": [0, 1, 10]})])
    made["set"].update(sky={"type": "air", "sun": {"height": height, "side": side}, "haze": .3, "strength": 1}, lights=[], finish={"exposure": 13 if height > 10 else 9.5},
                       ground={"material": {"color": "#8a8078", "rough": rough, "metal": 0}, "size": 60})
    track, (seen,) = drawn(store, made, files={}, width=320)
    far = np.array([[-.3, 0, d] for d in (10, 14, 18, 34, 45, 60)])  # the rim is at 30 metres
    rows = ((1 - projected(track, 0, far)[:, 1]) / 2 * len(seen)).round().astype(int)
    levels = seen[rows, 100:220].mean(1)
    steps = np.abs(np.diff(levels, axis=0)).max(1)
    assert steps[2] < 1.5 * max(steps[1], steps[3]) + 3, levels.round()


def test_a_side_gets_the_light_of_all_that_it_faces(store, crate, page_browser):
    """Matt sides under a dusk that is bright on one side look as they do under an even sky that sends each of them as much."""
    cube = box([1, 1, 1], grey=.8)
    made = scene([actor("crate", crate, y=3)], [shot(pose={"position": [2.4, 5.5, 3], "target": [0, 3.5, 0]})])
    white, black = ({"material": {"color": color, "rough": 1, "metal": 0}, "size": 1} for color in ("#ffffff", "#000000"))
    up, around = np.meshgrid(sky.UP, sky.ROUND, indexing="ij")
    ways = np.stack([np.cos(up) * np.cos(around), np.sin(up), np.cos(up) * np.sin(around)])
    pixel = np.cos(up) * (np.pi / sky.HEIGHT) * (2 * np.pi / sky.WIDTH)

    def sides(**look_):
        made["set"].update(lights=[], **look_)
        track, (seen,) = drawn(store, made, files={"crate": cube}, width=240)
        middles = projected(track, 0, np.array([[.5, 3.5, 0], [0, 4, 0], [0, 3.5, .5]]))
        places = ((middles * [1, -1] + 1) / 2 * seen.shape[1::-1]).round().astype(int)
        return np.array([seen[y - 3:y + 4, x - 3:x + 4].mean((0, 1)) for x, y in places])

    for side in (30, 210):
        dusk = {"type": "air", "sun": {"height": -4, "side": side}, "haze": .3, "strength": 1}
        built = sets.build(store, {**made["set"], "sky": dusk, "lights": [], "ground": black})
        light = cv2.imdecode(np.frombuffer(built.file("sky.hdr").read_bytes(), "u1"), cv2.IMREAD_UNCHANGED)[..., ::-1] * built.about["scale"]
        even = np.einsum("aij,ijc->ac", np.maximum(ways, 0) * pixel, light) / np.pi
        finish = {"exposure": round(float(np.log2(even.mean() * .8 / .3)), 2)}
        seen, same = sides(sky=dusk, ground=black, finish=finish), []
        for axis, one in enumerate(even):
            color = "#" + bytes((encoded(one / one.max()) * 255).round().astype(int).tolist()).hex()
            same.append(sides(sky={"type": "colors", **dict.fromkeys(("top", "horizon", "ground"), color), "strength": float(one.max())}, ground=white, finish=finish)[axis])
        assert seen == pytest.approx(np.array(same), abs=8), side


def test_engines_get_the_light_that_the_middle_of_the_set_sees(store, page_browser, light_around):
    grey = {"color": "#808080", "rough": 1, "metal": 0}
    solid = {"shape": "box", "size": [1, 1, 1], "edge": 0, "uneven": 0, "material": {**grey, "glow": {"color": "#ff0000", "strength": 5000}}, "seed": 1}
    made = {**scene()["set"], "sky": {"type": "colors", **dict.fromkeys(("top", "horizon", "ground"), "#ffffff"), "strength": 100}, "ground": {"material": grey, "size": 40},
            "lights": [], "finish": {"exposure": 6}, "solids": [{"solid": solid, "places": [{"at": [4, 1, 0]}]}]}
    seen, light = light_around(sets.build(store, made), 64), 1 / (1.2 * 2 ** 6)
    assert seen.shape == (64, 128, 3) and seen[3].mean(0) == pytest.approx([100 * light] * 3, rel=.05)
    assert abs((seen[28:36, :, 0] - seen[28:36, :, 1]).sum(0).argmax() - 64) < 6  # straight along x, as in the picture of the sky
    assert .1 < seen[-3, :, 1].mean() / (100 * light) < .35  # the ground sends back what falls on it


def test_a_lamp_over_a_corner_of_the_ground_shines_like_one_beside_it(store, page_browser):
    """A renderer without a graphics card cuts a triangle wrongly that has a corner exactly beside the camera, here a look of the lamp."""
    pose = {"position": [0, 6, 5], "target": [0, 0, 0]}
    lamp = lambda **more: {"id": "key", "type": "point", "kelvin": 5000, "strength": 400, "at": [0, .5, 0], "size": .02, "shadow": True, **more}
    set_ = lambda light: {**schema.blank()["set"], "lights": [light]}
    changed = lambda a, b: (np.abs(a - b).max(2) > 6).mean()
    over, beside = (drawn(store, scene([], [shot(pose=pose)], set=set_(lamp(at=at))), width=320)[1][0] for at in ([0, .5, 0], [.02, .5, .015]))
    assert changed(over, beside) < .01

    common = {"phase": "on", "marker": None, "start": 0, "length": 30}
    look_ = {"blend": "lit", "color": [[0, "#808080"], [1, "#808080"]], "colorBy": "life", "glow": 0, "opacity": 1, "mask": {"type": "full"}, "roughness": 1, "metallic": 0}
    body = {**common, "id": "body", "name": "body", "kind": "mesh", "position": [0, .5, 0], "scale": .4, "look": look_, "shape": {"type": "chunk", "detail": 1, "rough": 0, "stretch": [1, 1, 1], "taper": 0}}
    light = {**common, "id": "lamp", "name": "lamp", "kind": "light", "position": [0, .5, 0], "color": [[0, "#ffffff"], [1, "#ffffff"]], "intensity": 12, "range": 14, "flicker": 0, "flickerRate": 0, "shadows": True}
    phase = {"id": "on", "frames": 30, "loop": False, "repeats": 1, "fade": 0, "travel": [0, 0, 0]}
    made = scene([], [shot(pose=pose)], [effect("glow", rotation=40)], frames=30, set=set_(lamp(type="area", at=[3, 5, 3], to=[0, 0, 0], size=1, strength=200, shadow=False)))
    design = lambda *layers: compile_design({"version": 2, "design": {"radius": 2, "color": "#ffffff", "seed": 1, "phases": [phase], "markers": {}}, "layers": [*layers]}).pack()
    without, inside, free = (drawn(store, made, (10,), {"glow": design(*layers)}, width=320)[1][0] for layers in ([body], [body, light], [light]))
    assert changed(free, without) > .5 and changed(inside, without) < .01


def test_gas_is_dark_where_the_set_keeps_the_sun_away(store, page_browser):
    """A roof ends above the middle of a cloud."""
    white = [[0, "#ffffff"], [1, "#ffffff"]]
    cloud = dict(id="cloud", name="cloud", kind="volume", phase="on", marker=None, start=0, length=30, position=[0, 1.2, 0], size=[3, 2, 2],
                 field=dict(type="ellipsoid", hollow=0), detail=0, detailScale=1, drift=[0, 0, 0], scattering=dict(color=white, density=3))
    design = dict(version=2, design=dict(radius=2, color="#ffffff", seed=1, phases=[dict(id="on", frames=30, loop=True, repeats=1, fade=0, travel=[0, 0, 0])], markers={}), layers=[cloud])
    grey = {"color": "#808080", "rough": 1, "metal": 0}
    made = scene([], [shot(pose={"position": [0, 1.2, 9], "target": [0, 1.2, 0]})], items=[effect("cloud", "shield")])
    made["set"].update(sky={"type": "colors", "top": "#ffffff", "horizon": "#ffffff", "ground": "#ffffff", "strength": 100}, ground={"material": grey, "size": 40},
                       lights=[{"id": "noon", "type": "sun", "color": "#ffffff", "strength": 5000, "at": [0, 10, 0], "to": [0, 0, 0], "size": .1, "shadow": True}],
                       solids=[{"solid": {"shape": "box", "size": [8, .2, 8], "edge": 0, "uneven": 0, "material": grey, "seed": 1}, "places": [{"at": [-4, 4, 0]}]}])
    _, (seen,) = drawn(store, made, files={"cloud": compile_design(design).pack()}, width=320)
    row = seen[90].mean(-1)
    assert row[180:210].mean() > row[110:140].mean() + 60, row[100:220:10]
