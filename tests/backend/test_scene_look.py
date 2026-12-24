"""Pictures of whole scenes: the set around them, the camera of the shot, and the interfaces over them."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scene_fixtures import CORNERS, actor, box, effect, projected, scene, shot
from ui_documents import ALL
from vfx_designs import synthetic

from core_daemon import ui_vector
from core_daemon.api import create_app
from core_daemon.scene_design import camera, look, schema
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
