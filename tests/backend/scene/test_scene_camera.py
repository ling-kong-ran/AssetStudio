"""Shots as baked cameras: judged by projecting the real corners of things with a pinhole camera of the test's own."""
import numpy as np
import pytest
from glb_fixture import read_accessor, rotation, unpack_glb, world_matrix
from scene_fixtures import CORNERS, FIGURE, PLAIN, actor, box, effect, eye, projected, scene, shot, walker

from core_daemon.scene_design import bounds, camera, sets
from core_daemon.store import Problem, Store

SIZES = {"cup": (.2, .2, .1), "door": (.9, 1.8, .3), "tower": (3, 12, 3)}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("cameras"))
    files = {**{name: box(size) for name, size in SIZES.items()}, "wall": box((6, 4, .2)), "figure": FIGURE.read_bytes(), "walker": walker()}
    return store, {name: store.import_bytes(raw, name)["id"] for name, raw in files.items()}


def corners(name):
    size = np.array(SIZES[name])
    return CORNERS * size - [size[0] / 2, 0, size[2] / 2]


def shares(track, frame, points):
    """(share of the picture that is filled, middle [right, up] as share of it)."""
    seen = projected(track, frame, points)
    low, high = seen.min(0), seen.max(0)
    return float((high - low).max() / 2), (low + high) / 4


def codes(track):
    return {f["code"] for f in track["findings"]}


def test_a_subject_fills_the_share_it_is_given(library, subtests):
    for name in SIZES:
        for size in [(1920, 1080), (1080, 1920), (1000, 1000)]:
            for tilt in [-30, 0, 40]:
                with subtests.test(name, size=size, tilt=tilt):
                    store, ids = library
                    made = scene([actor("a", ids[name], rotation=30, x=2)], [shot(subjects=["a"], side=35, tilt=tilt, fill=.7, offset=[.1, -.05])], frame={"width": size[0], "height": size[1]})
                    track = camera.bake(store, made)
                    a = np.radians(30)
                    fill, middle = shares(track, 0, corners(name) @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]) + [2, 0, 0])
                    assert fill == pytest.approx(.7, rel=.02)
                    assert middle == pytest.approx([.1, -.05], abs=.01)
                    place, axes, _ = eye(track, 0)
                    assert place[1] >= .049
                    # Its own front is turned by 30, the camera stands 35 further.
                    assert np.degrees(np.arctan2(axes[0, 2], axes[2, 2])) == pytest.approx(65, abs=.1)
                    looks_down = np.degrees(np.arcsin(axes[1, 2]))
                    assert looks_down == pytest.approx(tilt, abs=.1) or "GROUND" in codes(track) and tilt < looks_down


def test_pivot_and_scale_are_what_the_camera_sees(library):
    store, ids = library
    made = scene([actor("a", ids["door"], scale=2, pivot=[0, 1.8, 0], y=5)], [shot(fill=.5)])
    points = (corners("door") - [0, 1.8, 0]) * 2 + [0, 5, 0]
    assert shares(camera.bake(store, made), 0, points)[0] == pytest.approx(.5, rel=.02)


@pytest.mark.parametrize("side", [0, 75, -160])
def test_two_people_apart_are_both_in_the_picture(library, side):
    store, ids = library
    made = scene([actor("a", ids["figure"], x=-2, rotation=90, role="character"), actor("b", ids["figure"], x=2, z=1, rotation=-90, role="character")],
                 [shot(subjects=["a", "b"], side=side, tilt=5, fill=.8)])
    cast = bounds.Cast(store, made)
    everything = np.concatenate([cast.surface(name, 0).triangles.reshape(-1, 3) for name in "ab"])
    fill, middle = shares(camera.bake(store, made), 0, everything)
    assert fill == pytest.approx(.8, rel=.02) and middle == pytest.approx([0, 0], abs=.01)


def test_a_part_of_the_height_and_a_bone_can_be_the_subject(library):
    store, ids = library
    people = [actor("a", ids["figure"], role="character")]
    whole, bust, head = (camera.bake(store, scene(people, [shot(**k)])) for k in ({}, {"height": [.6, 1]}, {"subjects": [{"actor": "a", "bone": "Head"}]}))
    away = [np.linalg.norm(eye(track, 0)[0] * [1, 0, 1]) for track in (whole, bust, head)]
    assert away[0] > 1.5 * away[1] > 1.5 * away[2]
    # The line of the shoulders and the crown are the lower and the upper edge of what was asked for.
    seen = projected(bust, 0, [[0, .6 * 1.78, 0], [0, 1.78, 0]])
    assert max(abs(seen[:, 1])) <= .81 and eye(head, 0)[0][1] > 1.4


def test_a_camera_stays_or_goes_along(library):
    store, ids = library
    people = [actor("a", ids["walker"], role="character")]
    still, along = (camera.bake(store, scene(people, [shot(side=90, follow=follow, fill=.5)], frames=120)) for follow in ("start", "always"))
    assert eye(still, 0)[0] == pytest.approx(eye(still, 119)[0]) and "CUT_OFF" in codes(still)
    assert "CUT_OFF" not in codes(along)
    ways = np.array(along["position"]).reshape(-1, 3)
    assert ways[-1, 2] - ways[0, 2] == pytest.approx(4 * 119 / 120, abs=.15) and np.ptp(ways[:, 0]) < .2
    cast = bounds.Cast(store, scene(people, frames=120))
    for frame in (0, 40, 119):
        fill, middle = shares(along, frame, cast.surface("a", frame).triangles.reshape(-1, 3))
        assert .38 < fill < .51 and np.abs(middle).max() < .06


def test_cuts_blends_and_moves(library):
    store, ids = library
    made = scene([actor("a", ids["door"])], [
        shot("a", 0, side=0), shot("b", 30, side=90, tilt=20),
        shot("c", 60, side=180, blend=20),
        shot("d", 120, pose={"position": [0, 2, 9], "target": [0, 1, 0]},
             move={"to": {"lens": {"mm": 100}, "pose": {"position": [3, 2, 9], "roll": 10}}, "ease": "smooth"})])
    track = camera.bake(store, made)
    assert track["cuts"] == [30, 120] and [(s["from"], s["to"]) for s in track["shots"]] == [(0, 29), (30, 59), (60, 119), (120, 179)]
    place = lambda f: np.array(camera.at(track, f)["position"])
    assert np.allclose(place(0), place(29)) and np.linalg.norm(place(30) - place(29)) > 1
    # The blend begins at the camera before it and ends at its own.
    assert np.allclose(place(60), place(59)) and np.allclose(place(80), place(119))
    steps = np.linalg.norm(np.diff([place(f) for f in range(60, 82)], axis=0), axis=1)
    assert steps.max() < .6 and steps[10] > steps[1]
    assert place(120) == pytest.approx([0, 2, 9]) and place(179) == pytest.approx([3, 2, 9])
    assert track["fov"][120] == pytest.approx(np.degrees(2 * np.arctan(12 / 50)), abs=1e-3) and track["fov"][179] == pytest.approx(np.degrees(2 * np.arctan(12 / 100)), abs=1e-3)
    # The horizon falls to the right for a positive roll.
    low = projected(track, 179, [eye(track, 179)[0] - eye(track, 179)[1][:, 2] * 5 + [dx, 0, 0] for dx in (-1, 1)])
    assert low[1][1] < low[0][1]
    turns = np.array(track["rotation"]).reshape(-1, 4)
    assert (np.einsum("ij,ij->i", turns[1:], turns[:-1]) > -1e-6).all() and np.allclose(np.linalg.norm(turns, axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("code,things,shots", [
    ("HIDDEN", ["cup", "wall"], [shot(subjects=["cup"], tilt=5, fill=.1)]),
    ("INSIDE", ["tower"], [shot(pose={"position": [.2, 5, 0], "target": [0, 5, 9]})]),
    ("UNDERGROUND", ["door"], [shot(pose={"position": [0, -1, 5], "target": [0, 1, 0]})]),
    ("EMPTY", ["door"], [shot(pose={"position": [0, 1, 5], "target": [0, 1, 9]})]),
    ("GROUND", ["cup"], [shot(tilt=-40)]),
    ("SHORT", ["door"], [shot("a"), shot("b", 170, side=90)]),
    ("JUMP", ["door"], [shot("a", side=10), shot("b", 60, side=20)]),
    ("FAST", ["door"], [shot(side=0, move={"to": {"frame": {"side": 300}}, "ease": "linear"})]),
])
def test_findings(library, code, things, shots):
    store, ids = library
    made = scene([actor(name, ids[name], z=2 if name == "wall" else 0) for name in things], shots, frames=30 if code == "FAST" else 180)
    track = camera.bake(store, made)
    assert code in codes(track)
    (row,) = [f for f in track["findings"] if f["code"] == code]
    assert row["shotId"] in {s["id"] for s in shots} and row["what"]
    if code == "HIDDEN":
        # What it proposes is worth something: from that side nothing is in the way.
        side = int(row["what"].split("方位改成 ")[1].split("°")[0])
        made["shots"][0]["frame"]["side"] = side
        assert "HIDDEN" not in codes(camera.bake(store, made))


def body(size, *places, **more):
    return {"solid": {"shape": "box", "size": size, "edge": 0, "uneven": 0, "material": PLAIN["ground"]["material"], "seed": 1, **more}, "places": [{"at": at} for at in places]}


def test_set_can_be_chosen_before_a_subject_is_added(library):
    store, ids = library
    stage = {**PLAIN, "solids": [body([8, 4, .3], [0, 0, 2])]}
    empty = scene(shots=[shot(fill=.5)], set=stage)
    track = camera.bake(store, empty)
    assert len(track["position"]) == 3 * empty["frames"]
    assert "HIDDEN" not in codes(track)
    # The same set still blocks a real subject, including when its obstacle data is reused.
    occupied = scene([actor("a", ids["door"])], empty["shots"], set=stage)
    assert "HIDDEN" in codes(camera.bake(store, occupied))


HILLS = {"flat": 3, "height": 5, "scale": 16, "sharp": 0, "seed": 2}


@pytest.mark.parametrize("code,parts,z,framing", [
    ("HIDDEN", {"solids": [body([8, 4, .3], [0, 0, 2])]}, 0, dict(fill=.5)),  # a wall before the door
    ("INSIDE", {"solids": [body([2, 4, 2], [0, 0, 6])]}, 0, dict(pose={"position": [0, 1, 6], "target": [0, 1, 0]})),
    ("UNDERGROUND", {"ground": {**PLAIN["ground"], "relief": HILLS}}, 0, "in the hill"),
    ("HIDDEN", {"ground": {**PLAIN["ground"], "relief": HILLS}}, 0, "behind the hill"),
    ("SUNK", {"ground": {**PLAIN["ground"], "relief": HILLS}}, "on the hill", dict(fill=.5, tilt=40)),
    ("SET_UNKNOWN", {"spread": [{"asset": "gone", "count": 2, "area": [1, 5], "gather": 0, "size": [1, 1], "sink": 0, "align": False, "seed": 1}]}, 0, {}),
])
def test_the_set_can_stand_in_the_way(library, code, parts, z, framing):
    store, ids = library
    set_ = {**PLAIN, **parts}
    # The highest place of the ground along the way to the front.
    line = np.array([[0, far] for far in np.linspace(4, 20, 200)])
    high = sets.land_of(set_).height(line)
    top, up = float(line[high.argmax(), 1]), float(high.max())
    if framing == "in the hill":
        framing = dict(pose={"position": [0, up / 2, top], "target": [0, 1, 0]})
    elif framing == "behind the hill":
        framing = dict(fill=.5, mm=next(mm for mm in range(40, 1000, 10) if camera.bake(store, scene([actor("a", ids["door"])], [shot(mm=mm, fill=.5)]))["position"][2] > top + 2))
    made = scene([actor("a", ids["door"], z=top if z == "on the hill" else z)], [shot(**framing)], set=set_)
    found = {f["code"]: f["what"] for f in camera.bake(store, made)["findings"]}
    assert code in found, found
    if code == "HIDDEN" and "solids" in parts:
        made["shots"][0]["frame"]["side"] = int(found[code].split("方位改成 ")[1].split("°")[0])
        assert "HIDDEN" not in codes(camera.bake(store, made))
    if code == "SUNK":
        made["actors"][0]["y"] = float(found[code].split("高度改成 ")[1].split(" ")[0])
        assert made["actors"][0]["y"] == pytest.approx(up, abs=.05) and "SUNK" not in codes(camera.bake(store, made))


def test_a_good_shot_has_no_findings(library):
    store, ids = library
    made = scene([actor("a", ids["figure"], role="character")], [shot("a", side=20, tilt=5), shot("b", 60, side=70, tilt=8, height=[.5, 1]), shot("c", 120, side=-40)])
    assert camera.bake(store, made)["findings"] == []


# ---------------------------------------------------------------- how large things are
def test_a_posed_body_is_measured_where_its_skin_is(library):
    """The bounds of a moving figure against skinning by hand with the matrices of its bones."""
    store, ids = library
    gltf, data = unpack_glb(walker())
    clip, seconds = gltf["animations"][0], 1.5
    for channel in clip["channels"]:
        times, values = (read_accessor(gltf, data, clip["samplers"][channel["sampler"]][k]) for k in ("input", "output"))
        value = np.array([np.interp(seconds, times, values[:, i]) for i in range(values.shape[1])])
        gltf["nodes"][channel["target"]["node"]][channel["target"]["path"]] = (value / np.linalg.norm(value) if len(value) == 4 else value).tolist()
    skin, part = gltf["skins"][0], gltf["meshes"][next(n["mesh"] for n in gltf["nodes"] if "skin" in n)]["primitives"][0]
    inverse = read_accessor(gltf, data, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    bones = np.array([world_matrix(gltf, gltf["nodes"][j]["name"]) for j in skin["joints"]]) @ inverse
    points, joints, weights = (read_accessor(gltf, data, part["attributes"][k]).astype(float) for k in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
    weights /= weights.sum(1, keepdims=True)
    placed = np.einsum("nk,nkij,nj->ni", weights, bones[joints.astype(int)][:, :, :3], np.c_[points, np.ones(len(points))])
    cast = bounds.Cast(store, scene([actor("a", ids["walker"], role="character")]))
    got = cast.points("a", [45])[0]
    assert got.min(0) == pytest.approx(placed.min(0), abs=.005) and got.max(0) == pytest.approx(placed.max(0), abs=.005)
    assert cast.bone("a", "LeftHand", [45])[0] == pytest.approx(world_matrix(gltf, "LeftHand")[:3, 3], abs=1e-3)
    end = cast.bone("a", "LeftHand", [45], (0, .3, 0))[0] - cast.bone("a", "LeftHand", [45])[0]
    axis = world_matrix(gltf, "LeftHand")[:3, 1]
    assert end == pytest.approx(.3 * axis / np.linalg.norm(axis), abs=1e-3)


def test_an_effect_has_a_size_and_goes_where_it_is_held(library):
    store, ids = library
    held = {"actorId": "a", "boneName": "RightHand", "mode": "follow"}
    made = scene([actor("a", ids["walker"], role="character", rotation=90, x=1)],
                 items=[effect("free", "shield", x=3, scale=2), effect("one", "shield", scale=1), effect("held", "melee_slash", socketBinding=held),
                        effect("left", "melee_slash", socketBinding={**held, "mode": "detach_at_start"}, startFrame=30)])
    cast = bounds.Cast(store, made)
    free, one = (np.ptp(cast.points(name, [0])[0], axis=0) for name in ("free", "one"))
    assert free == pytest.approx(2 * one) and .3 < one[1] < 10
    hand = cast.bone("a", "RightHand", [0, 30, 90])
    assert cast.stands(made["items"][2], [0, 30, 90]) == pytest.approx(hand)
    assert cast.stands(made["items"][3], [90])[0] == pytest.approx(hand[1])
    assert hand[2][0] - hand[0][0] == pytest.approx(3, abs=.05)  # it walks along its own front, which is turned to x


def test_what_cannot_be_measured_is_said(library):
    store, ids = library
    gone = {**effect("gone"), "unavailable": {"code": "AUTH_REQUIRED", "detail": "sign in"}}
    gone.pop("vfx")
    (row,) = [f for f in camera.bake(store, scene(items=[gone]))["findings"] if f["code"] == "SIZE_UNKNOWN"]
    assert "sign in" in row["what"]
    with pytest.raises(Problem) as wrong:
        camera.bake(store, scene([actor("a", ids["figure"])], [shot(subjects=[{"actor": "a", "bone": "Tail"}])]))
    assert wrong.value.code == "SCENE_NO_BONE" and wrong.value.extra["bone"] == "Tail"


def test_turns_are_real_rotations():
    for side in range(-180, 181, 45):
        for tilt in (-89, -20, 0, 60, 89):
            turn = camera._towards(side, tilt, 25)
            assert rotation(camera.quaternion(turn).tolist()) == pytest.approx(turn, abs=1e-9) and np.linalg.det(turn) == pytest.approx(1)
