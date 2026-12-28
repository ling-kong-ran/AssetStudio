"""Pose keys: the rule that lays them on a clip, and that a pose set on a body is the one seen on it after saving."""
import asyncio
import json

import numpy as np
import pytest
from engine_clips import STANDARD, engine_character, engine_clip
from fastapi.testclient import TestClient
from motion_designs import from_clip, plain_pictures
from motion_fixtures import asset_of, job_of
from places import TESTS

from core_daemon import damaged_files, motion_doc, motion_edit as edit, motion_engine, motion_keys, motion_library, production
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.motion_design import clips, make
from core_daemon.motion_design.rig import STANDARD as LIBRARY
from core_daemon.presets import store as presets
from core_daemon.store import Store

TABLE = json.loads((TESTS / "motion-keys.json").read_text(encoding="utf-8"))


def named(rows):
    return [pytest.param(row, id=row["about"]) for row in rows]


def turn(steps):
    q = np.array([0.0, 0.0, 0.0, 1.0])
    for axis, degrees in steps:
        q = edit._quat_mul(q, edit._euler_xyz_deg_to_quat(*(degrees if axis == name else 0 for name in "xyz")))
    return q


def mark(given):
    return motion_keys.Mark(given["frame"], given["ease"], given.get("before"), given.get("after"))


def test_both_languages_know_the_same_joints_by_the_same_names():
    assert {slot for standard in edit.SKELETON_STANDARD_MAPS.values() for slot in standard} == set(TABLE["slots"])
    for row in edit.CORE_HUMANOID_SLOTS:
        assert row["label"].split(" (")[0] == TABLE["slots"][row["canonical"]]


@pytest.mark.parametrize("case", named(TABLE["influence"]))
def test_what_acts_at_a_frame(case):
    marks = [mark(given) for given in case["marks"]]
    for frame, expected in case["at"].items():
        found = motion_keys.influence(marks, case["last"], case.get("loop", False), float(frame))
        assert found == [(index, pytest.approx(weight)) for index, weight in expected], frame


@pytest.mark.parametrize("case", named(TABLE["turns"]))
@pytest.mark.parametrize("sign", [1, -1])
def test_a_key_turns_the_motion(case, sign):
    motion = np.array([turn(row) for row in case["motion"]])
    out = motion_keys.laid_on(motion, [mark(key) for key in case["keys"]], [sign * turn(key["pose"]) for key in case["keys"]], case.get("loop", False))
    for row, expected in zip(out, case["expected"], strict=True):
        assert abs(row @ turn(expected)) == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("case", named(TABLE["places"]))
def test_a_key_moves_the_motion(case):
    out = motion_keys.laid_on(np.array(case["motion"], dtype=float), [mark(key) for key in case["keys"]], [key["pose"] for key in case["keys"]], False)
    np.testing.assert_allclose(out, case["expected"], atol=1e-12)


# ----------------------------------------------------------------------------------------------- a pose on a body
TOKEN = "motion-keys-token-0123456789abcdef"
FEMALE = {"mannequin": "female"}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "store")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as api:
        yield api


def recorded(store):
    return motion_library.generate_preset_motion(store, "run_cycle")["asset"]["id"]


def strange(store):
    """A clip in which a joint moves that its bone map does not name, above the arms."""
    swing = [(0, 40 * np.sin(t / 5), 0) for t in range(31)]
    data = engine_clip(frames=31, turns={"Chest": swing, "LeftUpperArm": [(0, 0, 2 * t) for t in range(31)]})
    ident = store.import_bytes(data, "odd.glb")["id"]
    slots = edit.inspect_target_rig(data, skeleton_standard=STANDARD)["effectiveMap"]
    motion_doc.save_bone_map(store, ident, {name: bone for name, bone in slots.items() if name != "chest"})
    return ident


def own_character(store):
    """A taller body whose arms hang and whose bones have other names."""
    names = {joint: f"b{number}" for number, joint in enumerate(motion_engine.JOINT_ORDER)}
    slots = edit.inspect_target_rig(engine_character(), skeleton_standard=STANDARD)["effectiveMap"]
    ident = store.import_bytes(engine_character(1.35, a_pose=True, names=names), "tall.glb")["id"]
    motion_doc.save_bone_map(store, ident, {slot: names[bone] for slot, bone in slots.items()})
    return {"modelId": ident}


def seen(client, motion_id, body, **more):
    """The clip on a body as the stage gets it, with its joints by slot."""
    answer = client.get(f"/production/motion/preview/{motion_id}", params={**body, **more})
    assert answer.status_code == 200, answer.text
    route = f"/production/motion/rig-map/{body['modelId']}" if "modelId" in body else "/production/motion/mannequins/female/rig-map"
    return edit._SampledClip(edit._load_glb(answer.content), 0, 30, bone_map=client.get(route).json()["effectiveMap"])


def largest_difference(a, b):
    """(degrees, centimetres) between two clips on the same body, over all joints and frames."""
    turns = [np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a.track(node, "rotation") * b.track(node, "rotation"), axis=1)), 0, 1))).max() for node in a.rig.values()]
    ours, theirs = a.world(), b.world()
    return max(turns), 100 * max(np.linalg.norm(ours[node][:, :3, 3] - theirs[node][:, :3, 3], axis=1).max() for node in a.rig.values())


@pytest.mark.parametrize("body", [lambda store: FEMALE, own_character], ids=["mannequin", "own character"])
@pytest.mark.parametrize("motion", [recorded, strange])
def test_the_pose_set_on_a_body_is_the_one_seen_after_saving(store, client, motion, body):
    ident, body = motion(store), body(store)
    stage = seen(client, ident, body)
    keys = []
    for frame, slot, degrees, step in ((4, "left_upper_arm", (0, 35, 60), None), (9, "left_upper_arm", (-50, 0, 0), None), (6, "head", (0, 50, 0), None),
                                       (12, "right_upper_leg", (-60, 0, 20), None), (12, "hips", (0, 20, 5), (0.04, -0.25, 0.07))):
        node = stage.rig[slot]
        key = {"frame": frame, "bone": slot, "body": body, "reach": [5, 5], "ease": "smooth",
               "rotation": edit._quat_mul(stage.track(node, "rotation")[frame], edit._euler_xyz_deg_to_quat(*degrees)).tolist()}
        if step:
            key["translation"] = (stage.track(node, "translation")[frame] + step).tolist()
        keys.append(key)
    asked = client.post("/production/motion/keys", json={"clip": {"assetId": ident}, "body": body, "keys": keys}).json()
    assert {"hips", "head", "left_upper_arm"} <= set(asked["joints"]) and ("chest" in asked["joints"]) == (motion is recorded)
    assert [key["rotation"] for key in asked["keys"]] == [key["rotation"] for key in keys]
    edit._lay_keys(stage, [(stage.rig[key["bone"]], motion_doc.PoseKeyOverride.model_validate(key)) for key in keys], asked["loop"])

    saved = asset_of(client, client.post(f"/production/motion/doc/{ident}/commit", json={"assetId": ident, "overrides": keys, "replaceSource": True}))
    degrees, centimetres = largest_difference(stage, seen(client, saved["id"], body))
    assert degrees < 0.05 and centimetres < 0.01

    # The file itself has the pose too: a program that knows nothing of the keys and puts it on the body sees the same turns.
    file = store.asset_path(saved["id"])
    own_map = edit.inspect_target_rig(file, store=store, asset_id=saved["id"])["effectiveMap"]
    named_bones = {slot: stage.nodes[node]["name"] for slot, node in stage.rig.items()}
    target = store.asset_path(body["modelId"]) if "modelId" in body else production.find_mannequin_glb("female")
    again, without = [edit._SampledClip(edit._load_glb(edit.retarget_motion(
        one, target, ground_feet=False, anti_clip=False, bone_map=named_bones, source_rig_profile={"version": 2, "slotMap": own_map})), 0, 30, bone_map=named_bones)
        for one in (file, store.asset_path(ident))]
    for key in keys:
        node = stage.rig[key["bone"]]
        assert abs(again.track(node, "rotation")[key["frame"]] @ np.array(key["rotation"])) > 1 - 1e-6
        if "translation" in key:
            moved = again.track(node, "translation")[key["frame"]] - without.track(node, "translation")[key["frame"]]
            np.testing.assert_allclose(moved, (0.04, -0.25, 0.07), atol=1e-4)

    # Opened again, the keys are there as they were set, on this body and on any other one.
    doc = client.get(f"/production/motion/doc/{saved['id']}").json()
    assert doc["baseAssetId"] == ident and len(doc["overrides"]) == len(keys) and not doc["keysInClip"]
    back = client.post("/production/motion/keys", json={"clip": {"assetId": saved["id"]}, "body": body, "keys": doc["overrides"]}).json()["keys"]
    for key, given in zip(back, keys, strict=True):
        assert (key["bone"], key["frame"], key["reach"]) == (given["bone"], given["frame"], given["reach"])
        assert abs(np.array(key["rotation"]) @ np.array(given["rotation"])) > 1 - 1e-9


ARM = {"frame": 4, "bone": "left_upper_arm", "rotation": [0.6, 0, 0, 0.8], "reach": [5, 5], "body": FEMALE}


def test_hips_that_are_held_stay_where_each_body_has_them(store, client):
    """How far a body is moved to stand on the ground differs from body to body; a key takes nothing of it along."""
    ident, bodies = motion_library.generate_preset_motion(store, "punch_jab")["asset"]["id"], {"mannequin": FEMALE, "tall": own_character(store)}
    stages = {name: seen(client, ident, body) for name, body in bodies.items()}
    places = {name: stage.track(stage.rig["hips"], "translation")[12] for name, stage in stages.items()}
    for here, there in (("mannequin", "tall"), ("tall", "mannequin")):
        key = {"frame": 12, "bone": "hips", "body": bodies[here], "translation": places[here].tolist()}
        asked = client.post("/production/motion/keys", json={"clip": {"assetId": ident}, "body": bodies[there], "keys": [key]}).json()
        np.testing.assert_allclose(asked["keys"][0]["translation"], places[there], atol=1e-5)


def test_a_toy_and_a_giant_move_as_the_same_body_of_a_persons_size():
    """On the ground, with the arms clear of the body, with its steps, and with the physics correction."""
    clip, rig = motion_library.load_preset_glb_bytes("run_cycle"), {"source_skeleton_standard": LIBRARY, "target_skeleton_standard": STANDARD}
    seen_on = []
    for scale in (1.0, 0.05, 15.0):
        body = edit._load_glb(engine_character(1.35, a_pose=True))
        scene = body.gltf["scenes"][body.gltf.get("scene", 0)]
        body.gltf["nodes"].append({"name": "size", "scale": [scale] * 3, "children": scene["nodes"]})
        scene["nodes"] = [len(body.gltf["nodes"]) - 1]
        moved = edit.retarget_motion(clip, edit._dump_glb(body), **rig)
        doc = edit.default_motion_document(moved, "glb-size", 0, skeleton_standard=STANDARD)
        corrected = edit.apply_motion_document(moved, {**doc.model_dump(), "autoPhysics": True, "physicsBlend": 1.0}, skeleton_standard=STANDARD)
        clips = [edit._SampledClip(edit._load_glb(data), 0, 30, skeleton_standard=STANDARD) for data in (moved, corrected)]
        seen_on.append(([(one.effector, one.startFrame, one.endFrame) for one in doc.contacts], [
            one.track(one.rig[slot], path) for one in clips for slot, path in (("hips", "translation"), ("left_upper_leg", "rotation"), ("left_upper_arm", "rotation"))]))
    (steps, usual), *others = seen_on
    assert steps
    for other_steps, other in others:
        assert other_steps == steps
        for one, two in zip(usual, other, strict=True):
            np.testing.assert_allclose(two, one, atol=1e-3)


def listed(client):
    return {row["id"] for row in client.get("/assets", params={"project": "all"}).json()["assets"]}


def commit(client, ident, keys, **more):
    return client.post(f"/production/motion/doc/{ident}/commit", json={"assetId": ident, "overrides": keys, **more})


def doc_of(client, ident):
    return client.get(f"/production/motion/doc/{ident}").json()


def test_a_replaced_version_stays_in_the_history_and_comes_back(store, client):
    origin = recorded(store)
    first = asset_of(client, commit(client, origin, [ARM], replaceSource=True))
    assert first["name"] == store.asset(origin)["name"] and first["motionCategory"] == store.asset(origin)["motionCategory"]
    kept = doc_of(client, first["id"])
    second = asset_of(client, commit(client, first["id"], [*kept["overrides"], {**ARM, "frame": 9}], baseAssetId=origin, replaceSource=True))
    assert {origin, first["id"], second["id"]} & listed(client) == {second["id"]}
    assert doc_of(client, second["id"])["baseAssetId"] == origin  # not the version in between, whose keys are baked

    history = {row["asset"]: row["replaced"] for row in client.get(f"/assets/{second['id']}/history").json()["revisions"]}
    assert history == {origin: True, first["id"]: True, second["id"]: False}
    back = client.post(f"/production/motion/versions/{first['id']}/restore", json={"inPlaceOf": second["id"]})
    assert back.status_code == 200, back.text
    assert {origin, first["id"], second["id"]} & listed(client) == {first["id"]} and len(doc_of(client, first["id"])["overrides"]) == 1
    assert {row["asset"] for row in client.get(f"/assets/{first['id']}/history").json()["revisions"]} == set(history)  # and the newer one is not lost
    stranger = store.import_bytes(engine_clip(), "other.glb")["id"]
    assert client.post(f"/production/motion/versions/{stranger}/restore", json={"inPlaceOf": first["id"]}).status_code == 409

    # Without its last key it is the clip it was made from again.
    assert asset_of(client, commit(client, first["id"], [], baseAssetId=origin, replaceSource=True))["id"] == origin
    assert {origin, first["id"], second["id"]} & listed(client) == {origin}
    assert client.delete(f"/assets/{origin}").status_code == 200
    assert [f"glb-{file.stem}" for file in store.objects.iterdir()] == [stranger]
    for ident in (origin, first["id"], second["id"]):
        assert client.get(f"/production/motion/doc/{ident}").status_code == 404


def test_going_back_to_the_keys_of_an_earlier_version(store, client):
    """The same keys make the same file: the version that was replaced is the one in the library again."""
    origin = recorded(store)
    first = asset_of(client, commit(client, origin, [ARM]))["id"]
    second = asset_of(client, commit(client, first, [{**ARM, "frame": 11}], baseAssetId=origin, replaceSource=True))["id"]
    again = asset_of(client, commit(client, second, [ARM], baseAssetId=origin, replaceSource=True))["id"]
    assert again == first and {origin, first, second} & listed(client) == {origin, first}
    assert [key["frame"] for key in doc_of(client, again)["overrides"]] == [ARM["frame"]]
    assert client.delete(f"/assets/{first}").status_code == 200
    assert listed(client) == {origin} and client.get(f"/production/motion/doc/{second}").status_code == 404


def test_a_document_that_cannot_be_read_does_not_keep_motions_from_being_deleted(store, client):
    origin = recorded(store)
    keyed = asset_of(client, commit(client, origin, [ARM]))["id"]
    with motion_doc._open(store) as db, db:
        db.execute("INSERT INTO motion_docs VALUES (?, 0, 99, '{broken')", (keyed,))
    assert client.delete(f"/assets/{origin}").status_code == 200
    # Its last readable document still lies on that clip.
    assert store.asset(origin)["replaced"] and client.delete(f"/assets/{keyed}").status_code == 200
    assert listed(client) == set()


@pytest.mark.parametrize("readable", [0, 4096], ids=["nothing", "no row"])
def test_a_damaged_database_of_documents_blocks_no_deletion_and_no_saving(store, client, readable):
    """Said once, wherever it is met first; the app goes on with what of it can still be read."""
    file = store.root / "production" / "motion_docs.db"
    character, origin = own_character(store)["modelId"], recorded(store)
    mapped = motion_doc.load_rig_profile(store, character)["slotMap"]
    keyed = asset_of(client, commit(client, origin, [ARM]))["id"]

    def damage():
        file.write_bytes(file.read_bytes()[:readable] + b"\xff" * 16384)

    damage()
    refused = client.get(f"/production/motion/doc/{keyed}")
    assert (refused.status_code, refused.json()["code"]) == (500, "MOTION_DOCS_DAMAGED")
    assert doc_of(client, keyed)["assetId"] == keyed
    damage()
    slots = {slot: mapped[slot] for slot in ("hips", "left_foot")}
    assert client.post(f"/production/motion/rig-map/{character}", json={"boneMap": slots}).status_code == 200
    assert motion_doc.load_rig_profile(store, character)["slotMap"] == slots
    damage()
    assert job_of(client, commit(client, origin, [ARM]))["errorCode"] == "MOTION_DOCS_DAMAGED"
    again = asset_of(client, commit(client, origin, [{**ARM, "frame": 11}]))["id"]
    assert [key["frame"] for key in doc_of(client, again)["overrides"]] == [11]
    damage()
    assert client.delete(f"/assets/{origin}").status_code == 200 and origin not in listed(client)
    assert any("motion_docs.db" in row["path"] for row in damaged_files.listed(store))


def test_what_a_damaged_database_still_holds_is_kept(store):
    file = store.root / "production" / "motion_docs.db"
    for n in range(400):  # over many pages
        motion_doc.save_doc(store, {"assetId": f"motion-{n}", "baseAssetId": "clip", "overrides": [ARM]})
    motion_doc.save_bone_map(store, "model", {"hips": "Hips"})
    data = bytearray(file.read_bytes())
    data[-4096:] = b"\xff" * 4096
    file.write_bytes(data)
    assert len(motion_doc.bases(store)["clip"]) > 200
    assert motion_doc.load_rig_profile(store, "model")["slotMap"] == {"hips": "Hips"}


def test_the_clip_under_the_keys_outlives_its_own_deletion(store, client):
    origin = recorded(store)
    keyed = asset_of(client, commit(client, origin, [ARM]))["id"]
    assert client.delete(f"/assets/{origin}").status_code == 200
    assert listed(client) & {origin, keyed} == {keyed} and len(doc_of(client, keyed)["overrides"]) == 1
    assert client.delete(f"/assets/{keyed}").status_code == 200
    assert client.get(f"/production/motion/doc/{origin}").status_code == 404


def test_keys_baked_by_an_older_version_are_reported_and_not_offered(store, client):
    origin = recorded(store)
    keyed = asset_of(client, commit(client, origin, [ARM]))["id"]
    # As older versions of the app wrote it: the document without the clip its keys lay on.
    motion_doc.save_doc(store, motion_doc.load_doc(store, keyed).model_copy(update={"baseAssetId": None}))
    old = doc_of(client, keyed)
    assert old["keysInClip"] and old["overrides"] == [] and old["baseAssetId"] is None
    again = asset_of(client, commit(client, keyed, [{**ARM, "frame": 11}]))["id"]
    assert doc_of(client, again)["baseAssetId"] == keyed and doc_of(client, again)["keysInClip"]
    # What is made out of a clip with keys has them inside too.
    mirrored = asset_of(client, client.post(f"/production/motion/mirror/{again}", json={}))["id"]
    assert doc_of(client, mirrored)["keysInClip"] and not doc_of(client, origin)["keysInClip"]
    worn = asset_of(client, client.post(f"/production/motion/retarget/{again}", json=own_character(store)))["id"]
    clips = [{"assetId": motion, "clipIndex": 0, "speed": 1, "blendFrames": 0} for motion in (origin, again)]
    joined = asset_of(client, client.post("/production/motion/sequence", json={"clips": clips}))["id"]
    assert doc_of(client, worn)["keysInClip"] and doc_of(client, joined)["keysInClip"]


def test_a_key_set_on_a_character_that_is_gone_says_so(store, client):
    ident, body = recorded(store), own_character(store)
    asked = {"clip": {"assetId": ident}, "body": FEMALE, "keys": [{**ARM, "body": body}]}
    assert client.post("/production/motion/keys", json=asked).json()["keys"][0]["body"]["mannequin"] == "female"
    store.delete_asset(body["modelId"])
    refused = client.post("/production/motion/keys", json=asked)
    assert refused.status_code == 404 and (refused.json()["code"], refused.json()["modelId"]) == ("KEY_BODY_GONE", body["modelId"])


def test_a_key_that_does_not_fit_is_refused_with_its_place(store, client):
    ident = strange(store)
    last = client.post("/production/motion/keys", json={"clip": {"assetId": ident}, "body": FEMALE, "keys": []}).json()["lastFrame"]
    late = job_of(client, commit(client, ident, [{**ARM, "frame": last + 1}]))
    assert late["status"] == "failed" and str(last + 1) in json.dumps(late, ensure_ascii=False)
    unmapped = job_of(client, commit(client, ident, [{**ARM, "bone": "chest"}]))
    assert unmapped["status"] == "failed" and "chest" in json.dumps(unmapped, ensure_ascii=False)
    # A base nobody saved keys on is not accepted from outside.
    assert job_of(client, commit(client, ident, [ARM], baseAssetId=recorded(store)))["status"] == "failed"


@pytest.mark.parametrize("clip", [{"presetId": "run_cycle"}, {"sample": "walk"}])
def test_keys_on_a_motion_of_the_app_give_a_copy_with_them(store, client, clip):
    before, files = listed(client), set(store.objects.iterdir())
    on_stage = client.post("/production/motion/keys", json={"clip": clip, "body": FEMALE, "keys": [ARM]}).json()
    assert on_stage["loop"] is True and on_stage["keys"][0]["rotation"] == ARM["rotation"]
    late = {**ARM, "frame": on_stage["lastFrame"] + 1}
    assert job_of(client, client.post("/production/motion/keys/commit", json={"clip": clip, "overrides": [late]}))["status"] == "failed"
    assert set(store.objects.iterdir()) == files  # nothing is left of a save that failed
    made = asset_of(client, client.post("/production/motion/keys/commit", json={"clip": clip, "overrides": [ARM]}))["id"]
    assert listed(client) - before == {made}  # the motion itself is not put into the library beside it
    doc = doc_of(client, made)
    assert len(doc["overrides"]) == 1 and motion_doc.recorded_loop(store.operation(made)) is True
    if "presetId" in clip:
        shown = client.get(f"/production/motion/presets/{clip['presetId']}/preview", params=FEMALE)
        stage = edit._SampledClip(edit._load_glb(shown.content), 0, 30, bone_map=client.get("/production/motion/mannequins/female/rig-map").json()["effectiveMap"])
        key = motion_doc.PoseKeyOverride.model_validate(ARM)
        edit._lay_keys(stage, [(stage.rig[key.bone], key)], True)
        degrees, centimetres = largest_difference(stage, seen(client, made, FEMALE))
        assert degrees < 0.05 and centimetres < 0.01


def test_a_motion_that_is_not_bought_is_refused_before_anything_is_made(store, client, monkeypatch):
    locked = {"id": "motion.locked", "slug": "locked", "tier": "paid", "access": "credits", "state": "locked", "price": 30, "bundled": False}
    real = presets.get
    monkeypatch.setattr(presets, "get", lambda ident: locked if ident == "motion.locked" else real(ident))
    before = listed(client)
    answer = client.post("/production/motion/keys/commit", json={"clip": {"presetId": "locked"}, "overrides": [ARM]})
    assert answer.status_code in (402, 403) and listed(client) == before


def test_a_copy_with_keys_stays_as_protected_as_its_motion(store, client, monkeypatch):
    monkeypatch.setattr(presets, "grant_key", lambda ident, version_id=None: (b"k" * 32, "v1"))
    monkeypatch.setattr(presets, "require_live_grant", lambda ident: None)
    paid = store.import_bytes(motion_library.load_preset_glb_bytes("run_cycle"), "paid.glb", origin_presets=["motion.paid"], skeleton_standard=LIBRARY)["id"]
    first = asset_of(client, commit(client, paid, [ARM], replaceSource=True))["id"]
    second = asset_of(client, commit(client, first, [], baseAssetId=paid))["id"]
    for ident in (first, second):
        assert store.asset(ident)["protected"] and store.asset(ident)["originPresets"] == ["motion.paid"]


# ------------------------------------------------------------------------------------------------ a design under keys
def designed(store, given, name="lean"):
    solved, _ = make.checked(given, {}, store)
    return make.save(store, given, {}, solved=solved, name=name, category="interact", prompt="stand")["id"]


def test_a_new_design_goes_under_the_keys(store, client):
    calm = from_clip("casual_idle_breath", 0.8)
    ident = designed(store, calm)
    keys = [ARM, {**ARM, "frame": 20, "bone": "head", "rotation": [0, 0.6, 0, 0.8]}]
    keyed = asset_of(client, commit(client, ident, keys))["id"]
    assert make.of_asset(store, keyed)["design"] == calm

    short = from_clip("casual_idle_breath", 0.5, chest=[{"t": 0, "turn": [12, 0, 0]}])
    solved, _ = make.checked(short, {}, store)
    doc = motion_doc.kept(store, keyed)
    shown, left = make.with_keys(store, doc, solved, loop=False)
    assert [(key.bone, key.frame) for key in left] == [("head", 20)]
    record = make.save(store, short, {}, solved=solved, name="lean", category="interact", prompt="stand", parent_id=keyed, keyed=doc)
    now = doc_of(client, record["id"])
    assert [(key["bone"], key["frame"]) for key in now["overrides"]] == [("left_upper_arm", 4)] and make.of_asset(store, record["id"])["design"] == short
    assert now["baseAssetId"] not in listed(client) and {keyed, record["id"]} <= listed(client)
    # The pose set by hand is the same one, on what is a different motion everywhere else, and the picture showed it before saving.
    old, new = (seen(client, one, FEMALE) for one in (keyed, record["id"]))
    arm, chest = old.rig["left_upper_arm"], old.rig["chest"]
    assert abs(old.track(arm, "rotation")[4] @ new.track(arm, "rotation")[4]) > 1 - 1e-6
    assert abs(old.track(chest, "rotation")[4] @ new.track(chest, "rotation")[4]) < 1 - 1e-4
    drawn = clips.opened(store, {"assetId": record["id"]})["motion"]
    assert np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(drawn.turn("LeftHand") * shown.motion.turn("LeftHand"), axis=1)), 0, 1))).max() < 0.1

    # With nothing left to lay on it, the new design is saved as it is.
    late = doc.model_copy(update={"overrides": doc.overrides[1:]})
    bare = make.save(store, short, {}, solved=solved, name="lean", category="interact", parent_id=keyed, keyed=late)["id"]
    assert doc_of(client, bare)["overrides"] == [] and bare in listed(client)


def test_an_agent_sets_keys_on_the_clips_own_skeleton_and_designs_under_them(store, client, monkeypatch):
    plain_pictures(monkeypatch)

    def motion(action, **given):
        answer = asyncio.run(create_compact_mcp(store).call_tool("motion", {"action": action, **given}))
        answer = answer[1] if isinstance(answer, tuple) else json.loads(answer[0].text)
        assert answer["ok"], answer
        return answer["data"]

    ident = designed(store, from_clip("casual_idle_breath", 0.8))
    doc = motion("get_doc", asset_id=ident)["doc"]
    assert doc["overrides"] == []
    # An agent leaves out what it does not say: the key is for the clip's own skeleton, and reaches to both ends.
    sent = [{"frame": 4, "bone": "head", "rotation": [0, 0.6, 0, 0.8]}, {"frame": 20, "bone": "chest", "rotation": [0.1305, 0, 0, 0.9914]}]
    keyed = motion("commit_doc", asset_id=ident, params={"doc": {**doc, "overrides": sent, "replaceSource": True}})["asset"]["id"]
    kept = motion("get_doc", asset_id=keyed)
    assert [(key["frame"], key["bone"], key["body"], key["reach"]) for key in kept["doc"]["overrides"]] == [(4, "head", None, None), (20, "chest", None, None)]
    assert kept["design"] == from_clip("casual_idle_breath", 0.8)
    own = edit._SampledClip(edit._load_glb(store.asset_path(keyed).read_bytes()), 0, 30, skeleton_standard=LIBRARY)
    assert abs(own.track(own.rig["head"], "rotation")[4] @ np.array(sent[0]["rotation"])) > 1 - 1e-6

    short = from_clip("casual_idle_breath", 0.5)
    looked = motion("check", asset_id=keyed, params={"design": short})
    made = motion("design", asset_id=keyed, name="Lean", params={"design": short, "category": "interact"})
    assert looked["poseKeysLeftOut"] == made["poseKeysLeftOut"] == [{"bone": "chest", "frame": 20}]
    assert [key["bone"] for key in doc_of(client, made["asset"]["id"])["overrides"]] == ["head"]
