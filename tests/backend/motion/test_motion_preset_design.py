"""Self-contained motion designs that travel with a free preset into the user's library."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from places import ROOT

from core_daemon import motion_library
from core_daemon.motion_design import make, rig
from core_daemon.presets import library, store as preset_store
from core_daemon.scene_design.bounds import Model
from core_daemon.store import Problem, Store


def test_a_shipped_design_is_editable_and_its_hands_travel_with_it(tmp_path):
    store = Store(tmp_path / "studio")
    motion = motion_library.generate_preset_motion(store, "arc_bound")["asset"]
    original = make.of_asset(store, motion["id"])
    assert original and original["kind"] == make.KIND and original["license"] == "Apache-2.0"
    assert original["clips"] == {} and not original["design"].get("clips")
    assert original["design"] == preset_store.bundled("motion")["motion.arc_bound"]["meta"]["motionDesign"]
    metadata = ROOT / "core_daemon/presets/bundled/motion/arc_bound/meta.json"
    provenance = json.loads(metadata.read_text("utf-8"))["provenance"]
    assert provenance["license"] == "Apache-2.0" and provenance["skeleton"]["license"] == "CC0-1.0"
    assert provenance["skeleton"]["author"] == "Quaternius"
    solved, found = make.checked(original["design"], {}, store)
    assert not found and all(distance.max() < 0.001 for distance in solved.short.values())
    initial = rig.read_clip(store.read_asset_bytes(motion["id"]))
    assert initial.frames == solved.motion.frames
    for joint in rig.NAMES:
        assert rig.angle(solved.motion.turn(joint), initial.turn(joint)).max() < 0.001
    edited = copy.deepcopy(original["design"])
    for key in edited["rightHand"]:
        key["curl"] = 0.0
    new, _ = make.checked(edited, {}, store)
    saved = make.save(store, edited, {}, solved=new, name="Separate", category="locomotion", parent_id=motion["id"])
    assert make.of_asset(store, saved["id"])["design"] == edited
    assert make.of_asset(store, motion["id"]) == original
    again = rig.read_clip(store.read_asset_bytes(saved["id"]))
    np.testing.assert_allclose(again.hips, initial.hips, atol=1e-6)
    assert rig.angle(again.turn("index_02_r"), initial.turn("index_02_r")).max() > 45
    assert rig.angle(again.turn("index_02_l"), initial.turn("index_02_l")).max() < 0.01


def test_a_preset_on_a_chosen_body_reopens_with_the_same_design_and_all_joint_tracks(tmp_path):
    store = Store(tmp_path / "studio")
    actor = ROOT / "bridges" / "mannequins" / "female_mannequin.glb"
    model = store.import_path(actor, skeleton_standard="assetstudio_mannequin")["id"]
    motion = motion_library.generate_preset_motion(store, "arc_bound", target_model_id=model)["asset"]
    draft = make.of_asset(store, motion["id"])
    assert draft["modelId"] == model and draft["presetId"] == "arc_bound"
    assert draft["license"] == "Apache-2.0" and draft["clipLoops"] == {}
    solved, _ = make.checked(draft["design"], {}, store)
    edited = make.build(store, draft["design"], {}, solved=solved, name=draft["title"], model_id=draft["modelId"])
    original = Model(store.read_asset_bytes(motion["id"]))
    rebuilt = Model(edited.data)
    np.testing.assert_allclose(rebuilt.pose(0, solved.times)[0], original.pose(0, solved.times)[0], atol=1e-6)


@pytest.mark.parametrize("changed", [{"left_hand_pose": "relaxed"}, {"anti_clip": False}])
def test_an_additional_edit_on_the_target_cannot_be_undone_by_reopening_the_source_design(tmp_path, changed):
    store = Store(tmp_path / "studio")
    actor = ROOT / "bridges" / "mannequins" / "male_mannequin.glb"
    model = store.import_path(actor, skeleton_standard="assetstudio_mannequin")["id"]
    motion = motion_library.generate_preset_motion(store, "arc_bound", target_model_id=model, **changed)["asset"]
    assert make.of_asset(store, motion["id"]) is None
    op = store.operation(motion["id"])
    assert op["kind"] == "preset_retarget"
    assert op["leftHandPose"] == changed.get("left_hand_pose")
    assert op["antiClip"] == changed.get("anti_clip", True)


def test_a_replaced_hand_cannot_reopen_a_design_that_would_put_it_back(tmp_path):
    store = Store(tmp_path / "studio")
    changed = motion_library.generate_preset_motion(store, "arc_bound", right_hand_pose="relaxed")["asset"]
    assert make.of_asset(store, changed["id"]) is None
    operation = store.operation(changed["id"])
    assert (operation["license"], operation["rightHandPose"]) == ("Apache-2.0", "relaxed")
    original = rig.read_clip(motion_library.load_preset_glb_bytes("arc_bound"))
    actual = rig.read_clip(store.read_asset_bytes(changed["id"]))
    assert rig.angle(actual.turn("index_01_r"), original.turn("index_01_r")).max() > 10
    assert rig.angle(actual.turn("index_01_l"), original.turn("index_01_l")).max() < 0.01


@pytest.mark.parametrize("change", ["null", "other_path", "unknown_source", "loop", "skeleton"])
def test_unreadable_or_mismatched_designs_are_not_silently_attached(monkeypatch, tmp_path, change):
    store = Store(tmp_path / "studio")
    entry = copy.deepcopy(preset_store.bundled("motion")["motion.arc_bound"])
    meta = entry["meta"]
    if change == "null":
        meta["motionDesign"] = None
    elif change == "other_path":
        meta["motionDesign"]["path"][0]["at"][0] += 2
    elif change == "unknown_source":
        meta["motionDesign"]["clips"] = [{"clip": "unavailable", "at": 0, "from": 0, "to": 1}]
    elif change == "loop":
        meta["loop"] = not meta["loop"]
    else:
        meta["skeletonStandard"] = "assetstudio_engine"
    plain = preset_store.bundled
    monkeypatch.setattr(preset_store, "bundled", lambda family: {entry["id"]: entry} if family == "motion" else plain(family))
    with pytest.raises(Problem) as problem:
        motion_library.generate_preset_motion(store, entry["slug"])
    assert problem.value.status == 422 and not store.list_assets()


def test_only_catalogue_metadata_can_opt_in_a_free_item(monkeypatch):
    entry = copy.deepcopy(preset_store.bundled("motion")["motion.arc_bound"])
    entry.update(slug="different", id="motion.different")
    preset = library.row(entry)
    data = motion_library.load_preset_glb_bytes("arc_bound")
    monkeypatch.setattr(preset_store, "bundled", lambda family: {entry["id"]: entry})
    assert motion_library._bundled_design(preset, data) == entry["meta"]["motionDesign"]
    assert motion_library._bundled_design({**preset, "bundled": False}, data) is None
    del entry["meta"]["motionDesign"]
    assert motion_library._bundled_design(preset, data) is None
