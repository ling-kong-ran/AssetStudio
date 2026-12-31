"""Unity preserves a director and its tracks beside optional controls bound by scene IDs."""

import re
from pathlib import Path

import pytest
from blender_env import has_blender
from scene_fixtures import courtyard, exported

from core_daemon.scene_design.engines.unity_controls import Bindings
from core_daemon.store import Problem, Store


def controls():
    return {
        "actorId": "guard", "keys": {"forward": "KeyI", "backward": "KeyK", "left": "KeyJ", "right": "KeyL"},
        "hudIds": ["overlay"], "players": [{
            "actorId": "guard", "idleClip": 1, "moveClip": 0, "metresPerSecond": 2.5,
            "cameraPosition": [1, 3, -4], "cameraTarget": [.25, 1, 1],
            "actions": [
                {"key": "MouseLeft", "clipIndex": 0, "actionFrom": 3, "actionTo": 110, "actionSpeed": 1.5,
                 "itemIds": ["glow", "burst"], "interfaceIds": ["talk"], "audioIds": ["bell"]},
                {"key": "Digit0", "actionFrom": 2, "actionTo": 48, "actionSpeed": .75, "itemIds": [], "interfaceIds": [], "audioIds": ["bell"]},
            ]}],
    }


def test_motion_selection_only_includes_players_of_this_model():
    about = {"actors": [{"id": "guard", "model": "one"}, {"id": "guest", "model": "another"}]}
    assert not list(Bindings(about).motions({"id": "one"}))
    bound = Bindings({**about, "controls": controls()})
    assert list(bound.motions({"id": "one"})) == [{"clip": 1, "loop": True}, {"clip": 0, "loop": True}, {"clip": 0, "loop": False}]
    assert not list(bound.motions({"id": "another"}))


@pytest.mark.skipif(not has_blender(), reason="Unity models are made in Blender")
def test_player_is_enabled_in_the_level_without_replacing_the_timeline(tmp_path):
    store = Store(tmp_path / "library")
    made = courtyard(store)
    made["ui"].append({**made["ui"][0], "id": "overlay", "order": 1})
    # Leave the second clip to the player alone.
    made["actors"][1]["clipIndex"] = 0
    made["controls"] = controls()
    result = exported(store, made, "unity")
    folder = Path(result["manifestPath"]).parent
    assert result["said"]["controls"] == made["controls"]
    assert len(list(folder.glob("motions/*/*.anim"))) == 2
    assert (folder / "timeline.playable").is_file()
    prefab = next(folder.glob("*.prefab")).read_text(encoding="utf-8")
    level = next(folder.glob("*.unity")).read_text(encoding="utf-8")
    assert 'propertyPath: "runOnStart"\n      value: 1' in level
    assert 'propertyPath: "m_InitialState"\n      value: 0' in level
    assert "runOnStart: 0" in prefab and "m_PlayableAsset:" in prefab
    assert 'forward: "KeyI"' in prefab and 'key: "Digit0"' in prefab
    assert "cameraPosition: {x: -1, y: 3, z: -4}" in prefab and "cameraTarget: {x: -0.25, y: 1, z: 1}" in prefab
    assert "actorStart: 12" in prefab and "actorSpeed: 1.25" in prefab and "actionSpeed: 1.5" in prefab
    assert "held: 1" in prefab and "held: 0" in prefab
    assert "idleClip: {fileID: 7400000," in prefab and "moveClip: {fileID: 7400000," in prefab
    assert "clip: {fileID: 0}" in prefab and "clip: {fileID: 8300000," in prefab
    ids = set(re.findall(r"^--- !u!\d+ &(-?\d+)", prefab, re.M))
    assert set(re.findall(r"\{fileID: (-?\d+)\}", prefab)) <= ids | {"0"}
    assert len(list(Path(result["path"]).rglob("StudioSceneControls.cs"))) == 1
    made["items"][0]["visible"] = False
    with pytest.raises(Problem):
        exported(store, made, "unity", ident="scene-hidden")
