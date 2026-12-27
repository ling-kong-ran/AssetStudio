"""The character a motion is made for, said by a client outside: in the app it is the one on the stage."""
from __future__ import annotations

import pytest
from engine_clips import STANDARD
from places import ROOT
from test_mcp_workshop_entry import _row, entry  # noqa: F401  (a fixture)

from core_daemon import motion_library
from core_daemon.workflow import registry


@pytest.fixture
def motion(entry):  # noqa: F811
    store, svc, _checks, call = entry
    svc.runtime.start = lambda workflow, data, *, title=None: svc.runtime.started.append(registry.get(workflow).prepare(store, data)) or {"run_id": "r"}
    svc.records.rows["r"] = _row("r", "motion", "running")
    hero = store.import_bytes((ROOT / "bridges/mannequins/female_mannequin.glb").read_bytes(), "hero.glb", skeleton_standard="assetstudio_mannequin")
    wave = store.import_bytes(motion_library.load_preset_glb_bytes("punch_jab"), "wave.glb", source="motion", skeleton_standard=STANDARD)
    return svc.runtime.started, lambda **more: call(action="run", workshop="motion", prompt="wave", **more), call, hero["id"], wave["id"]


def test_a_motion_is_made_and_changed_for_the_character_that_is_named(motion):
    started, run, call, hero, wave = motion
    listed = {row["workshop"]: row for row in call(action="list")["data"]["workshops"]}["motion"]["workflows"][0]
    assert "targetModelId" in listed["options"]["context"]
    for given in ({"options": {"context": {"targetModelId": hero}}}, {"options": {"context": {"targetModelId": hero, "span": {"from": 0, "to": .5}}}, "target": wave}, {"target": wave}, {}):
        out = run(**given)
        assert out["ok"], out
    assert [(row["modelId"], row["assetId"]) for row in started] == [(hero, None), (hero, wave), (None, wave), (None, None)]
    assert started[1]["mark"]["span"] == {"from": 0, "to": .5}


def test_what_the_target_says_is_not_said_a_second_time(motion):
    started, run, _call, hero, wave = motion
    for context in ({"assetId": hero}, "hero"):
        out = run(target=wave, options={"context": context})
        assert not out["ok"] and "assetId in it cannot be given with a target" in out["error"]["message"]
    out = run(options={"context": {"targetModelId": "gone"}})
    assert not out["ok"] and not started, out
