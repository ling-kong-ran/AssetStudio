"""The sounds of a scene: when feet come down, which sound plays then, and what becomes of it in edits, files and exports."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from blender_env import has_blender
from fastapi.testclient import TestClient
from glb_fixture import GlbBuilder
from scene_fixtures import CORNERS, FIGURE, SIDES, actor, box, effect, scene
from sound_designs import PLATE

from core_daemon import blender, motion_library, scene_director, scenes
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import paid_export
from core_daemon.scene_design import bounds, convert, schema, steps
from core_daemon.sound_design import deal, files, library, make
from core_daemon.sound_design.cues import Moment, cues
from core_daemon.store import Problem, Store
from core_daemon.workflow.scene_steps.steps import choose_sample_frames

TOKEN = "scene-sounds-token-0123456789abcdef"
START = {"type": "start"}
STEPS = {"type": "contacts"}
GODOT = os.environ.get("ASSET_STUDIO_GODOT")


# ------------------------------------------------------------------------------------------------------------------ cues
def test_sounds_come_in_turn_and_never_twice_in_a_row():
    moments = [Moment(n) for n in range(60)]
    for sounds in (["a", "b"], ["a", "b", "c"], ["a", "b", "c", "d", "e"]):
        dealt = [cue.audio for cue in cues(moments, sounds, volume=1, spread=0, seed="x")]
        assert all(one != other for one, other in zip(dealt, dealt[1:]))
        assert {dealt.count(one) for one in sounds} == {60 // len(sounds)}  # each as often as any other
    assert {cue.audio for cue in cues(moments, ["a"], volume=1, spread=0, seed="x")} == {"a"}
    assert cues(moments, [], volume=1, spread=0, seed="x") == cues([], ["a"], volume=1, spread=0, seed="x") == []


def test_the_same_seed_deals_the_same_and_later_moments_change_nothing_before_them():
    moments, sounds = [Moment(10 * n, 2) for n in range(12)], ["a", "b", "c", "d"]
    made = cues(moments, sounds, volume=.8, spread=6, seed="one")
    assert made == cues(moments[::-1], sounds, volume=.8, spread=6, seed="one") != cues(moments, sounds, volume=.8, spread=6, seed="two")
    assert made[:7] == cues(moments[:7], sounds, volume=.8, spread=6, seed="one")


def test_a_softer_moment_is_quieter_within_the_spread():
    moments = [Moment(n, strength) for n, strength in enumerate([4, 2, 0] * 40)]
    level = 20 * np.log10([cue.volume / .5 for cue in cues(moments, ["a"], volume=.5, spread=12, seed="x")])
    hard, half, soft = level[0::3], level[1::3], level[2::3]
    assert level.max() <= 1e-3 and level.min() >= -12 - 1e-2
    assert hard.mean() > half.mean() + 1.5 and half.mean() > soft.mean() + 1.5 and np.ptp(hard) > 3
    assert {cue.volume for cue in cues(moments, ["a"], volume=.5, spread=0, seed="x")} == {.5}


# ----------------------------------------------------------------------------------------------------------------- steps
MOTIONS = {"walk_cycle": True, "run_cycle": True, "jump_start": False, "casual_idle_breath": True, "lay_to_idle": False}


@pytest.fixture(scope="module")
def figure(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("figure"))
    body = store.import_path(FIGURE, skeleton_standard="assetstudio_mannequin")["id"]
    moved = motion_library.pack_clips_into_glb(store, body, [{"name": slug, "presetId": slug} for slug in MOTIONS])["asset"]["id"]
    return store, moved, list(MOTIONS)


@pytest.mark.parametrize("slug,feet", [("walk_cycle", 2), ("run_cycle", 2), ("jump_start", 1), ("casual_idle_breath", 0), ("lay_to_idle", 2)])
def test_the_steps_of_real_motions_are_where_a_sole_reaches_the_ground(figure, slug, feet):
    store, moved, order = figure
    clip = order.index(slug)
    found = steps.steps(store, moved, clip, MOTIONS[slug])
    assert len({step.foot for step in found.first}) == len(found.first) == feet and not found.missing
    # Judged with every point of the foot, from the file alone.
    body = bounds.model(store, moved)
    seconds = np.arange(0, found.seconds, 1 / 120)
    for step in found.first:
        sole = body.below(body.names[{"left_foot": "LeftFoot", "right_foot": "RightFoot"}[step.foot]])
        height = body.placed(clip, seconds, sole)[..., 1].min(1)
        at = np.searchsorted(seconds, step.seconds)
        assert height[at] < .06 and height[max(0, at - 30):at + 1].max() > height[at] + .02, (slug, step)
        assert height[at:at + 6].max() < height[at] + .02 and step.speed > .3, (slug, step)
    if MOTIONS[slug] and feet:
        # Round after round, each foot once, half a round apart.
        one, other = (step.seconds for step in found.again)
        assert abs(other - one - found.seconds / 2) < .12 * found.seconds


SWING = [(0, 0, 0), (.4, 0, 0), (.5, .10, .2), (.65, .02, .55), (.72, .02, .7), (.85, .15, .95), (1, 0, 1.2), (2, 0, 1.2)]  # seconds, up, forward


def strider(way=0.0, feet=("a", "b")) -> bytes:
    """A box 1.8 m high on two blocks. One stands, the other takes a step: low over the ground in the middle of its way, down after one
    second at 1 m/s. `way`: metres per second the ground goes by under it."""
    glb = GlbBuilder()
    faces = [t for a, b, c, d in SIDES for t in ([a, b, c], [a, c, d])]
    parts = [glb.primitive({"pos": CORNERS * size + low, "faces": faces}) for size, low in (((.4, 1.6, .3), (-.2, .2, -.15)), ((.1, .1, .3), (-.05, 0, -.15)))]
    clock = glb.accessor(np.array([key[0] for key in SWING], float))
    tracks = np.array([[-.15, up, forward - way * t] for t, up, forward in SWING]), np.array([[.15, 0, .3 - way * t] for t, *_ in SWING])
    clip = {"name": "stride", "samplers": [{"input": clock, "output": glb.accessor(track)} for track in tracks],
            "channels": [{"sampler": i, "target": {"node": i + 1, "path": "translation"}} for i in (0, 1)]}
    nodes = [{"name": "trunk", "mesh": 0, "children": [1, 2]}, *({"name": name, "mesh": 1, "translation": [x, 0, 0]} for name, x in zip(feet, (-.15, .15)))]
    return glb.pack(nodes, parts, animations=[clip])


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def web(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield client


def tone(store, name, pitch):
    t = np.arange(4800) / 48000
    return library.add_file(store, data=files.encode_wav((.4 * np.sin(2 * np.pi * pitch * t) * np.exp(-20 * t))[:, None], 48000), name=name, category="sfx")


@pytest.fixture
def three(store):
    return [tone(store, name, pitch) for name, pitch in (("Low", 200), ("Mid", 500), ("High", 900))]


def mapped(web, store, data, **slots):
    ident = store.import_bytes(data, "strider")["id"]
    if slots:
        answer = web.post(f"/production/motion/rig-map/{ident}", json={"boneMap": slots})
        assert answer.status_code == 200, answer.text
    return ident


@pytest.mark.parametrize("way", [0.0, 1.4, -2.0], ids=["through the scene", "on the spot", "backwards on the spot"])
def test_a_foot_that_only_passes_close_to_the_ground_makes_no_step(web, store, way):
    ident = mapped(web, store, strider(way), left_foot="a", right_foot="b")
    for loop in (False, True):
        found = steps.steps(store, ident, 0, loop)
        step, = found.first
        assert step.foot == "left_foot" and step.seconds == pytest.approx(1, abs=.035) and step.speed == pytest.approx(1, abs=.15)
        assert found.seconds == 2 and [s.seconds for s in found.again] == ([step.seconds] if loop else [])


# ------------------------------------------------------------------------------------------------------------------ deal
def rule(ident, sounds, when=START, **more):
    return {"id": ident, "audioIds": [entry["id"] for entry in sounds], "when": when, "volume": 1, "spread": 0, "seed": 0, **more}


def ask(web, given, status=200, **more):
    answer = web.post("/production/scene/sounds/deal", json={"scene": given, **more})
    assert answer.status_code == status, answer.text
    return answer.json()


def frames(answer, row):
    return [clip["startFrame"] for clip in answer["audioClips"] if (clip.get("by") or {}).get("row") == row]


def test_steps_follow_the_motion_and_a_sound_moved_by_hand_stays(web, store, three):
    ident = mapped(web, store, strider(), left_foot="a", right_foot="b")
    walker = actor("w", ident, startFrame=10, speed=2, loop=True, sounds=[rule("steps", three, STEPS)])
    made = scene([walker], fps=24, frames=125)
    first = ask(web, made)
    # One step in every round of one second, one second of the motion being twelve frames.
    assert frames(first, "w") == [22, 46, 70, 94, 118] and first["open"] == first["notes"] == []
    clips = first["audioClips"]
    assert all(one["audioId"] != other["audioId"] for one, other in zip(clips, clips[1:])) and {c["audioId"] for c in clips} == {e["id"] for e in three}
    clips[3]["muted"] = True
    made["audioClips"] = clips
    assert schema.problems(made) == [] and ask(web, made)["audioClips"] == clips

    # A person moves one; dealt again after the actor got slower, it is the only old one left.
    moved = made["audioClips"][1]
    moved.pop("by"), moved.update(startFrame=50)
    walker.update(speed=1, startFrame=0)
    again = ask(web, made)["audioClips"]
    assert [clip["startFrame"] for clip in again] == [24, 50, 72, 120] and moved in again and len({clip["id"] for clip in again}) == 4
    # Another seed deals them anew, at the same moments.
    walker["sounds"][0].update(seed=5, delay=-3)
    assert [clip["startFrame"] for clip in ask(web, made)["audioClips"]] == [21, 50, 69, 117]
    # Without its rule nothing of it is left.
    walker["sounds"] = []
    made["audioClips"] = [clip for clip in again if not clip.get("by")]
    assert ask(web, made)["audioClips"] == [moved]


def test_an_actor_without_that_motion_is_named_and_stops_nothing(web, store, three):
    still = store.import_path(FIGURE, skeleton_standard="assetstudio_mannequin")["id"]
    moving = mapped(web, store, strider(), left_foot="a", right_foot="b")
    rows = [actor("s", still, name="Statue", sounds=[rule("steps", three, STEPS)]), actor("n", moving, name="Ninth", clipIndex=9, sounds=[rule("steps", three, STEPS)]),
            actor("w", moving, sounds=[rule("steps", three, STEPS)])]
    answer = ask(web, scene(rows, fps=30, frames=90))
    assert [(note["row"], note["code"]) for note in answer["notes"]] == [("s", "SCENE_NO_CLIP"), ("n", "SCENE_NO_CLIP")]
    assert "Statue" in answer["notes"][0]["text"] and "Ninth" in answer["notes"][1]["text"] and frames(answer, "w") == [30]
    composed = tool(store, "scene", "compose", name="Yard", params={"fps": 30, "frames": 90, "actors": [{k: rows[0][k] for k in ("id", "assetId", "role", "name", "sounds")}]})
    assert any("Statue" in warning for warning in composed["warnings"])


def test_moments_with_a_name_are_found_in_effects_and_motions(web, store, three):
    low, mid, high = three
    door = store.import_bytes(box((.9, 1.8, .3)), "door")["id"]
    flash = effect("f", "projectile_impact", startFrame=20)  # its first part takes 24 frames
    flash["vfx"]["design"]["markers"]["bursts"] = {"phase": "impact", "frame": 6}
    flash["sounds"] = [rule("begin", [low]), rule("hit", [mid], {"type": "marker", "name": "bursts"}, delay=2), rule("typo", [mid], {"type": "marker", "name": "no such moment"})]
    leaf = actor("d", door, startFrame=5, events=[{"name": "slams", "frame": 7}], sounds=[rule("slam", [high], {"type": "marker", "name": "slams"})])
    # An effect runs at 30 frames per second in a scene of any rate.
    answer = ask(web, scene([leaf], items=[flash], fps=60, frames=600))
    assert frames(answer, "d") == [12] and frames(answer, "f") == [20, 20 + 2 * (24 + 6) + 2]
    note, = answer["notes"]
    assert (note["row"], note["sound"], note["code"]) == ("f", "typo", "VFX_MARKER") and "bursts" in note["text"]


def test_what_is_missing_is_said_and_nothing_is_put_in_its_place(web, store, three):
    unknown = mapped(web, store, strider())
    known = mapped(web, store, strider(1.0), left_foot="a")
    gone = tone(store, "Gone", 700)
    library.delete(store, gone["id"])
    old = {**deal.clip(three[0], "old", 12, 1.0), "by": {"row": "u", "sound": "steps"}}
    made = scene([actor("u", unknown, sounds=[rule("steps", three, STEPS)]), actor("k", known, sounds=[rule("steps", three, STEPS)]),
                  actor("b", unknown, startFrame=40, sounds=[rule("horn", [], name="Horn", request="a ship's horn, far away"), rule("lost", [gone, three[1]]), rule("late", three, delay=500)])],
                 fps=30, frames=90, audioClips=[old])
    answer = ask(web, made)
    assert answer["open"] == [{"row": "b", "sound": "horn", "name": "Horn", "request": "a ship's horn, far away", "frames": [40]}]
    notes = {(note["row"], note["sound"]): note for note in answer["notes"]}
    assert {place: note["code"] for place, note in notes.items()} == {("u", "steps"): "RIG_MAP_REQUIRED", ("k", "steps"): "FEET_MISSING", ("b", "lost"): "SOUND_GONE", ("b", "late"): "OUTSIDE"}
    assert notes["u", "steps"]["assetId"] == unknown and notes["u", "steps"]["missing"] == ["left_foot", "right_foot"]
    assert notes["k", "steps"]["missing"] == ["right_foot"]
    # The steps that were there stay until they can be measured, and what is there of a rule still plays.
    assert old in answer["audioClips"] and frames(answer, "k") == [30]
    assert [clip["audioId"] for clip in answer["audioClips"] if (clip.get("by") or {}).get("sound") == "lost"] == [three[1]["id"]]
    # After its feet were named the old one is replaced.
    assert web.post(f"/production/motion/rig-map/{unknown}", json={"boneMap": {"left_foot": "a", "right_foot": "b"}}).status_code == 200
    assert frames(ask(web, made, row="u"), "u") == [30]
    assert ask(web, made, 404, row="nobody")["code"] == "SCENE_NO_ROW"


@pytest.mark.parametrize("change,where", [
    (lambda s: s["items"][0]["sounds"][0].update(when=STEPS), "scene.items[0].sounds[0].when"),
    (lambda s: s["actors"][0]["sounds"][0].update(when={"type": "marker", "name": "never"}), "scene.actors[0].sounds[0].when.name"),
    (lambda s: s["actors"][0]["sounds"][0].update(audioIds=["a", "a"]), "scene.actors[0].sounds[0].audioIds"),
    (lambda s: s["actors"][0]["sounds"][0].update(audioIds=[]), "scene.actors[0].sounds[0].request"),
    (lambda s: s["actors"][0]["sounds"].append(copy.deepcopy(s["actors"][0]["sounds"][0])), "scene.actors[0].sounds"),
    (lambda s: s["actors"][0]["sounds"][0].update(soundClass="impact"), "scene.actors[0].sounds[0]"),
    (lambda s: s["audioClips"][0].update(by={"row": "e", "sound": "nothing"}), "scene.audioClips[0].by"),
])
def test_wrong_sounds_are_refused_with_their_place(web, store, three, change, where):
    made = scene([actor("a", "door", sounds=[rule("one", three)])], items=[effect("e", sounds=[rule("one", three)])], audioClips=[deal.clip(three[0], "c", 0, 1.0)])
    change(made)
    answer = ask(web, made, 422)
    assert answer["code"] == "INVALID_SCENE" and any(p["path"].startswith(where) for p in answer["problems"]), answer


# ------------------------------------------------------------------------------------------- edits, tools, files, exports
def tool(store, domain, action, ok=True, **args):
    result = asyncio.run(create_compact_mcp(store).call_tool(domain, {"action": action, **args}))
    answer = json.loads((result[0] if isinstance(result, tuple) else result)[0].text)
    assert answer["ok"] is ok, answer
    return answer["data"] if ok else answer["error"]


def test_an_edit_adds_a_sound_there_is_or_marks_one_that_is_missing(store, three, monkeypatch):
    made = scene([actor("a", "door")], fps=30, frames=120)
    seen = {}

    def planned(store, instruction, summary, frame, selected, **told):
        seen.update(told)
        return [{"addSound": {"name": "Slam", "frame": 90, "audioIds": [three[1]["id"]]}}, {"addSound": {"name": "Creak", "frame": 60, "request": "an old hinge turning slowly"}}]

    monkeypatch.setattr(scene_director, "plan_scene_edit", planned)
    edit = scene_director.ai_edit_scene_frame(store, {**made, "at": 90, "instruction": "the door slams at second 3, and creaks before"})
    assert [row["name"] for row in seen["sounds"]] and {row["id"] for row in seen["sounds"]} == {entry["id"] for entry in three}
    added, = edit["audioToAdd"]
    assert (added["name"], added["audioId"], added["startFrame"], added["url"]) == ("Slam", three[1]["id"], 90, three[1]["url"])
    cue, = edit["audioCues"]
    assert (cue["name"], cue["startFrame"], cue["request"]) == ("Creak", 60, "an old hinge turning slowly")
    assert scene_director.apply_edit(store, made, edit) == [] and schema.problems(made) == []

    for wrong in ({"name": "x", "frame": 0}, {"name": "x", "frame": 0, "audioIds": [three[0]["id"]], "request": "both"}, {"name": "x", "frame": 0, "soundClass": "impact"},
                  {"name": "x", "frame": 120, "request": "too late"}, {"name": "x", "frame": 0, "audioIds": ["feedfeedfeedfeed"]}, {"frame": 0, "request": "no name"}):
        with pytest.raises(Problem):
            scene_director.apply_scene_frame_patches(made, 0, [{"addSound": wrong}], store=store)


def test_an_edit_of_a_row_takes_its_sounds_along(store, three):
    made = scene([actor("a", "door", startFrame=10, sounds=[rule("one", three)]), actor("b", "door", sounds=[rule("one", three)])], fps=30, frames=120)
    made["audioClips"] = deal.dealt(store, made)["audioClips"]
    ident = {clip["by"]["row"]: clip["id"] for clip in made["audioClips"]}
    edit = scene_director.apply_scene_frame_patches(made, 0, [
        {"targetId": "a", "field": "startFrame", "op": "set", "value": 40}, {"targetId": ident["b"], "field": "startFrame", "op": "set", "value": 7}], store=store)
    assert scene_director.apply_edit(store, made, edit) == []
    assert [(clip["startFrame"], clip.get("by")) for clip in made["audioClips"]] == [(7, None), (40, {"row": "a", "sound": "one"})]


def test_an_edit_changes_all_sounds_of_a_row_at_once_and_keeps_them_dealt(web, store, three, monkeypatch):
    ident = mapped(web, store, strider(), left_foot="a", right_foot="b")
    made = scene([actor("w", ident, name="Guard", loop=True, sounds=[rule("steps", three, STEPS)])], items=[effect("e", sounds=[rule("one", three[:1], volume=.5)])], fps=30, frames=600)
    made["audioClips"] = [*ask(web, made)["audioClips"], deal.clip(three[0], "bell", 0, 1.0)]
    single = made["audioClips"][3]
    seen = {}

    def planned(store, instruction, summary, frame, selected, **told):
        seen.update(summary)
        return [{"targetId": "w", "sound": "steps", "field": "volume", "op": "scale", "value": .5}, {"targetId": "w", "sound": "steps", "field": "delay", "op": "shift", "value": 2},
                {"targetId": "e", "sound": "one", "field": "spread", "op": "set", "value": 6}, {"targetId": single["id"], "field": "muted", "op": "set", "value": True}]

    monkeypatch.setattr(scene_director, "plan_scene_edit", planned)
    edit = scene_director.ai_edit_scene_frame(store, {**made, "at": 590, "selectedAudioId": single["id"], "instruction": "softer steps, a little later"})
    # The model reads one line about the steps, not one of each.
    told, = seen["actors"][0]["sounds"]
    assert told["plays"] == 10 and [row["id"] for row in seen["audioClips"]] == [single["id"], "bell"]
    before = [clip["startFrame"] for clip in made["audioClips"] if clip.get("by", {}).get("row") == "w"]
    assert scene_director.apply_edit(store, made, edit) == [] and schema.problems(made) == []
    steps_now = [clip for clip in made["audioClips"] if clip.get("by", {}).get("row") == "w"]
    assert [clip["startFrame"] for clip in steps_now] == [at + 2 for at in before] and {clip["volume"] for clip in steps_now} == {.5}
    assert [clip["id"] for clip in made["audioClips"] if clip["muted"]] == [single["id"]] and made["items"][0]["sounds"][0]["spread"] == 6
    for wrong in ({"actors": [{**made["actors"][0], "sounds": "loud"}]}, {"audioClips": [{"id": "c", "by": {"row": "w", "sound": "steps"}}]}):
        assert web.post("/production/scene/ai-frame-edit", json={**made, **wrong, "at": 0, "instruction": "softer"}).status_code == 422
    for wrong in ({"sound": "nothing"}, {"value": 9}, {"field": "seed"}, {"op": "scale", "field": "delay"}):
        with pytest.raises(Problem):
            scene_director.apply_scene_frame_patches(made, 0, [{"targetId": "w", "sound": "steps", "field": "volume", "op": "set", "value": 1, **wrong}], store=store)


def test_pictures_for_a_review_are_spread_over_a_scene_full_of_steps(web, store, three):
    ident = mapped(web, store, strider(), left_foot="a", right_foot="b")
    made = scene([actor("w", ident, loop=True, sounds=[rule("steps", three, STEPS)])], fps=30, frames=900)
    made["audioClips"] = ask(web, made)["audioClips"]
    assert choose_sample_frames(made) == [0, 225, 450, 674]
    made["audioClips"] += [deal.clip(three[0], f"own{n}", 90 * n, 1.0) for n in range(10)]
    assert choose_sample_frames(made) == [0, 180, 360, 450, 630, 810]


def test_agents_compose_and_deal_with_the_same_rules(web, store, three):
    ident = mapped(web, store, strider(), left_foot="a", right_foot="b")
    walker = {"id": "w", "assetId": ident, "role": "character", "sounds": [rule("steps", three, STEPS), rule("horn", [], name="Horn", request="a horn")]}
    composed = tool(store, "scene", "compose", name="Walk", params={"fps": 30, "frames": 90, "actors": [walker]})
    assert any("Horn" in warning for warning in composed["warnings"])
    saved = scenes.get_scene(store, composed["sceneId"])
    assert [(clip["startFrame"], clip["by"]) for clip in saved["scene"]["audioClips"]] == [(30, {"row": "w", "sound": "steps"})]
    # Another agent changes the scene and has the sounds follow.
    changed = copy.deepcopy(saved["scene"])
    changed["actors"][0]["startFrame"] = 20
    tool(store, "scene", "save", scene_id=composed["sceneId"], name="Walk", params={"scene": changed, "revision": saved["revision"]})
    answer = tool(store, "scene", "deal_sounds", scene_id=composed["sceneId"])
    assert [row["sound"] for row in answer["open"]] == ["horn"]
    assert [clip["startFrame"] for clip in scenes.get_scene(store, composed["sceneId"])["scene"]["audioClips"]] == [50]
    # Only answered, only one row.
    assert [clip["startFrame"] for clip in tool(store, "scene", "deal_sounds", params={"scene": saved["scene"], "rows": ["w"]})["audioClips"]] == [30]
    assert tool(store, "scene", "deal_sounds", ok=False, params={"scene": saved["scene"], "rows": "w"})["code"]


def test_a_scene_leaves_with_every_sound_once_and_says_which_are_missing(web, store, three, monkeypatch):
    ident = mapped(web, store, strider(), left_foot="a", right_foot="b")
    made = scene([actor("w", ident, loop=True, sounds=[rule("steps", three[:2], STEPS), rule("horn", [], name="Horn", request="a horn")])], fps=30, frames=400,
                 audioCues=[{"id": "q", "startFrame": 3, "name": "Creak", "request": "a hinge"}])
    made["audioClips"] = [{**clip, "muted": n == 0} for n, clip in enumerate(ask(web, made)["audioClips"])]
    assert len(made["audioClips"]) == 7
    with pytest.raises(Problem, match="Horn.*F003 Creak") as refused:
        scene_director.export_scene_bundle(store, {"scene": made, "target": "blender"})
    assert refused.value.code == "SCENE_INCOMPLETE"
    assert refused.value.extra["sounds"] == [{"id": "horn", "row": "w", "name": "Horn"}, {"id": "q", "name": "Creak", "startFrame": 3}]
    bundle = scene_director.export_scene_bundle(store, {"scene": made, "target": "blender", "leaveOut": ["sounds"]})
    root, said = Path(bundle["bundleDir"]), json.loads(Path(bundle["manifestPath"]).read_text("utf-8"))
    assert sorted(p.name for p in (root / "audio").iterdir()) == ["sound_1.wav", "sound_2.wav"]
    for row, clip in zip(said["audioClips"], made["audioClips"]):
        assert (root / row["bundlePath"]).read_bytes() == library.path(store, clip["audioId"]).read_bytes()
        assert (row["startFrame"], row["volume"], row["muted"]) == (clip["startFrame"], clip["volume"], clip["muted"])
    assert any("Horn" in warning and "Creak" in warning for warning in bundle["warnings"])
    # Where sounds can be unpacked, whole ones come along and the scene plays their takes.
    plates = make.save(store, PLATE, {}, name="Plate", category="sfx", takes=[0, 1, 2])
    made["audioClips"].append(deal.clip(plates[1], "plate", 5, 1))
    for target, plays in (("godot", ".tres"), ("unity", ".asset")):
        bundle = scene_director.export_scene_bundle(store, {"scene": made, "target": target, "leaveOut": ["sounds"]})
        root, said = Path(bundle["bundleDir"]), json.loads(Path(bundle["manifestPath"]).read_text("utf-8"))
        for row, clip in zip(said["audioClips"], made["audioClips"]):
            assert files.read_wav((root / row["bundlePath"]).read_bytes())[0].tolist() == files.read_wav(library.path(store, clip["audioId"]).read_bytes())[0].tolist()
            assert (root / row["bundlePath"]).with_name((root / row["bundlePath"]).stem.rpartition("_")[0] + plays).is_file()
        assert len({row["bundlePath"] for row in said["audioClips"]}) == 3 and len(list(root.rglob("*.wav"))) == 5
        assert said["audioClips"][-1]["bundlePath"].endswith("_2.wav")
    # What an engine cannot do is said: a source of Unity is not louder than the file.
    made["audioClips"][-1]["volume"] = 1.4
    said = {target: " ".join(scene_director.export_scene_bundle(store, {"scene": made, "target": target, "leaveOut": ["sounds"]})["warnings"]) for target in ("godot", "unity")}
    assert "Plate #2" in said["unity"] and "Plate #2" not in said["godot"]
    # A sound that was deleted stops the export by its name, before anything in the scene is paid for.
    library.delete(store, three[0]["id"])
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: pytest.fail("paid for a bundle that cannot be made"))
    with pytest.raises(Problem, match="Low") as lost:
        scene_director.export_scene_bundle(store, {"scene": made, "target": "blender", "leaveOut": ["sounds"]})
    assert lost.value.code == "SCENE_SOUND_GONE"


GODOT_LISTENS = """extends Node
var heard := {}
func _process(_delta):
	for player in get_tree().root.find_children("*", "AudioStreamPlayer", true, false):
		if player.playing: heard[player.name] = true
	if Time.get_ticks_msec() > 9000: get_tree().quit()
func _exit_tree():
	print("HEARD ", JSON.stringify(heard.keys()))
"""


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor")
def test_godot_moves_and_sounds_as_the_scene_does(figure):
    store, moved, order = figure
    plate = make.save(store, PLATE, {}, name="Plate / 1", category="sfx", takes=[0])[0]
    made = scene([actor(slug, moved, clipIndex=n, x=n, loop=MOTIONS[slug]) for n, slug in enumerate(order)], fps=30, frames=60,
                 audioClips=[deal.clip(plate, f"heard-{slug}", 5 * n, 1) for n, slug in enumerate(order)])
    root = Path(scene_director.export_scene_bundle(store, {"scene": made, "target": "godot"})["bundleDir"])
    (root / "listens.gd").write_text(GODOT_LISTENS, encoding="utf-8")
    (root / "override.cfg").write_text('[autoload]\nListens="*res://listens.gd"\n', encoding="utf-8")
    for args in (["--import"], []):
        done = subprocess.run([GODOT, "--headless", "--path", str(root), *args], capture_output=True, text=True, encoding="utf-8", timeout=300)
        wrong = [line for line in (done.stdout + done.stderr).splitlines() if "ERROR" in line and "still in use at exit" not in line]
        assert not wrong, wrong  # one for every motion the timeline does not find
    assert sorted(json.loads(re.search(r"HEARD (.+)", done.stdout)[1])) == sorted(f"heard-{slug}" for slug in order)


@pytest.mark.blender
@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_blender_takes_more_sounds_than_it_has_channels(store, three, tmp_path):
    door = store.import_bytes(box((.9, 1.8, .3)), "door")["id"]
    made = scene([actor("d", door)], fps=30, frames=400, audioClips=[deal.clip(three[n % 3], f"c{n}", 2 * n, .5) for n in range(150)])  # each lasts three frames
    bundle = Path(scene_director.export_scene_bundle(store, {"scene": made, "target": "blender"})["bundleDir"])
    look = """
import bpy, json, runpy, sys
runpy.run_path(json.load(open(sys.argv[-1], encoding="utf-8")), run_name="__main__")
editor = bpy.context.scene.sequence_editor
strips = editor.strips_all if hasattr(editor, "strips_all") else editor.sequences_all
print("ASTUDIO_RESULT " + json.dumps({s.name: [s.frame_final_start, s.frame_final_end, s.channel, s.volume] for s in strips}))
"""
    placed = blender.result(blender.run_source(look, str(bundle / "assemble_in_blender.py"), cwd=tmp_path, what="test", store=store))
    assert {name: row[0] for name, row in placed.items()} == {f"c{n}": 2 * n for n in range(150)} and {row[3] for row in placed.values()} == {.5}
    lanes = sorted((row[2], row[0], row[1]) for row in placed.values())
    assert max(lane for lane, *_ in lanes) == 2 and all(one[0] != other[0] or one[2] <= other[1] for one, other in zip(lanes, lanes[1:]))


def test_a_scene_of_the_first_format_opens_and_says_which_settings_it_lost(store, three):
    door = store.import_bytes(box((.9, 1.8, .3)), "door")["id"]
    old = {"name": "Harbour", "fps": 30, "durationFrames": 90, "camera": {"preset": "closeup"}, "audioLinks": {"c": {"targetId": "a", "offsetFrames": 4}},
           "actors": [{"id": "a", "name": "Guard", "assetId": door, "role": "character", "surface": "stone", "footstepWeight": "heavy", "contactFrames": [3, 9]}, {"id": "b", "name": "Cat", "assetId": door, "role": "prop"}],
           "items": [{**effect("e"), "name": "Blast", "sound": {"soundClass": "explosion", "material": "stone", "weight": "heavy"}}],
           "audioClips": [{"id": "c", "audioId": three[0]["id"], "name": "Low", "url": three[0]["url"], "durationSec": .1, "category": "sfx", "startFrame": 12, "soundClass": "impact", "linkedTargetId": "a"}],
           "audioCues": [{"id": "q", "name": "Slam", "startFrame": 30, "soundClass": "impact", "material": "wood", "weight": "heavy", "reason": "the door"}]}
    opened = convert.upgraded(store, old)
    assert schema.problems(opened.scene) == []
    clip, = opened.scene["audioClips"]
    assert (clip["startFrame"], clip["audioId"]) == (12, three[0]["id"]) and set(clip) <= set(schema.FORMAT["audioClips"]["fields"])
    cue, = opened.scene["audioCues"]
    assert (cue["name"], cue["startFrame"]) == ("Slam", 30) and all(word in cue["request"] for word in ("impact", "wood", "heavy", "the door"))
    said = " ".join(opened.notes)
    assert "Guard" in said and "Blast" in said and "Cat" not in said and len(opened.notes) == 2
    # Saved in between, by whoever, the person is still told.
    ident = scenes.save_scene(store, name="Harbour", scene=scene())["id"]
    with store.write() as db:
        db.execute("UPDATE unified_scenes SET scene_json = ? WHERE id = ?", (json.dumps(old), ident))
    assert scenes.get_scene(store, ident)["notes"] == tool(store, "scene", "get_saved", scene_id=ident)["scene"]["notes"] == opened.notes
    assert tool(store, "scene", "deal_sounds", scene_id=ident)["sceneNotes"] == opened.notes and scenes.get_scene(store, ident)["notes"] == []


def test_the_sound_tool_of_agents(store, three, tmp_path):
    rows = tool(store, "sfx", "list", limit=2)
    assert rows["total"] == 3 and len(rows["items"]) == 2 and "waveform" not in rows["items"][0]
    wav = tmp_path / "recording.wav"
    wav.write_bytes(library.path(store, three[0]["id"]).read_bytes())
    entry = tool(store, "sfx", "import", name="Take one", category="voice", params={"filePath": str(wav)})["audio"]
    assert (entry["name"], entry["category"]) == ("Take one", "voice") and "waveform" not in entry
    assert "category" in tool(store, "sfx", "import", ok=False, name="x", params={"filePath": str(wav)})["message"]
    assert tool(store, "sfx", "rename", audio_id=entry["id"], name="Take 1")["audio"]["name"] == "Take 1" == library.get(store, entry["id"])["name"]
    packed = tool(store, "sfx", "export", params={"audioIds": [entry["id"], three[1]["id"]], "format": "ogg"})
    assert Path(packed["path"]).read_bytes()[:2] == b"PK"
    assert tool(store, "sfx", "delete", audio_id=entry["id"]) and tool(store, "sfx", "get", ok=False, audio_id=entry["id"])["code"]


@pytest.mark.parametrize("action,args", [("add_actor", {"asset_id": "missing", "params": {}}), ("bind_vfx_socket", {"item_id": "v", "params": {"actorId": "a"}}),
                                         ("bind_vfx_socket", {"item_id": "v", "params": {"actorId": "a", "boneName": "Spine", "mode": "snap"}})])
def test_a_tool_call_without_what_it_needs_is_refused(store, action, args):
    error = tool(store, "scene", action, ok=False, **args)
    assert any(word in error["message"] for word in ("role", "boneName", "mode")), error
