"""Whole scenes as files of Blender: what its script is given to make, that motions stay what they are between their keys, and that nothing is
paid for when no Blender is here that can make it. The last test needs Blender 5.2."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from blender_env import install_stand_in
from glb_fixture import quaternion
from places import HELPERS
from scene_fixtures import actor, box, courtyard, exported, hall, mill, scene, studio
from test_scene_engines import check_state

from core_daemon import blender as program
from core_daemon.presets import paid_export
from core_daemon.scene_design import bounds, engines
from core_daemon.scene_design.engines import blender
from core_daemon.store import Problem, Store

PROBE = HELPERS / "blender_scene_probe.py"
SCENES = {"studio": studio, "hall": hall, "courtyard": courtyard}
AGREED = ["effects", "interfaces"]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


# ----------------------------------------------------------------------------------------------------------------- the plan
def test_the_script_is_given_all_of_a_scene_under_names_that_blender_can_keep(store, monkeypatch):
    """Objects of one file share one list of names. The names people gave stay on the markers and the cast."""
    seen = {}

    def run(script, args, *, cwd, writes, **_more):
        seen.update(json.loads(Path(args[0]).read_text(encoding="utf-8")), files={file.name for file in cwd.iterdir()})
        writes[0].write_bytes(b"BLENDER")
        return ""

    monkeypatch.setattr(program, "run", run)
    monkeypatch.setattr(blender, "check_tools", lambda store: None)
    for name, make in SCENES.items():
        made = make(store)
        done = exported(store, made, "blender", title="Night / 夜 🏮", allowed=AGREED)
        said, (file,) = done["said"], Path(done["path"]).rglob("*.blend")
        assert file == Path(done["open"]) and file.read_bytes() == b"BLENDER"
        assert [row["label"] for row in seen["cast"]] == [row["name"] for row in made["actors"]] and [row["label"] for row in seen["shots"]] == [row["name"] for row in made["shots"]]
        names = [row["name"] for rows in (seen["cast"], seen["shots"], seen["lamps"]) for row in rows]
        assert len({one.casefold() for one in names}) == len(names) and set(names) <= set(said["names"].values()), name
        assert seen["files"] >= {row["file"] for row in (*seen["models"], *seen["sounds"])} | {"set.glb", "sky.hdr", "around.hdr"}
        assert [row["from"] for row in seen["shots"]] == [row["from"] for row in made["shots"]] and len(seen["sounds"]) == len(made["audioClips"])
        # Sounds that are heard at the same time lie in different lanes.
        lanes = [(row["lane"], row["from"], row["from"] + row["frames"]) for row in seen["sounds"]]
        assert not [1 for i, (lane, _, end) in enumerate(lanes) for other, start, _ in lanes[i + 1:] if lane == other and start < end]


def test_a_motion_is_the_same_between_keys_for_a_program_that_goes_straight(store):
    """Blender goes straight from one key of a rotation to the next, number by number; glTF goes around an arc."""
    raw = mill()
    doc = blender._load_glb(blender.plain_motions(raw))
    rest, clip = doc.gltf["animations"]
    assert [rest["name"], clip["name"]] == ["rest", "0"]
    turns = next(clip["samplers"][one["sampler"]] for one in clip["channels"] if one["target"]["path"] == "rotation")
    times, rows = np.ravel(blender._read_accessor(doc, turns["input"], "SCALAR")), np.asarray(blender._read_accessor(doc, turns["output"], "VEC4"), float)
    for at in np.linspace(0, 3, 200):
        straight = np.array([np.interp(at, times, column) for column in rows.T])
        there = abs(np.dot(straight / np.linalg.norm(straight), quaternion((0, 0, 1), 120 * at)))
        assert np.degrees(2 * np.arccos(min(1, there))) < .1
    still = {one["target"]["path"]: np.ravel(blender._read_accessor(doc, rest["samplers"][one["sampler"]]["output"], kind)) for one in rest["channels"]
             if (kind := {"rotation": "VEC4", "translation": "VEC3", "weights": "SCALAR"}[one["target"]["path"]])}
    assert np.allclose(still["translation"], [0, 1.3, .25]) and np.allclose(still["rotation"], [0, 0, 0, 1]) and np.allclose(still["weights"], 0)
    assert blender.plain_motions(box((1, 1, 1))) == box((1, 1, 1))


# ---------------------------------------------------------------------------------------------------------------- refusals
def test_nothing_is_authorized_when_there_is_no_blender_to_make_it_with(store, tmp_path, monkeypatch):
    """Unity gets its models from Blender, and a scene for Blender is written by it."""
    def paid(*_args, **_more):
        raise AssertionError("authorized before the programs were looked for")

    made = scene([actor("a", store.import_bytes(box((1, 1, 1)), "crate")["id"])])
    monkeypatch.setattr(paid_export, "authorize_export", paid)
    monkeypatch.setenv("ASSET_STUDIO_BLENDER", str(tmp_path / "missing"))
    for target in ("blender", "unity"):
        with pytest.raises(program.NotInstalled):
            exported(store, made, target)
    install_stand_in(tmp_path, monkeypatch)
    stand_in = tmp_path / "stand_in.py"
    stand_in.write_text(stand_in.read_text(encoding="utf-8").replace("Blender 5.2.2", "Blender 4.5.1"), encoding="utf-8")
    with pytest.raises(Problem) as refused:
        exported(store, made, "blender")
    assert refused.value.code == "BLENDER_VERSION" and "4.5.1" in str(refused.value)
    assert not list(store.root.glob("exports/scenes/*"))


# ------------------------------------------------------------------------------------------------------------- the program
@pytest.mark.blender
def test_blender_shows_what_the_app_shows(store, tmp_path):
    for name, make in SCENES.items():
        made = make(store)
        done = exported(store, made, "blender", title="Night / 夜 🏮", ident=f"scene-{name}", allowed=AGREED)
        said, job, answer = done["said"], tmp_path / f"{name}.json", tmp_path / f"{name}.said.json"
        said["effects"], said["interfaces"] = [], []  # they are not there, and the README says so
        cuts = [row["from"] for row in said["shots"][1:]]
        frames = sorted({0, *cuts, *(cut - 1 for cut in cuts), said["frames"] // 2, said["frames"] - 1})
        job.write_text(json.dumps({"frames": frames, "said": str(answer), "pictures": None}), encoding="utf-8")
        ran = subprocess.run([str(program.executable()), "--background", "--factory-startup", done["open"], "--python-exit-code", "1", "--python", str(PROBE), "--", str(job)],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]
        found = json.loads(answer.read_text(encoding="utf-8"))
        named = lambda group, rows: [said["names"][f"object/{group}/{row['id']}"] for row in rows]
        assert found["actors"] == named("actor", said["actors"])
        assert found["markers"] == [[row["from"], row["name"], node] for row, node in zip(said["shots"], named("shot", said["shots"]))]
        assert found["lamps"] == {node: {"sun": "SUN", "point": "POINT", "spot": "SPOT", "area": "AREA"}[row["type"]] for row, node in zip(said["set"]["lights"], named("light", said["set"]["lights"]))}
        assert found["frames"] == [0, said["frames"] - 1, said["fps"]] and found["size"] == [said["width"], said["height"]]
        heard = sorted([start, mute, volume] for _, _, start, _, volume, mute, _ in found["strips"])
        assert heard == [pytest.approx(row) for row in sorted([row["start"], row["muted"], row["volume"]] for row in said["sounds"])]
        # It is one file that needs no other and says nothing about this computer.
        assert all(packed for *_, packed in found["strips"]) and not found["missing"] and not found["loose"]
        cast = bounds.Cast(store, made)
        for row, node in zip(said["actors"], named("actor", said["actors"])):
            row["node"] = node
        for row, node in zip(said["shots"], named("shot", said["shots"])):
            row["node"] = node
        for frame in frames:
            state = found["states"][str(frame)]
            check_state(store, made, said, frame, state, focal=True, written=lambda bone: bone)
            for row in said["actors"]:
                whole = np.array(state["parts"][row["node"]])
                points = cast.surface(row["id"], frame).triangles.reshape(-1, 3)
                assert np.abs(whole[:, 0].min(0) - points.min(0)).max() < .01 and np.abs(whole[:, 1].max(0) - points.max(0)).max() < .01, (name, frame, row["node"])
