"""Sounds in game projects: which takes come along, what an engine makes of them, and what stays when a sound is sent again.
The editor of Unreal is played by `Game.run`. The last tests need a real one: ASSET_STUDIO_GODOT, ASSET_STUDIO_UNITY or
ASSET_STUDIO_UNREAL with its path."""

import asyncio
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sound_designs import PLATE, STREAM, one
from test_engine_place import MARKS, Game as Project

from core_daemon import engine_place, engine_projects
from core_daemon.api import create_app
from core_daemon.engine_place import ROOT, unity_guid
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.sound_design import engines, files

FIXED = one({"type": "tone", "pitch": 400, "partials": [{"ratio": 1, "gain": 0}]}, seconds=.4)
PLAYS = {"godot": ".tres", "unity": ".asset", "unreal": ".uasset"}
GODOT, UNITY, UNREAL = (os.environ.get(f"ASSET_STUDIO_{name}") for name in ("GODOT", "UNITY", "UNREAL"))


def recording(channels=2, *extra: bytes) -> bytes:
    """A WAV as other programs write it: 32-bit float at 44.1 kHz, with chunks of their own in front of the samples."""
    pcm = np.repeat(np.sin(np.arange(4410) / 9)[:, None] * .3, channels, 1).astype("<f4").tobytes()
    chunks = (b"fmt ", struct.pack("<HHIIHH", 3, channels, 44100, 44100 * 4 * channels, 4 * channels, 32)), *extra, (b"data", pcm)
    body = b"WAVE" + b"".join(name + struct.pack("<I", len(data)) + data for name, data in chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


ROUND = (b"smpl", struct.pack("<9I6I", 0, 0, 22676, 60, 0, 0, 0, 1, 0, 0, 0, 100, 2000, 0, 0))


class Game(Project):
    """A game project, and the library the sounds come from."""

    def __init__(self, *args):
        super().__init__(*args)
        self.web = TestClient(create_app(self.store, "test"), headers={"Authorization": "Bearer test"})

    def run(self, args, *, env=None, timeout=0):
        """What bridges/sfx/unreal/import_sounds.py does in the editor."""
        self.starts += 1
        job = json.loads(Path(env["ASSETSTUDIO_JOB"]).read_text(encoding="utf-8"))
        folder, made = Path(job["folder"]), []
        sound = json.loads((folder / "sound.json").read_text(encoding="utf-8"))
        for name, kind, content in (*((take["file"].removesuffix(".wav"), "SoundWave", (folder / take["file"]).read_bytes()) for take in sound["takes"]),
                                    (sound["name"], "MetaSoundSource", json.dumps(sound).encode())):
            asset = self.project / "Content" / job["destination"].removeprefix("/Game/") / f"{name}.uasset"
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(b"\0" + content)
            made.append({"path": f"{job['destination']}/{name}.{name}", "class": kind})
        Path(env["ASSETSTUDIO_ANSWER"]).write_text(json.dumps({"assets": made}), encoding="utf-8")

    def made(self, design, name, takes=(0,), **more) -> list[str]:
        answer = self.web.post("/production/sfx/save", json={"design": design, "name": name, "category": "sfx", "takes": list(takes), **more})
        return [entry["id"] for entry in answer.json()["audio"]]

    def brought(self, data: bytes, name: str) -> str:
        return self.web.post("/production/sfx/import", params={"name": name, "category": "sfx"}, content=data).json()["audio"]["id"]

    def give(self, ids, status=200, **more):
        answer = self.web.post(f"/production/sfx/send/{self.target}", json={"ids": ids, "projectPath": str(self.project), **more})
        assert answer.status_code == status, answer.text
        return answer.json()


@pytest.fixture(params=ROOT)
def game(request, tmp_path, monkeypatch):
    return Game(tmp_path, monkeypatch, request.param)


def wav_chunks(data: bytes) -> dict[bytes, bytes]:
    at, found = 12, {}
    while at < len(data):
        size = struct.unpack("<I", data[at + 4:at + 8])[0]
        found[data[at:at + 4]], at = data[at + 8:at + 8 + size], at + 8 + size + size % 2
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    return found


def test_an_archive_brings_every_sound_with_its_takes(game):
    plates, stream = game.made(PLATE, "Plate", [0, 1, 2, 3]), game.made(STREAM, "Fan / 2")
    bell = game.brought(recording(2, ROUND), "门铃")
    answer = game.web.post("/production/sfx/export", json={"ids": [plates[3], bell, plates[0], *stream], "target": game.target})
    with zipfile.ZipFile(io.BytesIO(answer.content)) as packed:
        there = {path: packed.read(path) for path in packed.namelist()}
    assert not any("{name}" in path or b"{name}" in data for path, data in there.items() if not path.endswith((".wav", ".py")))
    sounds = {said["title"]: (path.removesuffix("sound.json"), said) for path, data in there.items() if path.endswith("/sound.json") for said in [json.loads(data)]}
    assert set(sounds) == {"Plate", "Fan / 2", "门铃"} and all(folder.startswith(engines.ENGINES[game.target].folder + "/") for folder, _ in sounds.values())
    numbers = {title: [int(re.search(r"_(\d)\.wav$", take["file"])[1]) for take in said["takes"]] for title, (_, said) in sounds.items()}
    assert numbers == {"Plate": [1, 4], "Fan / 2": [1], "门铃": [1]}, "a take keeps its number"
    assert {title: (said["loop"], said["pitch"], said["level"]) for title, (_, said) in sounds.items()} == {
        "Plate": (False, 2, 2), "Fan / 2": (True, 0, 0), "门铃": (False, 0, 0)}
    for title, (folder, said) in sounds.items():
        assert (said["licence"], said["licenceUntil"], said["target"]) == ("commercial", "perpetual", game.target)
        assert said["name"] in there[folder + "README.md"].decode()
        for take in said["takes"]:
            chunks = wav_chunks(there[folder + take["file"]])
            audio, rate = files.read_wav(there[folder + take["file"]])
            assert (audio.shape[1], rate) == (take["channels"], take["sampleRate"]) and abs(len(audio) / rate - take["seconds"]) < .001
            assert struct.unpack("<H", chunks[b"fmt "][:2])[0] == 1 and chunks[b"fmt "][14] in (16, 24)
            # The mark of a loop is the only thing beside the samples, also when the file of a recording had one.
            assert set(chunks) == {b"fmt ", b"data"} | ({b"smpl"} if said["loop"] else set())
            if said["loop"]:
                assert struct.unpack("<II", chunks[b"smpl"][44:52]) == (0, len(audio) - 1)
        plays = {path: data.decode() for path, data in there.items() if path == f"{folder}{said['name']}{PLAYS[game.target]}"}
        assert len(plays) == (game.target != "unreal")
        for text in plays.values():
            if game.target == "godot":
                assert re.findall(r'path="([^"]+)"', text) == [take["file"] for take in said["takes"]]
            if game.target == "unity":
                guids = {re.search(rb"guid: (\w+)", data)[1].decode(): path for path, data in there.items() if path.endswith(".meta")}
                script, *clips = re.findall(r"guid: (\w+)", text)
                assert guids[script].endswith("/StudioSound.cs.meta") and [guids[clip] for clip in clips] == [f"{folder}{take['file']}.meta" for take in said["takes"]]
    if game.target == "unreal":
        assert f"{engines.ENGINES['unreal'].folder}/import_sounds.py" in there


def test_a_sound_is_sent_again_with_more_takes(game):
    plates, other = game.made(PLATE, "Plate", [0, 1, 2]), game.brought(recording(), "Bell")
    first = game.give(plates[:2])
    folder, name = Path(first["path"]), first["name"]
    assert first["title"] == "Plate" and name.startswith("Plate_") and {f"{name}_1.wav", f"{name}_2.wav"} < set(first["files"]) and f"{name}_3.wav" not in first["files"]
    if game.target == "unreal":
        assert [asset["path"].split(".")[-1] for asset in first["assets"]] == [name, f"{name}_1", f"{name}_2"]
    before = game.files()
    assert game.give(plates[:2])["reused"] is True and game.files() == before and game.starts == (game.target == "unreal")

    bell = game.give([other])
    assert {path: at for path, at in game.files().items() if path in before} == before, "another sound disturbs nothing"
    known = game.identities(folder)
    second = game.give([plates[2], plates[0], plates[1]])
    assert (second["path"], second["updated"], second["notes"]) == (first["path"], True, []) and f"{name}_3.wav" in second["files"]
    assert known.items() <= game.identities(folder).items()
    assert hashlib.sha256((folder / f"{name}_1.wav").read_bytes()).hexdigest() == first["files"][f"{name}_1.wav"] == second["files"][f"{name}_1.wav"]
    placed = game.web.get(f"/production/placed/{game.target}", params={"kind": "sfx", "ident": second["ident"], "projectPath": str(game.project)}).json()
    assert placed["delivered"] and {row["name"] for row in placed["updatable"]} == {"Plate", "Bell"}

    # A new design takes the place of the old one: what the project knows it by stays.
    newer = game.made({**PLATE, "vary": {"pitch": 1}}, "Better Plate", [0, 1])
    done = game.give(newer, replaces=second["ident"])
    assert (done["path"], done["name"], done["title"], done["replaced"]) == (first["path"], name, "Better Plate", second["ident"])
    said = json.loads((folder / "sound.json").read_text(encoding="utf-8"))
    assert (said["pitch"], said["level"], len(said["takes"])) == (1, 0, 2) and not (folder / f"{name}_3.wav").exists()
    if game.target != "unreal":
        plays = name + PLAYS[game.target]
        assert game.identities(folder)[plays + (".meta" if game.target == "unity" else "")] == known[plays + (".meta" if game.target == "unity" else "")]
    if game.target == "unity":
        text = (folder / f"{name}.asset").read_text(encoding="utf-8")
        assert all(known[f"{name}_{n}.wav.meta"] in text for n in (1, 2)) and unity_guid("sfx", done["ident"], "{name}_1.wav") not in text

    changed = game.project / "Content/AssetStudioAssets" / name / f"{name}.uasset" if game.target == "unreal" else folder / (name + PLAYS[game.target])
    changed.write_bytes(changed.read_bytes() + b"\nmine")
    before = game.files()
    refused = game.give(newer[:1], 409)
    assert (refused["code"], refused["files"]) == ("FILES_CHANGED", [changed.relative_to(game.project).as_posix()]) and game.files() == before
    assert Path(bell["path"]).is_dir()


def test_what_cannot_go_into_an_engine_is_said_and_nothing_is_written(game):
    plates, bell, wide = game.made(PLATE, "Plate", [0, 1]), game.brought(recording(), "Bell"), game.brought(recording(6), "Hall")
    before = game.files()
    assert game.give([*plates, bell], 422)["code"] == "SFX_ONE_SOUND"
    if game.target != "unity":  # which takes up to eight channels
        refused = game.give([wide], 422)
        assert refused["code"] == "SFX_CHANNELS" and "Hall" in refused["detail"] and "6" in refused["detail"]
        assert game.web.post("/production/sfx/export", json={"ids": [wide], "target": game.target}).json()["code"] == "SFX_CHANNELS"
    game.give(["feedfeedfeedfeed"], 404)
    game.give(plates, 404, replaces="nobody")
    game.give([], 422)
    export = {"ids": plates, "target": game.target}
    assert game.web.post("/production/sfx/export", json={**export, "format": "ogg"}).json()["code"] == "SFX_FORMAT"
    assert game.web.post("/production/sfx/send/blender", json={"ids": plates, "projectPath": str(game.project)}).status_code == 422
    (game.project / MARKS[game.target]).unlink()
    game.give(plates, 422)
    assert game.files().keys() == before.keys() - {MARKS[game.target]}


def test_an_agent_sends_only_into_a_project_a_person_chose(game):
    def tool(**params):
        result = asyncio.run(create_compact_mcp(game.store).call_tool("sfx", {"action": "export", "params": params}))
        return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)

    plates, into = game.made(PLATE, "Plate", [0, 1]), {"target": game.target, "projectPath": str(game.project)}
    engine_projects.remove(game.store, str(game.project))
    before = game.files()
    assert tool(audioIds=plates, **into)["error"]["details"]["code"] == "PROJECT_NOT_APPROVED" and game.files() == before
    engine_projects.approve(game.store, game.project)
    sent = tool(audioIds=plates, **into)["data"]
    assert Path(sent["path"]).is_dir() and tool(audioIds=plates, **into)["data"]["reused"] is True
    with zipfile.ZipFile(tool(audioIds=plates, target=game.target)["data"]["path"]) as packed:
        assert sum(path.endswith(".wav") for path in packed.namelist()) == 2
    for wrong in ({"target": "blender"}, {"target": game.target, "format": "ogg"}, {**into, "target": "files"}, {**into, "format": "wav"}, {"replaces": "x"}):
        assert tool(audioIds=plates, **wrong)["ok"] is False, wrong


def test_a_name_that_was_given_later_is_the_name_of_a_single_sound(game):
    alone, takes = game.made(FIXED, "Old"), game.made(PLATE, "Plate", [0, 1])
    for ident in (*alone, *takes):
        game.web.post(f"/production/sfx/{ident}/rename", json={"name": "New"})
    assert game.give(alone)["title"] == "New" and game.give(takes)["title"] == "Plate"


# ---------------------------------------------------------------------------------------------------- in the real engines
class Real(Game):
    """A project of an editor that is started, and three sounds that have nothing to do with each other."""

    def __init__(self, tmp_path, monkeypatch, target, editor, project):
        super().__init__(tmp_path, monkeypatch, target)
        monkeypatch.setattr(engine_place, "editor_path", lambda kind, store=None: editor)
        monkeypatch.setattr(engine_place.run_in_unreal, "__kwdefaults__", {**engine_place.run_in_unreal.__kwdefaults__, "run": engine_place.run})
        for path, text in project.items():
            (self.project / path).parent.mkdir(parents=True, exist_ok=True)
            (self.project / path).write_text(text, encoding="utf-8")
        self.plates, self.fan = self.made(PLATE, "Plate", [0, 1, 2, 3]), self.made(STREAM, "Fan")
        self.bell = [self.brought(recording(2, ROUND), "门铃")]

    def sent(self):
        """What the engine has to say of every sound that lies there."""
        said = [json.loads(file.read_text(encoding="utf-8")) for file in self.project.rglob("sound.json")]
        return {one["name"]: {**{key: one[key] for key in ("loop", "pitch", "level")},
                              "takes": [[take["file"].removesuffix(".wav"), round(take["seconds"], 3), take["channels"]] for take in one["takes"]]} for one in said}


def code_of(receipt) -> str:
    """The script that the README shows."""
    return re.search(r"```\w+\n(.+?)```", (Path(receipt["path"]) / "README.md").read_text(encoding="utf-8"), re.DOTALL)[1]


GODOT_LOOK = """extends SceneTree
func _initialize():
	var sounds := {}
	var seam := []
	for folder in DirAccess.get_directories_at("res://AssetStudioAssets"):
		var sound: AudioStreamRandomizer = load("res://AssetStudioAssets/%s/%s.tres" % [folder, folder])
		var takes := []
		var loops := true
		for i in sound.streams_count:
			var wav: AudioStreamWAV = sound.get_stream(i)
			takes.append([wav.resource_path.get_file().get_basename(), snappedf(wav.get_length(), .001), 2 if wav.stereo else 1])
			loops = loops and wav.loop_mode == AudioStreamWAV.LOOP_FORWARD
			if wav.loop_mode:
				var playback := wav.instantiate_playback()
				playback.start(wav.get_length() - .05)
				for frame in playback.mix_audio(1.0, 4800): seam.append(frame.x)
		sounds[folder] = {"loop": loops, "pitch": snappedf(sound.random_pitch_semitones, .001), "level": sound.random_volume_offset_db, "takes": takes}
	var game: Node = load("res://game.tscn").instantiate()
	root.add_child(game)
	await process_frame
	game.on_hit()
	await process_frame
	print("SAW ", JSON.stringify({"sounds": sounds, "seam": seam, "plays": game.sound.playing, "takes": game.sound.stream.streams_count}))
	quit()
"""


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4.8 editor")
def test_godot_plays_what_is_sent_and_sent_again(tmp_path, monkeypatch):
    game = Real(tmp_path, monkeypatch, "godot", GODOT, {
        "project.godot": 'config_version=5\n[application]\nconfig/name="t"\n[audio]\ndriver/mix_rate=48000\n', "look.gd": GODOT_LOOK})

    def look():
        for args in (["--editor", "--import"], ["-s", "res://look.gd"]):
            done = subprocess.run([GODOT, "--headless", "--path", str(game.project), *args], capture_output=True, text=True, encoding="utf-8", timeout=180)
            wrong = [line for line in (done.stdout + done.stderr).splitlines() if "ERROR" in line and "still in use at exit" not in line]
            assert not wrong, wrong
        return json.loads(re.search(r"SAW (.+)", done.stdout)[1])

    plates = game.give(game.plates[:3])
    fan, _ = game.give(game.fan), game.give(game.bell)
    uid = re.search(r"uid://\w+", (Path(plates["path"]) / f"{plates['name']}.tres").read_text(encoding="utf-8"))[0]
    (game.project / "hit.gd").write_text(code_of(plates), encoding="utf-8")
    (game.project / "game.tscn").write_text(
        f'[gd_scene load_steps=3 format=3]\n\n[ext_resource type="Script" path="res://hit.gd" id="1"]\n[ext_resource type="AudioStream" uid="{uid}" path="res://elsewhere.tres" id="2"]\n\n'
        '[node name="Game" type="Node"]\nscript = ExtResource("1")\n\n[node name="Sound" type="AudioStreamPlayer" parent="."]\nstream = ExtResource("2")\n', encoding="utf-8")
    first = look()
    assert first["sounds"] == game.sent() and (first["plays"], first["takes"]) == (True, 3)
    # Over the seam the loop goes on as if there were none. Godot leaves out one frame there.
    wave, heard = files.read_wav((Path(fan["path"]) / f"{fan['name']}_1.wav").read_bytes())[0][:, 0], np.array(first["seam"])
    after = max(np.corrcoef(heard[2500 + shift:4500 + shift], wave[100:2100])[0, 1] for shift in range(-4, 5))
    assert after > .95 and np.abs(np.diff(heard[2300:2500])).max() < 1.5 * np.abs(np.diff(wave)).max()

    settings = Path(plates["path"]) / f"{plates['name']}_1.wav.import"
    settings.write_text(re.sub(r"compress/mode=\d", "compress/mode=0", settings.read_text(encoding="utf-8")), encoding="utf-8")
    game.give(game.plates)
    second = look()
    assert second["sounds"] == game.sent() and (second["plays"], second["takes"]) == (True, 4)
    assert "compress/mode=0" in settings.read_text(encoding="utf-8")


@pytest.mark.skipif(not UNITY, reason="needs ASSET_STUDIO_UNITY, the path of a Unity 6000.3 editor")
def test_unity_plays_what_is_sent_and_sent_again(tmp_path, monkeypatch):
    modules = {f"com.unity.modules.{name}": "1.0.0" for name in ("audio", "jsonserialize")}
    game = Real(tmp_path, monkeypatch, "unity", UNITY, {
        "ProjectSettings/ProjectVersion.txt": "m_EditorVersion: 6000.3.27f1\n", "Packages/manifest.json": json.dumps({"dependencies": modules}),
        "Assets/Probe.cs": Path(__file__).with_name("unity_sound_probe.cs").read_text(encoding="utf-8")})

    def unity(what, *more):
        log = tmp_path / f"{what}.txt"
        subprocess.run([UNITY, "-batchmode", "-nographics", *more, "-projectPath", str(game.project), "-executeMethod", f"Probe.{what}", "-logFile", str(log)], timeout=900)
        said = log.read_text(encoding="utf-8", errors="replace")
        assert "error CS" not in said and "conflicts with" not in said, said[-4000:]

    plates = game.give(game.plates[:3])
    game.give(game.fan), game.give(game.bell)
    (game.project / "Assets/Hit.cs").write_text(code_of(plates), encoding="utf-8")
    unity("Make", "-quit")
    game.give(game.plates)
    unity("Play")
    out = json.loads((game.project / "out.json").read_text(encoding="utf-8"))
    # The search index of the editor stumbles over a project that is as small as this one.
    assert [one for one in out["wrong"] if "UnityEditor.Search." not in one] == []
    heard = {one["name"]: one for one in out["sounds"]}
    assert {name: [[take["name"], round(take["seconds"], 3), take["channels"]] for take in one["takes"]] for name, one in heard.items()} == {
        name: one["takes"] for name, one in game.sent().items()}
    for name, sent in game.sent().items():
        one, takes = heard[name], [take[0] for take in sent["takes"]]
        assert (one["loop"], one["plays"], one["stops"]) == (sent["loop"], True, True)
        assert one["two"] is not sent["loop"], "a sound goes on under the next play, a loop is there once"
        rounds = [one["turns"][at:at + len(takes)] for at in range(0, 60, len(takes))]
        assert all(sorted(turn) == sorted(takes) for turn in rounds) and (len(takes) == 1 or all(a != b for a, b in zip(one["turns"], one["turns"][1:])))
        for drawn, most, unit in ((12 * np.log2(one["pitches"]), sent["pitch"], .01), (20 * np.log10(one["levels"]), sent["level"], .01)):
            assert np.abs(drawn).max() <= most + unit and np.ptp(drawn) >= most


@pytest.mark.skipif(not UNREAL, reason="needs ASSET_STUDIO_UNREAL, the path of UnrealEditor-Cmd of Unreal Engine 5.8")
def test_unreal_holds_what_is_sent_and_a_level_keeps_it(tmp_path, monkeypatch):
    game = Real(tmp_path, monkeypatch, "unreal", UNREAL, {"Game.uproject": json.dumps({"FileVersion": 3, "EngineAssociation": "5.8"})})

    def look(**env):
        engine_place.run_in_unreal(UNREAL, game.project / "Game.uproject", Path(__file__).with_name("unreal_sound_probe.py"), env)
        return json.loads((game.project / "out.json").read_text(encoding="utf-8"))

    plates, _ = game.give(game.plates[:3]), game.give(game.bell)
    path = f"/Game/AssetStudioAssets/{plates['name']}/{plates['name']}.{plates['name']}"
    assert [path, "MetaSoundSource"] in [[asset["path"], asset["class"]] for asset in plates["assets"]]
    assert look(ASSETSTUDIO_PLAYS=path) == {"sounds": game.sent(), "level": path}
    game.give(game.plates)
    assert look() == {"sounds": game.sent(), "level": path}
    # A loop in the place of a sound that ends is another MetaSound at the same path.
    done = game.give(game.fan, replaces=plates["ident"])
    assert done["name"] == plates["name"] and look() == {"sounds": game.sent(), "level": path}

    # The script of an archive imports what is new and leaves alone what somebody changed.
    def unpack(ids):
        archive = game.web.post("/production/sfx/export", json={"ids": ids, "target": "unreal"}).content
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            packed.extractall(game.project)
        engine_place.run_in_unreal(UNREAL, game.project / "Game.uproject", game.project / "AssetStudio/Sounds/import_sounds.py", {})
        folder = game.project / "Content/AssetStudio/Sounds" / plates["name"]
        return folder, {file.stem.replace(plates["name"], "Plate"): file.stat().st_mtime_ns for file in folder.glob("*.uasset")}

    folder, first = unpack(game.plates[:3])
    assert set(first) == {"Plate", "Plate_1", "Plate_2", "Plate_3"} and unpack(game.plates[:3])[1] == first
    _, fewer = unpack(game.plates[:2])
    assert set(fewer) == {"Plate", "Plate_1", "Plate_2"} and fewer["Plate"] != first["Plate"]
    look(ASSETSTUDIO_TUNES=f"/Game/AssetStudio/Sounds/{plates['name']}/{plates['name']}")
    tuned = {file: file.read_bytes() for file in folder.iterdir()}
    unpack(game.plates)
    assert {file: file.read_bytes() for file in folder.iterdir()} == tuned
