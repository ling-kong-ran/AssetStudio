"""The library of sounds and its routes on real files."""
from __future__ import annotations

import io
import json
import threading
import tracemalloc
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from limits_fixture import changed
from scene_fixtures import scene
from sound_designs import PLATE

from core_daemon import projects, scenes
from core_daemon.api import create_app
from core_daemon.const import const
from core_daemon.sound_design import files, library, make
from core_daemon.sound_design.files import RATE
from core_daemon.store import Problem, Store

TOKEN = "sound-library-token-0123456789abcdef"


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


@pytest.fixture
def web(store):
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield client


def tone(seconds=0.5, pitch=500, rate=44100):
    t = np.arange(int(seconds * rate)) / rate
    return (0.4 * np.sin(2 * np.pi * pitch * t) * np.exp(-5 * t))[:, None]


def compressed(kind):
    out = io.BytesIO()
    files.soundfile_module().write(out, tone(), 44100, format=kind)
    return out.getvalue()


def bring(web, data, **more):
    return web.post("/production/sfx/import", params={"name": "Door", "category": "sfx", **more}, content=data)


def clip(entry, ident="c"):
    return {"id": ident, "audioId": entry["id"], "name": entry["name"], "url": entry["url"], "startFrame": 0, "durationSec": entry["durationSec"],
            "volume": 1, "muted": False, "category": entry["category"]}


@pytest.mark.parametrize("data", [
    lambda: files.encode_wav(tone(), 44100, 16), lambda: files.encode_wav(np.repeat(tone(), 2, 1), 44100, 24),
    lambda: compressed("OGG"), lambda: compressed("FLAC"), lambda: compressed("MP3")], ids=["wav16", "wav24stereo", "ogg", "flac", "mp3"])
def test_a_recording_of_any_format_becomes_a_wav_that_sounds_the_same(web, data):
    entry = bring(web, data()).json()["audio"]
    assert (entry["name"], entry["category"], entry["source"], entry["designed"], entry["group"]) == ("Door", "sfx", "imported", False, "")
    played = web.get(f"/production/sfx/file/{entry['id']}")
    audio, rate = files.read_wav(played.content)
    assert played.headers["content-type"] == "audio/wav" and rate == entry["sampleRate"] == 44100 and abs(len(audio) / rate - 0.5) < 0.1
    power = np.abs(np.fft.rfft(audio[:, 0]))
    assert abs(np.argmax(power) * rate / len(audio) - 500) < 5 and max(entry["waveform"]) == 1 and len(entry["waveform"]) == 96


def test_what_is_no_sound_is_refused_with_its_reason(store, web):
    good = files.encode_wav(tone(), 44100)
    for data, more, code in ((b"not a sound at all", {}, "SFX_UNREADABLE"), (files.encode_wav(np.zeros((4410, 1)), 44100), {}, "SFX_UNREADABLE"),
                             (b"", {}, "FILE_EMPTY"), (good, {"category": "music"}, None), (good, {"name": "  "}, None)):
        answer = bring(web, data, **more)
        assert answer.status_code == 422 and answer.json()["detail"] and (code is None or answer.json()["code"] == code), (more, code)
    assert web.get("/production/sfx/library").json() == {"items": [], "unreadable": []}
    assert not [*(store.root / "sfx_audio").iterdir()] and not [*store.stage.iterdir()]


@pytest.mark.parametrize("kind", ["wav", "flac"])
def test_a_long_recording_comes_in_whole_while_little_of_it_is_in_memory(store, web, tmp_path, kind):
    """Twelve minutes at another rate than ours, one beep near the end."""
    whole, beep = 12 * 60 * 44100, (tone(1, 900) * 32767).astype("<i2")
    with files.soundfile_module().SoundFile(str(tmp_path / "long"), "w", 44100, 2, "PCM_16", format=kind.upper()) as out:
        for at in range(0, whole, 60 * 44100):
            block = np.zeros((60 * 44100, 2), "<i2")
            if at == whole - 60 * 44100:
                block[-2 * 44100:-44100] = beep
            out.write(block)
    tracemalloc.start()
    entry = library.add_file(store, data=tmp_path / "long", name="Long", category="ambient")
    held = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert entry["durationSec"] == 720 and entry["waveform"][-1] == 1 and not any(entry["waveform"][:-1]) and any(entry["spectrum"])
    assert held < 2 ** 27, held  # the sound as numbers is half a GiB

    layer = {"name": "beep", "gain": 0, "source": {"type": "clip", "clip": "current", "from": 717, "to": 720}}
    late = {"seconds": 3, "loop": False, "loudness": -20, "layers": [layer]}
    kept, = make.save(store, late, {"current": {"audioId": entry["id"]}}, name="late", category="sfx")
    library.delete(store, entry["id"])
    again = make.of_asset(store, kept["id"])
    sound, _ = make.take(again["design"], make.checked(again["design"], again["clips"], store), seed=0)
    power = np.abs(np.fft.rfft(sound.audio[RATE:2 * RATE, 0]))
    assert abs(np.argmax(power) - 900) < 5 and np.abs(sound.audio[:RATE // 2]).max() < 0.01 * np.abs(sound.audio).max()


def test_a_window_of_a_sound_is_the_same_as_that_part_of_the_whole(tmp_path):
    rng = np.random.default_rng(1)
    for rate, channels in ((44100, 2), (96000, 1), (48000, 2), (22050, 1)):
        file = tmp_path / f"{rate}.wav"
        file.write_bytes(files.encode_wav(rng.uniform(-0.9, 0.9, (3 * rate, channels)), rate))
        whole, samples = files.resample(files.read_wav(file.read_bytes())[0], rate), files.Samples(files.Wav(file))
        assert samples.shape == whole.shape
        for a, b in ((0, 500), (70001, 91234), (len(whole) - 777, len(whole) + 50), (5, 5)):
            assert np.allclose(samples[a:b], whole[a:b], atol=1e-12)


def test_minutes_of_studio_quality_and_a_click_come_in_and_can_be_used(web):
    long = np.zeros((95 * 48000, 2))
    long[::7] = 0.2
    entry = bring(web, files.encode_wav(long, 48000)).json()["audio"]
    assert entry["durationSec"] == 95 and entry["size"] > 24 << 20
    click = bring(web, files.encode_wav(tone(0.004), 44100), name="Click").json()["audio"]
    opened = web.get(f"/production/sfx/{click['id']}/design").json()
    assert web.post("/production/sfx/render", json={key: opened[key] for key in ("design", "clips", "seed")}).status_code == 200
    assert web.post("/production/scene/sounds/deal", json={"scene": scene(audioClips=[clip(click)])}).status_code == 200


def test_a_long_name_is_kept_whole_wherever_it_is_given(web):
    name = "靴子踩在湿石板上 " * 40 + "end"
    entry = bring(web, files.encode_wav(tone(), 44100), name=name).json()["audio"]
    opened = web.get(f"/production/sfx/{entry['id']}/design").json()
    assert entry["name"] == opened["title"] == opened["design"]["layers"][0]["name"] == name
    saved = web.post("/production/sfx/save", json={**{key: opened[key] for key in ("design", "clips")}, "name": name + "2", "category": "sfx", "prompt": name * 20})
    assert saved.json()["audio"][0]["name"] == name + "2" and saved.json()["audio"][0]["prompt"] == name * 20
    assert web.post("/production/scene/sounds/deal", json={"scene": scene(audioClips=[clip(entry)])}).status_code == 200
    with zipfile.ZipFile(io.BytesIO(web.post("/production/sfx/export", json={"ids": [entry["id"]], "target": "files"}).content)) as packed:
        (row,) = json.loads(packed.read("manifest.json"))["sounds"]
        assert row["name"] == name and len(row["file"].encode()) < 255 and packed.read(row["file"])


def test_an_entry_is_renamed_exported_and_deleted(web):
    first = bring(web, files.encode_wav(tone(), 44100)).json()["audio"]
    takes = web.post("/production/sfx/save", json={"design": PLATE, "name": "Plate: big/loud", "category": "sfx", "takes": [0, 1]}).json()["audio"]
    assert web.post(f"/production/sfx/{first['id']}/rename", json={"name": " Gate "}).json()["audio"]["name"] == "Gate"
    refused = web.post(f"/production/sfx/{first['id']}/rename", json={"name": "   "})
    assert refused.status_code == 422 and web.post("/production/sfx/feedfeedfeedfeed/rename", json={"name": "x"}).status_code == 404

    ids = [first["id"], *(row["id"] for row in takes)]
    for row in takes:
        web.post(f"/production/sfx/{row['id']}/rename", json={"name": "Plate: big/loud"})
    for kind, begin in (("wav", b"RIFF"), ("ogg", b"OggS")):
        with zipfile.ZipFile(io.BytesIO(web.post("/production/sfx/export", json={"ids": ids, "target": "files", "format": kind}).content)) as packed:
            said = json.loads(packed.read("manifest.json"))
            names = [f"Gate.{kind}", f"Plate_big_loud.{kind}", f"Plate_big_loud_2.{kind}"]
            assert [row["file"] for row in said["sounds"]] == names and [row["id"] for row in said["sounds"]] == ids
            assert all(packed.read(name).startswith(begin) for name in names) and set(packed.namelist()) == {*names, "manifest.json"}
            assert said["licence"] == "commercial"
    for body in ({"ids": [], "target": "files"}, {"ids": ids}, {"ids": ids, "target": "files", "format": "mp3"}, {"ids": ids, "target": "blender"}):
        assert web.post("/production/sfx/export", json=body).status_code == 422, body

    assert web.delete(f"/production/sfx/{first['id']}").json() == {"ok": True, "id": first["id"]}
    assert web.get(f"/production/sfx/file/{first['id']}").status_code == 404 == web.delete(f"/production/sfx/{first['id']}").status_code
    assert {row["id"] for row in web.get("/production/sfx/library").json()["items"]} == set(ids[1:])
    assert web.post("/production/sfx/export", json={"ids": ids, "target": "files"}).status_code == 404


def test_a_sound_that_is_there_already_is_in_the_project_too(store, monkeypatch):
    """The app can be killed between the entry and the project: doing it once more completes it."""
    home = projects.create_project(store, name="Other game")["id"]
    record = projects.record_item

    def killed(*_):
        raise SystemExit

    def keep():
        return make.save(store, PLATE, {}, name="Tray", category="sfx", takes=[0, 1], group="tray")

    with projects.use_project(home):
        monkeypatch.setattr(projects, "record_item", killed)
        with pytest.raises(SystemExit):
            keep()
        assert library.count(store) == 1 and not library.read(store, project=home)[0]
        monkeypatch.setattr(projects, "record_item", record)
        ids = {one["id"] for one in keep()}
    assert len(ids) == 2 and {one["id"] for one in library.read(store, project=home)[0]} == ids


def test_who_plays_a_sound_is_known_before_it_goes(store, web):
    entry = bring(web, files.encode_wav(tone(), 44100)).json()["audio"]
    other = bring(web, files.encode_wav(tone(pitch=900), 44100)).json()["audio"]
    placed = scenes.save_scene(store, name="On the time line", scene=scene(audioClips=[clip(entry)]))
    rule = {"id": "hum", "audioIds": [other["id"], entry["id"]], "when": {"type": "start"}, "volume": 1, "spread": 0, "seed": 0}
    held = {"id": "a", "name": "Lamp", "assetId": "glb-lamp", "role": "prop", "x": 0, "y": 0, "z": 0, "pivot": [0, 0, 0], "rotation": 0, "scale": 1,
            "startFrame": 0, "speed": 1, "loop": True, "clipIndex": 0, "visible": True, "sounds": [rule]}
    ruled = scenes.save_scene(store, name="By a rule", scene=scene([held]))
    broken = scenes.save_scene(store, name="Broken", scene=scene())
    with store.write() as db:
        db.execute("UPDATE unified_scenes SET scene_json = '{' WHERE id = ?", (broken["id"],))
    used = web.get(f"/production/sfx/{entry['id']}/usage").json()
    assert {row["id"] for row in used["scenes"]} == {placed["id"], ruled["id"]} and used["unreadable"] == 1
    assert [row["name"] for row in web.get(f"/production/sfx/{other['id']}/usage").json()["scenes"]] == ["By a rule"]


def test_two_who_open_a_new_library_at_once_do_not_get_in_each_others_way(store, monkeypatch):
    """Both have looked which columns there are before either goes on."""
    both, connect = threading.Barrier(2, timeout=30), store.connect

    class Seen:
        def __init__(self):
            self.db = connect()

        def execute(self, text, *more):
            rows = self.db.execute(text, *more)
            if "table_info" in text:
                both.wait()
            return rows

        def __getattr__(self, name):
            return getattr(self.db, name)

    monkeypatch.setattr(store, "connect", Seen)
    with ThreadPoolExecutor(2) as pool:
        assert [found.result() for found in [pool.submit(library.read, store) for _ in range(2)]] == [([], [])] * 2


def test_entries_of_older_versions_play_on_and_a_broken_one_harms_no_other(store, web):
    old = library.add_file(store, data=files.encode_wav(tone(), 44100), name="Old", category="sfx")
    bad = library.add_file(store, data=files.encode_wav(tone(pitch=700), 44100), name="Bad", category="sfx")
    with store.write() as db:
        db.execute("UPDATE sfx_audio SET source = 'sfx_layered', archetype = 'impact', layers_json = '[1', render_json = ? WHERE id = ?",
                   (json.dumps({"soundClass": "impact", "gate": {"pass": True}, "warnings": ["quiet"]}), old["id"]))
        db.execute("UPDATE sfx_audio SET waveform_json = '[0.1' WHERE id = ?", (bad["id"],))
    listed = web.get("/production/sfx/library").json()
    assert [(row["id"], row["source"], row["warnings"]) for row in listed["items"]] == [(old["id"], "sfx_layered", ["quiet"])]
    assert [(row["id"], row["name"]) for row in listed["unreadable"]] == [(bad["id"], "Bad")]
    assert web.get(f"/production/sfx/file/{old['id']}").content[:4] == b"RIFF" and web.get(f"/production/sfx/{old['id']}/design").status_code == 200
    assert web.get(f"/production/sfx/{bad['id']}/design").json()["code"] == "SFX_DAMAGED"
    assert web.delete(f"/production/sfx/{bad['id']}").json()["ok"] and web.get("/production/sfx/library").json()["unreadable"] == []


def test_a_large_library_is_listed_whole(store, web, tmp_path):
    entry = library.add_file(store, data=files.encode_wav(tone(), 44100), name="First", category="sfx")
    with store.write() as db:
        row = dict(db.execute("SELECT * FROM sfx_audio").fetchone())
        for n in range(300):
            row.update(id=f"{n:016x}", name=f"Later {n}", created_at=row["created_at"] + 1)
            db.execute(f"INSERT INTO sfx_audio ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    listed = web.get("/production/sfx/library").json()["items"]
    assert len(listed) == 301 and listed[-1]["id"] == entry["id"] and listed[0]["name"] == "Later 299"
    told, older = library.described(store)
    assert len(told) == const("told.listed") and older == 301 - len(told), "what a model is not told of, it is told the number of"
    with changed(tmp_path, told__listed=7):
        assert [len(library.described(store)[0]), library.described(store)[1]] == [7, 294]


def test_wav_files_of_every_width_are_read():
    sound = tone()
    for bits in (16, 24):
        back, rate = files.read_wav(files.encode_wav(sound, 44100, bits))
        assert rate == 44100 and np.abs(back - sound).max() < 2 ** -(bits - 2)
    floats = b"RIFF" + (44).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + bytes.fromhex("0300010080bb000000ee020004002000") \
        + b"data" + (8).to_bytes(4, "little") + np.array([0.5, -0.25], "<f4").tobytes()
    assert files.read_wav(floats)[0][:, 0].tolist() == [0.5, -0.25]
    eight = io.BytesIO()
    with wave.open(eight, "wb") as out:
        out.setparams((1, 1, 8000, 0, "NONE", ""))
        out.writeframes(bytes([128, 255, 1]))
    assert np.allclose(files.read_wav(eight.getvalue())[0][:, 0], [0, 1, -1], atol=0.01)


def test_ogg_needs_no_program_of_the_computer_and_says_when_nothing_writes_it(store, monkeypatch):
    entry = library.add_file(store, data=files.encode_wav(np.hstack([tone(), tone(pitch=700)]), 44100), name="Two", category="sfx")
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", "")
    monkeypatch.setenv("PATH", "")
    back, rate = files.soundfile_module().read(io.BytesIO(library.as_ogg(store, entry["id"])))
    want = np.hstack([tone(), tone(pitch=700)])
    assert rate == 44100 and back.shape[1] == 2 and np.corrcoef(back[:len(want)].ravel(), want[:len(back)].ravel())[0, 1] > 0.99

    monkeypatch.setattr(files, "soundfile_module", lambda: None)
    with pytest.raises(Problem) as missing:
        library.as_ogg(store, entry["id"])
    assert (missing.value.status, missing.value.code) == (501, "SFX_NO_OGG")
    monkeypatch.setattr(files, "ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(files.run_program, "run", lambda *a, **k: (1, b"", b"libvorbis error", False))
    with pytest.raises(Problem, match="libvorbis error"):
        library.as_ogg(store, entry["id"])
