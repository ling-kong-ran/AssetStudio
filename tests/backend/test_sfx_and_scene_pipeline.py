"""End-to-end routes: sound classes, synthesis, mastering, export, auto-foley, structured frame edit, bundle export, thumbnails."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from fastapi.testclient import TestClient
from vfx_designs import synthetic

from core_daemon import planner, sfx_master
from core_daemon.api import create_app
from core_daemon.store import Store


def _make_client(tmp_path: Path) -> tuple[TestClient, Store, dict[str, str]]:
    store = Store(tmp_path / "core")
    token = "test-pipeline-token"
    app = create_app(store, token)
    headers = {"Authorization": f"Bearer {token}"}
    return TestClient(app), store, headers


def _wav_b64(seconds=0.6, sr=44100, lead=0.1, level=0.9):
    t = np.arange(int(seconds * sr)) / sr
    hit = level * np.sin(2 * np.pi * 220 * t) * np.exp(-t / 0.25)
    x = np.concatenate([np.zeros(int(lead * sr)), hit])
    return base64.b64encode(sfx_master.encode_wav(np.stack([x, x], axis=1), sr, 16)).decode()


def test_sound_classes_synthesis_variations_files_and_export(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    client, _store, headers = _make_client(tmp_path)

    classes = client.get("/production/sfx/classes", headers=headers).json()
    assert len(classes["classes"]) == 14 and classes["sources"] == ["recipe"]
    assert client.get("/production/sfx/presets", headers=headers).status_code in (404, 405)  # no preset route
    status = client.get("/production/sfx/status", headers=headers).json()
    assert status["sampleRate"] == 48000 and status["library"]["configured"] is False

    syn = client.post("/production/sfx/synthesize", headers=headers,
                      json={"soundClass": "swing", "material": "blade", "weight": "heavy", "variations": 4, "seed": 5,
                            "params": {"brightness": 40, "tightness": 70}})
    assert syn.status_code == 200, syn.text
    data = syn.json()
    assert len(data["variations"]) == 4 and data["roundRobin"][0] == "swing_blade_01"
    first = data["audio"]
    assert first["soundClass"] == "swing" and first["params"]["brightness"] == 40
    assert len(first["waveform"]) == 96 and len(first["spectrum"]) == 32 and first["layers"]

    wav = client.get(f"/production/sfx/file/{first['id']}", headers=headers)
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"
    x, sr = sfx_master.read_wav(wav.content)
    assert sr == 48000 and int.from_bytes(wav.content[34:36], "little") == 24

    # Free-text synthesis uses planner.plan_sound; unavailable planner returns 503.
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    no_planner = client.post("/production/sfx/synthesize", headers=headers, json={"prompt": "金币叮当入袋"})
    assert no_planner.status_code == 503

    monkeypatch.setattr(
        planner,
        "plan_sound",
        lambda prompt, **kw: {"soundClass": "pickup", "material": "coin", "weight": "medium"},
    )
    by_text = client.post("/production/sfx/synthesize", headers=headers, json={"prompt": "金币叮当入袋", "seed": 2})
    assert by_text.status_code == 200 and by_text.json()["audio"]["soundClass"] == "pickup"

    ids = [v["id"] for v in data["variations"]]
    zipped = client.post("/production/sfx/export-set", headers=headers, json={"ids": ids, "name": "sword heavy"})
    assert zipped.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as zf:
        assert sorted(zf.namelist()) == ["manifest.json", *[f"sword_heavy_0{i}.wav" for i in range(1, 5)]]
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest == {"schemaVersion": 1, "target": "sfx", "licence": "commercial", "licenceUntil": "perpetual"}

    empty_name = client.post(f"/production/sfx/{first['id']}/rename", headers=headers, json={"name": ""})
    assert empty_name.status_code == 422 and isinstance(empty_name.json()["detail"], str) and empty_name.json()["detail"]
    blank_name = client.post(f"/production/sfx/{first['id']}/rename", headers={**headers, "X-Studio-Locale": "de"}, json={"name": "   "})
    assert blank_name.status_code == 422 and blank_name.json()["detail"] == "Der Name darf nicht leer sein"
    renamed = client.post(f"/production/sfx/{first['id']}/rename", headers=headers, json={"name": "Cleave A"})
    assert renamed.json()["audio"]["name"] == "Cleave A"
    lib = client.get("/production/sfx/library", headers=headers).json()["items"]
    assert len(lib) == 5
    assert client.delete(f"/production/sfx/{first['id']}", headers=headers).json()["ok"] is True


def test_no_sources_honest_state_and_import_mastering(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "")
    client, _store, headers = _make_client(tmp_path)
    assert client.get("/production/sfx/classes", headers=headers).json()["sources"] == []
    res = client.post(
        "/production/sfx/synthesize",
        headers=headers,
        json={"soundClass": "footstep", "material": "stone", "weight": "medium"},
    )
    assert res.status_code == 503 and res.json()["code"] == "SFX_NO_SOURCE"

    imported = client.post("/audio/import", headers=headers, json={"wavBase64": _wav_b64(), "name": "door hit"}).json()["audio"]
    assert imported["engine"] == "imported" and imported["sampleRate"] == 44100
    # Mastering requires explicit soundClass (no guessing from imported name).
    no_class = client.post(f"/production/sfx/{imported['id']}/master", headers=headers, json={})
    assert no_class.status_code == 422
    mastered = client.post(f"/production/sfx/{imported['id']}/master", headers=headers, json={"soundClass": "impact"})
    assert mastered.status_code == 200, mastered.text
    out = mastered.json()
    before, after = out["mastering"]["before"], out["mastering"]["after"]
    assert before["leadSilenceMs"] >= 90 and after["leadSilenceMs"] <= 5
    assert after["truePeakDb"] <= -1.0 and after["lufsMMax"] < before["lufsMMax"]
    assert out["audio"]["engine"] == "mastered" and out["audio"]["soundClass"] == "impact"
    assert out["audio"]["mastering"]["after"]["tailDb"] <= -60
    ogg = client.get(f"/production/sfx/file/{out['audio']['id']}?format=ogg", headers=headers)
    assert ogg.status_code == 200 and ogg.headers["content-type"] == "audio/ogg"
    assert ogg.content[:4] == b"OggS"
    assert client.get("/production/sfx/status", headers=headers).json()["oggEncoder"] is True

    # With neither soundfile nor ffmpeg available, export must fail clearly instead of silently returning WAV.
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", "")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sfx_master, "_soundfile_module", lambda: None)
    no_ogg = client.get(f"/production/sfx/file/{out['audio']['id']}?format=ogg", headers=headers)
    assert no_ogg.status_code == 501 and no_ogg.json()["code"] == "SFX_NO_OGG"


def test_auto_foley_ai_frame_edit_without_sources_keep_the_plan(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "")
    client, _store, headers = _make_client(tmp_path)
    foley = client.post("/production/sfx/auto-foley", headers=headers, json={
        "fps": 30,
        "actors": [{
            "id": "a1",
            "name": "圣殿骑士",
            "clipName": "Walk",
            "surface": "stone",
            "footstepWeight": "heavy",
            "contactFrames": [12, 36, 60],
            "startFrame": 0,
            "durationFrames": 90,
        }],
    })
    assert foley.status_code == 200, foley.text
    fdata = foley.json()
    assert fdata["clips"] == [] and len(fdata["cues"]) == 3 and all(c["filled"] is False for c in fdata["cues"])
    assert {c["soundClass"] for c in fdata["cues"]} == {"footstep"} and {c["material"] for c in fdata["cues"]} == {"stone"}

    monkeypatch.setattr(
        planner,
        "plan_scene_edit",
        lambda instruction, scene_summary, frame, selection_ids, **kw: [
            {"addSound": {"soundClass": "impact", "material": "metal", "weight": "medium", "name": "金属格挡", "frame": 24}}
        ],
    )
    edit = client.post("/production/scene/ai-frame-edit", headers=headers, json={
        "frame": 24,
        "durationFrames": 180,
        "instruction": "add a metal clash at frame 24",
        "actors": [{"id": "a1", "name": "圣殿骑士", "speed": 1.0}],
    })
    assert edit.status_code == 200, edit.text
    edata = edit.json()
    assert edata["audioToAdd"] == [] and edata["audioCues"][0]["soundClass"] == "impact"
    assert edata["audioCues"][0]["startFrame"] == 24 and edata["audioCues"][0]["unfilledReason"] == "no_source"


def test_auto_foley_scene_ai_frame_edit_and_bundle_export(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    client, _store, headers = _make_client(tmp_path)

    foley = client.post("/production/sfx/auto-foley", headers=headers, json={
        "fps": 30,
        "actors": [{
            "id": "a1",
            "name": "ActorA",
            "startFrame": 0,
            "durationFrames": 60,
            "sound": {"soundClass": "swing", "material": "blade", "weight": "heavy", "at": 12},
        }],
        "items": [{
            "id": "v1",
            "name": "SlashVfx",
            "startFrame": 18,
            "durationFrames": 45,
            "sound": {"soundClass": "swing", "material": "blade", "weight": "medium"},
        }],
    })
    assert foley.status_code == 200
    fdata = foley.json()
    assert len(fdata["cues"]) == 2 and {c["soundClass"] for c in fdata["cues"]} == {"swing"}
    assert len(fdata["clips"]) == sum(c["filled"] for c in fdata["cues"])

    monkeypatch.setattr(
        planner,
        "plan_scene_edit",
        lambda instruction, scene_summary, frame, selection_ids, **kw: [
            {"targetId": "v1", "field": "scale", "op": "set", "value": 1.4},
            {"targetId": "v1", "field": "intensity", "op": "set", "value": 1.3},
            {"targetId": "v1", "field": "startFrame", "op": "shift", "value": -2},
            {"addSound": {"soundClass": "cast", "material": "fire", "weight": "medium", "name": "FlameBurst", "frame": 24}},
        ],
    )
    edit = client.post("/production/scene/ai-frame-edit", headers=headers, json={
        "frame": 24,
        "durationFrames": 180,
        "instruction": "scale up v1, brighten it, move earlier by 2 frames, add fire cast at frame 24",
        "actors": [{"id": "a1", "name": "ActorA", "speed": 1.0}],
        "items": [{"id": "v1", "name": "SlashVfx", "startFrame": 18, "durationFrames": 60, "scale": 1.0}],
        "audioClips": fdata["clips"],
    })
    assert edit.status_code == 200, edit.text
    edata = edit.json()
    assert len(edata["audioToAdd"]) + len(edata["audioCues"]) == 1
    assert edata["vfxPatches"][0]["scale"] == 1.4 and edata["vfxPatches"][0]["startFrame"] == 16
    added = edata["audioToAdd"] or [{**fdata["clips"][0], "id": "aud-1", "startFrame": 24}]

    actor = _store.import_path(Path("bridges/mannequins/male_mannequin.glb").resolve())
    bad_env = client.post("/production/scene/export-bundle", headers=headers, json={
        "name": "骑士斩击演示场", "target": "unity", "fps": 30, "environment": "dusk",
        "actors": [{"id": "a1", "name": "角色", "assetId": actor["id"]}],
    })
    assert bad_env.status_code == 422 and bad_env.json().get("code") == "SCENE_UNKNOWN_ENVIRONMENT"

    bad_cat = client.post("/production/sfx/synthesize", headers=headers, json={
        "soundClass": "impact", "material": "wood", "weight": "medium", "category": "invalid_cat",
    })
    assert bad_cat.status_code == 422

    scene = {
        "name": "骑士斩击演示场", "target": "godot", "fps": 30, "environment": "saltlake",
        "actors": [{"id": "a1", "name": "角色", "assetId": actor["id"]}],
        "items": [{"id": "v1", "name": "星光", "category": "战斗特效", "color": "#ffaa22", "startFrame": 16,
                   "vfx": synthetic("lightning")["graph"],
                   "socketBinding": {"actorId": "a1", "boneName": "RightHand", "mode": "follow"}}],
        "audioClips": added + [{"id": "cue-inline", "startFrame": 40, "filled": False, "soundClass": "land"}],
        "audioCues": [{"id": "cue-unfilled", "startFrame": 52, "soundClass": "footstep", "unfilledReason": "no_source"}],
    }
    # Markers without a sound are not left out behind the user's back.
    refused = client.post("/production/scene/export-bundle", headers=headers, json=scene)
    assert refused.status_code == 422 and refused.json()["code"] == "SCENE_INCOMPLETE" and refused.json()["leaveOut"] == ["sounds"]
    assert [(row["name"], row["startFrame"]) for row in refused.json()["sounds"]] == [("land", 40), ("footstep", 52)]
    exp = client.post("/production/scene/export-bundle", headers=headers, json={**scene, "leaveOut": refused.json()["leaveOut"]})
    assert exp.status_code == 200, exp.text
    exp_data = exp.json()
    manifest_p = Path(exp_data["manifestPath"])
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["schema"] == "assetstudio.scene_bundle.v1" and exp_data["counts"] == {"models": 1, "vfx": 1, "audio": 1}
    assert (manifest_p.parent / manifest["audioClips"][0]["bundlePath"]).is_file()

    # The same holds for the markers of a saved scene.
    saved = client.post("/scenes", headers=headers, json={
        "name": "含空位场景",
        "scene": {
            "name": "含空位场景",
            "actors": [{"id": "a1", "name": "角色", "assetId": actor["id"], "role": "character"}],
            "items": [],
            "audioClips": [],
            "audioCues": [{"id": "cue-saved", "startFrame": 18, "soundClass": "roll", "unfilledReason": "no_source"}],
        },
    })
    assert saved.status_code == 200, saved.text
    of_saved = {"sceneId": saved.json()["scene"]["id"], "target": "unity"}
    refused = client.post("/production/scene/export-bundle", headers=headers, json=of_saved)
    assert refused.status_code == 422 and [row["name"] for row in refused.json()["sounds"]] == ["roll"]
    exp_saved = client.post("/production/scene/export-bundle", headers=headers, json={**of_saved, "leaveOut": ["sounds"]})
    assert exp_saved.status_code == 200, exp_saved.text
    assert exp_saved.json()["counts"] == {"models": 1, "vfx": 0, "audio": 0}


def test_asset_thumbnail_upload_and_fetch(tmp_path: Path):
    client, _store, headers = _make_client(tmp_path)
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    b64_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    up = client.post("/assets/glb-demo123/thumbnail", headers=headers, json={"dataUrl": b64_url})
    assert up.status_code == 200
    got = client.get("/assets/glb-demo123/thumbnail", headers=headers)
    assert got.status_code == 200 and got.content == png_bytes
