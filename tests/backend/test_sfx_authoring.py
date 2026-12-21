"""Sound classes, candidate sources and their choice, and auto-foley with and without sound sources."""
from __future__ import annotations

import numpy as np
import pytest

from core_daemon import sfx_classes, sfx_engine as sfx, sfx_layering, sfx_master, sfx_sources
from core_daemon.store import Problem, Store

SR = 48000


def _write(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(sfx_master.encode_wav(x, SR, 24))


def _tone_hit(f, decay, noise=0.0, length=0.5, seed=0):
    t = np.arange(int(length * SR)) / SR
    rng = np.random.default_rng(seed)
    return (0.5 * np.sin(2 * np.pi * f * t) * np.exp(-t / decay) + noise * rng.standard_normal(len(t)) * np.exp(-t / 0.01))[:, None]


@pytest.fixture
def dev_library(tmp_path, monkeypatch):
    """A small source library of generated files named like the CC0 packs, indexed by the product indexer."""
    root = tmp_path / "devlib"
    for i in range(3):
        _write(root / "steps" / f"footstep_concrete_00{i}.wav", _tone_hit(160 + 20 * i, 0.02, 0.3, 0.15, i))
        _write(root / "steps" / f"footstep_grass_00{i}.wav", _tone_hit(400, 0.03, 0.5, 0.2, i + 5))
        _write(root / "impacts" / f"impactPunch_heavy_00{i}.wav", _tone_hit(90, 0.05, 0.4, 0.4, i + 9))
        _write(root / "impacts" / f"impactSoft_heavy_00{i}.wav", _tone_hit(60, 0.06, 0.1, 0.4, i + 13))
    _write(root / "misc" / "metalLatch.wav", _tone_hit(2400, 0.02, 0.6, 0.25, 21))
    manifest = sfx_layering.index_directory(root)
    assert manifest["count"] == 13
    step = next(e for e in manifest["entries"] if e["file"].endswith("footstep_concrete_000.wav"))
    assert step["tags"] == ["footstep", "stone"] and step["class"] == "footstep" and step["lengthSec"] > 0
    monkeypatch.setenv(sfx_layering.LIBRARY_ENV, str(root))
    return root


def test_classes_vocabulary_and_text_mapping():
    ids = [c["id"] for c in sfx_classes.list_classes()]
    assert len(ids) == len(set(ids)) == 14 and "footstep" in ids and "ambience" in ids
    assert sfx_classes.classify("骑士在石板上沉重地走") == {"soundClass": "footstep", "material": "metal", "weight": "heavy"}
    assert sfx_classes.classify("heavy greatsword cleave")["soundClass"] == "swing"
    assert sfx_classes.classify("第24帧加一声烈焰爆裂") == {"soundClass": "cast", "material": "fire", "weight": "medium"}
    assert sfx_classes.classify("one large explosion") == {"soundClass": "explosion", "material": "", "weight": "medium"}
    assert sfx_classes.classify("火球术")["material"] == "fire"
    assert sfx_classes.classify("宇宙遐思") is None
    with pytest.raises(KeyError):
        sfx_classes.normalize("preset_slash")


def test_recipe_source_renders_every_class_through_mastering_and_gate():
    for cls in sfx_classes.SOUND_CLASSES:
        cands, skipped = sfx_sources.candidates(cls, sources=("recipe",), seed=7, duration_sec=4.0)
        assert not skipped and len(cands) == 1
        c = cands[0]
        m = c["master"]["after"]
        assert m["truePeakDb"] <= -1.0 and m["clippedSamples"] == 0, cls
        if not sfx_classes.is_loop(cls):
            assert m["tailDb"] <= -60 and m["leadSilenceMs"] <= 5, cls
        else:
            assert c["master"]["loop"]["pass"], cls
        assert c["layers"] and all(len(layer["waveform"]) == 64 for layer in c["layers"])


def test_synthesize_variations_are_seeded_round_robin_takes(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    store = Store(tmp_path)
    res = sfx.synthesize(store, sound_class="impact", material="flesh", weight="heavy", seed=11, variations=4)
    takes = res["variations"]
    assert len(takes) == 4 and res["roundRobin"] == ["impact_flesh_01", "impact_flesh_02", "impact_flesh_03", "impact_flesh_04"]
    assert len({sfx.get_audio_file(store, t["id"]).read_bytes() for t in takes}) == 4
    first = takes[0]
    assert first["engine"] == "recipe" and first["soundClass"] == "impact" and first["sampleRate"] == 48000
    x, sr = sfx_master.read_wav(sfx.get_audio_file(store, first["id"]))
    assert sr == 48000 and x.shape[1] == 1  # impacts are mono one-shots
    assert first["gate"]["measures"]["truePeakDb"] <= -1.0
    again = sfx.synthesize(store, sound_class="impact", material="flesh", weight="heavy", seed=11)["audio"]
    assert sfx.get_audio_file(store, again["id"]).read_bytes() == sfx.get_audio_file(store, first["id"]).read_bytes()
    with pytest.raises(Problem) as err:
        sfx.synthesize(store, sound_class="weapon_light_slash")
    assert err.value.status == 422 and err.value.code == "SFX_UNKNOWN_CLASS"
    with pytest.raises(Problem) as err:
        sfx.synthesize_from_text(store, prompt="宇宙遐思")
    assert err.value.code == "SFX_UNKNOWN_TEXT"


def test_no_source_is_an_honest_503(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "")
    store = Store(tmp_path)
    assert sfx.get_sfx_engine_status(store)["sources"] == []
    with pytest.raises(Problem) as err:
        sfx.synthesize(store, sound_class="footstep")
    assert err.value.status == 503 and err.value.code == "SFX_NO_SOURCE"
    assert not sfx.list_audio(store)


def test_layering_from_a_source_library(dev_library):
    take = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3)
    roles = [layer["role"] for layer in take["layers"]]
    assert roles[0] == "body" and "low" in roles
    assert take["layers"][0]["source"].startswith("impacts/impactPunch_heavy")
    assert take["reverb"] == "off"  # no impulse response in the library: no reverb, nothing synthetic instead
    assert take["master"]["after"]["truePeakDb"] <= -1.0
    other = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3, variation=1)
    assert other["layers"][0]["source"] != take["layers"][0]["source"] or other["layers"][0]["pitchSt"] != take["layers"][0]["pitchSt"]
    muted = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3, layers={"low": {"enabled": False}})
    assert "low" not in [layer["role"] for layer in muted["layers"]]
    with pytest.raises(sfx_layering.SourceUnavailable) as err:
        sfx_layering.render("explosion", seed=1)
    assert err.value.code == "no_sources"


def test_selection_by_preference_and_by_a_listening_judge(dev_library):
    cands, skipped = sfx_sources.candidates("footstep", material="grass", seed=2)
    assert {c["source"] for c in cands} == {"recipe", "layered"} and not skipped
    for c in cands:  # both pass the gate here, so only the preference decides
        c["gate"] = {"pass": True, "failures": []}
    best, how = sfx_sources.select(cands, "footstep", material="grass")
    assert how["method"] == "preference" and best["source"] == sfx_sources.preference("footstep", "grass")[0] == "layered"
    best, _ = sfx_sources.select(cands, "footstep", material="stone")
    assert best["source"] == "recipe"

    def judge(scores):
        return lambda wavs, want: [{"usable": scores[w["source"]], "fit": 5, "realism": 5, "production": 5, "defects": []} for w in wavs]

    best, how = sfx_sources.select(cands, "footstep", "one step on grass", judge({"recipe": 8, "layered": 5}), material="grass")
    assert how["method"] == "judge" and best["source"] == "recipe"
    # A one-point preference of the judge is within its measured noise: the preference stands.
    best, _ = sfx_sources.select(cands, "footstep", "one step on grass", judge({"recipe": 6, "layered": 5}), material="grass")
    assert best["source"] == "layered"
    best, how = sfx_sources.select(cands, "footstep", "x", lambda wavs, want: 1 / 0, material="grass")
    assert how["method"] == "preference"


def test_auto_foley_plans_cues_without_sources_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "")
    store = Store(tmp_path)
    actor = {"id": "walker", "name": "Knight", "clipName": "Walk", "surface": "grass", "startFrame": 10, "durationFrames": 300}
    plan = sfx.plan_auto_foley(store, {"fps": 30, "actors": [actor, {"id": "a2", "name": "Mage", "clipName": "cast_spell",
                                                                          "startFrame": 0, "durationFrames": 60}]})
    steps = [c for c in plan["cues"] if c["soundClass"] == "footstep"]
    assert len(steps) == 19 and steps[-1]["startFrame"] >= 290 and {c["timing"] for c in steps} == {"estimated"}
    assert {c["material"] for c in steps} == {"grass"} and all(not c["filled"] for c in plan["cues"])
    assert {c["unfilledReason"] for c in plan["cues"]} == {"no_source"} and plan["clips"] == []
    assert any(c["soundClass"] == "cast" and c["startFrame"] == 8 for c in plan["cues"])
    actor.update(contactFrames=[100, 4, 20, 100, 300, 310])
    marked = sfx.plan_auto_foley(store, {"fps": 30, "actors": [actor]})["cues"]
    assert [c["startFrame"] for c in marked] == [20, 100, 300] and all(c["timing"] == "contact" for c in marked)
    actor["contactFrames"] = []
    assert sfx.plan_auto_foley(store, {"actors": [actor]})["cues"] == []
    empty = sfx.plan_auto_foley(store, {})
    assert empty["cues"][0]["soundClass"] == "ambience" and not empty["cues"][0]["filled"]
    with pytest.raises(Problem):
        sfx.plan_auto_foley(store, {"actors": [{**actor, "contactFrames": [1.5]}]})


def test_auto_foley_fills_cues_with_round_robin_takes(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    store = Store(tmp_path)
    actor = {"id": "walker", "clipName": "Walk", "surface": "stone", "startFrame": 0, "durationFrames": 150}
    plan = sfx.plan_auto_foley(store, {"fps": 30, "actors": [actor], "vfxItems": [{"id": "v1", "name": "苍青剑气纵斩", "startFrame": 18}]})
    filled = [c for c in plan["cues"] if c["filled"]]
    unfilled = [c for c in plan["cues"] if not c["filled"]]
    assert {c["unfilledReason"] for c in unfilled} <= {"gate_failed"}
    assert len(plan["clips"]) == len(filled) and filled
    steps = [c for c in plan["clips"] if c["soundClass"] == "footstep"]
    assert len({c["assetId"] for c in steps}) == min(4, len(steps))
    assert any(c["soundClass"] == "swing" and c["startFrame"] == 18 for c in plan["cues"])


def test_ambience_loops_default_12s_pass_seam_at_4_12_30s_and_do_not_tile():
    for mat in ("dungeon", "wind", "fire", "rain"):
        default_cand = sfx_sources.candidates("ambience", sources=("recipe",), material=mat, seed=0)[0][0]
        assert len(default_cand["audio"]) == 12 * SR
        assert default_cand["master"]["loop"]["pass"] and default_cand["gate"]["pass"]
        mono = default_cand["audio"].mean(axis=1)
        third = len(mono) // 3
        first_third, second_third = mono[:third], mono[third:2 * third]
        corr = float(np.corrcoef(first_third, second_third)[0, 1])
        assert abs(corr) < 0.25, f"{mat} repeated across thirds (corr={corr:.3f})"
        assert float(np.max(np.abs(first_third - second_third))) > 1e-2

        for dur in (4.0, 12.0, 30.0):
            for seed in (0, 7):
                c = sfx_sources.candidates("ambience", sources=("recipe",), material=mat, seed=seed, duration_sec=dur)[0][0]
                assert len(c["audio"]) == int(round(dur * SR))
                assert c["master"]["loop"]["pass"], (mat, dur, seed, c["master"]["loop"])
                assert c["gate"]["pass"], (mat, dur, seed, c["gate"]["failures"])


def test_auto_foley_leaves_cue_unfilled_when_loop_seam_fails(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    monkeypatch.setattr(sfx_master, "loop_check", lambda y, sr: {"pass": False, "seamLevelDb": 9.0, "innerLevelP95Db": 1.0})
    store = Store(tmp_path)
    plan = sfx.plan_auto_foley(store, {})
    assert len(plan["cues"]) == 1 and not plan["cues"][0]["filled"]
    assert plan["cues"][0]["unfilledReason"] == "gate_failed" and plan["clips"] == []
    # Direct synthesize still archives the take and reports the loopSeam gate failure to the user.
    rec = sfx.synthesize(store, sound_class="ambience", material="dungeon", seed=0, duration_sec=4.0)["audio"]
    assert not rec["gate"]["pass"] and "loopSeam" in {f["code"] for f in rec["gate"]["failures"]}

