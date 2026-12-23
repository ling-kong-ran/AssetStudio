"""Sound classes, explicit procedural/layering sources, selection, judge errors, and explicit auto-foley."""
from __future__ import annotations

import json
import numpy as np
import pytest

from core_daemon import planner, sfx_classes, sfx_engine as sfx, sfx_judge, sfx_layering, sfx_master, sfx_procedural, sfx_sources
from core_daemon.store import Problem, Store
from vfx_designs import synthetic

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
    """A small source library with an explicit tags.json sidecar manifest (never guessed from filenames)."""
    root = tmp_path / "devlib"
    tags: dict[str, list[str]] = {}
    for i in range(3):
        rel_stone = f"steps/clip_a_{i}.wav"
        _write(root / rel_stone, _tone_hit(160 + 20 * i, 0.02, 0.3, 0.15, i))
        tags[rel_stone] = ["footstep", "stone"]

        rel_grass = f"steps/clip_b_{i}.wav"
        _write(root / rel_grass, _tone_hit(400, 0.03, 0.5, 0.2, i + 5))
        tags[rel_grass] = ["footstep", "grass"]

        rel_punch = f"impacts/clip_c_{i}.wav"
        _write(root / rel_punch, _tone_hit(90, 0.05, 0.4, 0.4, i + 9))
        tags[rel_punch] = ["punch", "flesh", "heavy"]

        rel_soft = f"impacts/clip_d_{i}.wav"
        _write(root / rel_soft, _tone_hit(60, 0.06, 0.1, 0.4, i + 13))
        tags[rel_soft] = ["soft", "thump", "heavy"]

    # The layers a hit on a body has besides the blow itself.
    for rel, own, f in (("impacts/clip_f.wav", ["hit", "flesh"], 1800), ("misc/clip_g.wav", ["cloth"], 900)):
        _write(root / rel, _tone_hit(f, 0.02, 0.5, 0.2, f))
        tags[rel] = own

    rel_latch = "misc/clip_e.wav"
    _write(root / rel_latch, _tone_hit(2400, 0.02, 0.6, 0.25, 21))
    tags[rel_latch] = ["latch", "metal"]

    (root / sfx_layering.TAGS_MANIFEST).write_text(json.dumps(tags, indent=2), encoding="utf-8")
    manifest = sfx_layering.index_directory(root)
    assert manifest["count"] == 15
    step = next(e for e in manifest["entries"] if e["file"] == "steps/clip_a_0.wav")
    assert step["tags"] == ["footstep", "stone"] and step["lengthSec"] > 0
    monkeypatch.setenv(sfx_layering.LIBRARY_ENV, str(root))
    return root


def test_classes_vocabulary_and_explicit_normalize():
    ids = [c["id"] for c in sfx_classes.list_classes()]
    assert len(ids) == len(set(ids)) == 14 and "footstep" in ids and "ambience" in ids
    assert not hasattr(sfx_classes, "classify")
    assert not hasattr(sfx_classes, "DEFAULT_CLASS")

    assert sfx_classes.normalize("footstep", "stone", "heavy") == ("footstep", "stone", "heavy")
    assert sfx_classes.normalize("explosion", "", "medium") == ("explosion", "", "medium")
    assert sfx_classes.normalize("ui_click", None, "light") == ("ui_click", "", "light")

    # Missing or unknown class, material, or weight raises with allowed values listed.
    for bad_args, field in (
        (("preset_slash", "blade", "medium"), "soundClass"),
        (("footstep", None, "medium"), "material"),
        (("footstep", "lava", "medium"), "material"),
        (("explosion", "fire", "medium"), "material"),
        (("footstep", "stone", None), "weight"),
        (("footstep", "stone", "colossal"), "weight"),
    ):
        with pytest.raises(sfx_classes.InvalidSoundSpecError) as err:
            sfx_classes.normalize(*bad_args)
        assert err.value.field == field


def test_index_directory_requires_explicit_tags_manifest(tmp_path):
    root = tmp_path / "untagged"
    _write(root / "footstep_grass_01.wav", _tone_hit(300, 0.02, 0.3, 0.15, 0))
    with pytest.raises(ValueError, match="tags.json"):
        sfx_layering.index_directory(root)

    # Missing an entry for one WAV file also fails instead of guessing from filename.
    (root / sfx_layering.TAGS_MANIFEST).write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="footstep_grass_01.wav"):
        sfx_layering.index_directory(root)


def test_recipe_source_renders_supported_combinations_and_rejects_unsupported():
    # Every sound class has at least one supported procedural combination that passes mastering and gate.
    for cls, spec in sfx_classes.SOUND_CLASSES.items():
        mat = spec["materials"][0] if spec["materials"] else ""
        cands, skipped = sfx_sources.candidates(cls, sources=("recipe",), material=mat, weight="medium", seed=7, duration_sec=4.0)
        assert not skipped and len(cands) == 1, (cls, skipped)
        c = cands[0]
        m = c["master"]["after"]
        assert m["truePeakDb"] <= -1.0 and m["clippedSamples"] == 0, cls
        if not sfx_classes.is_loop(cls):
            assert m["tailDb"] <= -60 and m["leadSilenceMs"] <= 5, cls
        else:
            assert c["master"]["loop"]["pass"], cls
        assert c["layers"] and all(len(layer["waveform"]) == 64 for layer in c["layers"])

    # Unsupported procedural combinations must fail explicitly rather than substituting another material/class.
    for combo in (
        ("footstep", "snow", "medium"),
        ("footstep", "dirt", "medium"),
        ("swing", "cloth", "medium"),
        ("pickup", "item", "heavy"),
        ("shot", "shotgun", "medium"),
    ):
        with pytest.raises(sfx_procedural.UnsupportedRecipeError) as err:
            sfx_procedural.recipe_for(*combo)
        assert combo[0] in str(err.value) and combo[1] in str(err.value)

    # Rain ambience uses the pure "rain" recipe (not rain_thunder).
    assert sfx_procedural.recipe_for("ambience", "rain", "medium") == "rain"


def test_synthesize_variations_are_seeded_round_robin_takes(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    store = Store(tmp_path)
    res = sfx.synthesize(store, sound_class="impact", material="flesh", weight="heavy", seed=11, variations=4)
    takes = res["variations"]
    assert len(takes) == 4 and res["roundRobin"] == ["impact_flesh_01", "impact_flesh_02", "impact_flesh_03", "impact_flesh_04"]
    assert len({sfx.get_audio_file(store, t["id"]).read_bytes() for t in takes}) == 4
    first = takes[0]
    assert first["engine"] == "recipe" and first["soundClass"] == "impact" and first["sampleRate"] == 48000
    assert first["selection"]["selection"]["basis"] == "unjudged"
    x, sr = sfx_master.read_wav(sfx.get_audio_file(store, first["id"]))
    assert sr == 48000 and x.shape[1] == 1  # impacts are mono one-shots
    assert first["gate"]["measures"]["truePeakDb"] <= -1.0
    again = sfx.synthesize(store, sound_class="impact", material="flesh", weight="heavy", seed=11)["audio"]
    assert sfx.get_audio_file(store, again["id"]).read_bytes() == sfx.get_audio_file(store, first["id"]).read_bytes()

    with pytest.raises(Problem) as err:
        sfx.synthesize(store, sound_class="weapon_light_slash", material="blade", weight="medium")
    assert err.value.status == 422 and err.value.code == "SFX_UNKNOWN_CLASS"

    with pytest.raises(Problem) as err_mat:
        sfx.synthesize(store, sound_class="impact", material=None, weight="heavy")
    assert err_mat.value.status == 422 and err_mat.value.code == "SFX_UNKNOWN_MATERIAL"

    with pytest.raises(Problem) as err_wt:
        sfx.synthesize(store, sound_class="impact", material="flesh", weight=None)
    assert err_wt.value.status == 422 and err_wt.value.code == "SFX_UNKNOWN_WEIGHT"

    # Counterexample: changing description/name with same structured input produces identical audio; changing structured input changes audio.
    a1 = sfx.synthesize(store, sound_class="footstep", material="stone", weight="light", description="knight metal heavy", name="IronWalk", seed=5)["audio"]
    a2 = sfx.synthesize(store, sound_class="footstep", material="stone", weight="light", description="soft feather whisper", name="Feather", seed=5)["audio"]
    a3 = sfx.synthesize(store, sound_class="footstep", material="grass", weight="light", description="knight metal heavy", name="IronWalk", seed=5)["audio"]
    assert sfx.get_audio_file(store, a1["id"]).read_bytes() == sfx.get_audio_file(store, a2["id"]).read_bytes()
    assert sfx.get_audio_file(store, a1["id"]).read_bytes() != sfx.get_audio_file(store, a3["id"]).read_bytes()


def test_no_source_is_an_honest_503(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "")
    store = Store(tmp_path)
    assert sfx.get_sfx_engine_status(store)["sources"] == []
    with pytest.raises(Problem) as err:
        sfx.synthesize(store, sound_class="footstep", material="stone", weight="medium")
    assert err.value.status == 503 and err.value.code == "SFX_NO_SOURCE"
    assert not sfx.list_audio(store)


def test_layering_from_a_source_library_without_substitution(dev_library):
    take = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3)
    roles = [layer["role"] for layer in take["layers"]]
    assert roles == ["body", "low", "crack", "cloth"]
    assert take["layers"][0]["source"].startswith("impacts/clip_c_")
    assert take["reverb"] == "off"
    assert take["master"]["after"]["truePeakDb"] <= -1.0
    other = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3, variation=1)
    assert other["layers"][0]["source"] != take["layers"][0]["source"] or other["layers"][0]["pitchSt"] != take["layers"][0]["pitchSt"]
    muted = sfx_layering.render("impact", material="flesh", weight="heavy", seed=3, layers={"low": {"enabled": False}})
    assert "low" not in [layer["role"] for layer in muted["layers"]]

    # No material substitution: footstep:dirt must NOT reuse stone recordings.
    for cls, mat in (("explosion", ""), ("footstep", "dirt"), ("footstep", "metal"), ("ambience", "rain")):
        with pytest.raises(sfx_layering.SourceUnavailable) as err:
            sfx_layering.render(cls, material=mat, weight="medium", seed=1)
        assert err.value.code == "no_sources"


def test_selection_explicit_source_listening_judge_and_error_reporting(dev_library, monkeypatch):
    assert not hasattr(sfx_sources, "PREFERENCE")
    assert not hasattr(sfx_sources, "preference")

    cands, skipped = sfx_sources.candidates("footstep", material="grass", weight="medium", seed=2)
    assert {c["source"] for c in cands} == {"recipe", "layered"} and not skipped
    for c in cands:
        c["gate"] = {"pass": True, "failures": []}

    # Without judge or explicit source: uses recipe and reports basis="unjudged".
    best, how = sfx_sources.select(cands, "footstep")
    assert best["source"] == "recipe" and how["basis"] == "unjudged"

    def judge(scores):
        return lambda wavs, want: [{"usable": scores[w["source"]], "fit": 5, "realism": 5, "production": 5, "defects": []} for w in wavs]

    # Judge selects highest usable score directly.
    best_j, how_j = sfx_sources.select(cands, "footstep", "one step on grass", judge({"recipe": 5, "layered": 8}))
    assert how_j["method"] == "judge" and how_j["basis"] == "judged" and best_j["source"] == "layered"
    best_j2, _ = sfx_sources.select(cands, "footstep", "one step on grass", judge({"recipe": 7, "layered": 6}))
    assert best_j2["source"] == "recipe"

    # A judge that is switched on and gives no score for every sound chooses nothing.
    whole = {"usable": 9, "fit": 9, "realism": 9, "production": 9}
    for broken in (lambda wavs, want: 1 / 0, lambda wavs, want: [whole], lambda wavs, want: [whole, None], lambda wavs, want: None,
                   lambda wavs, want: [whole, {**whole, "usable": 11}]):
        with pytest.raises(Problem) as err:
            sfx_sources.select(cands, "footstep", "x", broken)
        assert err.value.status == 503 and err.value.code == "SFX_JUDGE_FAILED" and sfx_judge.MODE_ENV in str(err.value)

    # Switched on without a model that can listen is an error as well, and the status says which.
    monkeypatch.setenv(sfx_judge.MODE_ENV, "model")
    for active, reason in ((lambda _store: (_ for _ in ()).throw(RuntimeError("bad key")), "bad key"), (lambda _store: None, "Gemini"),
                           (lambda _store: {"protocol": "openai"}, "Gemini")):
        monkeypatch.setattr(sfx_judge.vfx_model, "active", active)
        with pytest.raises(Problem) as err:
            sfx_judge.available(None)
        assert err.value.code == "SFX_JUDGE_FAILED" and reason in str(err.value)
        st = sfx_judge.status(None)
        assert st["available"] is False and reason in st["error"]
    monkeypatch.setenv(sfx_judge.MODE_ENV, "yes")
    with pytest.raises(Problem, match="yes"):
        sfx_judge.available(None)
    monkeypatch.setenv(sfx_judge.MODE_ENV, "off")
    assert sfx_judge.available(None) is None


def test_a_named_source_is_the_only_one_used(dev_library, tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    spec = {"sound_class": "footstep", "material": "grass", "weight": "medium", "seed": 2}
    for source, engine in (("library", "layered"), ("recipe", "recipe")):
        made = sfx.synthesize(store, source=source, **spec)["audio"]
        assert made["engine"] == engine and made["selection"]["selection"] == {
            "method": "explicit", "basis": "explicit", "source": engine, "order": [engine]}

    # Without a recording for a layer, or without a room for a sound far away, the other source does not step in.
    boot = {"sound_class": "impact", "material": "flesh", "weight": "heavy"}
    assert sfx.synthesize(store, source="library", **boot)["audio"]["engine"] == "layered"
    manifest = dev_library / sfx_layering.MANIFEST
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    entries["entries"] = [e for e in entries["entries"] if "cloth" not in e["tags"]]
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.setattr(sfx_layering, "_LIBRARY", None)
    before = len(sfx.list_audio(store))
    for request, missing in ((boot, "cloth"), ({**spec, "params": {"distance": 60}}, "30")):
        with pytest.raises(Problem) as err:
            sfx.synthesize(store, source="library", **request)
        assert err.value.status == 503 and err.value.code == "SFX_NO_SOURCE" and missing in str(err.value)
        made = sfx.synthesize(store, **request)["audio"]  # no source named: the recipe is one like the other
        assert made["engine"] == "recipe" and missing in made["selection"]["skipped"]["layered"]
    assert len(sfx.list_audio(store)) == before + 2
    # A layer the request switches off needs no recording.
    assert sfx.synthesize(store, source="library", layers={"cloth": {"enabled": False}}, **boot)["audio"]["engine"] == "layered"

    # No library at all, or a source this installation has switched off: said before a model plans the sound.
    monkeypatch.setattr(sfx.planner, "plan_sound", lambda *a, **k: pytest.fail("planned"))
    monkeypatch.setenv(sfx.SOURCES_ENV, "layered")
    with pytest.raises(Problem, match=sfx.SOURCES_ENV):
        sfx.generate_sfx(store, prompt="a step", source="recipe")
    monkeypatch.delenv(sfx.SOURCES_ENV)
    monkeypatch.delenv(sfx_layering.LIBRARY_ENV)
    for call in (lambda: sfx.synthesize(store, source="library", **spec), lambda: sfx.generate_sfx(store, prompt="a step", source="library")):
        with pytest.raises(Problem, match=sfx_layering.LIBRARY_ENV) as err:
            call()
        assert err.value.status == 503 and err.value.code == "SFX_NO_SOURCE"


def test_two_layers_never_share_the_only_recording(dev_library, monkeypatch):
    """What the library is said to be able to make is always made: no layer runs out of recordings while mixing."""
    files = {"glass": ["glass"], "glass_hit": ["glass", "impact"]}
    manifest = dev_library / sfx_layering.MANIFEST
    listed = json.loads(manifest.read_text(encoding="utf-8"))
    entry = listed["entries"][0]
    for enough in (False, True):
        listed["entries"] = [{**entry, "id": name, "tags": tags} for name, tags in files.items()]
        manifest.write_text(json.dumps(listed), encoding="utf-8")
        monkeypatch.setattr(sfx_layering, "_LIBRARY", None)
        assert sfx_sources.can_render("layered", "shatter", "glass", "medium") is enough
        files["glass_2"] = ["glass"]
    for variation in range(4):
        take = sfx_layering.render("shatter", material="glass", weight="medium", seed=1, variation=variation)
        assert [layer["role"] for layer in take["layers"]] == ["hit", "body", "sparkle"]


def test_auto_foley_uses_only_explicit_contacts_and_sound_specs(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "")
    store = Store(tmp_path)

    # Empty scene -> empty plan (no hard-coded dungeon ambience).
    empty = sfx.plan_auto_foley(store, {})
    assert empty["cues"] == [] and empty["clips"] == []

    # Actor with Walk/Knight name but NO contactFrames -> no footsteps, listed in notes.
    no_contacts = sfx.plan_auto_foley(store, {
        "fps": 30,
        "actors": [{"id": "walker", "name": "Knight", "clipName": "Walk", "startFrame": 10, "durationFrames": 300}],
    })
    assert no_contacts["cues"] == [] and len(no_contacts["notes"]) == 1

    # Actor with contacts but missing surface / footstepWeight -> no footsteps, listed in notes.
    missing_fields = sfx.plan_auto_foley(store, {
        "fps": 30,
        "actors": [{"id": "walker", "name": "Knight", "startFrame": 10, "durationFrames": 300, "contactFrames": [20, 100]}],
    })
    assert missing_fields["cues"] == [] and "surface" in missing_fields["notes"][0] and "footstepWeight" in missing_fields["notes"][0]

    # Actor with contacts and missing durationFrames -> no footsteps (no 60-frame default), listed in notes.
    missing_dur = sfx.plan_auto_foley(store, {
        "fps": 30,
        "actors": [{"id": "walker", "name": "Knight", "surface": "grass", "footstepWeight": "light", "contactFrames": [20, 100]}],
    })
    assert missing_dur["cues"] == [] and "durationFrames" in missing_dur["notes"][0]

    # Actor with explicit contacts, surface, footstepWeight, and durationFrames -> exact contact cues.
    actor = {
        "id": "walker",
        "name": "TotallyUnrelatedName",
        "clipName": "Idle_999",
        "surface": "grass",
        "footstepWeight": "heavy",
        "startFrame": 10,
        "durationFrames": 300,
        "contactFrames": [100, 4, 20, 100, 300, 310],
    }
    mage = {
        "id": "a2",
        "name": "ActorTwo",
        "startFrame": 5,
        "durationFrames": 60,
        "sound": {"soundClass": "cast", "material": "fire", "weight": "medium", "at": 8},
    }
    plan = sfx.plan_auto_foley(store, {"fps": 30, "actors": [actor, mage]})
    steps = [c for c in plan["cues"] if c["soundClass"] == "footstep"]
    assert [c["startFrame"] for c in steps] == [20, 100, 300]
    assert {c["timing"] for c in steps} == {"contact"}
    assert {c["material"] for c in steps} == {"grass"}
    assert {c["weight"] for c in steps} == {"heavy"}
    assert all(not c["filled"] and c["unfilledReason"] == "no_source" for c in plan["cues"])
    cast_cues = [c for c in plan["cues"] if c["soundClass"] == "cast"]
    assert len(cast_cues) == 1 and cast_cues[0]["startFrame"] == 13

    # Counterexample: renaming actor/clip does not alter cues when structured fields are unchanged.
    renamed = sfx.plan_auto_foley(store, {"fps": 30, "actors": [{**actor, "name": "MetalRobot", "clipName": "RunFast"}]})
    assert [(c["soundClass"], c["material"], c["weight"], c["startFrame"]) for c in renamed["cues"]] == [
        (c["soundClass"], c["material"], c["weight"], c["startFrame"]) for c in steps
    ]

    with pytest.raises(Problem):
        sfx.plan_auto_foley(store, {"actors": [{**actor, "contactFrames": [1.5]}]})


def test_a_sound_can_wait_for_a_moment_the_effect_names(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "")
    graph = synthetic("travelling_shot")["graph"]
    first, last = graph["design"]["phases"][0], graph["design"]["phases"][-1]
    before = sum(p["frames"] * p["repeats"] for p in graph["design"]["phases"][:-1])
    graph["design"]["markers"] = {"release": {"phase": first["id"], "frame": 4}, "arrive": {"phase": last["id"], "frame": 2}}

    def frames(*, fps=30, **sound):
        row = {"id": "fx", "name": "x", "startFrame": 10, "vfx": graph,
               "sound": {"soundClass": "cast", "material": "fire", "weight": "medium", **sound}}
        return [c["startFrame"] for c in sfx.plan_auto_foley(Store(tmp_path), {"fps": fps, "items": [row]})["cues"]]

    assert frames() == [10] and frames(marker="release") == [14] and frames(marker="arrive") == [12 + before]
    assert frames(marker="release", fps=60) == [18]
    with pytest.raises(Problem, match="release"):  # names the moments there are
        frames(marker="nowhere")
    with pytest.raises(Problem, match="marker"):
        frames(marker="release", at=3)


def test_auto_foley_fills_cues_with_round_robin_takes(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    store = Store(tmp_path)
    actor = {
        "id": "walker",
        "surface": "stone",
        "footstepWeight": "medium",
        "startFrame": 0,
        "durationFrames": 150,
        "contactFrames": [10, 25, 40, 55, 70],
    }
    vfx_with_sound = {
        "id": "v1",
        "name": "FX_01",
        "startFrame": 18,
        "sound": {"soundClass": "swing", "material": "blade", "weight": "heavy"},
    }
    vfx_without_sound = {"id": "v2", "name": "苍青剑气纵斩", "startFrame": 30}
    plan = sfx.plan_auto_foley(store, {"fps": 30, "actors": [actor], "items": [vfx_with_sound, vfx_without_sound]})
    filled = [c for c in plan["cues"] if c["filled"]]
    assert len(plan["clips"]) == len(filled) and filled
    steps = [c for c in plan["clips"] if c["soundClass"] == "footstep"]
    assert len({c["audioId"] for c in steps}) == min(4, len(steps))
    assert any(c["soundClass"] == "swing" and c["startFrame"] == 18 for c in plan["cues"])
    # VFX without explicit sound spec is skipped with a note even if its name contains sound keywords.
    assert not any(c["linkedTargetId"] == "v2" for c in plan["cues"])
    assert any("苍青剑气纵斩" in n for n in plan["notes"])


def test_ambience_loops_default_12s_pass_seam_at_4_12_30s_and_do_not_tile():
    for mat in ("dungeon", "wind", "fire", "rain"):
        default_cand = sfx_sources.candidates("ambience", sources=("recipe",), material=mat, weight="medium", seed=0)[0][0]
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
                c = sfx_sources.candidates("ambience", sources=("recipe",), material=mat, weight="medium", seed=seed, duration_sec=dur)[0][0]
                assert len(c["audio"]) == int(round(dur * SR))
                assert c["master"]["loop"]["pass"], (mat, dur, seed, c["master"]["loop"])
                assert c["gate"]["pass"], (mat, dur, seed, c["gate"]["failures"])


def test_auto_foley_leaves_cue_unfilled_when_loop_seam_fails(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    monkeypatch.setattr(sfx_master, "loop_check", lambda y, sr: {"pass": False, "seamLevelDb": 9.0, "innerLevelP95Db": 1.0})
    store = Store(tmp_path)
    plan = sfx.plan_auto_foley(store, {
        "fps": 30,
        "items": [{
            "id": "amb1",
            "name": "RoomBed",
            "startFrame": 0,
            "durationFrames": 120,
            "sound": {"soundClass": "ambience", "material": "dungeon", "weight": "medium"},
        }],
    })
    assert len(plan["cues"]) == 1 and not plan["cues"][0]["filled"]
    assert plan["cues"][0]["unfilledReason"] == "gate_failed" and plan["clips"] == []
    # Direct synthesize still archives the take and reports the loopSeam gate failure to the user.
    rec = sfx.synthesize(store, sound_class="ambience", material="dungeon", weight="medium", seed=0, duration_sec=4.0)["audio"]
    assert not rec["gate"]["pass"] and "loopSeam" in {f["code"] for f in rec["gate"]["failures"]}


def test_generate_sfx_uses_planner_for_free_text_and_errors_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv(sfx.SOURCES_ENV, "recipe")
    store = Store(tmp_path)

    # Planner unavailable raises PlannerUnavailableError (no guessing fallback).
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    with pytest.raises(planner.PlannerUnavailableError):
        sfx.generate_sfx(store, prompt="heavy stone footstep")

    # With planner returning a fixed structured spec, rewording prompt keeps the same soundClass/material/weight.
    monkeypatch.setattr(
        planner,
        "plan_sound",
        lambda prompt, **kw: {"soundClass": "cast", "material": "ice", "weight": "light"},
    )
    a = sfx.generate_sfx(store, prompt="fire explosion")
    b = sfx.generate_sfx(store, prompt="quiet whisper")
    assert (a["soundClass"], a["material"], a["weight"]) == ("cast", "ice", "light")
    assert (b["soundClass"], b["material"], b["weight"]) == ("cast", "ice", "light")

    # Different planner return changes the output spec.
    monkeypatch.setattr(
        planner,
        "plan_sound",
        lambda prompt, **kw: {"soundClass": "pickup", "material": "coin", "weight": "medium"},
    )
    c = sfx.generate_sfx(store, prompt="fire explosion")
    assert (c["soundClass"], c["material"], c["weight"]) == ("pickup", "coin", "medium")


def test_sfx_silent_fallbacks_removed(tmp_path: Path, monkeypatch):
    from core_daemon import sfx_layering as L, sfx_sources as S

    # 1. index_directory fails on corrupt WAV instead of silently skipping it.
    bad_lib = tmp_path / "bad_wav_lib"
    bad_lib.mkdir()
    (bad_lib / "bad.wav").write_bytes(b"not a wav file")
    (bad_lib / "tags.json").write_text(json.dumps({"bad.wav": ["impact", "wood"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid WAV file bad.wav"):
        L.index_directory(bad_lib)

    # 2. Corrupt library manifest raises SourceUnavailable, is surfaced in status() and candidates().
    corrupt_lib = tmp_path / "corrupt_manifest_lib"
    corrupt_lib.mkdir()
    (corrupt_lib / L.MANIFEST).write_text("{broken json", encoding="utf-8")
    monkeypatch.setenv(L.LIBRARY_ENV, str(corrupt_lib))
    L._LIBRARY = None
    with pytest.raises(L.SourceUnavailable) as exc_info:
        L.library()
    assert exc_info.value.code == "invalid_library"
    st = L.status()
    assert st["configured"] is False and st.get("error")
    _cands, skipped = S.candidates("impact", material="wood", weight="medium", sources=("layered",))
    assert "layered" in skipped and skipped["layered"]
    monkeypatch.delenv(L.LIBRARY_ENV, raising=False)
    L._LIBRARY = None

    # 3. clamp_params rejects non-numeric, boolean, and non-finite inputs instead of substituting defaults.
    for bad in ({"weight": "heavy"}, {"tightness": True}, {"brightness": float("nan")}, {"distance": float("inf")}):
        with pytest.raises(ValueError, match="invalid parameter"):
            L.clamp_params(bad)

    # 4. sfx_engine.synthesize rejects invalid category & invalid params; DB JSON corruption raises.
    monkeypatch.setenv("ASSET_STUDIO_SFX_SOURCES", "recipe")
    store = Store(tmp_path / "store")
    with pytest.raises(Problem) as exc_cat:
        sfx.synthesize(store, sound_class="impact", material="wood", weight="medium", category="music")
    assert exc_cat.value.status == 422
    with pytest.raises(Problem) as exc_params:
        sfx.synthesize(store, sound_class="impact", material="wood", weight="medium", params={"weight": "nope"})
    assert exc_params.value.status == 422 and exc_params.value.code == "SFX_INVALID_PARAMS"

    rec = sfx.synthesize(store, sound_class="impact", material="wood", weight="medium")["audio"]
    with store.connect() as db:
        db.execute("UPDATE sfx_audio SET render_json = ? WHERE id = ?", ("{corrupt", rec["id"]))
        db.commit()
    with pytest.raises(ValueError):
        sfx.get_audio(store, rec["id"])

    # 5. plan_auto_foley propagates non-SFX_NO_SOURCE Problems instead of hiding them as unfilledReason="error".
    def _boom(*args, **kwargs):
        raise Problem(500, "disk full", code="STORAGE_FAILED")

    monkeypatch.setattr(sfx, "synthesize", _boom)
    with pytest.raises(Problem) as exc_foley:
        sfx.plan_auto_foley(store, {
            "fps": 30,
            "items": [{
                "id": "v1",
                "name": "FX",
                "startFrame": 5,
                "durationFrames": 20,
                "sound": {"soundClass": "impact", "material": "wood", "weight": "medium"},
            }],
        })
    assert exc_foley.value.code == "STORAGE_FAILED"
