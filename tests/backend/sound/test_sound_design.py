"""The sound workshop's format, renderer, measurements, picture and library, on real designs and real samples. What a
design says has to be found again in its sound by a measurement that knows nothing of the renderer."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from scipy import signal
from sound_designs import ALL, PIPE, PLATE, STREAM, changed, one

from core_daemon.api import create_app
from core_daemon.presets import store as preset_store
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.sound_design import clips, finish, levels, library, look, make, measure, schema
from core_daemon.sound_design.files import RATE, encode_wav, read_wav
from core_daemon.sound_design.render import render
from core_daemon.store import Problem, Store

SHIPPED = sorted(clips.shipped())
TOKEN = "sound-design-token-0123456789abcdef"
TONE = {"type": "tone", "pitch": 440}
HISS = {"type": "noise", "slope": -3}
BLOW = {"type": "hits", "events": [{"t": 0}], "strike": 0.1, "modes": [{"freq": 900, "gain": 0, "ring": 0.3}]}


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "studio")


def spectrum(audio, start=0.0, end=None):
    part = audio[int(start * RATE):None if end is None else int(end * RATE)].mean(axis=1)
    return np.abs(np.fft.rfft(part * np.hanning(len(part)))) ** 2, np.fft.rfftfreq(len(part), 1 / RATE)


def highest(audio, start=0.0, end=None):
    power, freqs = spectrum(audio, start, end)
    return freqs[np.argmax(power)]


def share(audio, low, high):
    """dB of the energy between two frequencies against all of it."""
    power, freqs = spectrum(audio)
    return 10 * np.log10(power[(freqs >= low) & (freqs < high)].sum() / power.sum())


def level(audio, start, end):
    return 10 * np.log10(np.mean(audio[int(start * RATE):None if end is None else int(end * RATE)] ** 2) + 1e-20)


# ------------------------------------------------------------------------------------------------------------- format
def test_what_does_not_fit_is_refused_at_its_place(subtests):
    for design, path, value, place in [
        (PLATE, "loudness", 3, "design.loudness"),
        (PLATE, "colour", "warm", "design"),
        (PLATE, "marks.0.t", 0.9, "design.marks[0].t"),
        (PLATE, "layers.1.name", "plate", "design.layers[1].name"),
        (PLATE, "layers.1.name", "drum \ud83e", "design.layers[1].name"),
        (PLATE, "layers.0.start", 0.8, "design.layers[0].start"),
        (PLATE, "layers.1.seconds", 0.9, "design.layers[1].seconds"),
        (PLATE, "layers.0.source.rate", 3, "design.layers[0].source"),
        (PLATE, "layers.0.source.modes", ..., "design.layers[0].source"),
        (PLATE, "layers.0.source.uneven", 1, "design.layers[0].source.uneven"),
        (PLATE, "layers.0.source.events.1.t", 0.79, "design.layers[0].source.events[1].t"),
        (PIPE, "layers.0.source.partials", [{"ratio": 1, "gain": 0}], "design.layers[0].source"),
        (PIPE, "layers.0.source.type", "strings", "design.layers[0].source"),
        (PIPE, "layers.0.gain", [[0, 0], [0.5, -6], [0.5, 0]], "design.layers[0].gain"),
        (PIPE, "layers.0.moves.0", {"rate": 5, "shape": "sine"}, "design.layers[0].moves[0]"),
        (PIPE, "layers.0.moves.0", {"rate": 5, "shape": "sine", "filter": 3}, "design.layers[0].moves[0].filter"),
        (PIPE, "layers.1.moves", [{"rate": 5, "shape": "sine", "pitch": 3}], "design.layers[1].moves[0].pitch"),
        (PIPE, "layers.0.moves.0.together", "gust", "design.layers[0].moves[0].together"),
        (PIPE, "layers.1.filters", [{"type": "low", "freq": 900, "gain": 3}], "design.layers[1].filters[0].gain"),
        (PIPE, "layers.1.filters", [{"type": "peak", "freq": 900}], "design.layers[1].filters[0].gain"),
        (PIPE, "layers.0.source", {"type": "clip", "clip": "rain", "from": 0, "to": 1}, "design.layers[0].source.clip"),
        (PIPE, "layers.0.source", {"type": "clip", "clip": "tape", "from": 0, "to": 3}, "design.layers[0].source"),
        (STREAM, "layers.1.gain", [[0, 0], [1, -6]], "design.layers[1].gain"),
        (STREAM, "layers.0.attack", 20, "design.layers[0].attack"),
        (STREAM, "layers.2.source.partials.0.fade", 1, "design.layers[2].source.partials"),
    ]:
        with subtests.test(path=path, value=value):
            known = {"tape": {"seconds": 2.0}}
            assert not schema.problems(design, known)
            found = [str(problem) for problem in schema.problems(changed(design, path, value), known)]
            assert found and all(text.startswith(place) for text in found), found


def test_every_fault_is_told_at_once_and_what_is_no_design_too():
    wrong = changed(changed(PIPE, "layers.0.source.pitch", 3), "layers.1.gain", "loud")
    assert len(schema.problems(wrong)) == 2
    for nothing in (None, [], "a bell", {}, {**PIPE, "layers": []}, {**PIPE, "layers": [None]}, {**PIPE, "layers": PIPE["layers"] * 9}):
        assert schema.problems(nothing)


def _fields(spec, out):
    if isinstance(spec, dict):
        for key, value in spec.items():
            if key == "type" and isinstance(value, str):
                continue
            out.add(key) if isinstance(key, str) else None
            _fields(value, out)
    elif isinstance(spec, (list, tuple)):
        for value in spec:
            _fields(value, out)


def test_the_text_for_the_model_names_every_field_the_check_knows():
    text = schema.contract()
    names: set[str] = set()
    for design in (*ALL.values(), *map(clips.design_of, SHIPPED)):
        _fields(design, names)
    assert not [name for name in names if name not in text] and len(text) < 12000


# ----------------------------------------------------------------------------------------------------------- renderer
@pytest.mark.parametrize("name", ALL)
def test_the_same_design_seed_and_take_are_the_same_samples(name):
    design = ALL[name]
    first, again = render(design, seed=5, take=2).audio, render(design, seed=5, take=2).audio
    assert np.array_equal(first, again)
    assert not np.array_equal(first, render(design, seed=6, take=2).audio) and not np.array_equal(first, render(design, seed=5, take=3).audio)


def test_a_layer_sounds_the_same_whatever_stands_beside_it():
    # Chance belongs to a layer by its name: moving or removing another one must not change it.
    noisy = {"seconds": 0.5, "loop": False, "loudness": -20, "layers": [
        {"name": name, "gain": 0, "source": {"type": "noise", "slope": slope}} for name, slope in (("a", 0), ("b", -6), ("c", 3))]}
    alone = render({**noisy, "layers": noisy["layers"][1:2]}).audio[:, 0]
    quiet = render({**noisy, "layers": [{**noisy["layers"][2], "gain": -80}, noisy["layers"][1]]}).audio[:, 0]
    assert np.corrcoef(alone, quiet)[0, 1] > 0.9999


@pytest.mark.parametrize("name", [*ALL, *SHIPPED])
def test_every_design_ends_at_its_loudness_without_a_fault(name):
    design = ALL.get(name) or clips.design_of(name)
    assert not schema.problems(design)
    sound = render(design)
    assert not [str(one_) for one_ in measure.findings(design, sound) if one_.fails]
    assert abs(finish.loudness(sound.audio, RATE, design["loop"]) - design["loudness"]) < measure.OFF
    assert levels.true_peak(sound.audio) <= finish.CEILING + 0.05 and np.isfinite(sound.audio).all()
    assert np.abs(sound.audio.mean(axis=0)).max() < 1e-3
    if design["loop"]:
        assert len(sound.audio) == round(design["seconds"] * RATE)
    else:  # it neither starts nor ends in the middle of a swing
        assert np.abs(sound.audio[-1]).max() < 0.002 and len(sound.audio) <= (design["seconds"] + 13) * RATE


def test_a_tone_has_the_pitch_that_is_written():
    steady, rising = one(TONE), one({"type": "tone", "pitch": [[0, 200], [1, 1600]]})
    assert abs(highest(render(steady).audio) - 440) < 2
    # Evenly in octaves: halfway between 200 and 1600 lies 566.
    assert abs(highest(render(rising).audio, 0.48, 0.52) - 566) < 40
    moved = one(TONE, moves=[{"rate": 1, "shape": "square", "pitch": 12}], seconds=2)
    audio = render(moved).audio
    assert abs(highest(audio, 0.1, 0.4) - 880) < 5 and abs(highest(audio, 0.6, 0.9) - 220) < 5


@pytest.mark.parametrize("pitch", [3000, 7000])
def test_overtones_above_hearing_are_left_out_and_not_folded_back(pitch):
    for more in ({"harmonics": {"slope": -3}}, {"fm": {"ratio": 1, "index": 4}}):
        power, freqs = spectrum(render(one({"type": "tone", "pitch": pitch, **more})).audio, 0.1, 0.9)
        off = np.abs(freqs / pitch - np.round(freqs / pitch)) * pitch > 40
        assert 10 * np.log10(power[off & (freqs > 100) & (freqs < 20000)].max() / power.max()) < -60


def test_modes_ring_at_their_frequency_for_as_long_as_written():
    body = {"type": "hits", "events": [{"t": 0}], "strike": 0.05, "modes": [{"freq": 500, "gain": 0, "ring": 1.6}, {"freq": 1700, "gain": -3, "ring": 0.5}]}
    audio = render(one(body, seconds=2)).audio
    for freq, ring in ((500, 1.6), (1700, 0.5)):
        band = signal.sosfiltfilt(signal.butter(4, [freq * 0.9, freq * 1.1], "bandpass", fs=RATE, output="sos"), audio[:, 0])[:, None]
        fall = (level(band, 0.05, 0.1) - level(band, 0.25, 0.3)) / 0.2
        assert abs(60 / fall / ring - 1) < 0.1


def test_a_longer_contact_is_duller():
    hard, soft = ({**BLOW, "modes": None, "noise": {"slope": 0, "ring": 0.1, "gain": 0}, "strike": strike} for strike in (0.05, 2))
    hard, soft = ({k: v for k, v in source.items() if v is not None} for source in (hard, soft))
    assert share(render(one(hard)).audio, 4000, 20000) > -4 and share(render(one(soft)).audio, 4000, 20000) < -25


def test_strikes_come_when_they_are_written_or_as_often():
    audio = render(one({**BLOW, "events": [{"t": 0.1}, {"t": 0.35}, {"t": 0.7}]})).audio
    assert np.allclose(measure.onsets(audio), [0.1, 0.35, 0.7], atol=0.012)
    even = render(one({**{k: v for k, v in BLOW.items() if k != "events"}, "rate": 8, "modes": [{"freq": 900, "gain": 0, "ring": 0.05}]}, seconds=2)).audio
    assert np.allclose(np.diff(measure.onsets(even)), 1 / 8, atol=0.006) and len(measure.onsets(even)) == 16
    uneven = {**BLOW, "uneven": 1, "strike": 0.05, "modes": [{"freq": 3000, "gain": 0, "ring": 0.004}]}
    del uneven["events"]
    counts = [len(measure.onsets(render(one({**uneven, "rate": 6}, seconds=6), seed=seed).audio)) for seed in range(6)]
    assert 26 < np.mean(counts) < 42 and len(set(counts)) > 1


def test_curves_filters_and_resonances_do_what_they_say():
    faded = render(one(HISS, gain=[[0, 0], [1, -40]])).audio
    assert abs((level(faded, 0.2, 0.3) - level(faded, 0.7, 0.8)) - 20) < 2.5
    flat = {"type": "noise", "slope": 0}
    low = render(one(flat, filters=[{"type": "low", "freq": 500}] * 2)).audio
    assert share(low, 0, 1000) > -0.2 and share(low, 4000, 20000) < -30
    opening = render(one(flat, resonances=[{"freq": [[0, 400], [1, 3200]], "q": 20, "gain": 0}])).audio
    assert highest(opening, 0, 0.15) < 550 and highest(opening, 0.85, 1.0) > 2300


def test_sides_and_width():
    left = render(one(HISS, pan=-1)).audio
    assert np.abs(left[:, 1]).max() < 1e-3 * np.abs(left[:, 0]).max()
    point, wide = render(one(HISS)).audio, render(one(HISS, width=1)).audio
    assert np.array_equal(point[:, 0], point[:, 1]) and abs(np.corrcoef(wide.T)[0, 1]) < 0.1


def test_a_place_answers_and_send_keeps_a_layer_out_of_it():
    hall = {"seconds": 1.5, "damping": 4000, "early": 20, "amount": 0.4}
    dry, wet = render(one(BLOW)).audio, render({**one(BLOW), "space": hall}).audio
    assert len(wet) > len(dry) + 0.5 * RATE and level(wet, 0.5, 0.7) > level(wet, 0, 0.1) - 40
    near = render({**one(BLOW, send=0), "space": hall}).audio
    assert np.allclose(near[:len(dry)], dry[:len(near)], atol=1e-6)
    echo = render({**one({**BLOW, "modes": [{"freq": 900, "gain": 0, "ring": 0.04}]}),
                   "space": {**hall, "seconds": 0.1, "repeat": {"every": 250, "fall": 6}}}).audio
    assert np.allclose(measure.onsets(echo)[:3], [0, 0.27, 0.52], atol=0.03)


# -------------------------------------------------------------------------------------------------------------- loops
@pytest.mark.parametrize("design", [
    STREAM, one({"type": "tone", "pitch": 333.3, "harmonics": {"slope": -6}, "spread": {"voices": 3, "cents": 9}}, loop=True),
    one({"type": "tone", "pitch": 91.7, "fm": {"ratio": 1.41, "index": 3}}, loop=True, moves=[{"rate": 2.7, "shape": "ramp", "gain": 9}]),
    {**one({**BLOW, "events": [{"t": 0.95}]}, loop=True), "space": {"seconds": 3, "damping": 3000, "early": 10, "amount": 0.3}}])
def test_a_loop_runs_on_without_a_seam(design):
    audio = render(design).audio
    assert len(audio) == round(design["seconds"] * RATE)
    around = np.concatenate([audio, audio])[:, 0]
    # The step over the seam is one of the steps everywhere, also in what is left of the sound above 8 kHz.
    for heard in (around, signal.sosfiltfilt(signal.butter(4, 8000, "highpass", fs=RATE, output="sos"), around)):
        steps = np.abs(np.diff(heard))
        assert steps[len(audio) - 3:len(audio) + 3].max() <= steps[RATE // 4:RATE // 2 + RATE // 4 + 1].max() * 1.5 + 1e-5


def test_a_recording_that_does_not_close_is_said_and_repeat_closes_it():
    tape = np.random.default_rng(1).standard_normal((RATE, 1)) * np.linspace(0, 1, RATE)[:, None]
    source = {"type": "clip", "clip": "tape", "from": 0, "to": 1}
    design = one(source, loop=True)
    assert render(design, {"tape": tape}).layers[0].cut
    assert any(found.fails and found.part == "only" for found in measure.findings(design, render(design, {"tape": tape})))
    assert not render(one({**source, "repeat": True}, loop=True, seconds=2.5), {"tape": tape}).layers[0].cut


def test_a_recording_plays_faster_backwards_and_from_where_it_is_cut():
    t = np.arange(2 * RATE) / RATE
    tape = {"tape": (np.sin(2 * np.pi * 500 * t) * np.where(t < 1, 1, 0.1))[:, None]}
    source = {"type": "clip", "clip": "tape", "from": 0, "to": 2}
    assert abs(highest(render(one({**source, "speed": 2}, seconds=1), tape).audio) - 1000) < 3
    back = render(one({**source, "reverse": True}, seconds=2), tape).audio
    assert level(back, 1.2, 1.8) - level(back, 0.2, 0.8) > 15
    assert abs(level(render(one({**source, "from": 0.9}, seconds=1), tape).audio, 0.02, 0.08) - level(render(one({**source, "from": 0.9}, seconds=1), tape).audio, 0.2, 0.3) - 20) < 1.5


# -------------------------------------------------------------------------------------------------------------- takes
@pytest.mark.parametrize("design", [PLATE, changed(PIPE, "vary", {"pitch": 3, "tilt": 1.5})])
def test_takes_stay_within_what_may_vary(design):
    first = highest(render(design).audio, 0.05, 0.4)
    others = [highest(render(design, take=take).audio, 0.05, 0.4) for take in range(1, 7)]
    moved = [12 * np.log2(freq / first) for freq in others]
    assert max(map(abs, moved)) <= design["vary"]["pitch"] + 0.7 and np.ptp(moved) > 0.5


def test_a_brighter_or_duller_take_ends_where_it_has_faded_away_too():
    boom = {**one({"type": "noise", "slope": -6}, seconds=0.4, gain=[[0, 0], [1, -60]]), "space": {"seconds": 1.5, "damping": 4000, "early": 20, "amount": 0.4}}
    long = len(render(boom).audio)
    for take in range(6):
        audio = render({**boom, "vary": {"tilt": 3}}, take=take).audio
        assert len(audio) < long + 0.25 * RATE and level(audio, -0.05, None) < level(audio, -0.3, -0.25)


def test_a_design_without_chance_gives_the_same_sound_in_every_take():
    still = one({"type": "tone", "pitch": 500, "partials": [{"ratio": 1, "gain": 0, "fade": 0.4}]})
    takes = [render(still, take=take) for take in range(3)]
    assert np.array_equal(takes[0].audio, takes[2].audio) and measure.alike(takes) and not measure.alike([render(PLATE, take=take) for take in range(3)])


# ----------------------------------------------------------------------------------------------------------- findings
@pytest.mark.parametrize("design, part", [
    (one(HISS, gain=-80), ""),
    ({**one(HISS), "layers": [*one(HISS)["layers"], {"name": "under it", "gain": -45, "source": {"type": "noise", "slope": -3}}]}, "under it"),
    ({**PLATE, "layers": [*PLATE["layers"], {"name": "gone", "gain": 0, "source": {"type": "tone", "pitch": 60}, "filters": [{"type": "high", "freq": 9000}] * 6}]}, "gone"),
    (changed(PIPE, "marks", [{"t": 0.7, "name": "bang", "shows": "something new", "onset": True}]), "bang"),
    (one({**BLOW, "strike": 0.02, "modes": [{"freq": 4000, "gain": 0, "ring": 0.002}]}, seconds=0.05, loudness=-8), ""),
])
def test_what_is_wrong_is_found_at_its_part(design, part):
    assert not schema.problems(design)
    failing = [found for found in measure.findings(design, render(design)) if found.fails]
    assert failing and {found.part for found in failing} == {part}, [str(found) for found in failing]


@pytest.mark.parametrize("gain, said", [(0, True), ([[0, 0], [0.9, 0], [1, -40]], False), ([[0, 0], [1, -40]], False)])
def test_a_sound_that_breaks_off_is_said(gain, said):
    design = changed(one(HISS, gain=gain), "layers.0.seconds", 0.6)
    design["layers"].append({"name": "ring", "gain": -36, "source": {**BLOW, "modes": [{"freq": 900, "gain": 0, "ring": 4}]}})
    assert [found.fails for found in measure.findings(design, render(design))] == [False] * said


def test_a_mark_is_met_by_a_soft_beginning_too():
    swell = {"name": "swell", "start": 0.4, "attack": 80, "gain": 0, "source": {"type": "noise", "slope": -6}}
    design = {**PIPE, "layers": [*PIPE["layers"], swell], "marks": [{"t": 0.42, "name": "swell", "shows": "wind sets in", "onset": True}]}
    assert not [found for found in measure.findings(design, render(design)) if found.part == "swell"]


def test_the_numbers_are_those_of_the_sound():
    facts = measure.facts(render(PLATE).audio)
    assert np.allclose(facts["onsets"], [0.05, 0.45], atol=0.012) and abs(facts["loudness"] + 22) < 0.2
    assert min(abs(tone["Hz"] - 700) for tone in facts["tones"]) < 8
    rush = measure.facts(render(one({"type": "noise", "slope": -3}, seconds=2)).audio)
    middle = [rush["octaves"][name] for name in ("125 Hz", "500 Hz", "2000 Hz", "8000 Hz")]
    assert np.ptp(middle) < 2.5 and not rush["tones"]
    json.dumps(facts)


def test_loudness_and_peak_are_those_of_the_standard():
    t = np.arange(RATE * 3) / RATE
    sine = 0.1 * np.sin(2 * np.pi * 997 * t)
    # A file of one channel plays on both speakers.
    for channels, loud in ((sine[:, None], -20), (np.stack([sine, sine], 1), -20), (np.stack([sine, 0 * sine], 1), -23)):
        assert levels.integrated(channels, RATE) == pytest.approx(loud, abs=0.15)
    # Sampled 45 degrees beside its peaks, the samples hide 3 dB of it.
    hidden = np.sin(2 * np.pi * np.arange(4800) / 4 + np.pi / 4)[:, None]
    assert levels.true_peak(hidden) == pytest.approx(0, abs=0.3)


@pytest.mark.parametrize("freq, start", [(400, 0.2), (6000, 0.6)])
def test_the_picture_shows_a_tone_where_it_is(freq, start):
    design = one({"type": "tone", "pitch": freq}, start=start, seconds=0.2)
    design["seconds"] = 1.0
    sound = render(design)
    sound.audio = np.pad(sound.audio, ((0, RATE - len(sound.audio)), (0, 0)))
    image = np.asarray(Image.open(io.BytesIO(look.picture(sound.audio))).convert("L"), float)[look.WAVE:look.WAVE + look.SPECTRUM, look.EDGE:look.EDGE + look.WIDE]
    row, column = np.unravel_index(int(np.argmax(image)), image.shape)
    shown = look.LOW * (look.HIGH / look.LOW) ** (1 - row / look.SPECTRUM)
    assert abs(np.log2(shown / freq)) < 0.12 and start - 0.02 < column / look.WIDE < start + 0.22


# ----------------------------------------------------------------------------------------------------------- library
def test_saved_takes_belong_together_and_carry_the_design(store):
    with pytest.raises(Problem) as twice:
        make.save(store, PLATE, {}, name="Tray", category="sfx", takes=[2, 0, 2])
    assert twice.value.status == 422 and not library.count(store)
    rows = make.save(store, PLATE, {}, name="Tray", category="sfx", prompt="a tray", seed=3, takes=[0, 2])
    assert [row["name"] for row in rows] == ["Tray #1", "Tray #2"] and len({row["group"] for row in rows}) == 1 and all(row["designed"] for row in rows)
    kept = make.of_asset(store, rows[1]["id"])
    assert (kept["design"], kept["seed"], kept["take"], kept["prompt"]) == (PLATE, 3, 2, "a tray")
    again, _ = make.take(kept["design"], {}, seed=kept["seed"], number=kept["take"])
    samples, rate = read_wav(library.path(store, rows[1]["id"]).read_bytes())
    assert rate == RATE and samples.shape[1] == 1 and np.allclose(samples[:, 0], again.audio[:, 0], atol=1e-5)
    assert make.save(store, STREAM, {}, name="Wide", category="ambient")[0]["loop"]


def test_what_was_saved_stays_as_it_is_when_the_same_sound_is_saved_again(store):
    first = make.save(store, PLATE, {}, name="Tray", category="sfx", takes=[0, 1, 2])
    library.rename(store, first[1]["id"], "Lid")
    again = make.save(store, PLATE, {}, name="Tray", category="voice", takes=[0, 1])
    assert [row["name"] for row in library.takes(store, first[0]["id"])] == ["Tray #1", "Lid", "Tray #3"]
    assert {row["category"] for row in library.takes(store, first[0]["id"])} == {"sfx"} and len(library.takes(store, again[0]["id"])) == 2
    # What it is called when work goes on has no number of a take in it, and is the name a person gave later.
    assert [make.to_change(store, row["id"])["title"] for row in first] == ["Tray", "Lid", "Tray"]


def imported(store, seconds=0.6):
    t = np.arange(int(seconds * 44100)) / 44100
    data = encode_wav((0.3 * np.sin(2 * np.pi * 700 * t) * np.exp(-6 * t))[:, None], 44100)
    return library.add_file(store, data=data, name="old", category="voice")


def test_a_recording_goes_on_as_a_layer_and_survives_the_entry_it_came_from(store):
    old = imported(store)
    start = make.to_change(store, old["id"])
    assert not schema.problems(start["design"], {"current": {"seconds": 0.6}}) and start["category"] == "voice"
    changed_ = {**start["design"], "layers": [*start["design"]["layers"], {"name": "air", "gain": -12, "source": HISS}]}
    new, = make.save(store, changed_, start["clips"], name="new", category="voice")
    library.delete(store, old["id"])
    again = make.to_change(store, new["id"])
    sound, _ = make.take(again["design"], make.checked(again["design"], again["clips"], store), seed=0)
    assert abs(highest(sound.audio, 0, 0.2) - 700) < 8


def test_any_part_of_a_recording_can_be_used_and_the_design_stays_whole(store):
    old = imported(store)
    late = one({"type": "clip", "clip": "current", "from": 0.4, "to": 0.5}, seconds=0.1)
    new, = make.save(store, late, {"current": {"audioId": old["id"]}}, name="late", category="voice")
    library.delete(store, old["id"])
    again = make.to_change(store, new["id"])
    make.checked(again["design"], again["clips"], store)


def test_a_recording_has_no_design_of_its_own(store):
    old = imported(store)
    assert make.of_asset(store, old["id"]) is None and library.get(store, old["id"])["designed"] is False
    with pytest.raises(Problem) as err:
        make.to_change(store, "feedfeedfeedfeed")
    assert err.value.status == 404


def test_a_design_that_breaks_the_format_or_misses_a_recording_is_refused(store):
    for design, sources, status, code in ((changed(PLATE, "loudness", 9), {}, 422, "SOUND_DESIGN"),
                                         (one({"type": "clip", "clip": "x", "from": 0, "to": 1}), {}, 422, "SOUND_DESIGN"),
                                         (one({"type": "clip", "clip": "x", "from": 0, "to": 1}), {"x": {"recording": "0" * 32}}, 404, "SOUND_RECORDING"),
                                         (one({"type": "clip", "clip": "x", "from": 0, "to": 1}), {"x": {"recording": "../../secret"}}, 404, "SOUND_RECORDING")):
        with pytest.raises(Problem) as err:
            make.save(store, design, sources, name="x", category="sfx")
        assert (err.value.status, err.value.code) == (status, code)
    assert not library.read(store)[0]
    for sources in ([], {"x": "y"}, {"x": {"path": "C:/secret.wav"}}, {"x": {"audioId": "a", "presetId": "b"}}, {"x": {"audioId": 3}}):
        with pytest.raises(Problem):
            clips.sources_of(sources)


# ------------------------------------------------------------------------------------------------------------ shipped
def test_what_ships_is_complete_and_can_be_a_layer(store):
    entries = preset_store.bundled("sfx")
    assert len(entries) >= 18 and {entry["meta"]["category"] for entry in entries.values()} == set(library.CATEGORIES)
    locales = {"zh-CN", "zh-TW", "en", "ja", "ko", "de", "fr", "es", "pt-BR", "ru", "it", "tr", "pl"}
    for asset_id, entry in entries.items():
        assert set(entry["i18n"]) == locales and all(row["name"] and row["description"] for row in entry["i18n"].values())
        design = clips.design_of(entry["slug"])
        assert entry["meta"]["loop"] == design["loop"] and entry["meta"]["seconds"] >= design["seconds"] * 0.8
        assert preset_store.thumbnail(asset_id)[:4] == b"\x89PNG"
    for name in SHIPPED[:2]:
        design = one({"type": "clip", "clip": name, "from": 0, "to": 0.3}, seconds=0.3)
        assert np.any(make.take(design, make.checked(design, {}, store), seed=0)[0].audio)


# ------------------------------------------------------------------------------------------------------------- routes
def test_the_routes_describe_render_and_save(store):
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    with TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}"}) as web:
        about = web.get("/production/sfx/format").json()
        assert set(PLATE) - {"space"} <= set(about["fields"]) and {row["id"] for row in about["presets"]} == set(SHIPPED)
        shown = web.post("/production/sfx/render", json={"design": PLATE, "seed": 1, "take": 1}).json()
        assert shown["audio"].startswith("data:audio/wav;base64,") and shown["picture"].startswith("data:image/png;base64,") and shown["issues"] == []
        assert not library.read(store)[0]
        saved = web.post("/production/sfx/save", json={"design": PLATE, "name": "Tray", "category": "sfx", "takes": [0, 1]}).json()["audio"]
        assert len(saved) == 2 and web.get(f"/production/sfx/{saved[0]['id']}/design").json()["design"] == PLATE
        for path, body in (("render", {"design": changed(PLATE, "loudness", 9)}), ("render", {"design": PLATE, "take": -1}), ("render", {"design": PLATE, "x": 1}),
                           ("save", {"design": PLATE, "name": "Tray", "category": "music"}), ("save", {"design": PLATE, "name": " ", "category": "sfx"}),
                           ("save", {"design": PLATE, "name": "Tray", "category": "sfx", "takes": []})):
            assert web.post(f"/production/sfx/{path}", json=body).status_code == 422, (path, body)


def test_the_tool_describes_renders_saves_and_opens_again(store):
    server = create_compact_mcp(store)

    def call(**args):
        blocks = asyncio.run(server.call_tool("sfx", args))
        return json.loads((blocks[0] if isinstance(blocks, tuple) else blocks)[0].text)

    assert "strike" in call(action="contract")["data"]["format"]
    ring = {"glass": {"presetId": "glass_break"}}
    wrap = {"seconds": 0.8, "loop": False, "loudness": -20, "layers": [{"name": "glass", "gain": 0, "source": {"type": "clip", "clip": "glass", "from": 0, "to": 0.8}}]}
    shown = call(action="render", params={"design": wrap, "clips": ring, "take": 1})["data"]
    assert Image.open(shown["picturePath"]).width > 500 and read_wav(Path(shown["audioPath"]).read_bytes())[1] == RATE
    assert not library.read(store)[0]
    entry, = call(action="save", name="Glass", category="sfx", params={"design": wrap, "clips": ring})["data"]["audio"]
    opened = call(action="get", audio_id=entry["id"])["data"]
    assert opened["design"] == wrap and opened["clips"].keys() == ring.keys() and opened["audio"]["designed"]
    for bad in ({"action": "render", "params": {"design": wrap}}, {"action": "render", "params": {"design": wrap, "clips": ring, "takes": [1]}},
                {"action": "save", "category": "sfx", "params": {"design": wrap, "clips": ring}}, {"action": "render", "params": {"design": changed(wrap, "loop", 1), "clips": ring}}):
        assert not call(**bad)["ok"], bad


def test_relative_shape_is_gain_invariant_and_independent_of_timing():
    time = np.arange(RATE) / RATE

    def pulses(hz, second):
        audio = sum(np.where(time >= t, np.sin(2 * np.pi * hz * (time - t)) * np.exp(-30 * (time - t)), 0)
                    for t in (.05, second))
        return np.repeat(audio[:, None], 2, axis=1)

    original = pulses(450, .45)
    target = measure.facts(original)
    copy = measure.compare(measure.facts(original * .5), target)
    assert copy["gainToMatchDb"] == pytest.approx(6, abs=.1)
    assert max(abs(v) for v in copy["octaveShapeDeltaDb"].values()) < .2 and copy["energySpanDeltaSec"] == 0
    other = measure.facts(pulses(3600, .45))
    assert max(abs(v) for v in measure.compare(other, target)["octaveShapeDeltaDb"].values()) > 10
    later = measure.facts(pulses(450, .65))
    assert later["onsetIntervals"] != target["onsetIntervals"] and measure.compare(later, target)["energySpanDeltaSec"] > .15


def test_stereo_tail_survives_cancellation_in_the_mono_sum():
    audio = np.zeros((RATE, 2))
    audio[:100] = .8
    audio[RATE // 2:RATE // 2 + 100] = (.4, -.4)
    trimmed = finish.trim_tail(audio, RATE)
    assert len(trimmed) > RATE // 2 and trimmed[RATE // 2, 0] == .4
