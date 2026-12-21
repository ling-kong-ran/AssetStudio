"""Measurement, mastering and gate on generated test signals (no audio files in the repo)."""
from __future__ import annotations

import numpy as np
import pytest

from core_daemon import sfx_master as M, sfx_quality as Q

SR = 48000


def _hit(sr=SR, f=180.0, decay=0.08, length=0.6, at=0.0, amp=0.5):
    t = np.arange(int(length * sr)) / sr
    x = np.zeros_like(t)
    on = t >= at
    tt = t[on] - at
    x[on] = amp * np.sin(2 * np.pi * f * tt) * np.exp(-tt / decay) + amp * 0.6 * np.random.default_rng(1).standard_normal(on.sum()) * np.exp(-tt / 0.01)
    return x[:, None]


def test_bs1770_loudness_and_true_peak():
    t = np.arange(SR * 3) / SR
    sine = 10 ** (-20 / 20) * np.sin(2 * np.pi * 997 * t)
    # A mono file is measured as dual mono, so it levels like the same signal on two channels.
    assert Q.integrated_loudness(sine[:, None], SR) == pytest.approx(-20.0, abs=0.15)
    assert Q.integrated_loudness(np.stack([sine, sine], axis=1), SR) == pytest.approx(-20.0, abs=0.15)
    assert Q.integrated_loudness(np.stack([sine, 0 * sine], axis=1), SR) == pytest.approx(-23.0, abs=0.15)
    # A quarter-rate sine sampled 45 degrees off its peaks hides 3 dB between the samples.
    n = np.arange(4800)
    x = np.sin(2 * np.pi * n / 4 + np.pi / 4)[:, None]
    assert 20 * np.log10(np.abs(x).max()) == pytest.approx(-3.01, abs=0.05)
    assert Q.true_peak(x) == pytest.approx(0.0, abs=0.3)


def test_measure_reports_events_tail_dc_and_mono_loss():
    two = _hit(length=0.8) + _hit(length=0.8, at=0.4)
    assert Q.measure(two, SR)["events"] == 2
    assert Q.measure(_hit(), SR)["events"] == 1
    cut = _hit(decay=0.5, length=0.3)
    assert Q.measure(cut, SR)["tailDb"] > -40
    offset = np.concatenate([_hit(length=0.3), np.zeros((SR // 2, 1))]) + 0.01
    assert Q.measure(offset, SR)["dcOffset"] == pytest.approx(0.01, rel=0.05)
    # A decaying hit is asymmetric but has no DC.
    assert Q.measure(_hit(), SR)["dcOffset"] == 0.0
    left = _hit()[:, 0]
    wide = np.stack([left, -left * 0.9], axis=1)
    assert Q.measure(wide, SR)["monoLossDb"] < -10


def test_gate_fails_technical_defects_only():
    clipped = np.clip(_hit(amp=3.0), -1, 1)
    codes = {f["code"] for f in Q.check(clipped, SR, "impact")["failures"]}
    assert {"clipped", "truePeak"} <= codes
    # Crest factor and PLR are reported but never fail a sound.
    flat = np.tanh(8 * _hit())
    report = Q.check(flat, SR, "impact")
    assert "crestDb" in report["measures"] and not {"crest", "plr"} & {f["code"] for f in report["failures"]}
    long_click = _hit(decay=0.3, length=1.5)
    assert "length" in {f["code"] for f in Q.check(long_click, SR, "ui_click")["failures"]}


def test_master_levels_limits_and_trims_without_flattening():
    lead = np.zeros((int(0.12 * SR), 1))
    raw = np.concatenate([lead, _hit(amp=0.9, decay=0.15, length=0.35)]) * 2.5 + 0.004
    raw = np.repeat(raw, 2, axis=1)
    out, report = M.master(raw, 44100, "impact")
    m = report["after"]
    assert m["truePeakDb"] <= -1.0 and m["clippedSamples"] == 0
    assert m["leadSilenceMs"] <= 5 and m["tailDb"] <= -60
    assert abs(m["dcOffset"]) < 1e-3 and out.shape[1] == 1  # impact is a mono class
    gate = Q.check(out, M.MASTER_RATE, "impact", measured=m)
    assert not {"truePeak", "tail", "leadSilence", "clipped", "dc"} & {f["code"] for f in gate["failures"]}
    # The limiter turns peaks down whole instead of shaving them: 4 dB over the ceiling, it keeps far more of
    # the attack's crest factor than a clipper at the same ceiling, and its gain moves smoothly.
    t = np.arange(int(0.3 * SR)) / SR
    hot = (np.sin(2 * np.pi * 220 * t) * np.exp(-t / 0.05) * 10 ** (3 / 20))[:, None]
    lim, gr = M.limit(hot, SR)
    assert Q.true_peak(lim) <= -1.0 and 2.5 < gr < 6

    def crest(x):
        seg = x[: int(0.02 * SR), 0]
        return 20 * np.log10(np.abs(seg).max() / np.sqrt(np.mean(seg ** 2)))

    clipped = np.clip(hot, -10 ** (-1.1 / 20), 10 ** (-1.1 / 20))
    assert crest(lim) > crest(clipped) + 0.5
    gain = np.abs(lim[:, 0]) / np.maximum(np.abs(hot[:, 0]), 1e-9)
    live = np.abs(hot[:, 0]) > 0.05
    assert np.max(np.abs(np.diff(gain[live]))) < 0.05


def test_stereo_classes_keep_width_but_sum_to_mono():
    rng = np.random.default_rng(3)
    t = np.arange(int(0.5 * SR)) / SR
    env = np.exp(-t / 0.08)
    wide = np.stack([rng.standard_normal(len(t)) * env, rng.standard_normal(len(t)) * env], axis=1) * 0.3
    out, report = M.master(wide, SR, "shatter")
    assert out.shape[1] == 2 and "narrow" in report["steps"]
    assert report["after"]["monoLossDb"] >= -1.0


def test_loop_crossfade_is_seamless_by_measurement():
    rng = np.random.default_rng(5)
    noise = np.repeat((rng.standard_normal(SR * 8) * 0.1)[:, None], 2, axis=1)
    loop = M.loop_crossfade(noise, SR, 6.0)
    assert len(loop) == 6 * SR
    assert M.loop_check(loop, SR)["pass"]
    # Cutting a level ramp without a crossfade leaves an audible jump at the wrap.
    ramp = noise[: 6 * SR] * np.linspace(0.1, 1.0, 6 * SR)[:, None]
    assert not M.loop_check(ramp, SR)["pass"]
    ramp_gate = Q.check(ramp, SR, "ambience")
    assert not ramp_gate["pass"] and "loopSeam" in {f["code"] for f in ramp_gate["failures"]}
    out, report = M.master(noise, SR, "ambience", loop_len_s=5.0)
    assert len(out) == 5 * M.MASTER_RATE and report["loop"]["pass"]
    assert Q.check(out, M.MASTER_RATE, "ambience", measured=report["after"], loop_report=report["loop"])["pass"]


def test_wav_io_formats_and_round_robin_names(tmp_path):
    x = _hit(amp=0.2)
    for bits in (16, 24):
        back, sr = M.read_wav(M.encode_wav(x, SR, bits))
        assert sr == SR and back.shape == x.shape
        assert np.max(np.abs(back - x)) < (2e-4 if bits == 16 else 1e-6)
    f32 = b"RIFF" + (36 + 8).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") \
        + bytes.fromhex("0300 0100 80bb0000 00ee0200 0400 2000".replace(" ", "")) + b"data" + (8).to_bytes(4, "little") \
        + np.array([0.5, -0.25], dtype="<f4").tobytes()
    data, sr = M.read_wav(f32)
    assert sr == 48000 and data[:, 0].tolist() == [0.5, -0.25]
    with pytest.raises(ValueError):
        M.read_wav(b"not a wav")
    assert M.round_robin_names("Sword swing/heavy", 3) == ["Sword_swing_heavy_01", "Sword_swing_heavy_02", "Sword_swing_heavy_03"]


def test_ogg_export_bundled_encoder_mono_and_stereo(monkeypatch):
    # Bundled soundfile/libsndfile works with no system ffmpeg on PATH.
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", "")
    monkeypatch.setenv("PATH", "")
    assert M.ffmpeg_path() is None and M.ogg_encoder_available() is True

    mono = _hit(length=0.8, amp=0.6)
    stereo = np.stack([mono[:, 0], _hit(length=0.8, f=260.0, amp=0.5)[:, 0]], axis=1)
    for ch, src in ((1, mono), (2, stereo)):
        ogg = M.encode_ogg(src, SR, quality=5)
        assert ogg is not None and ogg[:4] == b"OggS"
        dec, dsr = M.read_ogg(ogg)
        assert dsr == SR and dec.shape[1] == ch
        assert abs(len(dec) - len(src)) <= 256
        n = min(len(src), len(dec))
        corr = float(np.corrcoef(src[:n].ravel(), dec[:n].ravel())[0, 1])
        assert corr > 0.99


def test_ogg_export_reports_unavailable_when_no_encoder(monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_FFMPEG", "")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(M, "_soundfile_module", lambda: None)
    assert M.ffmpeg_path() is None and M.ogg_encoder_available() is False
    assert M.encode_ogg(_hit(), SR) is None


def test_ogg_export_raises_when_ffmpeg_fails(monkeypatch):
    import subprocess

    monkeypatch.setattr(M, "_soundfile_module", lambda: None)
    monkeypatch.setattr(M, "ffmpeg_path", lambda: "/usr/bin/fake-ffmpeg")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, b"", b"libvorbis error"),
    )
    with pytest.raises(RuntimeError, match="ffmpeg OGG encoding failed.*libvorbis error"):
        M.encode_ogg(_hit(), SR)
