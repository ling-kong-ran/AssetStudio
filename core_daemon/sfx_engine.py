"""Sound library, sound-class generation, mastering of imported audio and the auto-foley planner.

Sounds are requested by sound class (sfx_classes), never by preset. Candidate sources (sfx_sources:
procedural recipes, sample layering from a source library) render, master and gate candidates and the best
is kept. Auto-foley works out when a sound of which class is needed; a cue with no sound that passes the
gate stays in the plan, marked unfilled with the reason."""
from __future__ import annotations

import base64
from contextlib import closing
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from typing import Any, Literal
import zipfile

import numpy as np

from . import sfx_classes, sfx_layering, sfx_master, sfx_quality, sfx_sources
from .i18n import tr
from .store import Problem, Store

AudioCategory = Literal["sfx", "ambient", "voice"]
CATEGORIES = ("sfx", "ambient", "voice")
SAMPLE_RATE = sfx_master.MASTER_RATE
MAX_AUDIO_BYTES = 24 * 1024 * 1024
MAX_DURATION_SEC = 30.0
MIN_DURATION_SEC = 0.2
MAX_FOLEY_EVENTS = 512
SOURCES_ENV = "ASSET_STUDIO_SFX_SOURCES"
ENGINE_OF_SOURCE = {
    "sfx_recipe": "recipe", "sfx_layered": "layered", "mastered": "mastered", "imported": "imported",
    "sfx_4layer": "legacy", "ai_procedural": "legacy", "sfx_baked_master": "legacy",
    "sfx_tangoflux": "legacy", "sfx_tangoflux_cpu": "legacy",
}


def enabled_sources() -> tuple[str, ...]:
    """Sources this installation may use (ASSET_STUDIO_SFX_SOURCES, default all) that can render now."""
    raw = os.environ.get(SOURCES_ENV)
    wanted = tuple(s.strip() for s in raw.split(",") if s.strip()) if raw is not None else sfx_sources.SOURCES
    return tuple(s for s in sfx_sources.available_sources() if s in wanted)


def get_sfx_engine_status(store: Store | None = None) -> dict[str, Any]:
    from . import sfx_judge

    return {"sources": list(enabled_sources()), "library": sfx_layering.status(), "judge": sfx_judge.status(store),
            "classes": len(sfx_classes.SOUND_CLASSES), "sampleRate": SAMPLE_RATE, "bitDepth": 24,
            "oggEncoder": sfx_master.ogg_encoder_available()}


def list_sound_classes() -> dict[str, Any]:
    return {"classes": sfx_classes.list_classes(), "sources": list(enabled_sources()), "library": sfx_layering.status()}


def audio_dir(store: Store) -> Path:
    d = store.root / "sfx_audio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_schema(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS sfx_audio (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            prompt TEXT NOT NULL,
            category TEXT NOT NULL,
            archetype TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            size INTEGER NOT NULL,
            waveform_json TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at REAL NOT NULL,
            spectrum_json TEXT NOT NULL DEFAULT '[]',
            preset_id TEXT NOT NULL DEFAULT '',
            seed INTEGER NOT NULL DEFAULT 0,
            layers_json TEXT NOT NULL DEFAULT '{}',
            controls_json TEXT NOT NULL DEFAULT '{}',
            loop_flag INTEGER NOT NULL DEFAULT 0,
            tags_json TEXT NOT NULL DEFAULT '[]',
            render_json TEXT NOT NULL DEFAULT '{}'
        )
    """)
    cols = {row["name"] for row in db.execute("PRAGMA table_info(sfx_audio)").fetchall()}
    migrations = [
        ("spectrum_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("preset_id", "TEXT NOT NULL DEFAULT ''"),
        ("seed", "INTEGER NOT NULL DEFAULT 0"),
        ("layers_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("controls_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("loop_flag", "INTEGER NOT NULL DEFAULT 0"),
        ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("render_json", "TEXT NOT NULL DEFAULT '{}'"),
    ]
    for col, ddl in migrations:
        if col not in cols:
            db.execute(f"ALTER TABLE sfx_audio ADD COLUMN {col} {ddl}")


# ---------------------------------------------------------------------------
# Waveform and spectrum readouts for the UI
# ---------------------------------------------------------------------------

def _compute_waveform(audio: np.ndarray, bars: int = 96) -> list[float]:
    mono = np.mean(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    if len(mono) == 0:
        return [0.0] * bars
    peaks = [float(np.max(c)) if len(c) else 0.0 for c in np.array_split(mono, bars)]
    top = max(peaks) or 1.0
    return [round(min(1.0, p / top), 3) for p in peaks]


def _compute_spectrum(audio: np.ndarray, bands: int = 32, sample_rate: int = SAMPLE_RATE) -> list[float]:
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    n = len(mono)
    if n < 64:
        return [0.0] * bands
    # Up to 65536 samples around the loudest point give a crisp readout.
    win_n = min(n, 65536)
    if n > win_n:
        start = max(0, min(n - win_n, int(np.argmax(np.abs(mono))) - win_n // 4))
        seg = mono[start:start + win_n]
    else:
        seg = mono
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
    edges = np.geomspace(40.0, min(18000.0, sample_rate * 0.48), bands + 1)
    vals: list[float] = []
    for i in range(bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        energy = float(np.sqrt(np.mean(mag[mask] ** 2))) if np.any(mask) else float(mag[int(np.argmin(np.abs(freqs - (edges[i] + edges[i + 1]) * 0.5)))])
        vals.append(math.log1p(energy * 0.08))
    top = max(vals) or 1.0
    return [round(min(1.0, v / top), 3) for v in vals]


def _read(wav: bytes | Path) -> tuple[np.ndarray, int]:
    try:
        return sfx_master.read_wav(wav)
    except (ValueError, struct.error) as exc:
        raise Problem(422, tr("仅支持有效的标准 WAV 音频文件"), code="SFX_BAD_WAV") from exc



def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        return
    fd, name = tempfile.mkstemp(dir=path.parent)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            os.link(staging, path)
        except FileExistsError:
            pass
    finally:
        staging.unlink(missing_ok=True)


def _safe_json_loads(raw: Any, fallback: Any) -> Any:
    if not raw or not isinstance(raw, str):
        return fallback
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return fallback


def _legacy_layers(layers: Any, waveforms: dict[str, Any]) -> list[dict[str, Any]]:
    """Records from the removed four-layer engine stored a dict of gains and delays."""
    if isinstance(layers, list):
        return layers
    out = []
    for role, cfg in (layers or {}).items():
        if isinstance(cfg, dict):
            gain = max(1e-4, float(cfg.get("gain", 1.0) or 1e-4))
            out.append({"role": role, "gainDb": round(20 * math.log10(gain), 2), "offsetMs": float(cfg.get("delayMs", 0.0)),
                        "enabled": bool(cfg.get("enabled", True)), "waveform": waveforms.get(role, [])})
    return out


def _as_entry(row) -> dict[str, Any]:
    item = dict(row)
    render = _safe_json_loads(item.pop("render_json", "{}"), {})
    item["engine"] = ENGINE_OF_SOURCE.get(item["source"], "unknown")
    item["soundClass"] = render.get("soundClass", "")
    item["material"] = render.get("material", "")
    item["weight"] = render.get("weight", "")
    item["gate"] = render.get("gate")
    item["mastering"] = render.get("mastering")
    item["selection"] = render.get("selection")
    item["warnings"] = render.get("warnings", [])
    item["waveform"] = _safe_json_loads(item.pop("waveform_json", "[]"), [])
    item["spectrum"] = _safe_json_loads(item.pop("spectrum_json", "[]"), [])
    item["layers"] = _legacy_layers(_safe_json_loads(item.pop("layers_json", "[]"), []), render.get("layerWaveforms") or {})
    params = _safe_json_loads(item.pop("controls_json", "{}"), {})
    item["params"] = sfx_layering.clamp_params(params if "weight" in params else None)
    item["tags"] = _safe_json_loads(item.pop("tags_json", "[]"), [])
    item["durationSec"] = item.pop("duration_sec")
    item["sampleRate"] = item.pop("sample_rate")
    item["createdAt"] = item.pop("created_at")
    item.pop("preset_id", None)
    item["loop"] = bool(item.pop("loop_flag", 0))
    item["seed"] = int(item.get("seed") or 0)
    item["url"] = f"/__studio/api/production/sfx/file/{item['id']}"
    item["fileRoute"] = f"/production/sfx/file/{item['id']}"
    return item


# ---------------------------------------------------------------------------
# Library CRUD
# ---------------------------------------------------------------------------

def list_audio(store: Store, *, project: str | None = None) -> list[dict[str, Any]]:
    from . import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute("SELECT * FROM sfx_audio ORDER BY created_at DESC LIMIT 200").fetchall()
    return projects.filter_items(store, "audio", [_as_entry(r) for r in rows], project=project)


def get_audio(store: Store, audio_id: str) -> dict[str, Any]:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        row = db.execute("SELECT * FROM sfx_audio WHERE id = ?", (audio_id,)).fetchone()
    if row is None:
        raise Problem(404, tr("找不到指定的音效文件"))
    return _as_entry(row)


def audio_path(store: Store, audio_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12,32}", audio_id):
        raise Problem(404, tr("音效标识无效"))
    path = audio_dir(store) / f"{audio_id}.wav"
    if not path.is_file():
        raise Problem(404, tr("音效文件不存在"))
    return path


def get_audio_file(store: Store, audio_id: str) -> Path:
    """Alias of audio_path for route compatibility."""
    return audio_path(store, audio_id)


def delete_audio(store: Store, audio_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{12,32}", audio_id):
        raise Problem(404, tr("音效标识无效"))
    with closing(store.connect()) as db:
        _ensure_schema(db)
        if db.execute("SELECT id FROM sfx_audio WHERE id = ?", (audio_id,)).fetchone() is None:
            raise Problem(404, tr("找不到指定的音效文件"))
        db.execute("DELETE FROM sfx_audio WHERE id = ?", (audio_id,))
        db.commit()
    (audio_dir(store) / f"{audio_id}.wav").unlink(missing_ok=True)
    from . import projects
    projects.remove_item(store, "audio", audio_id)
    return {"ok": True, "id": audio_id}


def rename_audio(store: Store, audio_id: str, name: str) -> dict[str, Any]:
    clean = (name or "").strip()[:64]
    if not clean:
        raise Problem(422, tr("名称不能为空"))
    get_audio(store, audio_id)
    with closing(store.connect()) as db:
        _ensure_schema(db)
        db.execute("UPDATE sfx_audio SET name = ? WHERE id = ?", (clean, audio_id))
        db.commit()
    return get_audio(store, audio_id)


def _persist(store: Store, *, audio: np.ndarray, sr: int, name: str, prompt: str, category: str, sound_class: str,
             seed: int, layers: list[dict[str, Any]], params: dict[str, Any], loop: bool, tags: list[str], source: str,
             render: dict[str, Any], wav_bytes: bytes | None = None) -> dict[str, Any]:
    wav = wav_bytes if wav_bytes is not None else sfx_master.encode_wav(audio, sr, 24)
    # Equal samples from different requests stay separate records; re-renders of one request deduplicate.
    digest = hashlib.sha256(wav)
    digest.update(json.dumps([source, prompt, sound_class, name], ensure_ascii=False).encode("utf-8"))
    audio_id = digest.hexdigest()[:16]
    _write_once(audio_dir(store) / f"{audio_id}.wav", wav)
    with closing(store.connect()) as db:
        _ensure_schema(db)
        was_new = db.execute("SELECT 1 FROM sfx_audio WHERE id = ?", (audio_id,)).fetchone() is None
        db.execute(
            """
            INSERT OR REPLACE INTO sfx_audio
            (id, name, prompt, category, archetype, duration_sec, sample_rate, size,
             waveform_json, source, created_at, spectrum_json, preset_id, seed,
             layers_json, controls_json, loop_flag, tags_json, render_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?)
            """,
            (audio_id, name[:64], prompt, category, sound_class, round(audio.shape[0] / sr, 4), sr, len(wav),
             json.dumps(_compute_waveform(audio, 96)), source, time.time(), json.dumps(_compute_spectrum(audio, 32, sr)),
             int(seed), json.dumps(layers, ensure_ascii=False), json.dumps(params), 1 if loop else 0,
             json.dumps(tags, ensure_ascii=False), json.dumps(render, ensure_ascii=False)),
        )
        db.commit()
    if was_new:
        from . import projects
        projects.record_item(store, "audio", audio_id)
    return get_audio(store, audio_id)


# ---------------------------------------------------------------------------
# Generation by sound class
# ---------------------------------------------------------------------------

def _gate_summary(gate: dict[str, Any]) -> dict[str, Any]:
    keep = ("lufsMMax", "lufsI", "truePeakDb", "tailDb", "crestDb", "plrDb", "leadSilenceMs", "monoLossDb", "events",
            "eventLengthSec", "durationSec", "centroidHz", "energyAbove12kPct")
    return {"pass": gate["pass"], "failures": gate["failures"], "measures": {k: gate["measures"].get(k) for k in keep}}


def _check_class(sound_class: str, material: str | None, weight: str | None) -> tuple[str, str, str]:
    try:
        return sfx_classes.normalize(sound_class, material, weight)
    except KeyError as exc:
        raise Problem(422, tr("未知的声音类别：{name}", name=str(sound_class)[:32]), code="SFX_UNKNOWN_CLASS") from exc


def render_class(sound_class: str, *, material: str = "", weight: str = "medium", params: dict[str, Any] | None = None,
                 layers: dict[str, Any] | None = None, seed: int = 0, variation: int = 0, duration_sec: float | None = None,
                 description: str = "", judge=None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Best candidate for one take, or (None, info) when no source can render the class."""
    sources = enabled_sources()
    if not sources:
        return None, {"reason": "no_source", "skipped": {}}
    cands, skipped = sfx_sources.candidates(sound_class, sources=sources, material=material, weight=weight, params=params,
                                            layers=layers, seed=seed, variation=variation, duration_sec=duration_sec)
    best, sel = sfx_sources.select(cands, sound_class, description, judge, material=material)
    info = {"selection": sel, "skipped": skipped, "candidates": [
        {"source": c["source"], "recipe": c.get("recipe", ""), "gate": c["gate"]["pass"],
         "failures": [f["code"] for f in c["gate"]["failures"]], "judge": c.get("judge")} for c in cands]}
    if best is None:
        info["reason"] = "no_sources" if skipped else "no_source"
    return best, info


def synthesize(store: Store, *, sound_class: str, material: str | None = None, weight: str | None = None,
               params: dict[str, Any] | None = None, layers: dict[str, Any] | None = None, seed: int | None = None,
               variations: int = 1, name: str | None = None, duration_sec: float | None = None,
               description: str = "", category: str | None = None) -> dict[str, Any]:
    """Render 1-4 takes (a round-robin set) of a sound class and archive the chosen candidate of each."""
    cid, mat, wt = _check_class(sound_class, material, weight)
    loop = sfx_classes.is_loop(cid)
    if duration_sec is not None:
        if not math.isfinite(float(duration_sec)):
            raise Problem(422, tr("音效时长须在 {MIN_DURATION_SEC} 至 {MAX_DURATION_SEC} 秒之间", MIN_DURATION_SEC=MIN_DURATION_SEC, MAX_DURATION_SEC=MAX_DURATION_SEC))
        duration_sec = max(MIN_DURATION_SEC, min(MAX_DURATION_SEC, float(duration_sec)))
    count = max(1, min(4, int(variations or 1)))
    base_seed = int(seed) & 0x7FFFFFFF if seed is not None else int.from_bytes(
        hashlib.sha256(f"{cid}|{mat}|{wt}|{time.time_ns()}".encode()).digest()[:4], "big") & 0x7FFFFFFF
    from . import sfx_judge

    judge = sfx_judge.available(store)
    want = description or f"{cid} {mat} {wt}".strip()
    p = sfx_layering.clamp_params(params)
    base_name = (name or "").strip() or sfx_classes.label(cid)
    results = []
    for i in range(count):
        best, info = render_class(cid, material=mat, weight=wt, params=p, layers=layers, seed=base_seed, variation=i,
                                  duration_sec=duration_sec, description=want, judge=judge)
        if best is None:
            raise Problem(503, tr("现在没有能生成「{name}」的音源。音效库将由服务器下发，现在可以导入 WAV 文件。", name=sfx_classes.label(cid)),
                          code="SFX_NO_SOURCE")
        rec = _persist(
            store, audio=best["audio"], sr=SAMPLE_RATE, name=base_name if count == 1 else f"{base_name} #{i + 1}",
            prompt=description, category=category if category in CATEGORIES else ("ambient" if loop else "sfx"),
            sound_class=cid, seed=base_seed + i, layers=best["layers"], params=p, loop=loop, tags=[cid, mat, wt],
            source=f"sfx_{best['source']}",
            render={"soundClass": cid, "material": mat, "weight": wt, "recipe": best.get("recipe", ""),
                    "gate": _gate_summary(best["gate"]), "selection": info, "warnings": best["warnings"],
                    "variation": i},
        )
        results.append(rec)
    return {"ok": True, "engine": results[0]["engine"], "audio": results[0], "variations": results,
            "roundRobin": sfx_master.round_robin_names(f"{cid}_{mat}" if mat else cid, len(results))}


def synthesize_from_text(store: Store, *, prompt: str, **kwargs: Any) -> dict[str, Any]:
    """A description picks the class, material and weight; unknown text is a user error, not a fallback."""
    hit = sfx_classes.classify(prompt)
    if hit is None:
        raise Problem(422, tr("没有从描述里认出声音类别，请写明是什么声音（如脚步、挥砍、爆炸、点击）。"), code="SFX_UNKNOWN_TEXT")
    return synthesize(store, sound_class=hit["soundClass"], material=kwargs.pop("material", None) or hit["material"],
                      weight=kwargs.pop("weight", None) or hit["weight"], description=prompt.strip(), **kwargs)


def generate_sfx(store: Store, *, prompt: str, name: str | None = None, category: AudioCategory = "sfx",
                 duration_sec: float = 2.0) -> dict[str, Any]:
    """Single clip from a description (/audio/generate, MCP and the studio agent)."""
    clean = (prompt or "").strip()
    if not clean:
        raise Problem(422, tr("请提供音效描述提示词"))
    if category not in CATEGORIES:
        raise Problem(422, tr("无效的音效分类"))
    seed = int.from_bytes(hashlib.sha256(f"{clean}|{category}".encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
    return synthesize_from_text(store, prompt=clean, name=name or clean[:64], seed=seed, category=category,
                                duration_sec=duration_sec if category == "ambient" else None)["audio"]


# ---------------------------------------------------------------------------
# Import, mastering and export of existing audio
# ---------------------------------------------------------------------------

def import_sfx(store: Store, *, wav_base64: str, name: str = "", category: AudioCategory = "sfx") -> dict[str, Any]:
    if category not in CATEGORIES:
        raise Problem(422, tr("无效的音效分类"))
    payload = wav_base64.partition(",")[2] if wav_base64.startswith("data:") else wav_base64
    try:
        raw = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise Problem(422, tr("音效 base64 编码无效")) from exc
    if not raw or len(raw) > MAX_AUDIO_BYTES:
        raise Problem(422, tr("音效文件为空或超过 24 MiB"))
    x, sr = _read(raw)
    if x.shape[0] == 0:
        raise Problem(422, tr("仅支持有效的标准 WAV 音频文件"), code="SFX_BAD_WAV")
    return _persist(store, audio=x, sr=sr, name=name or tr("导入音效"), prompt="", category=category, sound_class="",
                    seed=0, layers=[], params={}, loop=False, tags=["imported"], source="imported", render={}, wav_bytes=raw)


def import_audio(store: Store, *, wav_base64: str, name: str = "", category: AudioCategory = "sfx") -> dict[str, Any]:
    """Alias of import_sfx."""
    return import_sfx(store, wav_base64=wav_base64, name=name, category=category)


def master_audio(store: Store, audio_id: str, sound_class: str | None = None) -> dict[str, Any]:
    """Explicit 母带处理 for any library sound: master to the class target, gate, archive as a new record."""
    entry = get_audio(store, audio_id)
    cid = sound_class or entry.get("soundClass") or ""
    if not cid:
        guess = sfx_classes.classify(entry["name"])
        cid = guess["soundClass"] if guess else sfx_classes.DEFAULT_CLASS
    cid, _, _ = _check_class(cid, None, None)
    x, sr = _read(audio_path(store, audio_id))
    y, report = sfx_master.master(x, sr, cid)
    gate = sfx_quality.check(y, SAMPLE_RATE, cid, measured=report["after"], loop_report=report.get("loop"))

    def brief(m: dict[str, Any]) -> dict[str, Any]:
        return {k: m.get(k) for k in ("lufsI", "lufsMMax", "truePeakDb", "tailDb", "leadSilenceMs", "monoLossDb", "durationSec")}

    mastering = {"before": brief(report["before"]), "after": brief(report["after"]), "gainDb": report["gainDb"],
                 "limiterDb": report["limiterDb"], "steps": report["steps"], "loop": report.get("loop")}
    rec = _persist(store, audio=y, sr=SAMPLE_RATE, name=tr("{name} · 母带", name=entry["name"])[:64], prompt=entry["prompt"],
                   category=entry["category"], sound_class=cid, seed=entry["seed"], layers=[], params={},
                   loop=sfx_classes.is_loop(cid), tags=[cid, "mastered"], source="mastered",
                   render={"soundClass": cid, "gate": _gate_summary(gate), "mastering": mastering, "masteredFrom": audio_id})
    return {"ok": True, "audio": rec, "mastering": mastering, "gate": _gate_summary(gate)}


def export_audio(store: Store, audio_id: str, fmt: str = "wav") -> tuple[bytes, str, str]:
    """(bytes, media type, file extension). OGG uses bundled soundfile/libsndfile (ffmpeg fallback); WAV is stored."""
    path = audio_path(store, audio_id)
    if fmt == "wav":
        return path.read_bytes(), "audio/wav", "wav"
    if fmt == "ogg":
        x, sr = _read(path)
        data = sfx_master.encode_ogg(x, sr)
        if data is None:
            raise Problem(501, tr("没有可用的 OGG 编码器（缺少 soundfile 或带 libvorbis 的 ffmpeg）"), code="SFX_NO_OGG")
        return data, "audio/ogg", "ogg"
    raise Problem(422, tr("不支持的导出格式"))


def export_set(store: Store, audio_ids: list[str], base_name: str, fmt: str = "wav") -> bytes:
    """A variation set as a zip with round-robin names (stem_01, stem_02, ...)."""
    from . import commercial, licence_mark

    if not audio_ids or len(audio_ids) > 16:
        raise Problem(422, tr("请选择 1 至 16 个音效"))
    lic = commercial.licence_info(store)
    fields = licence_mark.manifest_fields(lic["licence"], lic["licenceUntil"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps({"schemaVersion": 1, "target": "sfx", **fields}, indent=2))
        for name, aid in zip(sfx_master.round_robin_names(base_name, len(audio_ids)), audio_ids):
            data, _, ext = export_audio(store, aid, fmt)
            zf.writestr(f"{name}.{ext}", data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Auto-foley: when a sound of which class is needed, then fill what the sources can
# ---------------------------------------------------------------------------

_SURFACES = ("water", "grass", "metal", "stone", "wood", "snow", "dirt", "carpet")


def _actor_cues(actor: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    a_id = str(actor.get("id") or "")
    a_name = str(actor.get("name") or tr("角色"))
    clip_name = str(actor.get("clipName") or "")
    start_f = max(0, int(actor.get("startFrame") or 0))
    dur_f = max(1, int(actor.get("durationFrames") or 60))
    text = f"{clip_name} {a_name} {actor.get('surface', '')}".casefold()
    contacts = actor.get("contactFrames")
    explicit = isinstance(contacts, list)
    if contacts is not None and (not explicit or any(type(frame) is not int for frame in contacts)):
        raise Problem(422, tr("contactFrames 应为场景绝对帧号的整数列表。"))
    link = {"linkedTargetId": a_id, "linkedTargetName": a_name}
    if explicit or any(k in text for k in ("walk", "run", "jog", "sprint", "stride", "步", "走", "跑", "巡逻")):
        is_run = any(k in text for k in ("run", "sprint", "跑", "冲刺"))
        surface = str(actor.get("surface") or "").casefold()
        if surface not in _SURFACES:
            guess = sfx_classes.classify("step " + text) or {}
            surface = guess.get("material") or "stone"
        heavy = any(k in text for k in ("mech", "robot", "机甲", "机器", "knight", "armor", "骑士", "giant", "巨"))
        if explicit:
            steps = sorted({f for f in contacts if start_f <= f < start_f + dur_f})
        else:
            speed = max(0.1, min(5.0, float(actor.get("speed", 1))))
            interval = max(1.0, fps * (0.36 if is_run else 0.52) / speed)
            offset = min(round(fps * 0.13 / speed), dur_f - 1)
            # Round absolute timestamps independently so cadence never accumulates frame error.
            steps = []
            for i in range(MAX_FOLEY_EVENTS + 1):
                rel = offset + round(i * interval)
                if rel >= dur_f:
                    break
                steps.append(start_f + rel)
        return [{"soundClass": "footstep", "material": surface, "weight": "heavy" if heavy else "medium",
                 "startFrame": f, "volume": round((0.66, 0.61, 0.64, 0.62)[i % 4], 3), "take": i % 4,
                 "name": tr("{actor}·脚步 #{n}", actor=a_name, n=i + 1), **link,
                 "reason": tr("脚部接触标记") if explicit else tr("根据「{clip}」速度估算落脚点", clip=clip_name or tr("移动")),
                 "timing": "contact" if explicit else "estimated"} for i, f in enumerate(steps)]
    hit = sfx_classes.classify(text)
    if hit is None or hit["soundClass"] in ("footstep", "ambience", "ui_click", "pickup"):
        return []
    # Where in the action the sound lands: the force peak of a swing, a landing, a muzzle frame.
    at = {"swing": 0.28, "impact": 0.3, "shot": 0.18, "cast": 0.14, "land": 0.62, "roll": 0.05, "charge": 0.05}
    return [{**hit, "startFrame": start_f + int(round(dur_f * at.get(hit["soundClass"], 0.25))), "volume": 0.88,
             "name": tr("{actor}·{label}", actor=a_name, label=sfx_classes.label(hit["soundClass"])), **link,
             "reason": tr("匹配动作「{clip}」的发力时刻", clip=clip_name or sfx_classes.label(hit["soundClass"])),
             "timing": "event", "durationSec": min(3.2, max(1.4, dur_f / fps)) if hit["soundClass"] == "cast" else None}]


def plan_auto_foley(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """The plan always comes back: every cue says when, which class and why; `filled` cues carry a sound."""
    actors = payload.get("actors") or []
    vfx_items = payload.get("vfxItems") or payload.get("items") or []
    fps = max(12.0, min(120.0, float(payload.get("fps") or 30)))
    cues: list[dict[str, Any]] = []
    notes: list[str] = []
    for actor in actors:
        if isinstance(actor, dict) and actor.get("visible") is not False:
            cues += _actor_cues(actor, fps)
            if len(cues) > MAX_FOLEY_EVENTS:
                raise Problem(422, tr("当前拟音超过 {max_events} 个事件，请按时间段分别生成。", max_events=MAX_FOLEY_EVENTS))
    for vfx in vfx_items:
        if not isinstance(vfx, dict):
            continue
        v_name = str(vfx.get("name") or tr("特效"))
        hit = sfx_classes.classify(f"{v_name} {vfx.get('kind', '')}")
        if hit is None:
            notes.append(tr("「{v_name}」认不出声音类别，已跳过。", v_name=v_name[:32]))
            continue
        start_f = max(0, int(vfx.get("startFrame") or 0))
        cues.append({**hit, "startFrame": start_f, "volume": 0.92, "name": tr("特效·{name}", name=v_name[:22]),
                     "linkedTargetId": str(vfx.get("id") or ""), "linkedTargetName": v_name, "timing": "event",
                     "reason": tr("与特效「{v_name}」起始帧 F{start_f} 同步", v_name=v_name, start_f=start_f),
                     "durationSec": min(3.6, max(0.75, max(12, int(vfx.get("durationFrames") or 45)) / fps))})
    if not cues and not actors and not vfx_items:
        cues.append({"soundClass": "ambience", "material": "dungeon", "weight": "medium", "startFrame": 0, "volume": 0.55,
                     "name": tr("场景基础氛围底噪"), "linkedTargetId": "", "linkedTargetName": tr("全局场景"),
                     "reason": tr("当前场景未检测到特定动作或特效，自动铺设氛围底噪"), "timing": "event", "durationSec": 12.0})
    if len(cues) > MAX_FOLEY_EVENTS:
        raise Problem(422, tr("当前拟音超过 {max_events} 个事件，请按时间段分别生成。", max_events=MAX_FOLEY_EVENTS))
    cues.sort(key=lambda c: c["startFrame"])
    sources = enabled_sources()
    style = str(payload.get("style") or "")
    takes: dict[tuple, Any] = {}
    clips: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues):
        cue["id"] = f"cue_{idx + 1}"
        cue.setdefault("durationSec", None)
        key = (cue["soundClass"], cue.get("material", ""), cue.get("weight", ""), cue.get("take", cue["name"]), cue.get("durationSec"))
        if not sources:
            cue.update(filled=False, unfilledReason="no_source")
            continue
        if key not in takes:
            seed = int.from_bytes(hashlib.sha256(f"{key}|{style}".encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
            try:
                res = synthesize(store, sound_class=cue["soundClass"], material=cue.get("material"), weight=cue.get("weight"),
                                 seed=seed, duration_sec=cue.get("durationSec"),
                                 name=cue["name"] if cue.get("take") is None else f"{sfx_classes.label(cue['soundClass'])} · {cue['take'] + 1}")
                rec = res["audio"]
                takes[key] = rec if (rec.get("gate") or {}).get("pass") else ("gate_failed", rec)
            except Problem as exc:
                takes[key] = ("no_source" if exc.code == "SFX_NO_SOURCE" else "error", None)
        got = takes[key]
        if isinstance(got, tuple):
            cue.update(filled=False, unfilledReason=got[0])
            if got[1] is not None:
                cue["candidateId"] = got[1]["id"]
            continue
        cue.update(filled=True, assetId=got["id"])
        clips.append({"id": f"foley_{idx + 1}_{got['id'][:8]}", "assetId": got["id"], "name": cue["name"], "url": got["url"],
                      "startFrame": int(cue["startFrame"]), "durationSec": got["durationSec"], "volume": float(cue["volume"]),
                      "muted": False, "linkedTargetId": cue["linkedTargetId"], "linkedTargetName": cue["linkedTargetName"],
                      "reason": cue["reason"], "timing": cue.get("timing", "event"), "engine": got["engine"],
                      "soundClass": cue["soundClass"], "warnings": got["warnings"], "waveform": got["waveform"]})
    unfilled = sum(not c["filled"] for c in cues)
    summary = tr("已安排 {n} 个拟音点", n=len(cues))
    estimated = sum(c.get("timing") == "estimated" for c in cues)
    if estimated:
        summary += tr("，其中 {n} 步按动作速度估算", n=estimated)
    if unfilled:
        summary += tr("，{n} 个还没有声音，已在音效轨标出空位", n=unfilled)
    if notes:
        summary += tr("，跳过 {n} 个未识别的特效", n=len(notes))
    return {"ok": True, "summary": summary, "warnings": notes, "clips": clips, "cues": cues,
            "sources": list(sources)}
