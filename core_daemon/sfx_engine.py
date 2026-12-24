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

from . import planner, scenes, sfx_classes, sfx_layering, sfx_master, sfx_quality, sfx_sources, turn_work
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
}


def enabled_sources() -> tuple[str, ...]:
    """Sources this installation may use (ASSET_STUDIO_SFX_SOURCES, default all, empty for none) that can render now."""
    raw = os.environ.get(SOURCES_ENV)
    wanted = tuple(s.strip() for s in raw.split(",") if s.strip()) if raw is not None else sfx_sources.SOURCES
    if unknown := [s for s in wanted if s not in sfx_sources.SOURCES]:
        raise Problem(503, tr("环境变量 {env} 里有不认识的音源：{names}。可用：{allowed}。", env=SOURCES_ENV, names=", ".join(unknown),
                              allowed=", ".join(sfx_sources.SOURCES)), code="SFX_SOURCES_CONFIG")
    return tuple(s for s in sfx_sources.available_sources() if s in wanted)


def get_sfx_engine_status(store: Store | None = None) -> dict[str, Any]:
    from . import sfx_judge

    return {"sources": list(enabled_sources()), "library": sfx_layering.status(), "judge": sfx_judge.status(store),
            "classes": len(sfx_classes.SOUND_CLASSES), "sampleRate": SAMPLE_RATE, "bitDepth": 24,
            "oggEncoder": sfx_master.ogg_encoder_available()}


def list_sound_classes() -> dict[str, Any]:
    """The classes, each with the materials that no enabled source can make at any weight (`unavailableMaterials`)."""
    sources = enabled_sources()
    classes = sfx_classes.list_classes()
    for row in classes:
        row["unavailableMaterials"] = [
            mat for mat in row["materials"]
            if not any(sfx_sources.can_render(s, row["id"], mat, wt) for s in sources for wt in sfx_classes.WEIGHTS)
        ]
    return {"classes": classes, "sources": list(sources), "library": sfx_layering.status()}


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
            layers_json TEXT NOT NULL DEFAULT '[]',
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
        ("layers_json", "TEXT NOT NULL DEFAULT '[]'"),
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
            # Content-addressed WAV already written by a concurrent render.
            pass
    finally:
        staging.unlink(missing_ok=True)


def _parse_json(raw: Any, default: Any) -> Any:
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str):
        raise ValueError(f"expected JSON string in sfx_audio column, got {type(raw).__name__}")
    return json.loads(raw)


def _as_entry(row) -> dict[str, Any]:
    item = dict(row)
    render = _parse_json(item.pop("render_json", "{}"), {})
    if item["source"] not in ENGINE_OF_SOURCE:
        raise ValueError(f"unknown sfx_audio source {item['source']!r}")
    item["engine"] = ENGINE_OF_SOURCE[item["source"]]
    item["soundClass"] = render.get("soundClass", "")
    item["material"] = render.get("material", "")
    item["weight"] = render.get("weight", "")
    item["gate"] = render.get("gate")
    item["mastering"] = render.get("mastering")
    item["selection"] = render.get("selection")
    item["waveform"] = _parse_json(item.pop("waveform_json", "[]"), [])
    item["spectrum"] = _parse_json(item.pop("spectrum_json", "[]"), [])
    layers = _parse_json(item.pop("layers_json", "[]"), [])
    if not isinstance(layers, list):
        raise ValueError("sfx_audio layers_json must be a JSON array")
    item["layers"] = layers
    params = _parse_json(item.pop("controls_json", "{}"), {})
    item["params"] = sfx_layering.clamp_params(params if "weight" in params else None)
    item["tags"] = _parse_json(item.pop("tags_json", "[]"), [])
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

def read_library(store: Store, *, project: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The newest 200 records, and the ones among them this version cannot read: `[{"id", "name", "detail"}]`.

    Callers show the second list. Such a record can still be deleted by its id.
    """
    from . import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute("SELECT * FROM sfx_audio ORDER BY created_at DESC LIMIT 200").fetchall()
    entries: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    for row in rows:
        try:
            entries.append(_as_entry(row))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            unreadable.append({"id": row["id"], "name": row["name"], "detail": str(exc)})
    return (projects.filter_items(store, "audio", entries, project=project),
            projects.filter_items(store, "audio", unreadable, project=project))


def list_audio(store: Store, *, project: str | None = None) -> list[dict[str, Any]]:
    return read_library(store, project=project)[0]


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
    else:
        turn_work.note(store, "audio", audio_id)  # the same sound again is still what the turn made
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
    except sfx_classes.InvalidSoundSpecError as exc:
        raise Problem(422, str(exc), code=exc.code) from exc


def usable_sources(source: str | None = None) -> tuple[str, ...]:
    """What may make the sound of a request: the source it names and no other, or every enabled one."""
    try:
        named = sfx_sources.normalize_source_choice(source)
    except ValueError as exc:
        raise Problem(422, str(exc), code="SFX_UNKNOWN_SOURCE") from exc
    enabled = enabled_sources()
    if named is None:
        if not enabled:
            raise Problem(503, tr("现在没有可用的音源，可以导入 WAV 文件。"), code="SFX_NO_SOURCE")
        return enabled
    if named not in enabled:
        reason = tr("它被环境变量 {env} 关掉了", env=SOURCES_ENV) if named in sfx_sources.available_sources() \
            else tr("没有配置音效素材库（{env}）", env=sfx_layering.LIBRARY_ENV)
        raise Problem(503, tr("用不了指定的音源「{source}」：{reason}。", source=source, reason=reason), code="SFX_NO_SOURCE")
    return (named,)


def ready(store: Store, source: str | None = None) -> None:
    """An error when no source may make a sound here, or when the judge that is switched on cannot listen to it. Asked
    before a model is paid to plan the sound."""
    from . import sfx_judge

    usable_sources(source)
    sfx_judge.available(store)


def no_source(sound_class: str, why: dict[str, str]) -> Problem:
    """`why`: what keeps each source that may be used from making the sound."""
    return Problem(503, tr("现在没有能生成「{name}」的音源（{detail}）。", name=sfx_classes.label(sound_class),
                           detail="; ".join(f"{k}: {v}" for k, v in why.items())), code="SFX_NO_SOURCE")


def check_sources(source: str | None, sound_class: str, material: str, weight: str, *,
                  layers: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> None:
    """`SFX_NO_SOURCE` unless a source this request may use can make the sound. Nothing is rendered."""
    distance = sfx_layering.clamp_params(params)["distance"]
    why = {s: sfx_sources.obstacle(s, sound_class, material, weight, layers=layers, distance=distance) for s in usable_sources(source)}
    if all(why.values()):
        raise no_source(sound_class, why)


def render_class(sound_class: str, *, material: str = "", weight: str = "", params: dict[str, Any] | None = None,
                 layers: dict[str, Any] | None = None, seed: int = 0, variation: int = 0, duration_sec: float | None = None,
                 description: str = "", judge=None, judge_single: bool = True,
                 source: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The best candidate for one take and how it was chosen, or `SFX_NO_SOURCE`."""
    sources = usable_sources(source)
    try:
        sfx_layering.clamp_params(params)
    except ValueError as exc:
        raise Problem(422, str(exc), code="SFX_INVALID_PARAMS") from exc
    cands, skipped = sfx_sources.candidates(sound_class, sources=sources, material=material, weight=weight, params=params,
                                            layers=layers, seed=seed, variation=variation, duration_sec=duration_sec)
    if not cands:
        raise no_source(sound_class, skipped)
    best, sel = sfx_sources.select(cands, sound_class, description, judge if judge_single or len(cands) > 1 else None,
                                   named=bool(source))
    return best, {"selection": sel, "skipped": skipped, "candidates": [
        {"source": c["source"], "recipe": c.get("recipe", ""), "gate": c["gate"]["pass"],
         "failures": [f["code"] for f in c["gate"]["failures"]], "judge": c.get("judge")} for c in cands]}


def synthesize(store: Store, *, sound_class: str, material: str | None = None, weight: str | None = None,
               params: dict[str, Any] | None = None, layers: dict[str, Any] | None = None, seed: int | None = None,
               variations: int = 1, name: str | None = None, duration_sec: float | None = None,
               description: str = "", category: str | None = None, source: str | None = None,
               judge_single: bool = True) -> dict[str, Any]:
    """Render 1-4 takes (a round-robin set) of a sound class and archive the chosen candidate of each. `judge_single`
    False: the caller lets the judge hear the takes itself, so here it only chooses between sources."""
    cid, mat, wt = _check_class(sound_class, material, weight)
    loop = sfx_classes.is_loop(cid)
    if category is not None and str(category).strip() != "":
        if category not in CATEGORIES:
            raise Problem(422, tr("无效的音效分类"))
        resolved_category = category
    else:
        resolved_category = "ambient" if loop else "sfx"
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
    try:
        p = sfx_layering.clamp_params(params)
    except ValueError as exc:
        raise Problem(422, str(exc), code="SFX_INVALID_PARAMS") from exc
    base_name = (name or "").strip() or sfx_classes.label(cid)
    results = []
    for i in range(count):
        best, info = render_class(cid, material=mat, weight=wt, params=p, layers=layers, seed=base_seed, variation=i,
                                  duration_sec=duration_sec, description=want, judge=judge, judge_single=judge_single,
                                  source=source)
        rec = _persist(
            store, audio=best["audio"], sr=SAMPLE_RATE, name=base_name if count == 1 else f"{base_name} #{i + 1}",
            prompt=description, category=resolved_category,
            sound_class=cid, seed=base_seed + i, layers=best["layers"], params=p, loop=loop, tags=[cid, mat, wt],
            source=f"sfx_{best['source']}",
            render={"soundClass": cid, "material": mat, "weight": wt, "recipe": best.get("recipe", ""),
                    "gate": _gate_summary(best["gate"]), "selection": info,
                    "variation": i},
        )
        results.append(rec)
    return {"ok": True, "engine": results[0]["engine"], "audio": results[0], "variations": results,
            "roundRobin": sfx_master.round_robin_names(f"{cid}_{mat}" if mat else cid, len(results))}


def generate_sfx(store: Store, *, prompt: str = "", name: str | None = None, category: AudioCategory = "sfx",
                 duration_sec: float | None = 2.0, sound_class: str | None = None, material: str | None = None,
                 weight: str | None = None, source: str | None = None) -> dict[str, Any]:
    """Single clip from explicit soundClass/material/weight, or planned via planner.plan_sound when free text only."""
    if category not in CATEGORIES:
        raise Problem(422, tr("无效的音效分类"))
    clean = (prompt or "").strip()
    raw_class = str(sound_class or "").strip()
    if raw_class:
        cid, mat, wt = _check_class(raw_class, material, weight)
    else:
        if not clean:
            raise Problem(422, tr("请提供声音类别或音效描述提示词"))
        ready(store, source)
        planned = planner.plan_sound(clean, store=store)
        cid, mat, wt = _check_class(
            planned["soundClass"],
            material if material is not None else planned["material"],
            weight if weight is not None else planned["weight"],
        )
    seed_basis = clean or f"{cid}|{mat}|{wt}"
    seed = int.from_bytes(hashlib.sha256(f"{seed_basis}|{category}".encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
    use_dur = duration_sec if (category == "ambient" or sfx_classes.is_loop(cid)) else None
    return synthesize(
        store,
        sound_class=cid,
        material=mat,
        weight=wt,
        name=name or (clean[:64] if clean else sfx_classes.label(cid)),
        seed=seed,
        category=category,
        duration_sec=use_dur,
        description=clean,
        source=source,
    )["audio"]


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
    """Explicit 母带处理 for any library sound: master to the explicit class target, gate, archive as a new record."""
    entry = get_audio(store, audio_id)
    raw_cid = str(sound_class if sound_class is not None else entry.get("soundClass") or "").strip()
    try:
        cid = sfx_classes.validate_class(raw_cid)
    except sfx_classes.InvalidSoundSpecError as exc:
        raise Problem(422, str(exc), code=exc.code) from exc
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
    from . import commercial
    from .presets import licence_mark

    if not audio_ids or len(audio_ids) > 16:
        raise Problem(422, tr("请选择 1 至 16 个音效"))
    fields = licence_mark.manifest_fields(commercial.OWN_WORK["licence"], commercial.OWN_WORK["licenceUntil"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps({"schemaVersion": 1, "target": "sfx", **fields}, indent=2))
        for name, aid in zip(sfx_master.round_robin_names(base_name, len(audio_ids)), audio_ids):
            data, _, ext = export_audio(store, aid, fmt)
            zf.writestr(f"{name}.{ext}", data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Auto-foley: explicit contact frames and explicit sound specs only
# ---------------------------------------------------------------------------

def _marker_offset(row: dict[str, Any], marker: Any, fps: float) -> int:
    """Scene frames from the start of an effect to one of the moments its design names."""
    from .vfx import api as vfx_api, item as vfx_item

    if row.get("vfx") is None or not isinstance(marker, str):
        raise Problem(422, tr("sound.marker 需要写特效方案里的触发点名称。"), code="SFX_INVALID_SPEC")
    return round(vfx_item.marker_frame(vfx_api.checked(row["vfx"])["design"], marker) * fps / 30)


def _cue_from_sound_spec(
    row: dict[str, Any],
    *,
    target_id: str,
    target_name: str,
    default_volume: float,
    default_name: str,
    reason_fn: Any,
    fps: float,
) -> dict[str, Any] | None:
    spec = row.get("sound")
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise Problem(422, tr("「{name}」的 sound 字段必须是对象。", name=target_name), code="SFX_INVALID_SPEC")
    cid, mat, wt = _check_class(spec.get("soundClass"), spec.get("material"), spec.get("weight"))
    start_f = max(0, int(row.get("startFrame") or 0))
    if spec.get("at") is not None and spec.get("marker") is not None:
        raise Problem(422, tr("声音的 at 和 marker 只能写一个。"), code="SFX_INVALID_SPEC")
    if "at" in spec and spec["at"] is not None:
        raw_at = spec["at"]
        if isinstance(raw_at, bool) or not isinstance(raw_at, int) or raw_at < 0:
            raise Problem(422, tr("sound.at 必须是非负整数帧号。"), code="SFX_INVALID_SPEC")
        cue_frame = start_f + raw_at
    elif spec.get("marker") is not None:
        cue_frame = start_f + _marker_offset(row, spec["marker"], fps)
    else:
        cue_frame = start_f
    dur_sec: float | None = None
    if spec.get("durationSec") is not None:
        raw_d = spec["durationSec"]
        if isinstance(raw_d, bool) or not isinstance(raw_d, (int, float)) or not math.isfinite(float(raw_d)):
            raise Problem(422, tr("sound.durationSec 必须是有效数值。"), code="SFX_INVALID_SPEC")
        dur_sec = float(raw_d)
    elif sfx_classes.is_loop(cid):
        raw_frames = row.get("durationFrames")
        if isinstance(raw_frames, (int, float)) and not isinstance(raw_frames, bool) and float(raw_frames) > 0:
            dur_sec = float(raw_frames) / fps
    vol = default_volume
    if spec.get("volume") is not None:
        raw_v = spec["volume"]
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not (0.0 <= float(raw_v) <= 1.5):
            raise Problem(422, tr("sound.volume 须在 0 至 1.5 之间。"), code="SFX_INVALID_SPEC")
        vol = float(raw_v)
    cue_name = str(spec.get("name") or "").strip()[:64] or default_name
    return {
        "soundClass": cid,
        "material": mat,
        "weight": wt,
        "startFrame": cue_frame,
        "volume": round(vol, 3),
        "name": cue_name,
        "linkedTargetId": target_id,
        "linkedTargetName": target_name,
        "reason": reason_fn(target_name, cue_frame),
        "timing": "event",
        "durationSec": dur_sec,
    }


def _actor_cues(actor: dict[str, Any], fps: float, notes: list[str]) -> list[dict[str, Any]]:
    a_id = str(actor.get("id") or "")
    a_name = str(actor.get("name") or a_id or tr("角色"))
    start_f = max(0, int(actor.get("startFrame") or 0))
    contacts = actor.get("contactFrames")
    if contacts is not None and (not isinstance(contacts, list) or any(type(frame) is not int for frame in contacts)):
        raise Problem(422, tr("contactFrames 应为场景绝对帧号的整数列表。"))
    link = {"linkedTargetId": a_id, "linkedTargetName": a_name}
    cues: list[dict[str, Any]] = []

    if contacts:
        raw_dur = actor.get("durationFrames")
        if raw_dur is None or isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or int(raw_dur) <= 0:
            notes.append(tr("角色「{name}」缺少有效时长（durationFrames），未生成脚步拟音。", name=a_name))
        else:
            dur_f = int(raw_dur)
            steps = sorted({f for f in contacts if start_f <= f < start_f + dur_f})
            if steps:
                surface = str(actor.get("surface") or "").strip()
                foot_weight = str(actor.get("footstepWeight") or "").strip()
                missing: list[str] = []
                valid_surfaces = sfx_classes.SOUND_CLASSES["footstep"]["materials"]
                if surface not in valid_surfaces:
                    missing.append(f"surface ({', '.join(valid_surfaces)})")
                if foot_weight not in sfx_classes.WEIGHTS:
                    missing.append(f"footstepWeight ({', '.join(sfx_classes.WEIGHTS)})")
                if missing:
                    notes.append(
                        tr(
                            "角色「{name}」还没有选脚步的地面和轻重，未生成脚步声。请在角色的「配音」里选择（{fields}）。",
                            name=a_name,
                            fields=" · ".join(missing),
                        )
                    )
                else:
                    for i, f in enumerate(steps):
                        cues.append({
                            "soundClass": "footstep",
                            "material": surface,
                            "weight": foot_weight,
                            "startFrame": f,
                            "volume": round((0.66, 0.61, 0.64, 0.62)[i % 4], 3),
                            "take": i % 4,
                            "name": tr("{actor}·脚步 #{n}", actor=a_name, n=i + 1),
                            **link,
                            "reason": tr("脚部接触标记"),
                            "timing": "contact",
                        })

    explicit_cue = _cue_from_sound_spec(
        actor,
        target_id=a_id,
        target_name=a_name,
        default_volume=0.88,
        default_name=tr("{actor}·音效", actor=a_name),
        reason_fn=lambda n, f: tr("角色「{name}」在 F{frame} 的显式声音配置", name=n, frame=f),
        fps=fps,
    )
    if explicit_cue is not None:
        cues.append(explicit_cue)
    elif contacts is None:
        notes.append(tr("角色「{name}」没有脚部接触帧（contactFrames），也没有选声音，已跳过。可在角色的「配音」里选择声音（sound）。", name=a_name))

    return cues


def plan_auto_foley(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    """Build a cue plan strictly from explicit contact frames and row sound specs; empty scene -> empty plan."""
    scenes.check_scene_fields(payload, extra={"style"})
    actors = payload.get("actors") or []
    vfx_items = payload.get("items") or []
    fps = max(12.0, min(120.0, float(payload.get("fps") or 30)))
    cues: list[dict[str, Any]] = []
    notes: list[str] = []
    for actor in actors:
        if isinstance(actor, dict) and actor.get("visible") is not False:
            cues += _actor_cues(actor, fps, notes)
            if len(cues) > MAX_FOLEY_EVENTS:
                raise Problem(422, tr("当前拟音超过 {max_events} 个事件，请按时间段分别生成。", max_events=MAX_FOLEY_EVENTS))
    for vfx in vfx_items:
        if not isinstance(vfx, dict):
            continue
        v_id = str(vfx.get("id") or "")
        v_name = str(vfx.get("name") or v_id or tr("特效"))
        cue = _cue_from_sound_spec(
            vfx,
            target_id=v_id,
            target_name=v_name,
            default_volume=0.92,
            default_name=tr("特效·{name}", name=v_name[:22]),
            reason_fn=lambda n, f: tr("特效「{name}」在 F{frame} 的显式声音配置", name=n, frame=f),
            fps=fps,
        )
        if cue is None:
            notes.append(tr("特效「{v_name}」还没有选声音，已跳过。请在特效的「配音」里选择（sound）。", v_name=v_name[:32]))
            continue
        cues.append(cue)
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
                if exc.code != "SFX_NO_SOURCE":
                    raise
                takes[key] = ("no_source", None)
        got = takes[key]
        if isinstance(got, tuple):
            cue.update(filled=False, unfilledReason=got[0])
            if got[1] is not None:
                cue["candidateId"] = got[1]["id"]
            continue
        cue.update(filled=True, audioId=got["id"])
        clips.append({"id": f"foley_{idx + 1}_{got['id'][:8]}", "audioId": got["id"], "name": cue["name"], "url": got["url"],
                      "category": got["category"],
                      "startFrame": int(cue["startFrame"]), "durationSec": got["durationSec"], "volume": float(cue["volume"]),
                      "muted": False, "linkedTargetId": cue["linkedTargetId"], "linkedTargetName": cue["linkedTargetName"],
                      "reason": cue["reason"], "timing": cue.get("timing", "event"), "engine": got["engine"],
                      "soundClass": cue["soundClass"], "waveform": got["waveform"]})
    unfilled = sum(not c["filled"] for c in cues)
    summary = tr("已安排 {n} 个拟音点", n=len(cues))
    if unfilled:
        summary += tr("，{n} 个还没有声音，已在音效轨标出空位", n=unfilled)
    if notes:
        summary += tr("，另有 {n} 条提示", n=len(notes))
    return {"ok": True, "summary": summary, "warnings": notes, "notes": notes, "clips": clips, "cues": cues,
            "sources": list(sources)}
