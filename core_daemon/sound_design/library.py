"""The library of sounds: a WAV file and a row for every entry, whether it was designed here or imported."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from .. import turn_work
from ..i18n import tr
from ..store import Problem, Store
from . import files
from .files import RATE

CATEGORIES = ("sfx", "ambient", "voice")
FORMATS = ("wav", "ogg")
TOLD = 200  # entries a model is told of
SHORTEST, LONGEST = 0.001, 300.0  # seconds of a sound that is imported
MOST_BYTES = 88 * 1024 * 1024  # of a file that is imported: LONGEST at 48 kHz, 24 bits and two channels
AT_ONCE = 64  # entries in one export
NAME = 64  # characters; a clip of a scene takes 80
IDENT = re.compile(r"[0-9a-f]{12,32}")
BARS, BANDS = 96, 32  # of the small pictures


def _folder(store: Store) -> Path:
    folder = store.root / "sfx_audio"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# archetype, preset_id, layers_json, controls_json and what else render_json holds belong to entries of older versions.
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
            created_at REAL NOT NULL
        )
    """)
    there = {row["name"] for row in db.execute("PRAGMA table_info(sfx_audio)").fetchall()}
    for column, kind in (
        ("spectrum_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("preset_id", "TEXT NOT NULL DEFAULT ''"),
        ("seed", "INTEGER NOT NULL DEFAULT 0"),
        ("layers_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("controls_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("loop_flag", "INTEGER NOT NULL DEFAULT 0"),
        ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("render_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("design_json", "TEXT NOT NULL DEFAULT ''"),
        ("group_id", "TEXT NOT NULL DEFAULT ''"),
    ):
        if column not in there:
            db.execute(f"ALTER TABLE sfx_audio ADD COLUMN {column} {kind}")


# ------------------------------------------------------------------------------------------------------- small pictures
def _waveform(audio: np.ndarray) -> list[float]:
    peaks = [float(part.max()) if len(part) else 0.0 for part in np.array_split(np.abs(audio).mean(axis=1), BARS)]
    top = max(peaks) or 1.0
    return [round(peak / top, 3) for peak in peaks]


def _spectrum(audio: np.ndarray, rate: int) -> list[float]:
    mono = audio.mean(axis=1)
    if len(mono) < 64:
        return [0.0] * BANDS
    around = min(len(mono), 65536)  # samples around the loudest one
    start = max(0, min(len(mono) - around, int(np.argmax(np.abs(mono))) - around // 4))
    part = mono[start:start + around]
    strength = np.abs(np.fft.rfft(part * np.hanning(len(part))))
    pitch = np.fft.rfftfreq(len(part), 1.0 / rate)
    edges = np.geomspace(40.0, min(18000.0, rate * 0.48), BANDS + 1)
    out = []
    for low, high in zip(edges, edges[1:]):
        band = strength[(pitch >= low) & (pitch < high)]
        level = float(np.sqrt(np.mean(band ** 2))) if len(band) else float(strength[int(np.argmin(np.abs(pitch - (low + high) / 2)))])
        out.append(math.log1p(level * 0.08))
    top = max(out) or 1.0
    return [round(level / top, 3) for level in out]


# ------------------------------------------------------------------------------------------------------------ the entries
def _entry(row) -> dict[str, Any]:
    """Raises when a stored field cannot be read."""
    said, size = json.loads(row["render_json"]), row["size"]
    waveform, spectrum, tags = (json.loads(row[key]) for key in ("waveform_json", "spectrum_json", "tags_json"))
    if not all(isinstance(value, list) for value in (waveform, spectrum, tags)):
        raise ValueError("waveform_json, spectrum_json and tags_json hold lists")
    route = f"/production/sfx/file/{row['id']}"
    return {
        "id": row["id"], "name": row["name"], "prompt": row["prompt"], "category": row["category"], "durationSec": row["duration_sec"],
        "sampleRate": row["sample_rate"], "size": size, "waveform": waveform, "spectrum": spectrum, "createdAt": row["created_at"],
        "loop": bool(row["loop_flag"]), "designed": bool(row["design_json"]), "group": row["group_id"], "seed": row["seed"], "tags": tags,
        "source": row["source"], "warnings": said.get("warnings", []), "url": f"/__studio/api{route}", "fileRoute": route,
    }


def _row(store: Store, ident: str):
    with closing(store.connect()) as db:
        _ensure_schema(db)
        row = db.execute("SELECT * FROM sfx_audio WHERE id = ?", (ident,)).fetchone()
    if row is None:
        raise Problem(404, tr("找不到指定的音效文件"))
    return row


def described(store: Store) -> list[dict[str, Any]]:
    """The newest entries in the few words from which a model can choose one."""
    return [{"id": one["id"], "name": one["name"], "seconds": round(one["durationSec"], 2), **({"loop": True} if one["loop"] else {}),
             "description": one["prompt"][:200]} for one in read(store)[0][:TOLD]]


def read(store: Store, *, project: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The entries, the newest first, and those that cannot be read: `[{"id", "name", "detail"}]`. They can still be deleted."""
    from .. import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute("SELECT * FROM sfx_audio ORDER BY created_at DESC, rowid DESC").fetchall()
    entries, unreadable = [], []
    for row in rows:
        try:
            entries.append(_entry(row))
        except (ValueError, TypeError, AttributeError) as exc:
            unreadable.append({"id": row["id"], "name": row["name"], "detail": str(exc)})
    return (projects.filter_items(store, "audio", entries, project=project),
            projects.filter_items(store, "audio", unreadable, project=project))


def _opened(row) -> dict[str, Any]:
    try:
        return _entry(row)
    except (ValueError, TypeError, AttributeError) as exc:
        raise Problem(422, tr("音效「{name}」的记录读不出来：{reason}", name=row["name"], reason=exc), code="SFX_DAMAGED") from exc


def get(store: Store, ident: str) -> dict[str, Any]:
    return _opened(_row(store, ident))


def takes(store: Store, ident: str) -> list[dict[str, Any]]:
    """The entries that were kept together with this one, itself among them, in their order."""
    row = _row(store, ident)
    if not row["group_id"]:
        return [_opened(row)]
    with closing(store.connect()) as db:
        return [_opened(one) for one in db.execute("SELECT * FROM sfx_audio WHERE group_id = ? ORDER BY created_at, rowid", (row["group_id"],))]


def made_of(store: Store, ident: str) -> dict[str, Any] | None:
    """The design an entry was rendered from, None for one without."""
    design = _row(store, ident)["design_json"]
    return json.loads(design) if design else None


def count(store: Store) -> int:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        return db.execute("SELECT COUNT(*) FROM sfx_audio").fetchone()[0]


def path(store: Store, ident: str) -> Path:
    if not IDENT.fullmatch(ident):
        raise Problem(404, tr("音效标识无效"))
    found = _folder(store) / f"{ident}.wav"
    if not found.is_file():
        raise Problem(404, tr("音效文件不存在"))
    return found


def _named(name: str) -> str:
    clean = name.strip()
    if not clean:
        raise Problem(422, tr("名称不能为空"))
    if len(clean) > NAME:
        raise Problem(422, tr("名称最多 {most} 个字符", most=NAME))
    return clean


def rename(store: Store, ident: str, name: str) -> dict[str, Any]:
    clean = _named(name)
    get(store, ident)
    with store.write() as db:
        db.execute("UPDATE sfx_audio SET name = ? WHERE id = ?", (clean, ident))
    return get(store, ident)


def delete(store: Store, ident: str) -> dict[str, Any]:
    from .. import projects
    from . import clips

    _row(store, ident)
    with store.write() as db:
        db.execute("DELETE FROM sfx_audio WHERE id = ?", (ident,))
        designs = [row["design_json"] for row in db.execute("SELECT design_json FROM sfx_audio WHERE design_json != ''")]
    if IDENT.fullmatch(ident):
        (_folder(store) / f"{ident}.wav").unlink(missing_ok=True)
    clips.tidy(store, designs)
    projects.remove_item(store, "audio", ident)
    return {"ok": True, "id": ident}


# ----------------------------------------------------------------------------------------------------------- new entries
def _write_once(target: Path, data: bytes) -> None:
    """The name says what is in the file, so one that is there is the same."""
    if target.is_file():
        return
    fd, name = tempfile.mkstemp(dir=target.parent)
    staging = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            os.link(staging, target)
        except FileExistsError:
            pass  # written by another request at the same moment
    finally:
        staging.unlink(missing_ok=True)


def _add(store: Store, wav: bytes, audio: np.ndarray, rate: int, *, name: str, prompt: str, category: str, source: str, seed: int = 0,
         loop: bool = False, tags: tuple[str, ...] = (), warnings: list[str] | None = None, made: dict[str, Any] | None = None, group: str = "") -> dict[str, Any]:
    """The same file under the same name again is the same entry; what was designed belongs to one `group` and never moves to another."""
    from .. import projects

    if category not in CATEGORIES:
        raise Problem(422, tr("音效分类只能是 {allowed}", allowed=", ".join(CATEGORIES)))
    digest = hashlib.sha256(wav)
    digest.update(json.dumps([source, prompt, group, name], ensure_ascii=False).encode())
    if made is not None:
        digest.update(json.dumps(made["design"], sort_keys=True).encode())
    ident = digest.hexdigest()[:16]
    _write_once(_folder(store) / f"{ident}.wav", wav)
    values = {
        "id": ident, "name": _named(name), "prompt": prompt, "category": category, "archetype": "", "duration_sec": round(len(audio) / rate, 4),
        "sample_rate": rate, "size": len(wav), "waveform_json": json.dumps(_waveform(audio)), "source": source, "created_at": time.time(),
        "spectrum_json": json.dumps(_spectrum(audio, rate)), "seed": seed, "loop_flag": int(loop), "tags_json": json.dumps(tags),
        "render_json": json.dumps({"warnings": warnings or []}, ensure_ascii=False),
        "design_json": "" if made is None else json.dumps(made, ensure_ascii=False), "group_id": group,
    }
    with store.write() as db:
        _ensure_schema(db)
        known = db.execute("SELECT 1 FROM sfx_audio WHERE id = ?", (ident,)).fetchone()
        db.execute(f"INSERT OR REPLACE INTO sfx_audio ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
    if known:
        turn_work.note(store, "audio", ident)
    else:
        projects.record_item(store, "audio", ident)
    return get(store, ident)


def add_designed(store: Store, *, wav: bytes, audio: np.ndarray, name: str, prompt: str, category: str, made: dict[str, Any], group: str,
                 warnings: list[str]) -> dict[str, Any]:
    """A take of a design (make.save). `made` is the design with everything it takes to render it again."""
    return _add(store, wav, audio, RATE, name=name, prompt=prompt, category=category, source="design", seed=made["seed"], loop=made["design"]["loop"],
                warnings=warnings, made=made, group=group)


def _heard(data: bytes) -> tuple[np.ndarray, int, bytes]:
    """The samples of a file, their rate, and the file as a WAV that engines and browsers play: a usual one stays as it is."""
    try:
        return *files.read_wav(data), data
    except ValueError:
        pass  # another format, or a kind of WAV that only a decoder knows
    with tempfile.TemporaryDirectory(prefix="sound_") as temp:
        file = Path(temp) / "sound"
        file.write_bytes(data)
        audio, rate = files.read(file)
    return audio, rate, files.encode_wav(audio, rate)


def add_file(store: Store, *, data: bytes, name: str, category: str) -> dict[str, Any]:
    """A recording or a finished sound in any format that `files.read` knows."""
    clean = _named(name)
    if len(data) > MOST_BYTES:
        raise Problem(422, tr("音效文件超过 {most} MiB", most=MOST_BYTES >> 20))
    try:
        audio, rate, wav = _heard(data)
    except (ValueError, OSError) as exc:
        raise Problem(422, tr("读不出「{name}」里的声音：{reason}", name=clean, reason=exc), code="SFX_UNREADABLE") from exc
    if len(audio) < SHORTEST * rate or not np.any(audio):
        raise Problem(422, tr("「{name}」里没有声音", name=clean), code="SFX_UNREADABLE")
    if len(audio) > LONGEST * rate:
        raise Problem(422, tr("「{name}」长 {seconds} 秒，最多 {most} 秒", name=clean, seconds=round(len(audio) / rate), most=round(LONGEST)))
    return _add(store, wav, audio, rate, name=clean, prompt="", category=category, source="imported", tags=("imported",))


# --------------------------------------------------------------------------------------------------------------- outwards
def encoded(store: Store, ident: str, kind: str) -> bytes:
    """An entry as a file, `kind` one of FORMATS."""
    found = path(store, ident)
    if kind == "wav":
        return found.read_bytes()
    if kind != "ogg":
        raise Problem(422, tr("声音文件的格式只能是 {allowed}", allowed=", ".join(FORMATS)))
    try:
        data = files.encode_ogg(*files.read_wav(found))
    except RuntimeError as exc:
        raise Problem(500, tr("OGG 编码失败：{reason}", reason=exc), code="SFX_NO_OGG") from exc
    if data is None:
        raise Problem(501, tr("没有可用的 OGG 编码器（缺少 soundfile 或带 libvorbis 的 ffmpeg）"), code="SFX_NO_OGG")
    return data


def packed(store: Store, idents: list[str], kind: str) -> bytes:
    """Entries as a zip of files named after them, with a manifest that says which of them loops."""
    from .. import commercial
    from ..presets import licence_mark

    if not 1 <= len(idents) <= AT_ONCE:
        raise Problem(422, tr("一次导出 1 到 {most} 个音效", most=AT_ONCE))
    taken: set[str] = set()
    rows, out = [], io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zipped:
        for ident in dict.fromkeys(idents):
            entry = get(store, ident)
            stem = "_".join(re.findall(r"\w+", entry["name"])) or ident
            name = next(one for one in (stem, *(f"{stem}_{n}" for n in range(2, AT_ONCE + 2))) if one.lower() not in taken)
            taken.add(name.lower())
            zipped.writestr(f"{name}.{kind}", encoded(store, ident, kind))
            rows.append({"file": f"{name}.{kind}", "id": ident, "name": entry["name"], "durationSec": entry["durationSec"], "loop": entry["loop"]})
        licence = licence_mark.manifest_fields(commercial.OWN_WORK["licence"], commercial.OWN_WORK["licenceUntil"])
        zipped.writestr("manifest.json", json.dumps({"schemaVersion": 1, "target": "sfx", **licence, "sounds": rows}, ensure_ascii=False, indent=2))
    return out.getvalue()
