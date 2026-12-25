"""The library of sounds: a WAV file and a row for every entry, whether it was designed here or imported."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shutil
import tempfile
import time
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..const import const
from ..i18n import tr
from ..storage import need_room
from ..store import Problem, Store
from . import files

CATEGORIES = ("sfx", "ambient", "voice")
FORMATS = ("wav", "ogg")
SHORTEST = 0.001  # seconds of a sound that is imported
IDENT = re.compile(r"[0-9a-f]{12,32}")
BARS, BANDS = 96, 32  # of the small pictures


def _folder(store: Store) -> Path:
    folder = store.root / "sfx_audio"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# archetype, preset_id, layers_json, controls_json and what else render_json holds belong to entries of older versions.
_LATER = {  # columns that a library of an older version does not have yet
    "spectrum_json": "TEXT NOT NULL DEFAULT '[]'",
    "preset_id": "TEXT NOT NULL DEFAULT ''",
    "seed": "INTEGER NOT NULL DEFAULT 0",
    "layers_json": "TEXT NOT NULL DEFAULT '[]'",
    "controls_json": "TEXT NOT NULL DEFAULT '{}'",
    "loop_flag": "INTEGER NOT NULL DEFAULT 0",
    "tags_json": "TEXT NOT NULL DEFAULT '[]'",
    "render_json": "TEXT NOT NULL DEFAULT '{}'",
    "design_json": "TEXT NOT NULL DEFAULT ''",
    "group_id": "TEXT NOT NULL DEFAULT ''",
}


def _ensure_schema(db) -> None:
    db.execute(f"""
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
            {", ".join(f"{column} {kind}" for column, kind in _LATER.items())}
        )
    """)
    there = {row["name"] for row in db.execute("PRAGMA table_info(sfx_audio)").fetchall()}
    for column, kind in _LATER.items():
        if column not in there:
            db.execute(f"ALTER TABLE sfx_audio ADD COLUMN {column} {kind}")


# ------------------------------------------------------------------------------------------------------- small pictures
def _waveform(wav: files.Wav) -> tuple[list[float], int]:
    """The loudest place of every part, and the frame with the loudest sample of both sides together."""
    peaks, loudest, at = [], 0.0, 0
    edges = [wav.frames * i // BARS for i in range(BARS + 1)]
    for first, last in zip(edges, edges[1:]):
        peak = 0.0
        for i, block in enumerate(wav.blocks(first, last)):
            peak = max(peak, float(np.abs(block).mean(axis=1).max()))
            mono = np.abs(block.mean(axis=1))
            if mono.max() > loudest:
                loudest, at = float(mono.max()), first + i * files.BLOCK + int(np.argmax(mono))
        peaks.append(peak)
    top = max(peaks) or 1.0
    return [round(peak / top, 3) for peak in peaks], at


def _spectrum(wav: files.Wav, loudest: int) -> list[float]:
    if wav.frames < 64:
        return [0.0] * BANDS
    around, rate = min(wav.frames, 65536), wav.rate  # samples around the loudest one
    start = max(0, min(wav.frames - around, loudest - around // 4))
    part = wav.read(start, start + around).mean(axis=1)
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


def described(store: Store) -> tuple[list[dict[str, Any]], int]:
    """The newest entries in the few words from which a model can choose one, as many as the settings allow, and how many older ones there are."""
    found, most = read(store)[0], const("told.listed")
    return [{"id": one["id"], "name": one["name"], "seconds": round(one["durationSec"], 2), **({"loop": True} if one["loop"] else {}),
             "description": one["prompt"][:200]} for one in found[:most]], max(0, len(found) - most)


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
def _add(store: Store, wav: files.Wav, *, name: str, prompt: str, category: str, source: str, seed: int = 0,
         loop: bool = False, tags: tuple[str, ...] = (), warnings: list[str] | None = None, made: dict[str, Any] | None = None, group: str = "") -> dict[str, Any]:
    """Takes over a WAV that lies on the disk of the library. The same file under the same name again is the same entry; what was
    designed belongs to one `group` and never moves to another."""
    from .. import projects

    if category not in CATEGORIES:
        raise Problem(422, tr("音效分类只能是 {allowed}", allowed=", ".join(CATEGORIES)))
    clean = _named(name)
    waveform, loudest = _waveform(wav)
    if not any(waveform) and source == "imported":
        raise Problem(422, tr("「{name}」里没有声音", name=clean), code="SFX_UNREADABLE")
    with wav.path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256")
    digest.update(json.dumps([source, prompt, group, name], ensure_ascii=False).encode())
    if made is not None:
        digest.update(json.dumps(made["design"], sort_keys=True).encode())
    ident = digest.hexdigest()[:16]
    values = {
        "id": ident, "name": clean, "prompt": prompt, "category": category, "archetype": "", "duration_sec": round(wav.frames / wav.rate, 4),
        "sample_rate": wav.rate, "size": wav.path.stat().st_size, "waveform_json": json.dumps(waveform), "source": source, "created_at": time.time(),
        "spectrum_json": json.dumps(_spectrum(wav, loudest)), "seed": seed, "loop_flag": int(loop), "tags_json": json.dumps(tags),
        "render_json": json.dumps({"warnings": warnings or []}, ensure_ascii=False),
        "design_json": "" if made is None else json.dumps(made, ensure_ascii=False), "group_id": group,
    }
    target = _folder(store) / f"{ident}.wav"
    if not target.is_file():  # its name says what is in it, so one that is there is the same
        try:
            os.link(wav.path, target)
        except FileExistsError:
            pass  # written by another request at the same moment
    with store.write() as db:
        _ensure_schema(db)
        db.execute(f"INSERT OR REPLACE INTO sfx_audio ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
    projects.record_item(store, "audio", ident)  # also for one that is known: the app may have ended between the two
    return get(store, ident)


def add_designed(store: Store, *, wav: bytes, name: str, prompt: str, category: str, made: dict[str, Any], group: str,
                 warnings: list[str]) -> dict[str, Any]:
    """A take of a design (make.save). `made` is the design with everything it takes to render it again."""
    with tempfile.TemporaryDirectory(prefix="new_", dir=_folder(store)) as temp:
        file = Path(temp) / "take.wav"
        file.write_bytes(wav)
        return _add(store, files.Wav(file), name=name, prompt=prompt, category=category, source="design", seed=made["seed"], loop=made["design"]["loop"],
                    warnings=warnings, made=made, group=group)


def add_file(store: Store, *, data: bytes | Path, name: str, category: str) -> dict[str, Any]:
    """A recording or a finished sound in any format that a decoder on this computer reads, of any length: it is read in pieces. A usual WAV
    stays as it is, anything else becomes one, which engines and browsers play."""
    clean = _named(name)
    with tempfile.TemporaryDirectory(prefix="new_", dir=_folder(store)) as temp:
        given, made = Path(temp) / "sound", Path(temp) / "made.wav"
        need_room(given.parent, len(data) if isinstance(data, bytes) else data.stat().st_size)
        if isinstance(data, bytes):
            given.write_bytes(data)
        else:
            shutil.copyfile(data, given)
        try:
            wav = files.opened(given, made)
        except (ValueError, OSError) as exc:
            raise Problem(422, tr("读不出「{name}」里的声音：{reason}", name=clean, reason=exc), code="SFX_UNREADABLE") from exc
        if wav.frames < SHORTEST * wav.rate:
            raise Problem(422, tr("「{name}」里没有声音", name=clean), code="SFX_UNREADABLE")
        return _add(store, wav, name=clean, prompt="", category=category, source="imported", tags=("imported",))


# --------------------------------------------------------------------------------------------------------------- outwards
def as_ogg(store: Store, ident: str) -> bytes:
    try:
        data = files.encode_ogg(files.Wav(path(store, ident)))
    except RuntimeError as exc:
        raise Problem(500, tr("OGG 编码失败：{reason}", reason=exc), code="SFX_NO_OGG") from exc
    if data is None:
        raise Problem(501, tr("没有可用的 OGG 编码器（缺少 soundfile 或带 libvorbis 的 ffmpeg）"), code="SFX_NO_OGG")
    return data


def packed(store: Store, idents: list[str], kind: str, out: BinaryIO) -> None:
    """Entries as a zip of files named after them, `kind` one of FORMATS, with a manifest that says which of them loops."""
    from ..presets import licence_mark

    if kind not in FORMATS:
        raise Problem(422, tr("声音文件的格式只能是 {allowed}", allowed=", ".join(FORMATS)))
    if not idents:
        raise Problem(422, tr("请选择要导出的音效"))
    taken: set[str] = set()
    rows = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zipped:
        for ident in dict.fromkeys(idents):
            entry = get(store, ident)
            stem = "_".join(re.findall(r"\w+", entry["name"]))[:64] or ident  # the manifest has the whole name
            name = next(one for one in itertools.chain((stem,), (f"{stem}_{n}" for n in itertools.count(2))) if one.lower() not in taken)
            taken.add(name.lower())
            if kind == "wav":
                zipped.write(path(store, ident), f"{name}.wav")
            else:
                zipped.writestr(f"{name}.{kind}", as_ogg(store, ident))
            rows.append({"file": f"{name}.{kind}", "id": ident, "name": entry["name"], "durationSec": entry["durationSec"], "loop": entry["loop"]})
        mark = licence_mark.manifest_fields()
        zipped.writestr("manifest.json", json.dumps({"schemaVersion": 1, "target": "sfx", **mark, "sounds": rows}, ensure_ascii=False, indent=2))
