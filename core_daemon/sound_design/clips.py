"""The sounds a design may use as its material: those that ship with the app, those of the library, and recordings a
request brings along. A recording is kept beside the library under the digest of its samples, so that a design stays
whole when the file it came from is gone."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..i18n import tr
from ..presets import library as finished, store as preset_store
from ..storage import need_room
from ..store import Problem
from . import files, library
from .files import RATE

# {"presetId": slug}, {"audioId": id} or {"recording": digest}: where a clip comes from. A design is kept together with these.
Source = dict[str, str]
KINDS = ("presetId", "audioId", "recording")
HEARD = 180.0  # seconds of a recording that are drawn and measured for the model that designs
UNUSED = 7 * 86400  # seconds after which a recording that no design uses is thrown away


def design_of(slug: str) -> dict[str, Any]:
    """The design of a sound that ships with the app."""
    return json.loads(preset_store.open(f"sfx.{slug}"))


def shipped() -> dict[str, Source]:
    return {entry["slug"]: {"presetId": entry["slug"]} for entry in preset_store.bundled("sfx").values()}


@lru_cache(maxsize=4)
def _shipped(slug: str) -> np.ndarray:
    from .render import render

    return render(design_of(slug)).audio


def sources_of(raw: Any) -> dict[str, Source]:
    """What a caller sent as the sources of a design's clips."""
    if not isinstance(raw, dict) or any(
            not isinstance(row, dict) or len(row) != 1 or next(iter(row)) not in KINDS or not isinstance(next(iter(row.values())), str) for row in raw.values()):
        raise Problem(422, tr("clips 里每个片段只写一个来源，来源是 {kinds} 中的一个", kinds=", ".join(KINDS)), code="SOUND_DESIGN")
    return raw


def _folder(store: Any) -> Path:
    folder = store.root / "sfx_audio" / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def keep(store: Any, path: Path) -> Source:
    """A recording as a source of clips."""
    with tempfile.TemporaryDirectory(prefix="new_", dir=_folder(store)) as temp:
        try:
            wav = files.opened(path, Path(temp) / "sound.wav")
            source, heard = _put(store, files.Samples(wav), Path(temp) / "kept.wav")
        except (ValueError, OSError) as exc:
            raise Problem(422, tr("读不出「{name}」里的声音：{reason}", name=path.name, reason=str(exc)), code="SOUND_RECORDING") from exc
    if not heard:
        raise Problem(422, tr("「{name}」里没有声音", name=path.name), code="SOUND_RECORDING")
    return source


def _put(store: Any, samples: files.Samples, staging: Path) -> tuple[Source, bool]:
    """The sound as a recording of its own, written to `staging` first, and whether there is anything to hear in it."""
    heard = False

    def blocks():
        nonlocal heard
        for block in samples.blocks():
            heard = heard or bool(np.any(block))
            yield block

    need_room(staging.parent, len(samples) * samples.shape[1] * 3)
    files.write_wav(staging, blocks(), samples.shape[1], RATE)
    with staging.open("rb") as file:
        ident = hashlib.file_digest(file, "sha256").hexdigest()[:32]
    target = _folder(store) / f"{ident}.wav"
    if target.is_file():
        os.utime(target)
    else:
        os.replace(staging, target)
    return {"recording": ident}, heard


def opened(store: Any, source: Source) -> np.ndarray | files.Samples:
    """The samples of a clip at RATE, one or two channels; of a file only what is asked for as `samples[a:b]`."""
    (kind, ident), = source.items()
    if kind == "presetId":
        if f"sfx.{ident}" not in preset_store.bundled("sfx"):
            raise Problem(404, tr("没有自带声音 {name}", name=ident), code="SOUND_RECORDING")
        return _shipped(ident)
    if kind == "audioId":
        return files.Samples(files.Wav(library.path(store, ident)))
    path = _folder(store) / f"{ident}.wav"
    if not re.fullmatch(r"[0-9a-f]{32}", ident) or not path.is_file():
        raise Problem(404, tr("方案用到的录音已经不在了"), code="SOUND_RECORDING")
    return files.Samples(files.Wav(path))


def tidy(store: Any, designs: list[str]) -> None:
    """Throws away recordings that none of the saved `designs` uses; one of the last days may belong to a design still in the making."""
    for path in _folder(store).glob("*.wav"):
        if time.time() - path.stat().st_mtime > UNUSED and not any(path.stem in design for design in designs):
            path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def catalogue() -> dict[str, dict[str, Any]]:
    """What a designer has to know of every sound that ships with the app."""
    return {entry["slug"]: {"seconds": entry["meta"]["seconds"], "loop": entry["meta"]["loop"], "shows": entry["i18n"]["en"]["description"]}
            for entry in preset_store.bundled("sfx").values()}


def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only a sound has among the finished assets."""
    return finished.fields(entry, "category", "loop", "seconds")


def presets() -> list[dict[str, Any]]:
    """The sounds that ship with the app, for a panel: each with its design."""
    return [{"id": entry["slug"], "assetId": entry["id"], "i18n": entry["i18n"], "thumbUrl": entry["thumbUrl"], **entry["meta"], "design": design_of(entry["slug"])}
            for entry in preset_store.bundled("sfx").values()]


HELP = ("clips: sounds that can be the source of a layer, with their length. What a person sent is a real recording: when it already is most of what is "
        "asked, build on it. The others ship with the app; one is worth using when its sound is really a part of what is asked.")


def _named(design: Any) -> list[str]:
    layers = design.get("layers") if isinstance(design, dict) else None
    sources = [row.get("source") for row in layers if isinstance(row, dict)] if isinstance(layers, list) else []
    names = [row.get("clip") for row in sources if isinstance(row, dict) and row.get("type") == "clip"]
    return list(dict.fromkeys(name for name in names if isinstance(name, str)))


def used(design: Any, sources: dict[str, Source]) -> dict[str, Source]:
    """The sources of the clips a design names, those of `sources` before those that ship. One that is in neither is left
    to the check of the design, which says where it stands."""
    known = {**shipped(), **sources}
    return {name: known[name] for name in _named(design) if name in known}


def open_all(store: Any, design: Any, sources: dict[str, Source]) -> dict[str, np.ndarray | files.Samples]:
    return {name: opened(store, source) for name, source in used(design, sources).items()}


def lasting(store: Any, sources: dict[str, Source]) -> dict[str, Source]:
    """The same sources without entries of the library, which can be deleted: they are kept whole, for the design may take any part of them."""
    def kept(source: Source) -> Source:
        if "audioId" not in source:
            return source
        with tempfile.TemporaryDirectory(prefix="new_", dir=_folder(store)) as temp:
            return _put(store, opened(store, source), Path(temp) / "kept.wav")[0]

    return {name: kept(source) for name, source in sources.items()}
