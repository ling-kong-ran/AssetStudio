"""A sound design as something to listen to and to look at, and as entries of the library."""

from __future__ import annotations

import base64
import hashlib
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ..i18n import tr
from ..store import Problem
from ..workflow import procs
from . import clips as material
from . import finish, library, look, measure
from .files import RATE, encode_wav
from .render import Sound, render
from .schema import FORMAT, longest, problems

SEED = 2 ** 31  # seeds lie below


def checked(design: Any, sources: dict[str, material.Source], store: Any) -> dict[str, Any]:
    """The recordings a design uses. One that breaks the format is refused with every place."""
    clips = material.open_all(store, design, sources)
    wrong = problems(design, {name: {"seconds": len(samples) / RATE} for name, samples in clips.items()})
    if wrong:
        raise Problem(422, tr("声音方案不符合格式：{problem}", problem="；".join(map(str, wrong[:20]))), code="SOUND_DESIGN",
                      extra={"problems": [{"path": one.path, "message": one.message} for one in wrong]})
    return clips


def take(design: dict[str, Any], clips: dict[str, Any], *, seed: int, number: int = 0) -> tuple[Sound, list[measure.Finding]]:
    """One take of a checked design and what is wrong with it."""
    sound = render(design, clips, seed=seed, take=number)
    return sound, measure.findings(design, sound)


def picture(design: dict[str, Any], sound: Sound) -> bytes:
    return look.picture(sound.audio, layers=sound.layers, marks=design.get("marks") or [], onsets=measure.onsets(sound.audio, sound.loop), loop=sound.loop)


def heard(sound: Sound) -> dict[str, Any]:
    """A take in numbers, for the model that cannot hear it."""
    return {**measure.facts(sound.audio, sound.loop), "layers": measure.levels_of(sound)}


def file(sound: Sound, bits: int = 24) -> bytes:
    """A WAV; one channel when both sides are the same, which is what engines want to place in the world."""
    left, right = sound.audio.T
    return encode_wav(sound.audio[:, :1] if np.array_equal(left, right) else sound.audio, RATE, bits)


def preview(store: Any, design: Any, sources: dict[str, material.Source], *, seed: int, number: int) -> dict[str, Any]:
    """One take as data a page can play and show."""
    sound, found = take(design, checked(design, sources, store), seed=seed, number=number)
    return {"audio": "data:audio/wav;base64," + base64.b64encode(file(sound, 16)).decode(),
            "picture": "data:image/png;base64," + base64.b64encode(picture(design, sound)).decode(),
            "seconds": round(len(sound.audio) / RATE, 3), "heard": heard(sound), "issues": [one.out() for one in found]}


def to_files(store: Any, design: Any, sources: dict[str, material.Source], folder: Path, *, seed: int, number: int) -> dict[str, Any]:
    """One take as files for an agent, which looks at its picture."""
    sound, found = take(design, checked(design, sources, store), seed=seed, number=number)
    folder.mkdir(parents=True)
    audio, drawn = folder / "sound.wav", folder / "sound.png"
    audio.write_bytes(file(sound))
    drawn.write_bytes(picture(design, sound))
    return {"audioPath": str(audio), "picturePath": str(drawn), "seconds": round(len(sound.audio) / RATE, 3), "heard": heard(sound),
            "issues": [one.out() for one in found]}


def save(store: Any, design: dict[str, Any], sources: dict[str, material.Source], *, name: str, category: str, prompt: str = "", seed: int = 0,
         takes: list[int] | None = None, made_by: dict[str, Any] | None = None, group: str | None = None,
         reviewed: dict[int, str] | None = None) -> list[dict[str, Any]]:
    """The takes as entries of the library that belong together. Each carries the design, so that a later change goes on
    from there. What is saved again under the same `group` is the same entries."""
    clips = checked(design, sources, store)
    numbers = takes or [0]
    if len(set(numbers)) < len(numbers):
        raise Problem(422, tr("{name} 重复", name=f"takes {numbers}"), code="SOUND_DESIGN")
    rendered = []  # all of them before the first entry, so that whatever goes wrong or is stopped leaves none
    for number in numbers:
        procs.check_stop()
        sound, found = take(design, clips, seed=seed, number=number)
        wav = file(sound)
        if reviewed is not None and reviewed.get(number) != hashlib.sha256(wav).hexdigest():
            raise Problem(409, tr("第 {n} 条与试听版本不一致，请重新合成并试听", n=number + 1), code="SOUND_REVISION")
        rendered.append((wav, found))
    lasting, group = material.lasting(store, material.used(design, sources)), group or uuid.uuid4().hex[:16]
    out = []
    for i, (number, (wav, found)) in enumerate(zip(numbers, rendered), 1):
        entry = name if len(numbers) == 1 else f"{name} #{i}"
        made = {"prompt": prompt, "title": name, "entry": entry, "design": design, "clips": lasting, "seed": seed, "take": number, **(made_by or {})}
        out.append(library.add_designed(store, wav=wav, name=entry, prompt=prompt, category=category, made=made,
                                        group=group, warnings=[str(one) for one in found]))
    return out


def of_asset(store: Any, ident: str) -> dict[str, Any] | None:
    """The design an entry was made from, with its clips; None for one that was not designed."""
    return library.made_of(store, ident)


def to_change(store: Any, ident: str) -> dict[str, Any]:
    """What a change to an entry goes on from: its design, or for a sound without one a design that plays it."""
    entry, made, clip = library.get(store, ident), of_asset(store, ident), {"audioId": ident}
    if made is not None:
        # The number of a take is no part of what the sound is called, a name given later is.
        return {**made, "category": entry["category"], "title": made["title"] if made.get("entry") == entry["name"] else entry["name"]}
    samples = material.opened(store, clip)
    taken, low, high = min(len(samples) / RATE, longest()), FORMAT["loudness"]["min"], FORMAT["loudness"]["max"]
    seconds = max(taken, FORMAT["seconds"]["min"])
    loudness = min(high, max(low, round(finish.loudness(samples[:round(taken * RATE)], RATE, entry["loop"]), 1)))
    layer = {"name": entry["name"].strip(), "gain": 0, "width": 1, "source": {"type": "clip", "clip": "current", "from": 0, "to": taken}}
    return {"prompt": entry["prompt"], "title": entry["name"], "category": entry["category"], "clips": {"current": clip}, "seed": 0, "take": 0,
            "design": {"seconds": seconds, "loop": entry["loop"], "loudness": loudness, "layers": [layer]}}
