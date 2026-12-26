"""The sounds of a scene: finds the moments that the `sounds` of its rows ask for and deals them as clips of the time line."""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import replace
from typing import Any, Iterator

from .. import scenes
from ..i18n import tr
from ..scene_design import steps
from ..store import Problem, Store
from ..vfx import api as effects, item as effect_items
from . import library
from .cues import Moment, cues

EFFECT_FPS = 30  # effects are drawn at this rate whatever the rate of the scene


def _contacts(store: Store, scene: dict[str, Any], actor: dict[str, Any], name: str, notes) -> Iterator[Moment]:
    found = steps.steps(store, actor["assetId"], actor["clipIndex"], actor["loop"])
    if found.missing:
        notes("FEET_MISSING", tr("「{name}」的骨架映射里没有 {slots}，它们的脚步没有算进去。", name=name, slots=", ".join(found.missing)),
              assetId=actor["assetId"], missing=list(found.missing))
    if not found.first and not found.again:
        notes("NO_CONTACT", tr("「{name}」的这个动作里没有脚落地。", name=name))
    number, rate = 0, scene["fps"] / actor["speed"]
    while number == 0 or found.again:
        begin = actor["startFrame"] + number * found.seconds * rate
        if begin >= scene["frames"]:
            return
        for step in found.again if number else found.first:
            yield Moment(round(begin + step.seconds * rate), step.speed, step.foot, number * found.seconds + step.seconds)
        number += 1


def _marker(row: dict[str, Any], marker: str, fps: int) -> int:
    """Frames of the scene from the start of a row to one of its named moments."""
    for event in row.get("events") or ():
        if event["name"] == marker:
            return event["frame"]
    if row.get("vfx") is None:
        raise Problem(422, tr("特效的方案现在打不开，找不到触发点 {marker}。", marker=marker), code="VFX_CLOSED")
    return round(effect_items.marker_frame(effects.checked(row["vfx"])["design"], marker) * fps / EFFECT_FPS)


def _moments(store: Store, scene: dict[str, Any], row: dict[str, Any], rule: dict[str, Any], notes) -> list[Moment]:
    when, delay = rule["when"], rule.get("delay") or 0
    if when["type"] == "contacts":
        found = list(_contacts(store, scene, row, row["name"], notes))
    else:
        found = [Moment(row["startFrame"] + (_marker(row, when["name"], scene["fps"]) if when["type"] == "marker" else 0))]
    inside = [replace(one, frame=one.frame + delay) for one in found if 0 <= one.frame + delay < scene["frames"]]
    if found and not inside:
        notes("OUTSIDE", tr("「{name}」的声音落在场景的时间之外。", name=row["name"]))
    return inside


def _sounds(store: Store, rule: dict[str, Any], name: str, notes) -> list[dict[str, Any]]:
    """The entries a rule deals from."""
    found = []
    for ident in rule["audioIds"]:
        try:
            found.append(library.get(store, ident))
        except Problem as exc:
            if exc.status != 404:
                raise
    if gone := len(rule["audioIds"]) - len(found):
        notes("SOUND_GONE", tr("「{name}」用到的 {n} 个声音已经不在音效库里。", name=name, n=gone))
    return found


def clip(entry: dict[str, Any], ident: str, frame: int, volume: float, *, muted: bool = False, **more: Any) -> dict[str, Any]:
    """An entry of the library as a clip of a scene."""
    return {"id": ident, "audioId": entry["id"], "name": entry["name"], "url": entry["url"], "startFrame": frame, "durationSec": entry["durationSec"],
            "volume": volume, "muted": muted, "category": entry["category"], "waveform": entry["waveform"], **more}


def _names(place: dict[str, str], taken: set[str]) -> Iterator[str]:
    """The same ids for the same sounds every time; one that a person moved keeps the id it had."""
    stem = f"deal-{hashlib.sha256(f'{place}'.encode()).hexdigest()[:12]}"
    return (name for name in (f"{stem}-{n}" for n in itertools.count(1)) if name not in taken)


def missing(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """The sounds a scene still waits for: those of its rows, and the places on its time line."""
    return [*({"id": rule["id"], "row": row["id"], "name": rule.get("name") or row["name"]}
              for row in (*scene["actors"], *scene["items"]) for rule in row.get("sounds") or () if not rule["audioIds"]),
            *({key: cue[key] for key in ("id", "name", "startFrame")} for cue in sorted(scene.get("audioCues") or (), key=lambda cue: cue["startFrame"]))]


def missing_text(found: list[dict[str, Any]]) -> list[str]:
    """A line that names them, or nothing."""
    names = [f"F{row['startFrame']:03d} {row['name']}" if "startFrame" in row else row["name"] for row in found]
    return [tr("场景里还缺 {n} 个声音：{names}。", n=len(names), names="、".join(names))] if names else []


def dealt(store: Store, scene: dict[str, Any], only: list[str] | None = None) -> dict[str, Any]:
    """`audioClips`: the clips of the scene, those that were dealt before replaced by those of now, muted where they were; what
    a person placed or moved stays, and so do the old ones of a sound whose moments cannot be found now. `open`: the sounds
    that are still missing, with the frames they would play at. `notes`: what could not be dealt and why. `only`: the ids of
    the actors and effects to deal."""
    scenes.check_scene(scene)
    rows = {row["id"]: row for row in (*scene["actors"], *scene["items"])}
    chosen = list(rows) if only is None else only
    if unknown := [ident for ident in chosen if ident not in rows]:
        raise Problem(404, tr("场景里没有 {id}", id=", ".join(unknown)), code="SCENE_NO_ROW")
    clips = [one for one in scene["audioClips"] if not one.get("by") or one["by"]["row"] not in chosen]
    taken, quiet = {one["id"] for one in clips}, {one["id"] for one in scene["audioClips"] if one["muted"]}
    missing: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    for row in (rows[ident] for ident in chosen):
        for rule in row.get("sounds") or ():
            place = {"row": row["id"], "sound": rule["id"]}

            def note(code: str, text: str, **more: Any) -> None:
                notes.append({**place, "code": code, "text": text, **more})

            try:
                moments, sounds = _moments(store, scene, row, rule, note), _sounds(store, rule, row["name"], note)
            except Problem as exc:
                known = {key: exc.extra[given] for key, given in (("assetId", "assetId"), ("missing", "missingSlots")) if exc.extra.get(given)}
                note(exc.code or "FAILED", tr("「{name}」的声音排不出来：{reason}", name=row["name"], reason=exc), **known)
                clips += [one for one in scene["audioClips"] if one.get("by") == place]
                continue
            if not sounds and rule.get("request"):
                missing.append({**place, "name": rule.get("name") or row["name"], "request": rule["request"], "frames": [one.frame for one in moments]})
            entries, seed = {entry["id"]: entry for entry in sounds}, f"{rule['seed']} {row['id']} {rule['id']}"
            sequence = cues(moments, list(entries), volume=rule["volume"], spread=rule["spread"], seed=seed)
            for name, cue, moment in zip(_names(place, taken), sequence, sorted(moments, key=lambda one: one.frame)):
                timeline.append({**place, "clip": name, "frame": cue.frame, "eventFrame": moment.frame - rule.get("delay", 0),
                                 "when": rule["when"], "slot": moment.slot, "motionSeconds": moment.motion_seconds})
                clips.append(clip(entries[cue.audio], name, cue.frame, cue.volume, muted=name in quiet, by=place))
    return {"audioClips": sorted(clips, key=lambda one: one["startFrame"]), "open": missing, "notes": notes, "timeline": timeline}
