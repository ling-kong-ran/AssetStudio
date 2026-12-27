"""Scenes of the first format (no `version`, or 1) as scenes of this one, looking as they did."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..formats import group
from ..i18n import tr
from ..store import Problem, Store
from .bounds import Cast, model
from .schema import ACTORS, AUDIO, CUES, ITEMS, LENS, LONGEST, SENSOR, blank, problems, row_problems

FPS, FRAMES = 30, 180  # what every scene had whose file does not say it
# The view showed a model this small or large at two metres, whatever its size.
SMALLEST, LARGEST, SHOWN = 0.35, 7.5, 2.0
FOV = 38.0  # degrees
CAMERAS = {
    "director": ([6.4, 3.6, 7.6], [0, 0.9, 0]),
    "top": ([0, 11.5, 0.001], [0, 0, 0]),
    "closeup": ([2.6, 1.45, 3.4], [0, 1.05, 0]),
    "orbit": ([5.2, 2.8, 6.2], [0, 0.9, 0]),
}
PLAIN = "studio"  # the environment that was only a neutral room
PLACE = dict(x=0, y=0, z=0, rotation=0, scale=1, visible=True, startFrame=0)
# What the app put in when a row did not say it.
KEPT = {
    "actors": ({**PLACE, "clipIndex": 0, "speed": 1, "loop": True}, ACTORS),
    "items": ({**PLACE, "intensity": 1}, ITEMS),
    "audioClips": (dict(startFrame=0, volume=0.85, muted=False), AUDIO),
    "audioCues": (dict(startFrame=0), CUES),
}
RECIPE = ("sound", "surface", "footstepWeight")  # fields of a row from which sounds were worked out
WORDS = ("soundClass", "material", "weight", "reason")  # what a missing sound was described with


@dataclass
class Upgraded:
    scene: dict[str, Any]
    notes: list[str] = field(default_factory=list)  # what a person has to know about it
    unread: list[str] = field(default_factory=list)  # actors whose model could not be measured now


def is_old(scene: Any) -> bool:
    return isinstance(scene, dict) and scene.get("version") in (None, 1)


def _finite(value, otherwise):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else otherwise


def _row(old, standard, spec):
    """The fields that still exist, inside their limits."""
    row = {k: v for k, v in old.items() if k in spec["fields"] and v not in (None, "")}
    for key, value in standard.items():
        row.setdefault(key, value)
    for key, value in row.items():
        one = spec["fields"][key]
        if one["type"] in ("number", "integer") and _finite(value, None) is not None:
            value = min(one["max"], max(one["min"], value))
            row[key] = round(value) if one["type"] == "integer" else value
        elif one["type"] in ("text", "words") and isinstance(value, str):
            row[key] = value.strip()[:one["most"]]
    return row


def _stood(store, row):
    """Pivot and scale that put the model where the view stood it: its middle over x, z and its lowest point at y."""
    low, high = model(store, row["assetId"]).box()
    largest = float((high - low).max())
    shown = SHOWN / largest if largest > 0.0001 and not SMALLEST <= largest <= LARGEST else 1.0
    row["pivot"] = [round(float((low[0] + high[0]) / 2), 6), round(float(low[1]), 6), round(float((low[2] + high[2]) / 2), 6)]
    row["scale"] = row["scale"] * shown


def _shot(camera):
    """The camera as a shot that stands where it stood. One that nobody can read does not pass the check of the scene."""
    place, target = CAMERAS.get(camera.get("preset") or "director", (None, None))
    place, target = camera.get("position") or place, camera.get("target") or target
    mm = SENSOR / 2 / math.tan(math.radians(min(178.0, max(1.0, _finite(camera.get("fov"), FOV)))) / 2)
    shot = {**blank()["shots"][0], "lens": {"mm": round(min(LENS["mm"]["max"], max(LENS["mm"]["min"], mm)), 3)}, "pose": {"position": place, "target": target}}
    shot.pop("frame")
    return shot


def upgraded(store: Store, old: dict[str, Any]) -> Upgraded:
    """Sizes and places come from the models themselves. What cannot be read is left out, counted and said."""
    out, lost = Upgraded(blank()), Counter()
    scene, notes = out.scene, out.notes
    scene["name"] = str(old.get("name") or "").strip() or tr("未命名场景")
    scene["fps"] = round(min(240, max(1, _finite(old.get("fps"), FPS))))
    scene["frames"] = round(min(LONGEST, max(1, _finite(old.get("durationFrames"), FRAMES))))
    taken: set[str] = set()
    for key, (standard, spec) in KEPT.items():
        # Actors and effects share their names; the other lists have their own.
        seen = taken if key in ("actors", "items") else set()
        for i, raw in enumerate(old.get(key) or ()):
            raw = raw if isinstance(raw, dict) else {}
            if key == "audioCues":
                raw = {**raw, "request": ", ".join(str(raw[word]) for word in WORDS if raw.get(word))}
            row = _row(raw, {**standard, "id": f"{key}-{i + 1}", "name": f"{key} {i + 1}"}, spec)
            if key == "actors":
                row["pivot"] = [0, 0, 0]
            elif key == "items":
                _held(row, {actor["id"]: actor for actor in scene["actors"]}, notes)
            if row["id"] in seen or row_problems(row, group(spec["fields"], ""), key, taken):
                lost[row["name"]] += 1
                continue
            if key == "actors":
                try:
                    _stood(store, row)
                except (Problem, ValueError) as exc:
                    out.unread.append(row["id"])
                    notes.append(tr("读不到「{name}」的模型，不知道它原来显示多大，先按原始尺寸放着：{reason}", name=row["name"], reason=exc))
            seen.add(row["id"])
            scene.setdefault(key, []).append(row)
    scene["customAssets"] = [a for a in old.get("customAssets") or () if isinstance(a, dict) and isinstance(a.get("id"), str)]
    if isinstance(old.get("camera"), dict):
        scene["shots"] = [_shot(old["camera"])]
        if old["camera"].get("preset") == "orbit":
            notes.append(tr("旧场景的相机会自己绕圈，现在停在它开始的位置。要让它动，给镜头加一段移动。"))
    recipes = [str(row.get("name") or row.get("id")) for key in ("actors", "items") for row in old.get(key) or () if isinstance(row, dict) and any(map(row.get, RECIPE))]
    if recipes:
        notes.append(tr("旧场景给 {what} 按类别写的声音设定没有带过来。已经在时间轴上的声音照常播放；要重新排，给它们加上声音。", what="、".join(recipes)))
    if old.get("audioLinks"):
        notes.append(tr("旧场景里跟着角色或特效走的声音，现在停在它们原来的时间上。"))
    _aside(store, scene, out.unread)
    if old.get("environment") not in (None, "", PLAIN):
        notes.append(tr("旧场景的布景「{name}」已经没有了，换成了中性的影棚。", name=old["environment"]))
    if lost:
        notes.append(tr("旧场景里有 {n} 项读不出来，没有带过来：{what}", n=sum(lost.values()), what="、".join(sorted(lost))))
    if any(p.path.startswith("scene.shots") for p in problems(scene)):
        scene["shots"] = blank()["shots"]
        notes.append(tr("旧场景的相机读不出来，换成了对着全部角色的镜头。"))
    for wrong in problems(scene):
        raise Problem(422, tr("旧场景读不出来：{reason}", reason=wrong), code="INVALID_SCENE")
    return out


def _aside(store, scene, unread):
    """What a bone held stood aside from it along the axes of the scene, and now does along those of the bone."""
    cast = Cast(store, scene)
    for item in scene["items"]:
        held, aside = item.get("socketBinding"), np.array([item["x"], item["y"], item["z"]], float)
        if not held or not aside.any() or held["actorId"] in unread:
            continue
        try:
            here, *ends = (cast.bone(held["actorId"], held["boneName"], [item["startFrame"]], axis)[0] for axis in ((0, 0, 0), *np.eye(3)))
        except Problem:
            continue  # a bone that is not there is named by the view and the export
        item["x"], item["y"], item["z"] = (round(float((end - here) @ aside), 6) for end in ends)


def _held(item, actors, notes):
    """Ties to actors that are not there any more go."""
    bound = item.get("socketBinding")
    if isinstance(bound, dict):
        item["socketBinding"] = {"mode": "follow", **bound}
    loose = []
    if isinstance(bound, dict) and bound.get("actorId") not in actors:
        loose.append(item.pop("socketBinding"))
    for key in ("pointBindings", "bodyBindings"):
        rows = item.get(key)
        if isinstance(rows, list):
            left = [row for row in rows if isinstance(row, dict) and row.get("actorId") in actors]
            loose += [None] * (len(rows) - len(left))
            item[key] = left
    trigger = item.get("triggerEvent")
    if isinstance(trigger, dict) and not any(e.get("name") == trigger.get("eventName") for e in actors.get(trigger.get("actorId"), {}).get("events") or ()):
        loose.append(item.pop("triggerEvent"))
    if loose:
        notes.append(tr("「{name}」有 {n} 处绑定的角色或事件已经不在场景里，已经去掉。", name=item["name"], n=len(loose)))
