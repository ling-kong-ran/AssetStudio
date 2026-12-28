"""The motions a design may start from: those that ship with the app, and the ones a request brings along."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from .. import motion_doc, motion_edit, motion_library
from ..presets import store as preset_store
from .rig import FPS, PLACE, STANDARD, Motion, read_clip, write_clip
from .solve import _pace, _steps

# {"presetId": slug} or {"assetId": id}: where a clip comes from. A design is kept together with these.
Source = dict[str, str]


@lru_cache(maxsize=64)
def _shipped(slug: str) -> Motion:
    return read_clip(motion_library.load_preset_glb_bytes(slug))


def shipped() -> dict[str, Source]:
    return {entry["slug"]: {"presetId": entry["slug"]} for entry in preset_store.bundled("motion").values()}


@lru_cache(maxsize=1)
def skeleton() -> bytes:
    """The library's skeleton without a motion, for `retarget_motion` to put one onto."""
    return write_clip(Motion({}, np.tile(PLACE["Hips"], (2, 1))), "rest")


def on_skeleton(store: Any, ident: str) -> bytes:
    """A choice saved on the source has priority even when its declared standard is the library's."""
    data = store.read_asset_bytes(ident, purpose="internal")
    if store.asset(ident).get("skeletonStandard") == STANDARD:
        gltf = motion_edit._load_glb(data).gltf
        saved = motion_doc.load_rig_profile(store, ident)
        if not (saved and (saved["slotMap"] or saved["directPairs"] or saved["rootBone"])) and not motion_edit._extract_vrm_humanoid_map(gltf):
            return data
    return motion_edit.retarget_motion(data, skeleton(), store=store, source_asset_id=ident, target_skeleton_standard=STANDARD,
                                       ground_feet=False, anti_clip=False)


def opened(store: Any, source: Source) -> dict[str, Any]:
    """{"motion", "loop"} of a clip. One on another skeleton is brought onto the library's, by the bone map of its asset."""
    if "presetId" in source:
        slug = source["presetId"]
        return {"motion": _shipped(slug), "loop": bool(preset_store.bundled("motion")[f"motion.{slug}"]["meta"]["loop"])}
    ident = source["assetId"]
    data = on_skeleton(store, ident)
    return {"motion": read_clip(data), "loop": motion_doc.asset_loop(store, ident) is True}


def _spans(steps) -> list[list[float]]:
    return [[round(int(a) / FPS, 2), round(int(b) / FPS, 2)] for a, b in steps]


def facts(motion: Motion, loop: bool, shows: str) -> dict[str, Any]:
    """What a designer has to know of a clip without seeing it, measured."""
    toes = motion.places(("LeftToeBase", "RightToeBase"))
    pace = _pace(motion) if loop else np.zeros(2)
    if np.linalg.norm(pace) < 0.1:
        pace = np.zeros(2)
    way = np.arange(motion.frames)[:, None] / FPS * np.array([pace[0], 0, pace[1]])
    gone = motion.hips[-1] - motion.hips[0]
    out = {"seconds": round((motion.frames - 1) / FPS, 2), "loop": loop, "shows": shows,
           "footDown": {side: _spans(_steps(place + way, level=motion.ground.get(side, 0)))
                        for side, place in (("left", toes["LeftToeBase"]), ("right", toes["RightToeBase"]))}}
    if pace.any():
        out["travels"] = [round(float(v), 2) for v in pace]
    if np.linalg.norm(gone) > 0.1:
        out["hipsEnd"] = [round(float(v), 2) for v in gone]
    return out


@lru_cache(maxsize=1)
def catalogue() -> dict[str, dict[str, Any]]:
    """The facts of every clip that ships with the app."""
    out = {}
    for entry in preset_store.bundled("motion").values():
        said = entry["i18n"].get("en") or entry["i18n"]["zh-CN"]
        out[entry["slug"]] = facts(_shipped(entry["slug"]), bool(entry["meta"]["loop"]), said["description"])
    return out


HELP = ("clips: saved motions on this body, with their measurements. travels: metres per second [left, forward] its steps "
        "cover when `travel` is set. footDown: seconds in which each foot stands. hipsEnd: how far the hips are from where they began [left, up, forward]. "
        "Every part without keys of its own does what the clip does. A part with keys leaves the clip while it has them; for hips, "
        "chest and head the keys are added to it.")


def used(design: Any, sources: dict[str, Source]) -> dict[str, Source]:
    """The sources of the clips a design names, those of `sources` before those that ship. One that is in neither is left
    to the check of the design, which says where it stands."""
    known = {**shipped(), **sources}
    rows = design.get("clips") if isinstance(design, dict) else None
    names = [row.get("clip") for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    return {name: known[name] for name in dict.fromkeys(name for name in names if isinstance(name, str)) if name in known}


def open_all(store: Any, design: Any, sources: dict[str, Source]) -> dict[str, dict[str, Any]]:
    return {name: opened(store, source) for name, source in used(design, sources).items()}
