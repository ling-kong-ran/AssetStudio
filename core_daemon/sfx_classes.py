"""Sound classes: the fixed vocabulary of what a game sound is for, shared by auto-foley, the director,
the quality gate, mastering and the layering engine. A sound request is an explicit class, material and
weight, never a preset or guessed from free text."""
from __future__ import annotations

from typing import Any

from .i18n import tr

# length: event length range in seconds; events: required onset count (None: not checked);
# loudness: mix level in LUFS that mastering normalises to (max momentary for one-shots, integrated for
# loops): footsteps and UI sit low, impacts and shots high; mono: fold one-shots to mono by default
# (positional sounds are panned by the engine); reverb: the class may carry a room or outdoor tail.
# These are technical targets, not a quality bar: a blind listening test showed signal measures such as
# crest factor do not track how good a sound is, so they are reported but never fail the gate.
SOUND_CLASSES: dict[str, dict[str, Any]] = {
    # Hard soles on concrete last 40 ms, so the floor is 30 ms rather than 60.
    "footstep": {"length": (0.03, 0.30), "events": 1, "loudness": -24.0,
                 "materials": ("stone", "grass", "wood", "metal", "snow", "carpet", "water", "dirt"), "mono": True},
    "swing": {"length": (0.08, 1.00), "events": 1, "loudness": -17.0,
              "materials": ("blade", "blunt", "cloth"), "mono": False},
    "impact": {"length": (0.05, 1.50), "events": 1, "loudness": -16.0,
               "materials": ("flesh", "metal", "wood", "stone", "soft"), "mono": True},
    "shot": {"length": (0.15, 2.50), "events": 1, "loudness": -19.0,
             "materials": ("pistol", "rifle", "shotgun", "laser"), "mono": False, "reverb": True},
    "explosion": {"length": (0.20, 4.00), "events": None, "loudness": -14.0,
                  "materials": (), "mono": False, "reverb": True},
    "cast": {"length": (0.25, 3.00), "events": None, "loudness": -15.0,
             "materials": ("fire", "ice", "lightning", "arcane", "holy"), "mono": False, "reverb": True},
    "charge": {"length": (0.30, 3.00), "events": None, "loudness": -13.0,
               "materials": ("energy", "arcane"), "mono": False, "reverb": True},
    "land": {"length": (0.05, 0.80), "events": 1, "loudness": -18.0,
             "materials": ("stone", "grass", "wood", "metal", "dirt"), "mono": True},
    "roll": {"length": (0.15, 1.20), "events": None, "loudness": -22.0,
             "materials": ("cloth", "leather", "stone", "grass"), "mono": True},
    "shatter": {"length": (0.10, 2.00), "events": None, "loudness": -18.0,
                "materials": ("glass", "ice", "wood", "stone"), "mono": False},
    "mechanism": {"length": (0.03, 1.20), "events": None, "loudness": -21.0,
                  "materials": ("metal", "wood"), "mono": True},
    "ui_click": {"length": (0.01, 0.15), "events": 1, "loudness": -24.0,
                 "materials": (), "mono": True},
    "pickup": {"length": (0.08, 1.00), "events": None, "loudness": -21.0,
               "materials": ("coin", "gem", "item"), "mono": False, "reverb": True},
    "ambience": {"length": (2.0, 60.0), "events": None, "loudness": -25.0,
                 "materials": ("dungeon", "fire", "wind", "rain"), "mono": False, "reverb": True, "loop": True},
}
WEIGHTS = ("light", "medium", "heavy")


class InvalidSoundSpecError(ValueError):
    """Raised when soundClass, material, or weight is missing or outside the allowed enum."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field
        self.code = {
            "soundClass": "SFX_UNKNOWN_CLASS",
            "material": "SFX_UNKNOWN_MATERIAL",
            "weight": "SFX_UNKNOWN_WEIGHT",
        }.get(field, "SFX_INVALID_SPEC")


def is_loop(sound_class: str) -> bool:
    return bool(SOUND_CLASSES.get(sound_class, {}).get("loop"))


def label(sound_class: str) -> str:
    """Localised class name for daemon messages (the table keeps the Chinese source for the catalogue)."""
    names = {
        "footstep": lambda: tr("脚步"), "swing": lambda: tr("挥击"), "impact": lambda: tr("撞击"),
        "shot": lambda: tr("射击"), "explosion": lambda: tr("爆炸"), "cast": lambda: tr("施法"),
        "charge": lambda: tr("蓄力"), "land": lambda: tr("落地"), "roll": lambda: tr("翻滚"),
        "shatter": lambda: tr("碎裂"), "mechanism": lambda: tr("机关"), "ui_click": lambda: tr("界面点击"),
        "pickup": lambda: tr("拾取"), "ambience": lambda: tr("环境循环"),
    }
    return names[sound_class]() if sound_class in names else sound_class


def list_classes() -> list[dict[str, Any]]:
    return [{"id": cid, "label": label(cid), "loop": bool(c.get("loop")), "materials": list(c["materials"]),
             "lengthSec": list(c["length"]), "loudness": c["loudness"]} for cid, c in SOUND_CLASSES.items()]


def validate_class(sound_class: Any) -> str:
    cid = str(sound_class or "").strip()
    if cid not in SOUND_CLASSES:
        raise InvalidSoundSpecError(
            "soundClass",
            f"unknown soundClass {cid!r}; allowed: {', '.join(SOUND_CLASSES)}",
        )
    return cid


def normalize(sound_class: Any, material: Any = None, weight: Any = None) -> tuple[str, str, str]:
    """Validate explicit (soundClass, material, weight) against the fixed vocabulary."""
    cid = validate_class(sound_class)
    mats = SOUND_CLASSES[cid]["materials"]
    mat = "" if material is None else str(material).strip()
    if mats:
        if mat not in mats:
            raise InvalidSoundSpecError(
                "material",
                f"invalid material {mat!r} for soundClass {cid!r}; allowed: {', '.join(mats)}",
            )
    elif mat:
        raise InvalidSoundSpecError(
            "material",
            f"soundClass {cid!r} does not take a material (got {mat!r}); omit or pass empty string",
        )
    wt = "" if weight is None else str(weight).strip()
    if wt not in WEIGHTS:
        raise InvalidSoundSpecError(
            "weight",
            f"invalid weight {wt!r}; allowed: {', '.join(WEIGHTS)}",
        )
    return cid, mat, wt
