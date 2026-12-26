"""Deals sounds to the moments they belong to."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Moment:
    frame: int
    strength: float = 1.0  # in any unit; only how it compares with the strongest of the moments counts
    slot: str | None = None  # only from the explicit rig mapping
    motion_seconds: float | None = None  # from the start of the motion, including full repeats


@dataclass(frozen=True)
class Cue:
    frame: int
    audio: str
    volume: float


def _turns(sounds: list[str], chance: random.Random):
    """The sounds in an order of chance, each once before any comes again, and never one twice in a row when there are several."""
    last = None
    while True:
        bag = chance.sample(sounds, len(sounds))
        if len(bag) > 1 and bag[0] == last:
            bag.append(bag.pop(0))
        yield from bag
        last = bag[-1]


def cues(moments: list[Moment], sounds: list[str], *, volume: float, spread: float, seed: str) -> list[Cue]:
    """One of the `sounds` for every moment. The strongest moment plays at `volume`; the others are up to `spread` dB quieter,
    half of it by their strength and half by chance. The same `seed` deals the same, and a softer moment that comes later
    changes nothing about those before."""
    if not moments or not sounds:
        return []
    order, level = _turns(sounds, random.Random(f"{seed} order")), random.Random(f"{seed} level")
    strongest = max(moment.strength for moment in moments)
    out = []
    for moment in sorted(moments, key=lambda one: one.frame):
        weak = 1 - moment.strength / strongest if strongest > 0 else 0.0
        out.append(Cue(moment.frame, next(order), round(volume * 10 ** (-spread * (weak + level.random()) / 40), 4)))
    return out
