"""Sound designs the tests share: a struck plate, a blown pipe, a stream of grains and a loop, none of them of the product."""
from __future__ import annotations

import copy
from typing import Any

PLATE = {
    "seconds": 0.8, "loop": False, "loudness": -22,
    "marks": [{"t": 0.05, "name": "one", "shows": "the first blow", "onset": True}, {"t": 0.45, "name": "two", "shows": "a softer one", "onset": True}],
    "vary": {"pitch": 2, "gain": 2, "time": 5},
    "layers": [
        {"name": "plate", "start": 0.05, "gain": 0,
         "source": {"type": "hits", "events": [{"t": 0}, {"t": 0.4, "gain": -6}], "strike": 0.2,
                    "modes": [{"freq": 700, "gain": 0, "ring": 0.35}, {"freq": 1910, "gain": -6, "ring": 0.2}]}},
        {"name": "dust", "start": 0.05, "seconds": 0.2, "gain": [[0, -8], [1, -50]], "source": {"type": "noise", "slope": 0},
         "filters": [{"type": "high", "freq": 5000}]},
    ],
}
PIPE = {
    "seconds": 1.0, "loop": False, "loudness": -20,
    "layers": [
        {"name": "note", "attack": 40, "gain": [[0, -6], [0.3, 0], [1, -40]],
         "source": {"type": "tone", "pitch": [[0, 300], [1, 600]], "harmonics": {"slope": -9, "odd": True}}, "moves": [{"rate": 5, "shape": "sine", "pitch": 0.3}]},
        {"name": "breath", "attack": 20, "gain": [[0, -14], [1, -40]], "source": {"type": "noise", "slope": -3}, "resonances": [{"freq": 2400, "q": 4, "gain": 0}]},
    ],
}
STREAM = {
    "seconds": 2.0, "loop": True, "loudness": -26,
    "layers": [
        {"name": "grains", "gain": 0, "width": 0.6,
         "source": {"type": "hits", "rate": 40, "uneven": 1, "strike": 0.1, "noise": {"slope": -3, "ring": 0.02, "gain": 0},
                    "scatter": {"gain": 12, "pitch": 8, "spot": 6}}},
        {"name": "bed", "gain": -6, "source": {"type": "noise", "slope": -6}, "filters": [{"type": "low", "freq": 300}],
         "moves": [{"rate": 1.3, "shape": "random", "gain": 8, "filter": 6}]},
        {"name": "hum", "gain": -8, "source": {"type": "tone", "pitch": 151.3, "partials": [{"ratio": 1, "gain": 0}, {"ratio": 2.003, "gain": -6}]}},
    ],
}
ALL = {"plate": PLATE, "pipe": PIPE, "stream": STREAM}


def changed(design: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """The design with one place set, or taken out with `...`: "layers.0.source.pitch"."""
    out = copy.deepcopy(design)
    *way, last = [int(part) if part.isdigit() else part for part in path.split(".")]
    at = out
    for part in way:
        at = at[part]
    if value is ...:
        del at[last]
    elif isinstance(at, list) and last == len(at):
        at.append(value)
    else:
        at[last] = value
    return out


def one(source: dict[str, Any], *, seconds: float = 1.0, loop: bool = False, loudness: float = -24, **layer: Any) -> dict[str, Any]:
    """A design of a single layer."""
    return {"seconds": seconds, "loop": loop, "loudness": loudness, "layers": [{"name": "only", "gain": 0, "source": source, **layer}]}
