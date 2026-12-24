"""Pictures of what an engine cannot draw itself, made by the workshop's own renderer.

    painter = Painter()
    picture = painter.box(shadow=..., radius=[8, 8, 8, 8], size=(None, 48))
    files = painter.files(store, check_cancelled)      {picture.name: png}, all of them in one go

A picture knows its place before it is painted, so an engine can write its files in any order. `size` holds the sides that
are known. A long one is painted short, like one that is None, and `slice` says how much of the picture belongs to each edge
and must not be stretched. White takes the color an engine multiplies it with.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from PIL import Image

from ...store import Store
from .. import look
from . import paths
from .describe import Node

Sides = tuple[float, float, float, float]  # left, top, right, bottom


@dataclass(frozen=True)
class Picture:
    name: str
    size: tuple[float, float]  # that was painted, in px of the interface, without what goes past it
    reach: Sides  # how far the picture goes past the node, in px of the interface
    slice: Sides  # in px of the picture, from its own edge
    scale: float  # px of the picture for one of the interface


class Painter:
    def __init__(self):
        self._wanted: dict[str, tuple[Node, Picture]] = {}

    def box(self, *, fill=None, stroke: Node | None = None, radius: Sequence[float] = (0, 0, 0, 0), shadow: Node | None = None,
            size: tuple[float | None, float | None] = (None, None), scale: float = 1) -> Picture:
        """The paint of a box. A gradient reaches over the whole of it, so it needs both sides."""
        if isinstance(fill, dict) and None in size:
            raise ValueError("a gradient cannot be stretched: give both sides")
        reach = _shadow_reach(shadow) if shadow else (0, 0, 0, 0)
        soft = sum((1.5 * shadow["blur"], abs(shadow["x"]), abs(shadow["y"]), abs(shadow.get("spread", 0)))) if shadow else 0
        # One px more than the paint changes in: where engines cut, they blend what lies on both sides of the line.
        edge = math.ceil(max(*radius, *(stroke["width"] if stroke else (0,))) + soft) + 1
        short = 2 * edge + 2  # what is between the edges is all the same
        sides = [side if isinstance(fill, dict) else short if side is None else min(side, short) for side in size]
        kept = [min(edge, side / 2) for side in sides]
        look_ = {"fill": fill, "stroke": stroke, "radius": [*radius], "shadow": shadow}
        node = {"type": "box", **{name: value for name, value in look_.items() if value is not None}}
        slices = (0, 0, 0, 0) if isinstance(fill, dict) else tuple(math.floor((out + kept[i % 2]) * scale) for i, out in enumerate(reach))
        return self._want(node, tuple(sides), reach, slices, scale)

    def vector(self, node: Node, size: tuple[float, float], scale: float = 1) -> Picture:
        """A vector as it is fitted into a node of this size. `ink` of the node is needed where a path names no color."""
        kept = {name: node[name] for name in ("view", "paths", "ink") if name in node}
        return self._want({"type": "vector", **kept}, size, tuple(math.ceil(side) for side in paths.overhang(node, size)), (0, 0, 0, 0), scale)

    def _want(self, node, size, reach, slices, scale) -> Picture:
        wanted = json.dumps([node, size, scale], sort_keys=True)
        picture = Picture(f"{node['type']}-{hashlib.sha256(wanted.encode()).hexdigest()[:10]}.png", size, reach, slices, scale)
        self._wanted[picture.name] = ({**node, "id": picture.name.removesuffix(".png"), "width": size[0], "height": size[1]}, picture)
        return picture

    def files(self, store: Store, check_cancelled: Callable[[], None] = lambda: None) -> dict[str, bytes]:
        if not self._wanted:
            return {}
        nodes = {name: _larger(node, picture.scale) for name, (node, picture) in self._wanted.items()}
        root = {"id": "root", "type": "box", "layout": "stack", "width": "fill", "height": "fill", "children": list(nodes.values())}
        document = {"version": 2, "projectId": "pictures", "revision": 1, "name": "Pictures", "colors": {}, "numbers": {}, "fonts": {}, "textStyles": {}, "texts": {},
                    "components": [], "artboards": [{"id": "all", "name": "All", "x": 0, "y": 0, "width": 64, "height": 64, "root": root}]}
        with look.view(store, document, check_cancelled=check_cancelled) as view:
            paints = view.paint("all", [node["id"] for node in nodes.values()])
        return {name: _framed(paints[node["id"]], self._wanted[name][1]) for name, node in nodes.items()}


def _shadow_reach(shadow) -> Sides:
    out = 1.5 * shadow["blur"] + shadow.get("spread", 0)  # three standard deviations, which are half a blur each
    return tuple(max(0, math.ceil(out + way)) for way in (-shadow["x"], -shadow["y"], shadow["x"], shadow["y"]))


def _framed(paint: look.Paint, picture: Picture) -> bytes:
    """The paint in the frame that `picture` promised."""
    (x, y, w, h), (left, top, right, bottom) = paint.rect, (side * picture.scale for side in picture.reach)
    frame = Image.new("RGBA", (math.ceil(w + left + right), math.ceil(h + top + bottom)))
    with Image.open(io.BytesIO(paint.png)) as painted:
        frame.paste(painted.convert("RGBA"), (round(paint.around[0] - x + left), round(paint.around[1] - y + top)))
    out = io.BytesIO()
    frame.save(out, "PNG")
    return out.getvalue()


LENGTHS = ("width", "height", "radius", "x", "y", "blur", "spread")


def _larger(node: Any, scale: float) -> Any:
    """Every length of a node times `scale`; what is inside of a vector stays in its own space."""
    def grown(value):
        return [grown(one) for one in value] if isinstance(value, list) else value * scale

    return {name: value if name == "paths" else grown(value) if name in LENGTHS else _larger(value, scale) if isinstance(value, dict) else value
            for name, value in node.items()}
