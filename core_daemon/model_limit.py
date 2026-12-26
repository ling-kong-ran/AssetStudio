"""Which parts of a model were changed although they were not marked for it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np

from .delivery_audit import _geometry, _instances
from .i18n import tr
from .motion_edit import _load_glb
from .workflow import procs

# Of the longest side of the model: what a round trip through Blender may move a surface.
STILL = 1e-3
LOOK = 0.02


class _Piece(NamedTuple):
    name: str
    above: tuple[str, ...]  # its own name and those of the nodes over it, as the 3D view shows them
    box: np.ndarray
    faces: int
    looks: tuple


def _shown(name: str) -> str:
    """The name under which the 3D view knows a node: three.js, PropertyBinding.sanitizeNodeName."""
    return re.sub(r"[\[\].:/]", "", re.sub(r"\s", "_", name))


def _look(gltf: dict[str, Any], primitive: dict[str, Any]) -> tuple:
    if "material" not in primitive:
        return ()
    material = gltf["materials"][primitive["material"]]
    pbr = material.get("pbrMetallicRoughness") or {}
    return ("baseColorTexture" in pbr, *pbr.get("baseColorFactor", (1, 1, 1, 1)), pbr.get("metallicFactor", 1), pbr.get("roughnessFactor", 1),
            *material.get("emissiveFactor", (0, 0, 0)))


def _pieces(path: Path) -> list[_Piece]:
    doc = _load_glb(path)
    nodes = doc.gltf["nodes"]
    parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
    found = []
    for index, node, world, _ in _instances(doc.gltf):
        procs.check_stop()
        names, at = [], index
        while at is not None:
            if nodes[at].get("name"):
                names.append(nodes[at]["name"])
            at = parent.get(at)
        primitives = doc.gltf["meshes"][node["mesh"]]["primitives"]
        shapes = [_geometry(doc, primitive, world) for primitive in primitives]
        points = np.concatenate([points for points, _ in shapes])
        found.append(_Piece(names[0] if names else f"#{index}", tuple(map(_shown, names)), np.stack([points.min(0), points.max(0)]),
                            sum(len(faces) for _, faces in shapes), tuple(sorted(_look(doc.gltf, primitive) for primitive in primitives))))
    return found


def _same(one: _Piece, other: _Piece, still: float) -> bool:
    return (one.faces == other.faces and np.abs(one.box - other.box).max() <= still and len(one.looks) == len(other.looks)
            and all(len(a) == len(b) and all(abs(x - y) <= LOOK for x, y in zip(a, b)) for a, b in zip(one.looks, other.looks)))


def strayed(before: Path, after: Path, parts: Sequence[str]) -> list[str]:
    """The pieces beside `parts` that are gone, or have another place, size, number of triangles or colour. They are compared by what
    they are, so another name alone is no change. Raises ValueError when `parts` are not in the model."""
    was, now = _pieces(before), _pieces(after)
    marked = set(parts) | {_shown(name) for name in parts}
    if lost := [name for name in parts if not any({name, _shown(name)} & set(piece.above) for piece in was)]:
        raise ValueError(tr("原模型里没有这些零件：{names}", names="、".join(lost)))
    still = STILL * float(max(np.ptp(np.concatenate([piece.box for piece in was]), axis=0)))
    changed = []
    for piece in was:
        procs.check_stop()
        if marked & set(piece.above):
            continue
        same = next((index for index, other in enumerate(now) if _same(piece, other, still)), None)
        if same is None:
            changed.append(piece.name)
        else:
            now.pop(same)
    return list(dict.fromkeys(changed))
