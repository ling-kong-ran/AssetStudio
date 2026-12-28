"""Models as the glTF importer of Unreal needs them. It reads a motion at whole steps of time, gives its assets the names of the clips, and
its picture shows nothing of a glow that does not come near the light of the scene."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...engine_place import plain_name
from ...motion_edit import _dump_glb, _load_glb, _read_accessor, _sample_channel
from ...workflow import shape
from ... import glb_file
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from .. import bounds
from ..glb import SHINES
from ..spread import INSTANCES
from .godot_motions import one_name_each
from .one_skeleton import STILL, flat, one_skeleton
from .unity_models import straight_keys

RATES = (30, 60, 120)  # poses a second in which a motion is stored: the first that meets every key, else the last, as for what jumps
POSES, ASKEW = 24, 0.02  # moments of a clip that are looked at, and the cosine from which on axes are not upright on each other
MEETS = 2e-4  # seconds by which a key may miss a pose
ENDS = 16  # letters at the end of a name that stay when the importer shortens it
FORBIDDEN = str.maketrans({" ": "-", **dict.fromkeys("+\"',/.:|&!~\n\r\t@#(){}[]=;^%$`", "_")})


def bone_name(name: str) -> str:
    """As the importer writes the name of a bone."""
    return name.translate(FORBIDDEN)


@dataclass(frozen=True)
class Model:
    """`stretch`: what the times of each clip were multiplied with, so that it ends with a pose. `clips`: their names in the file, of
    which a model that moves has at least one. `complete`: its materials need what those of the importer have not. `mirrored`: as
    `one_skeleton` answers it. `leans`: something of it is drawn askew, which a bone cannot do."""

    raw: bytes
    complete: bool
    rate: int
    clips: list[str]
    stretch: list[float]
    mirrored: dict[str, np.ndarray]
    leans: bool


def model(raw: bytes, moves: bool, clips: list[dict[str, Any]], light: float) -> Model:
    """`moves`: it has bones or clips. `clips` as in the manifest. `light`: what a cd/m2 becomes in the picture; a model glows in it as
    it does without a scene."""
    mirrored, leans = {}, False
    if moves:
        (raw, mirrored), clips = one_skeleton(raw), clips or [{"name": STILL, "seconds": 1.0}]
        leans = _leans(raw)
    elif _leans(raw):
        raw = flat(raw)
    doc = read_glb_bytes(one_name_each(raw, lambda name: bone_name(name).casefold()))
    keys = [np.concatenate([np.ravel(shape._read_accessor(doc, one["input"], "SCALAR")) for one in clip["samplers"]]) for clip in doc.gltf.get("animations", [])]
    rate, stretch = RATES[-1], []
    for rate in RATES[-1:] if _jumps(doc) else RATES:  # between two poses a jump is a glide
        stretch = [max(1, round(clip["seconds"] * rate)) / rate / clip["seconds"] if clip["seconds"] else 1.0 for clip in clips]
        if all(np.abs(times * by * rate - np.round(times * by * rate)).max(initial=0) < MEETS * rate for times, by in zip(keys, stretch)):
            break
    names = _names(clips)
    for clip, name, by in zip(doc.gltf.get("animations", []), names, stretch):
        clip["name"] = name
        if by != 1:
            _stretch(doc, clip, by)
    _shine(doc, set(range(len(doc.gltf.get("materials", [])))), 1 / light)
    parts = [part for mesh in doc.gltf["meshes"] for part in mesh["primitives"]]
    clear = any(material.get("alphaMode") == "BLEND" for material in doc.gltf.get("materials", []))
    return Model(_straight(write_glb_bytes(doc), rate), clear or any("targets" in part or "COLOR_0" in part["attributes"] for part in parts), rate, names, stretch, mirrored, leans)


def _jumps(doc: glb_file.Document) -> bool:
    """Whether a node changes its place, turn or size from one moment to the next."""
    for clip in doc.gltf.get("animations", []):
        for channel in clip["channels"]:
            sampler = clip["samplers"][channel["sampler"]]
            if channel["target"]["path"] != "weights" and sampler.get("interpolation") == "STEP":
                values = shape._read_accessor_raw(doc, sampler["output"])[0]
                if (values != values[0]).any():
                    return True
    return False


def _leans(raw: bytes) -> bool:
    """Whether a node is turned inside of one that is stretched unevenly, at rest or in a clip, or was when a skin was bound to it."""
    body, doc = bounds.Model(raw), read_glb_bytes(raw)
    for clip in [*range(len(body.clips))] or [None]:
        if _askew(body.pose(clip, np.linspace(0, body.clips[clip]["length"] if clip is not None else 0, POSES))[0][:, :, :3, :3]):
            return True
    for skin in doc.gltf.get("skins", []):
        inner = [i for i, node in enumerate(skin["joints"]) if doc.gltf["nodes"][node].get("children")]
        if inner and "inverseBindMatrices" in skin and _askew(shape._read_accessor(doc, skin["inverseBindMatrices"], "MAT4").reshape(-1, 4, 4).swapaxes(1, 2)[inner, :3, :3]):
            return True
    return False


def _askew(turns: np.ndarray) -> bool:
    axes = turns / np.maximum(np.linalg.norm(turns, axis=-2, keepdims=True), 1e-30)
    return np.abs((np.swapaxes(axes, -1, -2) @ axes)[..., [0, 0, 1], [1, 2, 2]]).max(initial=0) > ASKEW


def _names(clips: list[dict[str, Any]]) -> list[str]:
    """Each once, by its last letters too: the importer puts the name of the file before them, and takes the middle out of what gets too long."""
    out: list[str] = []
    for clip in clips:
        wanted, taken = plain_name(clip["name"]) or "motion", {name[-ENDS:].casefold() for name in out}
        out.append(next(one for i in range(1, len(out) + 2) if (one := f"_{wanted}" if i == 1 else f"_{wanted}_{i}")[-ENDS:].casefold() not in taken))
    return out


def _stretch(doc: glb_file.Document, clip: dict[str, Any], by: float) -> None:
    clocks: dict[int, int] = {}
    for sampler in clip["samplers"]:
        if sampler.get("interpolation") == "CUBICSPLINE":  # its tangents are changes in a second
            values, about = shape._read_accessor_raw(doc, sampler["output"])
            values = values.astype("f4").reshape(len(values), -1).copy()
            third = values.reshape(doc.gltf["accessors"][sampler["input"]]["count"], 3, -1)
            third[:, [0, 2]] /= by
            sampler["output"] = _added(doc, values, type=about["type"])
        if sampler["input"] not in clocks:
            times = (np.ravel(shape._read_accessor(doc, sampler["input"], "SCALAR")) * by).astype("f4")
            clocks[sampler["input"]] = _added(doc, times, type="SCALAR", min=[float(times.min())], max=[float(times.max())])
        sampler["input"] = clocks[sampler["input"]]


def _straight(raw: bytes, rate: int) -> bytes:
    """What the importer reads wrongly, as straight keys: a value that stays until the next key changes for it halfway, and of the curves
    of several shapes it takes the numbers of others."""
    doc, changed = _load_glb(raw), False
    for clip in doc.gltf.get("animations", []):
        for channel in clip["channels"]:
            path, given = channel["target"]["path"], clip["samplers"][channel["sampler"]]
            mode, times = given.get("interpolation", "LINEAR"), np.ravel(_read_accessor(doc, given["input"], "SCALAR")).astype(float)
            if mode == "STEP" and path != "weights":
                last = times[1:] - 1 / rate
                more = np.sort(np.concatenate([times, last[last > times[:-1] + MEETS]]))
            elif mode == "CUBICSPLINE" and path == "weights":
                more = np.linspace(times[0], times[-1], max(1, math.ceil((times[-1] - times[0]) * rate - MEETS)) + 1)
            else:
                continue
            channel["sampler"], changed = straight_keys(doc, clip, path, more, np.asarray(_sample_channel(doc, given, path, more), float)), True
    return _dump_glb(doc) if changed else raw


def _added(doc: glb_file.Document, rows: np.ndarray, **about: Any) -> int:
    view = shape._append_buffer_view(doc, np.ascontiguousarray(rows.astype("<f4")).tobytes())
    doc.gltf["accessors"].append({"bufferView": view, "componentType": 5126, "count": len(rows), **about})
    return len(doc.gltf["accessors"]) - 1


def _shine(doc: glb_file.Document, which: set[int], by: float) -> None:
    """Materials that shine by themselves, `by` times as bright."""
    for index in which:
        material = doc.gltf["materials"][index]
        if any(material.get("emissiveFactor", ())):
            extension = material.setdefault("extensions", {}).setdefault(SHINES, {})
            extension["emissiveStrength"] = extension.get("emissiveStrength", 1.0) * by
            if SHINES not in doc.gltf.setdefault("extensionsUsed", []):
                doc.gltf["extensionsUsed"].append(SHINES)


def parts_of_set(raw: bytes, nodes: list[dict[str, Any]], light: float) -> tuple[bytes, list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]]:
    """The model of a set with every thing once, and for each of its nodes where it stands: (its row of `nodes`, places, turns, sizes)."""
    about, doc, shows, out = {node["name"]: node for node in nodes}, read_glb_bytes(raw), set(), []
    for node in doc.gltf["nodes"]:
        said, given = about[node["name"]], node.get("extensions", {}).pop(INSTANCES, None)
        if said.get("model"):
            shows |= {part["material"] for part in doc.gltf["meshes"][node["mesh"]]["primitives"]}
        if given:
            rows = [shape._read_accessor(doc, given["attributes"][key], kind) for key, kind in (("TRANSLATION", "VEC3"), ("ROTATION", "VEC4"), ("SCALE", "VEC3"))]
        else:
            rows = [np.array([node.pop(key, [*rest])], float) for key, rest in (("translation", (0, 0, 0)), ("rotation", (0, 0, 0, 1)), ("scale", (1, 1, 1)))]
        out.append((said, *rows))
        if not node.get("extensions", True):
            del node["extensions"]
    if used := [one for one in doc.gltf.pop("extensionsUsed", []) if one != INSTANCES]:
        doc.gltf["extensionsUsed"] = used
    _shine(doc, shows, 1 / light)
    return write_glb_bytes(doc), out
