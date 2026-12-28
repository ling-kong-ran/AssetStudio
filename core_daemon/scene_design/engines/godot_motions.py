"""The motions of a model as files of their own for Godot, whose time line plays clips as they are: every speed, and a clip that goes round,
is one of its own there. Such a file has the nodes of the model and hardly any surface, and is imported as an animation library."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ...motion_edit import _CHANNEL_TYPES, _load_glb, _read_accessor
from ... import glb_file
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from ..glb import Glb

STANDING = ("standing",)  # instead of (speed, loop): the first pose of a clip, for the time before it begins


def bone_name(name: str) -> str:
    """As Godot writes the name of a bone."""
    return name.replace(":", "_").replace("/", "_")


def one_name_each(raw: bytes, written: Callable[[str], str] = bone_name) -> bytes:
    """The model with the names of its nodes changed where two are the same once an engine has `written` them. The first of them keeps
    it, as the app counts them; the engine would do the same in another order."""
    doc = read_glb_bytes(raw)
    nodes, scenes = doc.gltf.get("nodes") or [], doc.gltf.get("scenes") or [{}]
    order, todo = [], list(reversed(scenes[doc.gltf.get("scene", 0)].get("nodes", [])))
    while todo:
        order.append(node := todo.pop())
        todo += reversed(nodes[node].get("children", []))
    taken = {written(node.get("name", "")) for node in nodes}
    seen, changed = set(), False
    for node in (nodes[i] for i in order):
        if not (name := node.get("name")):
            continue
        if written(name) in seen:
            node["name"] = next(one for i in range(2, len(nodes) + 2) if written(one := f"{name}_{i}") not in taken)
            taken.add(written(node["name"]))
            changed = True
        seen.add(written(node["name"]))
    return write_glb_bytes(doc) if changed else raw


def _plain(name: str) -> str:
    """Without what Godot takes out of the name of a clip."""
    return " ".join("".join(" " if c in '.:@/"%,[' else c for c in name).split())


def clip_names(clips: list[dict[str, Any]], uses: Iterable[tuple[int, tuple]]) -> tuple[list[str], dict[tuple[int, tuple], str]]:
    """What the clips of a model are called, and what the ways are called in which the scene plays them: `uses`, (clip, (speed, loop)
    or STANDING). A clip that is played as it is needs no other name."""
    taken: set[str] = set()

    def once(wanted: str) -> str:
        name = next(one for i in range(1, len(taken) + 2) if (one := wanted if i == 1 else f"{wanted} {i}") not in taken)
        taken.add(name)
        return name

    whole = [once(_plain(clip["name"]) or "motion") for clip in clips]
    ways = {}
    for clip, way in sorted(set(uses), key=str):
        if way == STANDING:
            ways[clip, way] = once(f"{whole[clip]} (standing)")
        elif way == (1, False):
            ways[clip, way] = whole[clip]
        else:
            speed, loop = way
            ways[clip, way] = once(" ".join(filter(None, (whole[clip], f"x{speed:g}".replace(".", "_") if speed != 1 else "", "loop" if loop else ""))))
    return whole, ways


def library(raw: bytes, clips: dict[str, tuple[int, tuple]]) -> bytes:
    """A GLB with the nodes, bones and shapes of the model and these clips by their names, each a clip of the model played in one way."""
    source, out = _load_glb(raw), Glb()
    gltf = source.gltf
    out.doc = {"asset": {"version": "2.0"}, "scene": gltf.get("scene", 0), "scenes": copy.deepcopy(gltf["scenes"]),
               "nodes": [{key: node[key] for key in ("name", "children", "matrix", "translation", "rotation", "scale", "mesh", "skin", "weights") if key in node} for node in gltf["nodes"]]}
    known: dict[Any, int] = {}

    def numbers(index: int, kind: str) -> int:
        if index not in known:
            known[index] = out.accessor(_read_accessor(source, index, kind).astype("f4"))
        return known[index]

    if gltf.get("skins"):
        out.doc["skins"] = [{**{key: skin[key] for key in ("name", "joints", "skeleton") if key in skin},
                             **({"inverseBindMatrices": _matrices(out, _read_accessor(source, skin["inverseBindMatrices"], "MAT4"))} if "inverseBindMatrices" in skin else {})}
                            for skin in gltf["skins"]]
    if gltf.get("meshes"):
        skinned = {node["mesh"] for node in gltf["nodes"] if "mesh" in node and "skin" in node}
        out.doc["meshes"] = [_speck(out, mesh, i in skinned) for i, mesh in enumerate(gltf["meshes"])]

    def clip(index: int, name: str, way: tuple) -> dict[str, Any]:
        given = gltf["animations"][index]
        samplers = []
        for channel in given["channels"]:
            sampler, path = given["samplers"][channel["sampler"]], channel["target"]["path"]
            samplers.append(_sampler(source, out, numbers, sampler, path, way, known))
        return {"name": name, "samplers": samplers, "channels": [{"sampler": i, "target": {k: c["target"][k] for k in ("node", "path") if k in c["target"]}} for i, c in enumerate(given["channels"])]}

    out.doc["animations"] = [clip(index, name, way) for name, (index, way) in clips.items()]
    out.doc["buffers"] = [{"byteLength": len(out.data)}]
    return write_glb_bytes(glb_file.Document(out.doc, bytes(out.data), True, []))


def _sampler(source, out: Glb, numbers, sampler: dict[str, Any], path: str, way: tuple, known: dict[Any, int]) -> dict[str, Any]:
    kind = _CHANNEL_TYPES[path]
    if way == STANDING:
        times, values = _read_accessor(source, sampler["input"], "SCALAR"), _read_accessor(source, sampler["output"], kind)
        row = len(values) // len(times)  # a spline has tangents beside the value, and shapes have a value each
        first = values[:row] if sampler.get("interpolation") != "CUBICSPLINE" else values[row // 3:2 * row // 3]
        return {"input": _clock(out, np.zeros(1)), "output": out.accessor(first.astype("f4")), "interpolation": "STEP"}
    speed = way[0]
    key = (sampler["input"], speed)
    if key not in known:
        times = np.ravel(_read_accessor(source, sampler["input"], "SCALAR")).astype("f4") / speed
        known[key] = _clock(out, times)
    made = {"input": known[key], "interpolation": sampler.get("interpolation", "LINEAR")}
    if made["interpolation"] != "CUBICSPLINE" or speed == 1:
        return {**made, "output": numbers(sampler["output"], kind)}
    values = _read_accessor(source, sampler["output"], kind).astype("f4").copy()  # its tangents are changes in a second
    third = values.reshape(len(_read_accessor(source, sampler["input"], "SCALAR")), 3, -1)
    third[:, [0, 2]] *= speed
    return {**made, "output": out.accessor(values)}


def _clock(out: Glb, times: np.ndarray) -> int:
    index = out.accessor(times.astype("f4"))
    out.doc["accessors"][index] |= {"min": [float(times[0])], "max": [float(times[-1])]}
    return index


def _matrices(out: Glb, rows: np.ndarray) -> int:
    index = out.accessor(np.ravel(rows).astype("f4"))
    out.doc["accessors"][index] |= {"type": "MAT4", "count": len(rows)}
    return index


def _speck(out: Glb, mesh: dict[str, Any], skinned: bool) -> dict[str, Any]:
    """One triangle without a size, with as many shapes as the mesh has."""
    spot = out.accessor(np.zeros((3, 3), "f4"), extent=True)
    attributes = {"POSITION": spot}
    if skinned:
        attributes |= {"JOINTS_0": out.accessor(np.zeros((3, 4), "u1")), "WEIGHTS_0": out.accessor(np.tile(np.array([1, 0, 0, 0], "f4"), (3, 1)))}
    targets = len(mesh["primitives"][0].get("targets", []))
    part = {"attributes": attributes, **({"targets": [{"POSITION": spot}] * targets} if targets else {})}
    return {"primitives": [part], **{key: mesh[key] for key in ("name", "weights") if key in mesh},
            **({"extras": {"targetNames": mesh["extras"]["targetNames"]}} if "targetNames" in (mesh.get("extras") or {}) else {})}
