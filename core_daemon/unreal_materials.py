"""The materials of a model for Unreal: a GLB with nothing else in it, which the editor's own importer reads. The model itself comes as an
FBX, whose importer leaves out metallic, roughness, occlusion, transparency and what else such a file has no place for.
bridges/materials/unreal/unreal_materials.py brings them in, and says what it adds to them there."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from .engine_place import RESERVED, bridge_scripts
from .materials_apart import STORED, colored, each_once, extensions, image_of, lies, picture, shown, surfaces
from .workflow.edits import _read_image_bytes, read_glb, write_glb
from .workflow.shape import _append_buffer_view, _read_accessor

SCRIPT = "unreal_materials.py"
NOT_IN_SLOTS = ".,/`%:"  # what the FBX importer of Unreal replaces, and what it takes for the end of a namespace
NOT_IN_ASSETS = NOT_IN_SLOTS + "\"' |&!~@#(){}[]=;^$\\*?<>\n\r\t"
NOT_ALONE = RESERVED | {"none"}  # for Unreal the last means that there is no name
NUMBERED = re.compile(r"_skin[-+\d]+$", re.IGNORECASE)  # at the end of a material, its importers read a place in the order of the slots into this, and take it off
COLORS = {"baseColorTexture", "emissiveTexture", "sheenColorTexture", "specularColorTexture", "diffuseTexture", "specularGlossinessTexture"}  # of glTF, stored as sRGB
NORMALS = {"normalTexture", "clearcoatNormalTexture"}
# What the materials of its importer have a place for.
KNOWN = {"KHR_texture_transform", *(f"KHR_materials_{name}" for name in ("unlit", "emissive_strength", "ior", "specular", "clearcoat", "sheen", "transmission", "pbrSpecularGlossiness"))}


def script() -> Path:
    return bridge_scripts() / "materials" / "unreal" / SCRIPT


def _clean(name: str, without: str) -> str:
    name = "".join("_" if letter in without else letter for letter in name)
    return f"{name}_" if name.casefold() in NOT_ALONE else name


def _asset(name: str) -> str:
    name = _clean(name, NOT_IN_ASSETS)
    return f"{name}_" if NUMBERED.search(name) else name


def laid_out(doc):
    """The model with its pictures where they are, said so that Unreal lays them there. Pictures of bumps come on the first UV set, and what
    was there on another: Unreal knows which way a surface runs along the first set only, and lights the bumps on any other from the wrong
    side. So it does where a picture is turned or mirrored on its set: there the bumps, and what lies as they do, get a set of their own, on
    which it is neither. And its importer turns pictures the wrong way when the turn is below zero, so none is."""
    doc = replace(doc, gltf=(gltf := copy.deepcopy(doc.gltf)), bin_data=bytes(doc.bin_data))
    laid: dict[tuple[Any, ...], int] = {}

    def place(uvs: int, sizes: tuple[float, float], offset: tuple[float, float], turn: float) -> int:
        if (key := (uvs, sizes, offset, turn)) not in laid:
            cos, sin = math.cos(turn), math.sin(turn)
            rows = (_read_accessor(doc, uvs, "VEC2") * sizes @ np.array([[cos, -sin], [sin, cos]]) + offset).astype("<f4")
            gltf["accessors"].append({"bufferView": _append_buffer_view(doc, rows.tobytes()), "componentType": 5126, "count": len(rows), "type": "VEC2"})
            laid[key] = len(gltf["accessors"]) - 1
        return laid[key]

    for index, row in enumerate(gltf.get("materials", [])):
        if "normalTexture" not in row:
            continue
        at, sizes, offset, turn = there = lies(row["normalTexture"])
        parts, straight = [part["attributes"] for part in surfaces(gltf) if part.get("material") == index], []
        if turn or min(sizes) < 0:
            moved = {0: next(free for free in count(1) if not any(f"TEXCOORD_{free}" in about for about in parts))}
            straight = [use for _, use in shown(row) if lies(use) == there]
            for about in parts:
                first, uvs = about.get("TEXCOORD_0"), about.get(f"TEXCOORD_{at}")
                if first is not None:
                    about |= {f"TEXCOORD_{number}": about.get(f"TEXCOORD_{number}", first) for number in range(1, moved[0] + 1)}  # Blender stops at a gap
                if uvs is not None:
                    about["TEXCOORD_0"] = place(uvs, sizes, offset, turn)
        elif at:
            moved = {0: at, at: 0}
            for about in parts:
                sets = {name: about.pop(name, None) for name in ("TEXCOORD_0", f"TEXCOORD_{at}")}
                about |= {name: uvs for name, uvs in zip(sets, reversed(sets.values())) if uvs is not None}
        else:
            continue
        for said in [_says_set(use) for _, use in shown(row) if not any(use is one for one in straight)]:
            said["texCoord"] = moved.get(said.get("texCoord", 0), said.get("texCoord", 0))
        for use in straight:
            use["texCoord"] = 0
            del use["extensions"]["KHR_texture_transform"]
    for where in [use.get("extensions", {}).get("KHR_texture_transform", {}) for row in gltf.get("materials", []) for _, use in shown(row)]:
        if "rotation" in where:
            where["rotation"] %= math.tau
    return doc


def _says_set(use: dict[str, Any]) -> dict[str, Any]:
    """The part of what a material says of a picture that names the UV set."""
    where = use.get("extensions", {}).get("KHR_texture_transform", {})
    return where if "texCoord" in where else use


def readable(doc, title: str):
    """The model with its pictures as PNG or JPEG, for the importer of glTF in Unreal reads no others and says nothing of that."""
    gltf = copy.deepcopy(doc.gltf)
    textures = [gltf["textures"][index] for index in sorted({use["index"] for row in gltf.get("materials", []) for _, use in shown(row)})]
    for texture in textures:
        texture["source"] = image_of(texture)
        for kind in STORED:
            texture.get("extensions", {}).pop(kind, None)
    doc = replace(doc, gltf=gltf, bin_data=bytes(doc.bin_data))
    for index in {texture["source"] for texture in textures}:
        raw, ending = picture(doc, index, title)
        if raw != bytes(_read_image_bytes(doc, index)):
            gltf["images"][index] = {"bufferView": _append_buffer_view(doc, raw)}
        gltf["images"][index]["mimeType"] = "image/png" if ending == "png" else "image/jpeg"
    for key in ("extensionsUsed", "extensionsRequired"):
        if names := [name for name in gltf.pop(key, []) if name not in STORED or name in extensions(gltf.get("textures", []))]:
            gltf[key] = names
    return doc


def slots(doc) -> list[str]:
    """What the materials of the model are called in the FBX, so that the slots of its meshes have the same names. Those of a mesh that has
    bones or moves, Unreal names like assets."""
    if not (doc.gltf.get("skins") or doc.gltf.get("animations")):
        return each_once(_clean(row["name"], NOT_IN_SLOTS) for row in doc.gltf["materials"])
    names = [_clean(row["name"], NOT_IN_ASSETS) for row in doc.gltf["materials"]]
    if not all(map(NUMBERED.search, names)):  # its importer refuses a model in which some are numbered and others are not
        names = map(_asset, names)
    return each_once(names)


def write(doc, names: dict[str, int], path: Path, *, title: str, bones: bool) -> list[dict[str, Any]]:
    """Writes the GLB. `names`: {what a material is called in the FBX: its index in the model}. Returns for each {slot, asset, more}: the
    slot it belongs in, what its asset is called, and whether it needs what those of the importer have not. `bones`: the meshes have some."""
    gltf, painted = doc.gltf, colored(doc.gltf)
    names = dict(sorted(names.items(), key=lambda row: row[1]))  # a picture that several share is called after the first of them
    # What the FBX importer calls the meshes. An asset of another kind cannot have the name of one.
    meshes = ["model", "model_Skeleton", "model_PhysicsAsset", *(f"model_{_clean(node.get('name', ''), NOT_IN_ASSETS)}" for node in gltf.get("nodes", []))]
    assets = each_once(map(_asset, names), meshes)
    rows = [{**copy.deepcopy(gltf["materials"][index]), "name": asset} for index, asset in zip(names.values(), assets)]
    samplers, textures, images, views, data, made, stored = [], [], [], [], bytearray(), {}, {}
    for row in rows:
        for role, said in shown(row):
            kind = "color" if role in COLORS else "normal" if role in NORMALS else "data"  # a picture is read as one of them
            source = gltf["textures"][said["index"]]
            key = image_of(source), source.get("sampler"), kind
            if key not in made:
                if key[0] not in stored:
                    raw, ending = picture(doc, key[0], title)
                    views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
                    data += raw + bytes(-len(raw) % 4)
                    stored[key[0]] = {"bufferView": len(views) - 1, "mimeType": "image/png" if ending == "png" else "image/jpeg"}
                called = each_once([f"{row['name']}_{role.removesuffix('Texture')}"], [*meshes, *assets, *(one["name"] for one in textures)])[0]
                images.append({**stored[key[0]], "name": called})
                textures.append({"source": len(images) - 1, "name": called})
                if key[1] is not None:
                    samplers.append(gltf["samplers"][key[1]])
                    textures[-1]["sampler"] = len(samplers) - 1
                made[key] = len(textures) - 1
            said["index"] = made[key]
    used = sorted(extensions(rows))
    lists = {"materials": rows, "textures": textures, "images": images, "samplers": samplers, "bufferViews": views, "extensionsUsed": used,
             "buffers": [{"byteLength": len(data)}] if data else []}
    write_glb(replace(doc, gltf={"asset": {"version": "2.0"}, **{key: value for key, value in lists.items() if value}}, bin_data=data, has_bin=bool(data), extra_chunks=[]), path)
    return [{"slot": name, "asset": row["name"], "more": bones or index in painted or row.get("alphaMode") == "BLEND"} for (name, index), row in zip(names.items(), rows)]


def pictures(glb: Path, names: Iterable[str], folder: Path) -> dict[str, Path]:
    """Those of its pictures with these names, as files: {name: file}."""
    doc, out = read_glb(glb), {}
    for index, image in enumerate(doc.gltf.get("images", [])):
        if image["name"] in names:
            raw, ending = picture(doc, index, image["name"])
            out[image["name"]] = folder / f"{image['name']}.{ending}"
            out[image["name"]].write_bytes(raw)
    return out
