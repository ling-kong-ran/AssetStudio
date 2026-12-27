"""A model for an engine that takes its shape as an FBX. That format has no place for metallic and roughness and for most of what else a
glTF material says, so the FBX is made without them and the engine gets the materials beside it (unity/model.py, unreal_materials.py).

    doc = opened(glb)            every surface has a material, and every material a name
    plain(doc, path)             the GLB to make the FBX of; `import_glb.py --materials-apart` says {name in the FBX: index in `doc`}
    marked(doc, path)            the same with everything that is in the model, for a script that says that itself

The engines change some names while they import. Both take `names` for the materials that an engine leaves as they are.
"""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .i18n import tr
from .image_limits import open_texture
from .store import Problem
from .workflow.edits import _read_image_bytes, read_glb, write_glb

MARK = "assetstudio_material"  # says in the GLB for Blender which material this is, see import_glb.py
PLAIN = ("baseColorFactor", "metallicFactor", "roughnessFactor")
KTX = "KHR_texture_basisu"  # nothing here reads these pictures
STORED = ("EXT_texture_webp", "EXT_texture_avif", KTX)  # where a texture names a picture of another kind
SETS = 4  # as many UV sets as the app shows
FILES = {"fbx": {"KHR_texture_transform", "KHR_materials_emissive_strength"}, "usd": {"KHR_texture_transform", "KHR_materials_ior", "KHR_materials_clearcoat"}}  # what these say, too, as Blender writes them
AS_THEY_ARE = {b"\x89PNG": "png", b"\xff\xd8\xff": "jpg"}  # what every engine reads


def opened(glb: Path):
    """The model with a material on every surface: one without looks as glTF says it does. Names are those Blender gives, too."""
    doc = read_glb(glb)
    rows = doc.gltf.setdefault("materials", [])
    if bare := [part for part in surfaces(doc.gltf) if "material" not in part]:
        rows.append({})
        for part in bare:
            part["material"] = len(rows) - 1
    for index, row in enumerate(rows):
        row["name"] = row.get("name") or f"Material_{index}"
    return doc


def marked(doc, path: Path, names: Sequence[str] | None = None) -> Path:
    """The model with its pictures and with the index of every material in it, for an FBX that shows its pictures itself, too."""
    rows = [{**noted(row, {MARK: index}), "name": names[index] if names else row["name"]} for index, row in enumerate(doc.gltf["materials"])]
    return write_glb(replace(doc, gltf={**doc.gltf, "materials": rows}), path)


def noted(row: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    """A material that says more in its extras. glTF allows anything there, programs that read them take only this."""
    return {**row, "extras": {**(said if isinstance(said := row.get("extras"), dict) else {}), **more}}


def each_once(names: Iterable[str], taken: Iterable[str] = ()) -> list[str]:
    """The names with a number where one is there already. Unreal does not tell capitals from small letters."""
    out, known = [], {name.casefold() for name in taken}
    for name in names:
        count, one = 0, name
        while one.casefold() in known:
            count += 1
            one = f"{name}_{count:03d}"
        known.add(one.casefold())
        out.append(one)
    return out


def surfaces(gltf: dict[str, Any]) -> list[dict[str, Any]]:
    return [part for mesh in gltf.get("meshes", []) for part in mesh["primitives"]]


def colored(gltf: dict[str, Any]) -> set[int]:
    """The materials of surfaces whose points have colours."""
    return {part["material"] for part in surfaces(gltf) if "COLOR_0" in part["attributes"]}


def plain(doc, path: Path, names: Sequence[str] | None = None) -> Path:
    """The model without its pictures, for the engine gets those otherwise, and with the index of every material in it."""
    rows = [{"name": names[index] if names else row["name"], "pbrMetallicRoughness": {key: value for key, value in row.get("pbrMetallicRoughness", {}).items() if key in PLAIN},
             **({"alphaMode": row["alphaMode"]} if "alphaMode" in row else {}), "extras": {MARK: index}} for index, row in enumerate(doc.gltf["materials"])]
    left = {key: value for key, value in doc.gltf.items() if key not in ("textures", "images", "samplers")} | {"materials": rows}
    # Blender refuses a file that asks for something it does not know, also where only the pictures that are gone needed it.
    gone = extensions(doc.gltf) - extensions(left)
    lists = {key: [name for name in left.pop(key, []) if name not in gone] for key in ("extensionsUsed", "extensionsRequired")}
    return write_glb(replace(doc, gltf={**left, **{key: names for key, names in lists.items() if names}}), path)


def extensions(value: Any) -> set[str]:
    """The names of all extensions that are used in a part of a glTF file."""
    if isinstance(value, list):
        return set().union(*map(extensions, value))
    if not isinstance(value, dict):
        return set()
    return {*(value.get("extensions") or {}), *set().union(*(extensions(row) for key, row in value.items() if key != "extras"))}


def shown(about: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every picture a material names, and what the material calls it."""
    for key, value in about.items():
        if isinstance(value, dict) and key != "extras":
            if "index" in value:
                yield key, value
            yield from shown(value)


def lies(use: dict[str, Any]) -> tuple[int, tuple[float, float], tuple[float, float], float]:
    """How a picture lies on a surface, as glTF counts: its UV set, its scale, its offset and its turn."""
    change = use.get("extensions", {}).get("KHR_texture_transform", {})
    return change.get("texCoord", use.get("texCoord", 0)), tuple(change.get("scale", (1, 1))), tuple(change.get("offset", (0, 0))), change.get("rotation", 0)


def differences(gltf: dict[str, Any], title: str, engine: str, known: set[str], more: dict[int, set[str]] | None = None) -> list[str]:
    """What to say of the materials that look other than in the app, for an engine whose importer knows these extensions. `more`: what else it
    does not show, by the index of the material."""
    names = _lost(gltf, known, more or {})
    return [tr("{model} 的这些材质用到了 {engine} 的导入器没有的效果，看起来会和应用里不同：{names}。", model=title, engine=engine, names=names)] if names else []


def unsaid(gltf: dict[str, Any], title: str, kind: str) -> list[str]:
    """The same for a file of one of these FILES."""
    names = _lost(gltf, FILES[kind], {})
    return [tr("{format} 文件里写不下「{model}」这些材质的部分效果，用它导入时看起来会和应用里不同：{names}。", model=title, format=kind.upper(), names=names)] if names else []


def _lost(gltf: dict[str, Any], known: set[str], more: dict[int, set[str]]) -> str:
    names = []
    for index, row in enumerate(gltf.get("materials", [])):
        if lost := {*extensions(row)} - known | {f"TEXCOORD_{at}" for _, use in shown(row) if (at := lies(use)[0]) >= SETS} | more.get(index, set()):
            names.append(f"{row.get('name') or f'Material_{index}'} ({', '.join(sorted(lost))})")
    return "、".join(names)


def image_of(texture: dict[str, Any]) -> int | None:
    """The picture to take of a texture that may name the same one in several kinds."""
    kinds = {key: row["source"] for key, row in texture.get("extensions", {}).items() if key in STORED}
    if "source" in texture:
        kinds.pop(KTX, None)
    return next((kinds[key] for key in STORED if key in kinds), texture.get("source"))


def picture(doc, image: int, title: str) -> tuple[bytes, str]:
    """A picture of the model as PNG or JPEG, and the ending of its name."""
    if image is None:  # the texture names one of a kind that is not STORED, and no other
        raise _unreadable(title)
    raw = bytes(_read_image_bytes(doc, image))
    ending = next((end for begin, end in AS_THEY_ARE.items() if raw.startswith(begin)), None)
    if ending:
        return raw, ending
    with _decoded(raw, title) as other:
        return png(other), "png"


def light(raw: bytes, title: str) -> np.ndarray:
    """The red, green and blue of a picture of the model, from 0 to 255."""
    with _decoded(raw, title) as picture:
        if picture.mode.startswith("I;16"):  # grey with 16 bits, which Pillow would cut off at 255
            return np.repeat(np.asarray(picture)[..., None] / 257, 3, axis=2)
        return np.asarray(picture.convert("RGB")).astype(float)


@contextmanager
def _decoded(raw: bytes, title: str) -> Iterator[Image.Image]:
    try:
        with open_texture(raw) as picture:
            yield picture
    except ValueError as exc:
        raise Problem(422, str(exc), code="SCENE_PICTURE") from exc
    except OSError as exc:
        raise _unreadable(title) from exc


def _unreadable(title: str) -> Problem:
    return Problem(422, tr("模型「{name}」里有一张贴图的格式游戏引擎用不了，也没法转换。请先把它的贴图转成 PNG 或 JPEG。", name=title), code="SCENE_PICTURE")


def png(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()
