"""Bind a local GLB material edit to one exact source revision, node and primitive.

An instance here is a glTF node, including all its GPU instances. A shared
edit addresses a material index, never a displayed name or matching colour.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

from PIL import Image

from . import glb_file, materials_apart, storage
from .i18n import tr
from .image_limits import open_texture
from .input_checks import InputError, validate_finite_float, validate_vec
from .store import file_digest, inspect_glb_document
from .workflow.edits import read_glb, write_glb

_PBR = "pbrMetallicRoughness"
_PBR_SLOTS = ("baseColorTexture", "metallicRoughnessTexture")
SLOTS = (*_PBR_SLOTS, "normalTexture", "occlusionTexture", "emissiveTexture")
# glTF 2.0 defines these values for omitted material properties, including a bare primitive.
_DEFAULTS = {
    "baseColorFactor": [1., 1., 1., 1.], "metallicFactor": 1., "roughnessFactor": 1.,
    "emissiveFactor": [0., 0., 0.], "alphaMode": "OPAQUE", "alphaCutoff": .5, "doubleSided": False,
}


def _bad(field: str) -> InputError:
    return InputError(tr("GLB 材质绑定无效，请检查 {field}", field=field))


def _item(rows, index, field):
    if not isinstance(rows, list) or type(index) is not int or not 0 <= index < len(rows) or not isinstance(rows[index], dict):
        raise _bad(f"{field}[{index}]")
    return rows[index]


def _part(gltf, binding):
    return gltf["meshes"][binding["mesh"]]["primitives"][binding["primitive"]]


def _bindings(gltf):
    """Keep node indices from the file, including nodes outside the active scene."""
    nodes = gltf.get("nodes", [])
    if not isinstance(nodes, list):
        raise _bad("nodes")
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise _bad(f"nodes[{i}]")
        if "mesh" not in node:
            continue
        mi = node["mesh"]
        parts = _item(gltf.get("meshes"), mi, "meshes").get("primitives")
        if not isinstance(parts, list) or not parts:
            raise _bad(f"meshes[{mi}].primitives")
        for j, part in enumerate(parts):
            if not isinstance(part, dict):
                raise _bad(f"meshes[{mi}].primitives[{j}]")
            if "material" in part:
                _item(gltf.get("materials"), part["material"], "materials")
            yield {"node": i, "mesh": mi, "primitive": j, "material": part.get("material")}


def section(material, key):
    if key in materials_apart.PLAIN or key in _PBR_SLOTS:
        return material.get(_PBR, {})
    return material


def check_source(source: Path, digest: str):
    if file_digest(source) != digest:
        raise InputError(tr("源模型已变化，请重新选择要修改的表面"))


def inventory(source: Path) -> dict[str, Any]:
    """Read just the checked JSON for the inventory, without decoding any textures."""
    digest = file_digest(source)
    gltf = inspect_glb_document(source)
    surfaces = []
    for row in _bindings(gltf):
        index = row["material"]
        mat = gltf["materials"][index] if index is not None else {}
        if not isinstance(mat.get(_PBR, {}), dict):
            raise _bad(f"materials[{index}].{_PBR}")
        names = gltf["nodes"][row["node"]].get("name", ""), mat.get("name", "")
        if not all(isinstance(name, str) for name in names):
            raise _bad(f"nodes[{row['node']}].name / materials[{index}].name")
        surfaces.append({
            **row, "nodeName": names[0], "materialName": names[1],
            "variantMaterials": sorted(_variant_indices(gltf, _part(gltf, row))),
            "factors": {k: _factor(k, section(mat, k).get(k, v)) for k, v in _DEFAULTS.items()},
            "textures": [k for k in SLOTS if k in section(mat, k)],
        })
    check_source(source, digest)
    return {"sha256": digest, "surfaces": surfaces}


def _keys(values, allowed, field):
    if not isinstance(values, dict) or any(k not in allowed for k in values):
        raise InputError(tr("{field} 只接受以下字段：{keys}", field=field, keys=", ".join(allowed)))


def _factor(key, value):
    if key in ("emissiveFactor", "baseColorFactor"):
        return validate_vec(value, len(_DEFAULTS[key]), 0, 1, key)
    if key == "alphaMode":
        if value not in ("OPAQUE", "MASK", "BLEND"):
            raise InputError(tr("alphaMode 必须是 OPAQUE、MASK 或 BLEND"))
        return value
    if key == "doubleSided":
        if not isinstance(value, bool):
            raise InputError(tr("doubleSided 必须是布尔值"))
        return value
    return validate_finite_float(value, 0, math.inf if key == "alphaCutoff" else 1, key)


def _picture_type(slot: str, raw: bytes) -> str:
    try:
        if not isinstance(raw, bytes):
            raise TypeError(slot)
        with open_texture(raw, formats=("PNG", "JPEG")) as picture:
            mime = Image.MIME[picture.format]
            picture.verify()
        # verify checks the PNG container, not the actual decoded pixels (especially for JPEG).
        with open_texture(raw, formats=("PNG", "JPEG")) as picture:
            picture.load()
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    except (OSError, SyntaxError, TypeError, Image.DecompressionBombError) as exc:
        raise InputError(tr("{slot} 需要可读取的 PNG 或 JPEG 贴图", slot=slot)) from exc
    return mime


def _image(doc: glb_file.Document, mime: str, raw: bytes) -> int:
    gltf = doc.gltf
    if doc.has_bin:
        buffers = gltf.get("buffers")
        if "uri" in _item(buffers, 0, "buffers") or len(doc.bin_data) < buffers[0]["byteLength"]:
            raise _bad("buffers[0]")
        views = gltf.setdefault("bufferViews", [])
        image = {"mimeType": mime, "bufferView": len(views)}
        views.append({"buffer": 0, "byteOffset": doc.append(raw), "byteLength": len(raw)})
    else:
        # A GLB with embedded data URIs need not own buffer zero. Do not renumber its accessors.
        image = {"uri": f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")}
    images = gltf.setdefault("images", [])
    images.append(image)
    return len(images) - 1


def _check_uv(gltf, binding, slot, affected):
    if not isinstance(binding, dict):
        raise _bad(slot)
    try:
        uv = materials_apart.lies(binding)[0]
    except (AttributeError, TypeError) as exc:
        raise _bad(f"{slot}.extensions.KHR_texture_transform") from exc
    if type(uv) is not int or uv < 0:
        raise _bad(f"{slot}.texCoord")
    key = f"TEXCOORD_{uv}"
    for row in affected:
        attributes = _part(gltf, row).get("attributes", {})
        field = f"nodes[{row['node']}].mesh.primitives[{row['primitive']}].{key}"
        if not isinstance(attributes, dict):
            raise _bad(field)
        coords = _item(gltf.get("accessors"), attributes.get(key), field)
        positions = _item(gltf.get("accessors"), attributes.get("POSITION"), "POSITION")
        if (coords.get("type") != "VEC2" or type(coords.get("count")) is not int or coords["count"] <= 0
                or coords["count"] != positions.get("count")):
            raise _bad(field)


def _texture(doc, target, slot, raw, mime):
    textures = doc.gltf.setdefault("textures", [])
    binding = target.get(slot, {})
    texture = {}
    if slot in target:
        texture = deepcopy(_item(textures, binding.get("index"), "textures"))
        # A decoder preferring an optional compressed alternative must not show the old picture.
        if "extensions" in texture:
            for name in materials_apart.STORED:
                texture["extensions"].pop(name, None)
            if not texture["extensions"]:
                del texture["extensions"]
    texture["source"] = _image(doc, mime, raw)
    target[slot] = {**binding, "index": len(textures)}
    textures.append(texture)


def _variant_indices(gltf, part):
    variants = part.get("extensions", {}).get("KHR_materials_variants", {})
    if not isinstance(variants, dict) or not isinstance(variants.get("mappings", []), list):
        raise _bad("KHR_materials_variants.mappings")
    result = set()
    for mapping in variants.get("mappings", []):
        index = mapping.get("material") if isinstance(mapping, dict) else None
        _item(gltf.get("materials"), index, "KHR_materials_variants.mappings.material")
        result.add(index)
    return result


def _copy_channels(gltf, collection, source, target):
    """An animation pointer follows a specific mesh or material index, unlike node transforms."""
    if source is None:
        return
    for animation in gltf.get("animations", []):
        channels = animation.get("channels", [])
        for channel in tuple(channels):
            pointer = channel["target"].get("extensions", {}).get("KHR_animation_pointer")
            if pointer is None:
                continue
            path = pointer["pointer"].split("/")
            if path[:3] == ["", collection, str(source)]:
                path[2] = str(target)
                copy = deepcopy(channel)
                copy["target"]["extensions"]["KHR_animation_pointer"]["pointer"] = "/".join(path)
                channels.append(copy)


def _split(gltf, row, uses, material):
    """Copy only the descriptors being edited. Mesh buffers, skins and morph targets stay shared."""
    mesh = row["mesh"]
    if any(r["node"] != row["node"] and r["mesh"] == mesh for r in uses):
        row["mesh"] = len(gltf["meshes"])
        gltf["meshes"].append(deepcopy(gltf["meshes"][mesh]))
        gltf["nodes"][row["node"]]["mesh"] = row["mesh"]
        _copy_channels(gltf, "meshes", mesh, row["mesh"])
    materials = gltf.setdefault("materials", [])
    _copy_channels(gltf, "materials", row["material"], len(materials))
    row["material"] = len(materials)
    _part(gltf, row)["material"] = len(materials)
    materials.append(material)


def _publish(doc, source, digest, target):
    check_target(target)
    meta = len(json.dumps(doc.gltf, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
    extra = sum(8 + len(chunk) for _, chunk in doc.extra_chunks)
    storage.need_room(target.parent, 20 + meta + (-meta % 4) + (8 + len(doc.bin_data) if doc.has_bin else 0) + extra)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        write_glb(doc, staged)
        if inspect_glb_document(staged) != doc.gltf:
            raise _bad("GLB")
        result = file_digest(staged)
        check_source(source, digest)
        publish(staged, target)
        return result
    finally:
        staged.unlink(missing_ok=True)


def check_target(target):
    if target.exists() or target.is_symlink():
        raise InputError(tr("请使用新路径保存修改后的模型"))


def publish(staged: Path, target: Path):
    """Exclusive, same-volume publication. Windows rename never overwrites, even on a non-NTFS volume."""
    if os.name == "nt":
        staged.rename(target)
    else:
        os.link(staged, target)


@dataclass
class Selection:
    index: int | None
    material: dict
    uses: list[dict]
    affected: list[dict]
    patch: dict
    mime: dict[str, str]


def address(gltf, node, primitive, scope) -> Selection:
    """Resolve the same binding for a new edit and for replay of its archived indices."""
    if scope not in ("instance", "shared"):
        raise InputError(tr("scope 必须是 instance 或 shared"))
    uses = list(_bindings(gltf))
    row = next((r for r in uses if r["node"] == node and r["primitive"] == primitive), None)
    if type(node) is not int or type(primitive) is not int or row is None:
        raise _bad(f"nodes[{node}].mesh.primitives[{primitive}]")
    index = row["material"]
    material = deepcopy(gltf["materials"][index]) if index is not None else {}
    if scope == "shared":
        if index is None:
            raise InputError(tr("这个图元没有材质索引，不能按共享材质修改"))
        affected = []
        for use in uses:
            if use["material"] == index:
                affected.append(use)
            elif index in _variant_indices(gltf, _part(gltf, use)):
                affected.append({**use, "variantMaterial": index})
    else:
        affected = [row]
    if not isinstance(material.get(_PBR, {}), dict):
        raise _bad(_PBR)
    return Selection(index, material, uses, affected, {}, {})


def properties(patch):
    _keys(patch, _DEFAULTS, "patch")
    return {key: _factor(key, value) for key, value in patch.items()}


def select(gltf, node, primitive, scope, patch, textures) -> Selection:
    """The two delivery formats must agree about every affected primitive and property."""
    chosen = address(gltf, node, primitive, scope)
    chosen.patch = properties(patch)
    _keys(textures, SLOTS, "textures")
    if not patch and not textures:
        raise InputError(tr("请选择要修改的材质属性或贴图"))
    for slot, raw in textures.items():
        target = section(chosen.material, slot)
        binding = target.get(slot, {})
        _check_uv(gltf, binding, slot, chosen.affected)
        if slot in target:
            _item(gltf.get("textures"), binding.get("index"), "textures")
        chosen.mime[slot] = _picture_type(slot, raw)
    return chosen


def attach(gltf, chosen, scope):
    if scope == "shared":
        gltf["materials"][chosen.index] = chosen.material
    else:
        _split(gltf, chosen.affected[0], chosen.uses, chosen.material)


def apply(source: Path, target: Path, *, expected_sha256: str, node: int, primitive: int,
          scope: Literal["instance", "shared"], patch: dict, textures: dict[str, bytes]) -> dict[str, Any]:
    """Produce a new GLB, retaining every unrelated buffer view and image byte for byte."""
    check_source(source, expected_sha256)
    check_target(target)
    doc = read_glb(source)
    gltf = doc.gltf
    chosen = select(gltf, node, primitive, scope, patch, textures)
    material = chosen.material
    attach(gltf, chosen, scope)
    if any(k in patch for k in materials_apart.PLAIN) or any(k in textures for k in _PBR_SLOTS):
        material.setdefault(_PBR, {})
    for key, value in chosen.patch.items():
        section(material, key)[key] = value
    for slot, raw in textures.items():
        _texture(doc, section(material, slot), slot, raw, chosen.mime[slot])
    invalidated = []
    extras = material.get("extras")
    if isinstance(extras, dict):
        stale = ["studioTile", "studioSource"]
        # Baked projection coordinates and maps survive scalar edits. A replaced projected map
        # can no longer certify that all relevant channels came from the same bake.
        if (textures.keys() & {"metallicRoughnessTexture", "normalTexture", "occlusionTexture"}
                or "baseColorTexture" in textures and "albedo" in extras.get("studioBake", {})):
            stale.append("studioBake")
        for key in stale:
            if key in extras:
                invalidated.append(key)
                del extras[key]
        if invalidated and not extras:
            del material["extras"]
    digest = _publish(doc, source, expected_sha256, target)
    return {"sha256": digest, "affected": chosen.affected, "invalidated": invalidated}
