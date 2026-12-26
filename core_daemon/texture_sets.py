"""The materials of a GLB as sets of pictures that `deliver.pack_engine_textures` can write for an engine.

One set for every material that looks different, however much two of them share. A set names its pictures (`files`, and in `channels` which
part of a picture it is), what glTF multiplies each of them with (`scalars`, also where there is no picture), and how each lies (`lies`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from . import materials_apart


def seen_through(material: dict[str, Any]) -> bool:
    """Whether a glTF material uses alpha blending, a cut-out, or lets light through."""
    through = material.get("extensions", {}).get("KHR_materials_transmission", {})
    alpha = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", (1, 1, 1, 1))[3]
    return material.get("alphaMode") in ("BLEND", "MASK") or alpha < .999 or through.get("transmissionFactor", 0) > .01 or "transmissionTexture" in through


def _pictures(row: dict[str, Any]) -> dict[str, tuple[dict[str, Any], int | None]]:
    """What the material shows in each slot, and which part of the picture that is."""
    surface, more = row.get("pbrMetallicRoughness", {}), row.get("extensions", {})
    both = surface.get("metallicRoughnessTexture")
    found = {"albedo": (surface.get("baseColorTexture"), None), "normal": (row.get("normalTexture"), None), "roughness": (both, 1), "metallic": (both, 2),
             "ao": (row.get("occlusionTexture"), 0), "emission": (row.get("emissiveTexture"), None),
             "transmission": (more.get("KHR_materials_transmission", {}).get("transmissionTexture"), 0),
             "thickness": (more.get("KHR_materials_volume", {}).get("thicknessTexture"), 1)}
    return {slot: (use, part) for slot, (use, part) in found.items() if use}


def _factors(row: dict[str, Any]) -> dict[str, Any]:
    surface, more = row.get("pbrMetallicRoughness", {}), row.get("extensions", {})
    color, strength = surface.get("baseColorFactor", (1, 1, 1, 1)), more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)
    glow = [part * strength for part in row.get("emissiveFactor", (0, 0, 0))]
    bright = max(1., *glow)  # a picture holds no more than 1; the rest is told beside it
    return {"albedo": list(color[:3]), "alpha": color[3] if row.get("alphaMode") in ("BLEND", "MASK") else 1., "roughness": surface.get("roughnessFactor", 1.),
            "metallic": surface.get("metallicFactor", 1.), "normal": row.get("normalTexture", {}).get("scale", 1.), "ao": row.get("occlusionTexture", {}).get("strength", 1.),
            "emission": [part / bright for part in glow], "emission_strength": bright, "transmission": more.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.)}


def _features(row: dict[str, Any]) -> dict[str, Any]:
    more, extras = row.get("extensions", {}), row.get("extras")
    coat, mode = more.get("KHR_materials_clearcoat"), row.get("alphaMode", "OPAQUE")
    return {"alphaMode": mode, "alphaCutoff": row.get("alphaCutoff", .5) if mode == "MASK" else None, "doubleSided": row.get("doubleSided", False),
            "transmission": more["KHR_materials_transmission"].get("transmissionFactor", 0.) if "KHR_materials_transmission" in more else None,
            "ior": more.get("KHR_materials_ior", {}).get("ior"),
            "clearcoat": {"factor": coat.get("clearcoatFactor", 0.), "roughness": coat.get("clearcoatRoughnessFactor", 0.)} if coat else None,
            "sheen": more.get("KHR_materials_sheen"),
            "subsurface": more.get("KHR_materials_subsurface") or more.get("EXT_materials_subsurface") or (extras.get("subsurface") if isinstance(extras, dict) else None)}


def _has(row: dict[str, Any], set_: dict[str, Any]) -> dict[str, bool]:
    """What a note about an engine has to speak of."""
    more, found = row.get("extensions", {}), set_["features"]
    passes = (found["transmission"] or 0) > .01 or "transmission" in set_["files"]
    sheen = found["sheen"] or {}
    said = {"hasAlphaMask": found["alphaMode"] == "MASK", "hasTransmission": passes, "hasAlphaBlend": found["alphaMode"] != "MASK" and not passes and set_["transparent"],
            "hasVolume": "KHR_materials_volume" in more, "hasDoubleSided": found["doubleSided"], "hasIor": found["ior"] is not None,
            "hasClearcoat": bool(found["clearcoat"]) and (found["clearcoat"]["factor"] > 0 or "clearcoatTexture" in more["KHR_materials_clearcoat"]),
            "hasSheen": any(part > 1e-4 for part in sheen.get("sheenColorFactor", ())) or "sheenColorTexture" in sheen, "hasSubsurface": bool(found["subsurface"]),
            "hasNormal": "normal" in set_["files"], "hasEmission": any(part > 1e-4 for part in set_["scalars"]["emission"])}
    return {name: True for name, there in said.items() if there}


def of_glb(glb: Path, folder: Path, title: str) -> tuple[dict[str, Any], dict[str, bool]]:
    """The sets of a model, with their pictures in `folder`, and what a note about an engine has to speak of."""
    folder.mkdir(parents=True, exist_ok=True)
    doc = materials_apart.opened(glb)
    colored, files, sides = materials_apart.colored(doc.gltf), {}, {}

    def file(image: int) -> str:
        if image not in files:
            raw, ending = materials_apart.picture(doc, image, title)
            path = folder / f"image_{image}.{ending}"
            path.write_bytes(raw)
            with Image.open(path) as picture:
                sides[str(path)] = max(4, 1 << (max(picture.size) - 1).bit_length())
            files[image] = str(path)
        return files[image]

    sets: dict[str, dict[str, Any]] = {}
    said: dict[str, bool] = {}
    for index, row in enumerate(doc.gltf["materials"]):
        # The colours of points are a part of how a material looks, too.
        looks = json.dumps([{key: value for key, value in row.items() if key != "name"}, index in colored], sort_keys=True)
        if looks not in sets:
            shown = {slot: (use, part, doc.gltf["textures"][use["index"]]) for slot, (use, part) in _pictures(row).items()}
            names = {slot: file(materials_apart.image_of(texture)) for slot, (_, _, texture) in shown.items()}
            features = _features(row)
            sets[looks] = {"index": len(sets), "name": row["name"], "materials": [], "transparent": seen_through(row), "alphaMode": features["alphaMode"],
                           **({"alphaCutoff": features["alphaCutoff"]} if features["alphaMode"] == "MASK" else {}), "doubleSided": features["doubleSided"], "features": features,
                           "files": names, "channels": {slot: part for slot, (_, part, _) in shown.items() if part is not None}, "scalars": _factors(row),
                           "lies": {slot: [*materials_apart.lies(use), texture.get("sampler")] for slot, (use, _, texture) in shown.items()},
                           "sourceSides": {slot: sides[path] for slot, path in names.items()}, "sourceResolution": max([4, *(sides[path] for path in names.values())])}
            said |= _has(row, sets[looks])
        if row["name"] not in sets[looks]["materials"]:
            sets[looks]["materials"].append(row["name"])
    rows = list(sets.values())
    return {"sets": rows, "textureSets": len(rows)}, said
