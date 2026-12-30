"""Metric UVs, tiling PBR finishes and glTF export for procedural solids."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from . import finish_layers, glb_file, surface_program
from .motion_edit import _dump_glb
from .multiview_glb import _GLB
from .solid_model import Shell, triangle_split


RENDER_FLAG_KEYS = frozenset({"alphaMode", "alphaCutoff", "doubleSided"})
ALPHA_MODES = ("OPAQUE", "MASK", "BLEND")
_PALETTE_DICT_KEYS = frozenset({
    "color", "roughness", "metallic", "surface", "emission", "opacity", "variation",
    "alphaMode", "alphaCutoff", "doubleSided",
    "clearcoat", "transmission", "ior", "volume", "edge", "contact", "micro", "layers", "seed",
})


def patch_format() -> str:
    """Describe the same field names that the palette reader accepts."""
    return (
        'A "palettePatch" maps finish IDs to changed fields or complete palette arrays. '
        'Use "color" for the sRGB hex value. The allowed field names are '
        + ", ".join(sorted(_PALETTE_DICT_KEYS)) + ". "
        "Array order: [color, roughness, metallic, surface, emission, opacity, variation, optional render flags]. "
        "Omit unchanged keys. In a design or review answer, omit palettePatch or use {} when no finish changes. "
        "A shared finish applies to every surface bound to its ID. "
        + surface_program.VECTOR_FORMAT + " " + surface_program.LAYER_FORMAT
    )


def patch_schema() -> dict:
    fields = {k: {} for k in sorted(_PALETTE_DICT_KEYS)}
    return {"type": "object", "additionalProperties": {"anyOf": [
        {"type": "array"},
        {"type": "object", "properties": fields, "additionalProperties": False, "minProperties": 1},
    ]}}


def _validate_render_flags(raw_flags: Any, name: str) -> dict[str, Any]:
    if not isinstance(raw_flags, dict):
        raise ValueError(f"{name}: render flags must be an object")
    unknown = set(raw_flags) - RENDER_FLAG_KEYS
    if unknown:
        raise ValueError(f"{name}: unknown render flags {sorted(unknown)}")
    out: dict[str, Any] = {}
    alpha_mode = raw_flags.get("alphaMode")
    if alpha_mode is not None:
        if not isinstance(alpha_mode, str) or alpha_mode not in ALPHA_MODES:
            raise ValueError(f"{name}: alphaMode must be one of {', '.join(ALPHA_MODES)}")
        out["alphaMode"] = alpha_mode
    if "alphaCutoff" in raw_flags and raw_flags["alphaCutoff"] is not None:
        cutoff = raw_flags["alphaCutoff"]
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or not 0.0 <= float(cutoff) <= 1.0:
            raise ValueError(f"{name}: alphaCutoff must be a finite number in [0, 1]")
        if out.get("alphaMode") is not None and out["alphaMode"] != "MASK":
            raise ValueError(f"{name}: alphaCutoff requires alphaMode='MASK'")
        out["alphaMode"] = "MASK"
        out["alphaCutoff"] = float(cutoff)
    elif out.get("alphaMode") == "MASK":
        out["alphaCutoff"] = 0.5
    if "doubleSided" in raw_flags and raw_flags["doubleSided"] is not None:
        if type(raw_flags["doubleSided"]) is not bool:
            raise ValueError(f"{name}: doubleSided must be a boolean")
        if raw_flags["doubleSided"]:
            out["doubleSided"] = True
    return out


def palette_render_flags(params: Any) -> dict[str, Any]:
    if isinstance(params, (list, tuple)) and len(params) > 7 and isinstance(params[7], dict):
        return dict(params[7])
    return {}


def _unpack_palette_entry(name: str, args: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any, dict[str, Any]]:
    if isinstance(args, dict):
        unknown = set(args) - _PALETTE_DICT_KEYS
        if unknown:
            raise ValueError(f"{name}: unknown palette fields {sorted(unknown)}")
        for req in ("color", "roughness", "metallic"):
            if req not in args:
                raise ValueError(f"{name}: palette object requires {req}")
        surface = dict(args.get("surface") or {}) if args.get("surface") is not None else {}
        for skey in ("layers", "seed", "micro", "edge", "contact", "clearcoat", "volume"):
            if skey in args and args[skey] is not None:
                surface[skey] = args[skey]
        if "transmission" in args and args["transmission"] is not None:
            tr_val = args["transmission"]
            if isinstance(tr_val, (int, float)) and type(tr_val) is not bool:
                ior_val = args.get("ior", 1.5)
                surface["transmission"] = [float(tr_val), float(ior_val)]
            else:
                surface["transmission"] = tr_val
        elif "ior" in args and args["ior"] is not None:
            raise ValueError(f"{name}: ior requires positive transmission")
        raw_flags = {k: args[k] for k in RENDER_FLAG_KEYS if k in args and args[k] is not None}
        flags = _validate_render_flags(raw_flags, name) if raw_flags else {}
        return (
            args["color"],
            args["roughness"],
            args["metallic"],
            surface,
            args.get("emission", 0),
            args.get("opacity", 1),
            args.get("variation", 1),
            flags,
        )
    if not isinstance(args, list) or not 3 <= len(args) <= 8:
        raise ValueError(
            f"{name}: use [hex,roughness,metallic,surface?,emission?,opacity?,variation?,renderFlags?]"
        )
    flags = _validate_render_flags(args[7], name) if len(args) == 8 else {}
    core = args[:7]
    color, rough, metal, surface, emit, alpha, variation = core + [{}, 0, 1, 1][len(core) - 3 :]
    return color, rough, metal, surface, emit, alpha, variation, flags


def validate_palette_keys(raw) -> None:
    """Only stable IDs can be the targets of a local palette correction."""
    # A baked map names the finish of each pixel with one byte, and 0 is none.
    if not isinstance(raw, dict) or not 1 <= len(raw) <= 255:
        raise ValueError("palette must be a map with 1 to 255 finishes")
    for name in raw:
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,46}", name):
            raise ValueError("use short snake_case finish keys")


def validate_palette(raw) -> dict:
    """Short arrays keep the CLI response small. Values are sRGB, roughness,
    metallic, surface parameters, light emission, opacity, variation multiplier,
    and optional render flags ({alphaMode, alphaCutoff, doubleSided}).
    """
    validate_palette_keys(raw)
    palette = {}
    for name, args in raw.items():
        color, rough, metal, surface, emit, alpha, variation, flags = _unpack_palette_entry(name, args)
        if not isinstance(color, str) or not re.fullmatch(r"#?[A-Fa-f0-9]{6}", color):
            raise ValueError(f"{name}: use a six digit sRGB colour")
        try:
            surface_program.validate(surface)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        for v, max_v in ((rough, 1), (metal, 1), (emit, surface_program.ANY), (alpha, 1), (variation, surface_program.ANY)):
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= max_v:
                raise ValueError(f"{name}: value {v} outside [0,{max_v}]")
        if not alpha and flags.get("alphaMode") != "MASK":
            raise ValueError(f"{name}: a surface with opacity 0 is not drawn at all")
        entry: list[Any] = [color.strip("#").lower(), rough, metal, surface, emit, alpha, variation]
        if flags:
            entry.append(flags)
        palette[name] = entry
    return palette


def apply_palette_patch(base_palette: dict[str, Any], patch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply explicit palette/finish refinements validated strictly through `validate_palette`.

    Each patch value may be a complete palette array `[hex, rough, metal, ...]` or a field-level
    patch dict (`color`, `roughness`, `metallic`, `surface`, `clearcoat`, `transmission`, `ior`,
    `volume`, `edge`, `contact`, `micro`, `layers`, `seed`, `emission`, `opacity`, `variation`,
    `alphaMode`, `alphaCutoff`, `doubleSided`).
    """
    if not isinstance(patch, dict) or not patch:
        raise ValueError("palettePatch must be a non-empty object mapping finish keys to updates")
    current = validate_palette(base_palette)
    merged: dict[str, Any] = {k: [*(v[:3]), dict(v[3]), *v[4:7], *([dict(v[7])] if len(v) > 7 else [])] for k, v in current.items()}
    for name, spec in patch.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,46}", name):
            raise ValueError("use short snake_case finish keys")
        if isinstance(spec, list):
            merged[name] = spec
            continue
        if not isinstance(spec, dict) or not spec:
            raise ValueError(f"{name}: palettePatch entry must be a palette array or non-empty object")
        unknown = set(spec) - _PALETTE_DICT_KEYS
        if unknown:
            raise ValueError(f"{name}: unknown palettePatch fields {sorted(unknown)}. Allowed: {sorted(_PALETTE_DICT_KEYS)}")
        if name not in merged:
            merged[name] = spec
            continue
        existing = merged[name]
        color, rough, metal, surface_old, emit, alpha, variation = existing[:7]
        flags_old = dict(existing[7]) if len(existing) > 7 else {}
        surface = dict(surface_old)
        if "surface" in spec:
            if spec["surface"] is None:
                surface = {}
            elif isinstance(spec["surface"], dict):
                for sk, sv in spec["surface"].items():
                    if sv is None:
                        surface.pop(sk, None)
                    else:
                        surface[sk] = sv
            else:
                raise ValueError(f"{name}: surface patch must be an object or null")
        for skey in ("layers", "seed", "micro", "edge", "contact", "clearcoat", "volume"):
            if skey in spec:
                if spec[skey] is None:
                    surface.pop(skey, None)
                else:
                    surface[skey] = spec[skey]
        if "transmission" in spec:
            tr_val = spec["transmission"]
            if tr_val is None:
                surface.pop("transmission", None)
                surface.pop("volume", None)
            elif isinstance(tr_val, (int, float)) and type(tr_val) is not bool:
                prev_ior = surface["transmission"][1] if isinstance(surface.get("transmission"), list) and len(surface["transmission"]) == 2 else 1.5
                ior_val = spec["ior"] if spec.get("ior") is not None else prev_ior
                surface["transmission"] = [float(tr_val), float(ior_val)]
            else:
                surface["transmission"] = tr_val
        elif "ior" in spec and spec["ior"] is not None:
            prev_tr = surface.get("transmission")
            if not isinstance(prev_tr, list) or len(prev_tr) != 2 or not prev_tr[0]:
                raise ValueError(f"{name}: ior requires positive transmission")
            surface["transmission"] = [prev_tr[0], spec["ior"]]
        flags = dict(flags_old)
        for fkey in RENDER_FLAG_KEYS:
            if fkey in spec:
                if spec[fkey] is None:
                    flags.pop(fkey, None)
                else:
                    flags[fkey] = spec[fkey]
        if flags.get("alphaMode") in ("OPAQUE", "BLEND"):
            flags.pop("alphaCutoff", None)
        entry: list[Any] = [
            spec.get("color", color),
            spec.get("roughness", rough),
            spec.get("metallic", metal),
            surface,
            spec.get("emission", emit),
            spec.get("opacity", alpha),
            spec.get("variation", variation),
        ]
        if flags:
            entry.append(flags)
        merged[name] = entry
    validated = validate_palette(merged)
    changed = {k: validated[k] for k in patch}
    return validated, changed


def palette_changes(base_palette: dict[str, Any], entries: dict[str, Any]) -> dict[str, dict[str, list]]:
    """What differs between the finishes of a palette and new entries for them, by field: [before, after]."""
    names = ("color", "roughness", "metallic", "surface", "emission", "opacity", "variation")
    current, rows = validate_palette(base_palette), {}
    for name, entry in validate_palette(entries).items():
        if name in current:
            before, after = ({**dict(zip(names, one)), **palette_render_flags(one)} for one in (current[name], entry))
            fields = {k: [before.get(k), after.get(k)] for k in {**before, **after} if before.get(k) != after.get(k)}
            if fields:
                rows[name] = fields
    return rows


def _png(pixels):
    stream = BytesIO()
    rgb = np.clip(pixels + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-15)


def finish_maps(color, rough, metal, surface, variation, side):
    if type(side) is not int or side not in (64, 128, 256, 512, 1024):
        raise ValueError("invalid tile resolution")
    return _finish_maps(color, rough, metal, surface_program.canonical(surface), variation, side)


@lru_cache(maxsize=48)
def _finish_maps(color, rough, metal, source, variation, side):
    if side >= 512:
        from . import surface_detail

        layers = surface_detail.render([color, rough, metal, json.loads(source), 0, 1, variation], side)
        return tuple(surface_detail.encode(v) for v in layers)
    tint, scatter, bump, alloy = surface_program.fields(source, side)
    srgb = np.frombuffer(bytes.fromhex(color), np.uint8)
    base = _png(srgb * (1 + variation * tint))
    surface = _png(
        255 * np.stack([np.ones_like(bump), rough + variation * scatter, metal + variation * alloy], axis=-1)
    )
    # glTF tangent space is +Y up, V increases down the bitmap.
    u = (np.roll(bump, 1, 1) - np.roll(bump, -1, 1)) * variation
    v = (np.roll(bump, 1, 0) - np.roll(bump, -1, 0)) * variation
    normal = _png(127.5 * (1 + _unit(np.stack([u, v, np.ones_like(bump)], axis=-1))))
    return base, surface, normal


def tile_metrics(params, side, density):
    """Measure the compiler's native normal map before filtering, lighting or instance scaling."""
    color, rough, metal, surface, _, _, variation = params[:7]
    normal = finish_maps(color, rough, metal, surface, variation, side)[2]
    with Image.open(BytesIO(normal)) as picture:
        xyz = np.asarray(picture, dtype=np.float32) - 127.5
    # A flat tangent normal encodes x,y at one of the two nearest integer midpoints.
    xy = np.hypot(xyz[..., 0], xyz[..., 1])
    xy[xy <= math.sqrt(.5)] = 0
    degrees = np.degrees(np.arctan2(xy, xyz[..., 2]))
    samples = min(side, surface_program.TILE_SAMPLES)
    return {"tileMM": 1000 * side / density, "tilePixels": side, "layerSamples": samples,
            "samplesPerPeriodUV": [
                [round(samples / abs(freq), 3) if freq else None for freq in layer[1:3]]
                for layer in surface.get("layers", ())
            ],
            "normalTiltDegP50P95": np.percentile(degrees, [50, 95]).round(2).tolist()}


def _finish(writer, key, params, side, td, layer=None, *, source_maps=None):
    color, rough, metal, surface, emit, alpha, variance = params[:7]
    flags = palette_render_flags(params)
    base, orm, normal = source_maps if source_maps is not None else finish_maps(color, rough, metal, surface, variance, side)
    if layer:
        if layer.get("baseLevels"):
            from .workflow.model3d.material_source import material_key

            # Verify the actual archive mip against the deterministic compiler.
            selected = layer["baseLevels"][material_key(params)]
            if selected != base:
                raise ValueError("source material mip differs from the archived design")
            base = selected
        orm, normal = layer["orm"], layer["normal"]
    # UV0 is the original repeating material coordinate. UV1 is the unique
    # projection including the colour of raised details removed from LOD0.
    projected = layer.get("albedo") if layer else None
    index = writer.material(key, texture=projected or base, packed=orm)
    mat = writer.materials[index]
    mat["normalTexture"] = writer._image(key + "_normal", normal)
    mat["extras"] = {
        "studioTile": {
            "finishId": key,
            # The whole palette entry, render flags included, is the finish identity for every reader.
            "parameters": [*params[:7], *([flags] if flags else [])],
            "size": side,
            "metres": side / td,
            "maps": [sha256(p).hexdigest() for p in (base, orm, normal)],
        }
    }
    if layer:
        mr = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]
        mr["texCoord"] = 1
        mat["normalTexture"]["texCoord"] = 1
        mat["occlusionTexture"] = {**mr}
        mat["extras"]["studioBake"] = {"size": layer["side"], "texCoord": 1}
        slots = [mr, mat["normalTexture"]]
        if projected:
            albedo = mat["pbrMetallicRoughness"]["baseColorTexture"]
            albedo["texCoord"] = 1
            slots.append(albedo)
            mat["extras"]["studioBake"]["albedo"] = sha256(projected).hexdigest()
            if layer.get("weathered"):
                mat["extras"]["studioBake"]["weathering"] = True
        for slot in slots:
            writer.textures[slot["index"]]["sampler"] = 1
    if emit > 0:
        srgb = np.array(list(bytes.fromhex(color))) / 255.0
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        mat["emissiveFactor"] = list(linear * min(1, emit))
        if emit > 1:
            mat["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": emit}}
    alpha_mode = flags.get("alphaMode")
    if alpha_mode == "MASK":
        mat["alphaMode"] = "MASK"
        mat["alphaCutoff"] = float(flags.get("alphaCutoff", 0.5))
        if alpha < 1:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, float(alpha)]
    elif alpha_mode == "BLEND" or (alpha_mode is None and alpha < 1):
        mat["alphaMode"] = "BLEND"
        mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, float(alpha)]
    elif alpha_mode == "OPAQUE":
        mat["alphaMode"] = "OPAQUE"
    if flags.get("doubleSided"):
        mat["doubleSided"] = True
    return index


def stitch_metric(shell, *, develop_curves=False, develop_radial=False):
    """Develop broad surface patches across shallow edge loops.

    Interpolated bevel bands next to a cap use the same frame as the cap.
    Preserve developed curves if planar projection would fold a triangle,
    stretch a texel too far or separate any originally connected UV edge.
    """
    f = shell.faces
    if len(f) < 2:
        return shell.charts
    q = shell.points[f]
    a, b = _pairs(f, len(shell.points))
    if not len(a):
        return shell.charts
    i, j = a // 4, b // 4
    vec = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    normal = _unit(vec)
    flat = np.einsum("ij,ij->i", normal[i], normal[j]) > 0.93969
    if not flat.any():
        return shell.charts
    coords = shell.charts.reshape(-1, 2)
    an = i * 4 + (a + 1) % 4
    bn = j * 4 + (b + 1) % 4

    def split(uv):
        return (np.max(np.abs(uv[a] - uv[bn]), axis=1) > 1.0e-7) | (np.max(np.abs(uv[an] - uv[b]), axis=1) > 1.0e-7)

    seams = split(coords)
    if not (flat & seams).any():
        return shell.charts
    # Never split an existing connected chart at a patch boundary.
    share = flat | ~seams
    region = _regions(len(f), i[share], j[share])
    mean = _unit(np.stack([np.bincount(region, weights=axis, minlength=len(f)) for axis in vec.T], axis=1))
    involved = np.zeros(len(f), bool)
    involved[region[i[flat & seams]]] = True
    bent = involved.copy()
    for x, y in ((1, 2), (2, 3)):
        tn = _unit(np.cross(q[:, x] - q[:, 0], q[:, y] - q[:, 0]))
        cosine = np.einsum("ij,ij->i", tn, mean[region])
        involved[region[cosine < 0.88]] = False
    # Both high and low CSG shells retain a shared centre for each trio
    # of quads. The LOD-only facets flag says whether to export triangles.
    split_facets = develop_curves and len(f) % 3 == 0 and np.all(f[:, 2].reshape(-1, 3) == f[::3, 2:3])
    if not involved.any() and not split_facets:
        return shell.charts
    u = _unit(np.cross(np.eye(3)[np.argmin(np.abs(mean), axis=1)], mean))
    axes = np.stack((u, np.cross(mean, u)), axis=1)
    projected = np.einsum("nkj,nij->nki", q, axes[region])
    result = np.where(involved[region, None, None], projected, shell.charts)
    if split_facets:
        from .strip_uv import develop_extrusion, radial_chart

        failed = np.flatnonzero((bent & ~involved)[region])
        if len(failed):
            ids = failed[np.argsort(region[failed], kind="stable")]
            for group in np.split(ids, np.flatnonzero(np.diff(region[ids])) + 1):
                developed = develop_extrusion(q[group], normal[group])
                if developed is None and develop_radial:
                    developed = radial_chart(q[group], normal[group])
                if developed is not None:
                    result[group] = developed
    return result


def stitch_patches(shell, *, metric_only=False):
    """Remove residual shallow seams without flattening a long curved strip.

    A path of nearly parallel neighbours can wrap all the way around a
    surface. Merge whole existing islands, starting with the longest shared
    seams. Reject any projection that would compress either triangle of
    any quad by more than 12 percent. Keep original UVs on unmerged islands.
    """
    f = shell.faces
    a, b = _pairs(f, len(shell.points))
    if not len(a):
        return shell.charts
    i, j = a // 4, b // 4
    an, bn = i * 4 + (a + 1) % 4, j * 4 + (b + 1) % 4
    uv = shell.charts.reshape(-1, 2)
    split = (np.max(abs(uv[a] - uv[bn]), axis=1) > 1e-7) | (np.max(abs(uv[an] - uv[b]), axis=1) > 1e-7)
    if not split.any():
        return shell.charts
    q = shell.points[f]
    vec = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    normals = _unit(vec)
    cosine = np.einsum("ij,ij->i", normals[i], normals[j])
    candidates = split & (cosine > 0.93969)
    # Tiled finishes are sampled from shared metre-space charts. Repainting a
    # face must leave these charts intact. Keep the old rule for archived UVs.
    if not metric_only:
        finishes = np.asarray(shell.finishes)
        candidates &= finishes[i] == finishes[j]
    if not candidates.any():
        return shell.charts
    region = _regions(len(f), i[~split], j[~split])
    left, right = region[i[candidates]], region[j[candidates]]
    different = left != right
    if not different.any():
        return shell.charts
    # Combine collinear half-edges of triangulated and Boolean surfaces.
    pairs = np.sort(np.stack((left, right), axis=1)[different], axis=1)
    edges = q.reshape(-1, 3)[a[candidates]] - q.reshape(-1, 3)[an[candidates]]
    lengths = np.linalg.norm(edges[different], axis=1)
    keys, ids = np.unique(pairs, axis=0, return_inverse=True)
    order = np.argsort(-np.bincount(ids.ravel(), weights=lengths), kind="stable")
    area = np.stack([np.bincount(region, weights=x, minlength=len(f)) for x in vec.T], axis=1)
    tri = np.stack([_unit(np.cross(q[:, x] - q[:, 0], q[:, y] - q[:, 0])) for x, y in ((1, 2), (2, 3))], axis=1)
    indices = np.argsort(region, kind="stable")
    groups = {region[g[0]]: g for g in np.split(indices, np.flatnonzero(np.diff(region[indices])) + 1)}
    merged = np.zeros(len(f), bool)
    # Bound worst-case work on huge triangulated shells. Developed wraps
    # remain intact even when the neighbouring small patch cannot be joined.
    budget = max(4096, 32 * len(f))
    for edge in order:
        x, y = region[keys[edge]]
        if x == y:
            continue
        cost = len(groups[x]) + len(groups[y])
        if cost > 1024 or cost > budget:
            continue
        budget -= cost
        faces = np.concatenate([groups[x], groups[y]])
        total = area[x] + area[y]
        magnitude = np.linalg.norm(total)
        if magnitude <= 1.0e-15 or np.min(tri[faces].reshape(-1, 3) @ total) < 0.88 * magnitude:
            continue
        area[x] = total
        region[groups.pop(y)] = x
        groups[x] = faces
        merged[faces] = True
    if not merged.any():
        return shell.charts
    mean = _unit(area[region[merged]])
    u = _unit(np.cross(np.eye(3)[np.argmin(np.abs(mean), axis=1)], mean))
    axes = np.stack((u, np.cross(mean, u)), axis=1)
    result = shell.charts.copy()
    result[merged] = np.einsum("nkj,nij->nki", q[merged], axes)
    return result


def _pairs(faces, count):
    ids = faces.ravel()
    other = np.roll(faces, -1, axis=1).ravel()
    lo = np.minimum(ids, other).astype(np.int64)
    hi = np.maximum(ids, other)
    key = lo * count + hi
    order = key.argsort()
    match = np.diff(key[order]) == 0
    idx = np.flatnonzero(match & ~np.r_[False, match[:-1]] & ~np.r_[match[1:], False])
    a, b = order[idx], order[idx + 1]
    valid = ids[a] == other[b]
    return a[valid], b[valid]


def _regions(count, x, y):
    root = np.arange(count, dtype=np.int32)
    while len(x):
        m = root[x]
        n = root[y]
        keep = m != n
        if not keep.any():
            break
        x, y = m[keep], n[keep]
        np.minimum.at(root, np.maximum(x, y), np.minimum(x, y))
        while not np.array_equal(root, root[root]):
            root = root[root]
    return root


def _smooth_fans(faces, normals, count, crease=0.76):
    """Join face corners across smooth manifold edges, never across a point touch."""
    a, b = _pairs(faces, count)
    valid = np.einsum("ij,ij->i", normals[a // 4], normals[b // 4]) > crease
    a, b = a[valid], b[valid]
    x = np.concatenate([a, a // 4 * 4 + (a + 1) % 4])
    y = np.concatenate([b // 4 * 4 + (b + 1) % 4, b])
    return _regions(faces.size, x, y)


def _normals(shell, q):
    area = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    normals = _unit(area)
    if not shell.smooth:
        return np.broadcast_to(normals[:, None], q.shape)
    fan = _smooth_fans(shell.faces, normals, len(shell.points))
    edge = _unit(np.roll(q, -1, axis=1) - q)
    cos = -np.einsum("ijk,ijk->ij", edge, np.roll(edge, 1, axis=1))
    angles = np.arccos(np.clip(cos, -1.0, 1.0))
    # Area and corner angle keep a broad face level beside narrow bevels.
    weight = np.sqrt(np.linalg.norm(area, axis=1))[:, None] * angles
    values = (normals[:, None] * weight[:, :, None]).reshape(-1, 3)
    total = np.stack([np.bincount(fan, weights=axis) for axis in values.T], axis=1)
    average = _unit(total)[fan].reshape(q.shape)
    shading = np.where(np.sum(average * normals[:, None], axis=2, keepdims=True) > 0, average, normals[:, None])
    if shell.interpolate_normals and (step := triangle_split(shell)):
        # A synthetic centroid has only coplanar incident faces. Computing a fresh normal there
        # would flatten the middle of each smooth triangle. Interpolate on its own side of the
        # crease using the original three corner normals, just as in the compact triangle mesh.
        groups = shading.reshape(-1, 3, 4, 3)
        corners = groups[:, :, 0]
        mid = _unit(corners + np.roll(corners, step, axis=1))
        groups[:, :, 1] = mid
        groups[:, :, 3] = np.roll(mid, -step, axis=1)
        groups[:, :, 2] = _unit(corners.mean(axis=1))[:, None]
    return shading


def _tangents(q, charts, normals):
    # Match the two actual triangles exported for each face, including handedness.
    tangents = np.zeros_like(q)
    bitangents = np.zeros_like(q)
    for j, k in ((1, 2), (2, 3)):
        a = q[:, j] - q[:, 0]
        b = q[:, k] - q[:, 0]
        u = charts[:, j] - charts[:, 0]
        v = charts[:, k] - charts[:, 0]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        if np.any(abs(det) <= 1e-14):
            raise ValueError("degenerate quad UV")
        t = (a * v[:, 1, None] - b * u[:, 1, None]) / det[:, None]
        b = (b * u[:, 0, None] - a * v[:, 0, None]) / det[:, None]
        tangents[:, [0, j, k]] += t[:, None]
        bitangents[:, [0, j, k]] += b[:, None]
    t = _unit(tangents - normals * np.sum(tangents * normals, axis=-1, keepdims=True))
    sign = np.sum(np.cross(normals, t) * bitangents, axis=-1, keepdims=True)
    return np.concatenate([t, np.where(sign >= 0, 1.0, -1.0)], axis=2)


def _tile_areas(uv):
    # Signed double areas on the diagonal exported to glTF.
    a, b, c = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    return np.column_stack((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]))


_MIN_TILE_AREA2 = 1.e-13


def _rounded_folds(uv, reference):
    # A GLB stores these coordinates as floats. Inspect those exact
    # values in double precision as the tile footprint audit does.
    areas = _tile_areas(uv.astype(np.float32).astype(np.float64))
    return np.any((areas * reference <= 0) | (np.abs(areas) <= _MIN_TILE_AREA2), axis=1)


def _tile_islands(shell, uv, metres):
    a, b = _pairs(shell.faces, len(shell.points))
    i, j = a // 4, b // 4
    an, bn = i * 4 + (a + 1) % 4, j * 4 + (b + 1) % 4
    p = uv.reshape(-1, 2)
    # Use the same metric edge criterion as stitch_metric. Never place
    # the ends of a continuous edge on different copies of the tile.
    joined = ((np.max(abs(p[a] - p[bn]), axis=1) <= 1.e-7 / metres)
              & (np.max(abs(p[an] - p[b]), axis=1) <= 1.e-7 / metres))
    return _regions(len(uv), i[joined], j[joined])


def _shared_rounding(triangles, choices, allowed, count):
    # A shared corner gets one decision. Each removal affects only its
    # incident faces. Prefer nearest when several choices remain possible.
    incident = defaultdict(list)
    for i, tri in enumerate(triangles):
        for vertex in tri:
            incident[vertex].append(i)
    viable = np.ones((count, 3), dtype=bool)
    pending = list(range(len(triangles)))
    for vertex in sorted(incident):
        while pending:
            i = pending.pop()
            tri = triangles[i]
            allowed[i] &= viable[tri, choices].all(axis=1)
            if not allowed[i].any():
                return None
            for j, k in enumerate(tri):
                possible = np.bincount(choices[allowed[i], j], minlength=3) > 0
                if not np.array_equal(viable[k], possible):
                    viable[k] = possible
                    pending.extend(incident[k])
        if viable[vertex].sum() > 1:
            viable[vertex] = np.arange(3) == viable[vertex].argmax()
            pending.extend(incident[vertex])
    return viable.argmax(axis=1)


def _round_tile_corners(uv, reference):
    """Try adjacent floats for distinct corners whose triangles invert on rounding."""
    if np.any(np.abs(reference) <= _MIN_TILE_AREA2):
        return None
    points, inverse = np.unique(uv.reshape(-1, 2), axis=0, return_inverse=True)
    quads = inverse.reshape(-1, 4)
    nearest = points.astype(np.float32)
    # Never invent a separation for two corners that quantise to the same point.
    for i in range(1, 4):
        if (nearest[quads[:, :i]] == nearest[quads[:, i:i+1]]).all(axis=2).any():
            return None
    faces = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    rounded = nearest.astype(np.float64)
    signs = np.sign(reference.ravel())
    areas = _tile_areas(rounded[quads]).ravel() * signs
    choices = np.indices((3, 3, 3)).reshape(3, -1).T
    for axis in (0, 1):
        # With one axis fixed, signed double area is linear in the other
        # three ordinates. Only faces that could cross zero need constraints.
        fixed = rounded[faces, 1 - axis]
        gradient = (np.roll(fixed, 1, axis=1) - np.roll(fixed, -1, axis=1)) * (2 * axis - 1)
        coord = nearest[:, axis]
        options = np.column_stack((coord, np.nextafter(coord, np.float32(-np.inf)),
                                   np.nextafter(coord, np.float32(np.inf)))).astype(np.float64)
        delta = (options - options[:, :1])[faces] * (gradient * signs[:, None])[:, :, None]
        risk = areas + delta.min(axis=2).sum(axis=1) <= _MIN_TILE_AREA2
        triangles = faces[risk]
        changes = delta[risk][:, np.arange(3), choices].sum(axis=2)
        allowed = areas[risk, None] + changes > _MIN_TILE_AREA2
        if not allowed.any(axis=1).all():
            continue
        selection = _shared_rounding(triangles, choices, allowed, len(points))
        if selection is not None:
            candidate = rounded.copy()
            candidate[:, axis] = options[np.arange(len(points)), selection]
            if not _rounded_folds(candidate[quads], reference).any():
                return candidate[quads]
    return None


def _precise_tiles(shell, uv, metres):
    """Keep the tile phase, trying exact whole-period moves before directed rounding."""
    reference = _tile_areas(uv)
    if np.any(reference[:, 0] * reference[:, 1] <= 0):
        raise ValueError(f"solids[{shell.source}]: the original material UV folds across a quad diagonal")
    bad = _rounded_folds(uv, reference)
    if not bad.any():
        return uv
    result = uv.copy()
    regions = _tile_islands(shell, uv, metres)
    affected = np.flatnonzero(np.isin(regions, np.unique(regions[bad])))
    order = affected[np.argsort(regions[affected], kind="stable")]
    for group in np.split(order, np.flatnonzero(np.diff(regions[order])) + 1):
        failed = group[bad[group]]
        patch = uv[failed].reshape(-1, 2)
        # Keep a coordinate unchanged when shifting just the other
        # coordinate suffices. All proposals must preserve every face.
        u, v = np.rint((patch.min(axis=0) + patch.max(axis=0)) * .5)
        for du, dv in ((u, 0.), (0., v), (u, v)):
            if not (du or dv):
                continue
            trial = uv[group] - (du, dv)
            if not _rounded_folds(trial, reference[group]).any():
                result[group] = trial
                break
        else:
            candidate = _round_tile_corners(uv[group] - (u, v), reference[group])
            if candidate is not None:
                result[group] = candidate
                continue
            raise ValueError(
                f"solids[{shell.source}]: UVs collapse at float32 precision near quad {failed[0]}. "
                "Neither whole-tile offsets nor adjacent floats preserved the connected chart."
            )
    return result


def material_uv(shell, index, metres):
    """Local metric UVs shared by the editable source, exchange and bake."""
    if shell.tile_index >= 0:
        index = shell.tile_index
    charts = stitch_metric(shell) / metres
    # Connected coplanar caps and revolved strips share the same phase.
    uv = charts + np.mod([index * 0.41421356, index * 0.73205081], 1.0)
    # Compact LODs export only the original triangle corners, not the quad fan.
    return _precise_tiles(shell, uv, metres) if shell.precise_tiles and not shell.facets else uv


def precision_repair(before, after, metres):
    """Prove an archived replay differs only by whole UV periods on folded islands."""
    from dataclasses import fields

    if len(before) != len(after):
        return False
    changed = False
    for i, (old, new) in enumerate(zip(before, after)):
        if (old.precise_tiles or not new.precise_tiles or old.facets
                or any(not np.array_equal(getattr(old, f.name), getattr(new, f.name))
                       for f in fields(old) if f.name != "precise_tiles")):
            return False
        uv = material_uv(old, i, metres)
        try:
            candidate = material_uv(new, i, metres)
        except ValueError:
            return False
        if np.array_equal(uv, candidate):
            continue
        area = _tile_areas(uv)
        bad = _rounded_folds(uv, area)
        if not bad.any() or _rounded_folds(candidate, area).any():
            return False
        regions = _tile_islands(old, uv, metres)
        shifts = np.rint(uv[:, 0] - candidate[:, 0])
        if not np.array_equal(uv - shifts[regions, None], candidate):
            return False
        if not np.array_equal(np.unique(regions[np.any(shifts != 0, axis=1)]), np.unique(regions[bad])):
            return False
        changed = True
    return changed


def shape_slot(tile):
    """Stable face assignment across one-to-one, geometry-preserving finish forks only."""
    key = tile.get("finishId")
    if "shapeSlot" not in tile:
        return key
    slot = tile["shapeSlot"]
    if (not isinstance(slot, dict) or not key or slot.get("finish") != key
            or not isinstance(slot.get("original"), str) or not slot["original"]):
        raise ValueError("the procedural surface slot does not match this finish")
    return slot["original"]


def bound_tiles(doc, recipe, finish_ids):
    """Only our unbaked procedural master has this explicit, single-primitive-per-finish contract."""
    palette = validate_palette(recipe["palette"])
    if recipe["purpose"] != "highpoly" or len(doc["meshes"]) != 1:
        raise ValueError("expected an isolated procedural master")
    primitives = doc["meshes"][0]["primitives"]
    materials = doc["materials"]
    if not primitives or len(primitives) != len(materials):
        raise ValueError("incomplete primitive bindings")
    keys = []
    explicit = ["finishId" in material["extras"]["studioTile"] for material in materials]
    if any(explicit) and not all(explicit):
        raise ValueError("incomplete procedural finish IDs")
    for i, (primitive, material) in enumerate(zip(primitives, materials, strict=True)):
        extra = material["extras"]
        tile = extra["studioTile"]
        if explicit[i]:
            key = tile["finishId"]
        else:
            # Earlier masters bound each slot by its full tile identity. A display
            # name cannot disambiguate two different IDs with identical parameters.
            matches = [key for key in finish_ids if palette[key] == tile["parameters"]]
            if len(matches) != 1:
                raise ValueError("ambiguous archived procedural finish binding")
            key = matches[0]
        if (primitive["material"] != i or "studioBake" in extra or tile["parameters"] != palette[key]
                or tile["size"] != recipe.get("tileSize", 256) or tile["metres"] != tile["size"] / recipe["density"]):
            raise ValueError("the material slot no longer matches its source")
        keys.append(key)
    if len(set(keys)) != len(keys) or sorted(keys) != sorted(finish_ids):
        raise ValueError("the source finish IDs do not match the mesh")
    if all(explicit) and len({shape_slot(m["extras"]["studioTile"]) for m in materials}) != len(materials):
        raise ValueError("the procedural surface slots are not distinct")
    return keys


def rebind_solids(solids, bindings):
    """One-to-one substitution at the declared finish slots, including cuts. Leave other strings alone."""
    if not bindings:
        return solids
    from copy import deepcopy

    def replace(rows):
        for row in rows:
            row[1] = bindings.get(row[1], row[1])
            if not isinstance(row[-1], dict):
                continue
            options = row[-1]
            for field in ("cap", "rim"):
                if field in options:
                    options[field] = bindings.get(options[field], options[field])
            for field in ("bands", "facets"):
                if field in options:
                    options[field] = [bindings.get(k, k) for k in options[field]]
            for step in options.get("inset", []):
                if len(step) >= 4:
                    step[3] = bindings.get(step[3], step[3])
            replace(options.get("difference", []))

    copied = deepcopy(solids)
    replace(copied)
    return copied


def repaint_glb(path, source, recipe, finish_ids, *, bindings=None, prepared=None):
    """Copy the original attribute/index bytes. Re-encode only changed finishes with the normal exporter."""
    bindings = bindings or {}
    if (not bindings.keys() <= set(finish_ids) or set(bindings.values()).intersection(source["palette"])
            or len(set(bindings.values())) != len(bindings)):
        raise ValueError("a local finish requires a distinct new ID for each bound source")
    revised = {**source, "solids": rebind_solids(source["solids"], bindings)}
    if {k: v for k, v in revised.items() if k != "palette"} != {k: v for k, v in recipe.items() if k != "palette"}:
        raise ValueError("the source geometry or UV recipe changed")
    doc, data, chunks = glb_file.read(path)
    keys = bound_tiles(doc, source, finish_ids)
    palette = validate_palette(recipe["palette"])
    writer = _GLB()
    if data is None or chunks or len(doc["buffers"]) != 1:
        raise ValueError("expected a self-contained model")

    def payload(index):
        if type(index) is not int or not 0 <= index < len(doc["bufferViews"]):
            raise ValueError("invalid source buffer view index")
        view = doc["bufferViews"][index]
        start, size = view["byteOffset"], view["byteLength"]
        if view["buffer"] != 0 or start < 0 or size <= 0 or start + size > len(data):
            raise ValueError("invalid source buffer view")
        return memoryview(data)[start:start + size]

    for i, (prior_key, prim) in enumerate(zip(keys, doc["meshes"][0]["primitives"], strict=True)):
        key = bindings.get(prior_key, prior_key)
        old = doc["materials"][i]
        tile = old["extras"]["studioTile"]
        images = prepared.get(key) if prepared else None
        if images is None and tile["parameters"] == palette[key]:
            pbr = old["pbrMetallicRoughness"]
            slots = (pbr["baseColorTexture"], pbr["metallicRoughnessTexture"], old["normalTexture"])
            images = tuple(payload(doc["images"][doc["textures"][s["index"]]["source"]]["bufferView"]) for s in slots)
            if [sha256(image).hexdigest() for image in images] != tile["maps"]:
                raise ValueError("the archived texture no longer matches its binding")
        _finish(writer, key, palette[key], tile["size"], recipe["density"], source_maps=images)
        if key != prior_key or "shapeSlot" in tile:
            # bound_tiles proved the original assignment. The transfer below
            # copies the same index and vertex buffers to that same primitive.
            origin = shape_slot(tile) if "shapeSlot" in tile else prior_key
            writer.materials[i]["extras"]["studioTile"]["shapeSlot"] = {"original": origin, "finish": key}
        if optics := finish_layers.optics(palette[key]):
            writer.materials[i].setdefault("extensions", {}).update(optics)
        for index in (*prim["attributes"].values(), prim["indices"]):
            if index != len(writer.accessors):
                raise ValueError("expected a dedicated accessor for each procedural channel")
            acc = doc["accessors"][index]
            view = acc["bufferView"]
            target = doc["bufferViews"][view]["target"]
            writer.accessors.append({**acc, "bufferView": writer.view(payload(view), target=target)})
    if len(writer.accessors) != len(doc["accessors"]):
        raise ValueError("unbound mesh channels")
    doc.update(bufferViews=writer.views, materials=writer.materials, images=writer.images, textures=writer.textures,
               accessors=writer.accessors)
    return _write_maps(doc, writer)


def _write_maps(doc, writer):
    extensions = sorted({e for m in writer.materials for e in m.get("extensions", {})})
    if extensions:
        doc["extensionsUsed"] = extensions
    else:
        doc.pop("extensionsUsed", None)
    doc["buffers"][0]["byteLength"] = len(writer.data)
    return _dump_glb(glb_file.Document(doc, writer.data, True, []))


def export_glb(
    shells: list[Shell],
    palette: dict[str, Any],
    *,
    stage="maps",
    texels_per_metre=1024,
    tile_size=256,
    bake_uv=None,
    layer=None,
    prepared=None,
) -> bytes:
    """Emit each workflow stage with the same topology and semantic surface names."""
    if stage not in ("shape", "uv", "mat", "maps") or not 16 <= texels_per_metre <= 4096:
        raise ValueError("invalid stage or texture density")
    palette = validate_palette(palette)
    if not shells:
        raise ValueError("empty construction")
    if layer and bake_uv is None:
        raise ValueError("a baked surface needs the corresponding UV atlas")
    compact = any(s.facets for s in shells)
    if compact:
        if bake_uv is not None:
            raise ValueError("a compact LOD cannot use an atlas from another topology")
        from .solid_bake import CORNERS, tangent_frame
    if bake_uv is not None:
        from .solid_bake import CORNERS, tangent_frame

        if bake_uv.shape != (sum(2 * len(s.faces) for s in shells), 3, 2):
            raise ValueError("UV atlas does not correspond to the mesh")
    cursor = 0
    slots = defaultdict(list)
    shape_only = stage == "shape" and bake_uv is None and not compact
    for idx, shell in enumerate(shells):
        q = shell.points[shell.faces]
        n = _normals(shell, q)
        if shape_only:
            # The geometry checkpoint stores neither UVs nor tangents.
            names = np.asarray(shell.finishes)
            for key in sorted(set(shell.finishes)):
                if key not in palette:
                    raise ValueError(f"undefined finish: {key}")
                sel = names == key
                slots[key].append((q[sel], n[sel]))
            continue
        charts = material_uv(shell, idx, tile_size / texels_per_metre)
        if compact and shell.facets:
            # Invert the exact midpoint/centroid split of a closed CSG
            # boundary. All three original corners keep the source material.
            def corners_of_facet(a, shell=shell):
                ordered = a[:, 0].reshape(-1, 3, a.shape[-1])
                if shell.faces[0, 1] == shell.faces[1, 3]:
                    return ordered
                return ordered[:, [0, 2, 1]]

            positions, shading, metric = map(corners_of_facet, (q, n, charts))
            t = tangent_frame(positions, metric, shading)
            marker = np.tile([[0, 0, 1], [1, 0, 1], [0, 1, 1]], (len(positions), 1, 1))
            attrs = (positions, shading, metric, t, marker)
            names = np.asarray(shell.finishes)[::3]
        elif bake_uv is None:
            t = _tangents(q, charts, n)
            attrs = (q, n, charts, t)
            names = np.asarray(shell.finishes)
            if compact:
                marker = np.broadcast_to([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], q.shape)
                attrs = tuple(x[:, CORNERS].reshape(-1, 3, x.shape[-1]) for x in (*attrs, marker))
                names = np.repeat(names, 2)
        else:
            # A cut across the diagonal needs distinct UVs and tangents
            # on either side. Keep the authoring quad corners in _AS_FACE.
            atlas = bake_uv[cursor : cursor + 2 * len(q)]
            cursor += len(atlas)
            positions = q[:, CORNERS].reshape(-1, 3, 3)
            shading = n[:, CORNERS].reshape(-1, 3, 3)
            metric = charts[:, CORNERS].reshape(-1, 3, 2)
            t = tangent_frame(positions, atlas, shading)
            attrs = (positions, shading, metric, t, atlas)
            names = np.repeat(np.asarray(shell.finishes), 2)
        for key in sorted(set(shell.finishes)):
            if key not in palette:
                raise ValueError(f"undefined finish: {key}")
            sel = names == key
            slots[key].append(tuple(v[sel] for v in attrs))
    writer = _GLB()
    doc = {
        "asset": {"version": "2.0", "generator": "AssetStudio Solids"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "solid_body", "mesh": 0}],
        "meshes": [{"name": "solid_body", "primitives": writer.primitives}],
        "materials": writer.materials,
        "buffers": [{}],
        "bufferViews": writer.views,
        "accessors": writer.accessors,
    }
    for key, groups in slots.items():
        q, normals, *surface = [np.concatenate(v, axis=0) for v in zip(*groups)]
        atlas = []
        if surface:
            charts, tangents, *atlas = surface
        if stage == "maps":
            mat = _finish(writer, key, palette[key], tile_size, texels_per_metre, layer,
                          source_maps=prepared.get(key) if prepared else None)
        elif stage == "mat":
            color, rough, metal = palette[key][:3]
            mat = writer.material(key, color=list(bytes.fromhex(color)), roughness=rough, metallic=metal)
            flags = palette_render_flags(palette[key])
            mat_obj = writer.materials[mat]
            if flags.get("alphaMode") == "MASK":
                mat_obj["alphaMode"] = "MASK"
                mat_obj["alphaCutoff"] = float(flags.get("alphaCutoff", 0.5))
            elif flags.get("alphaMode") == "BLEND" or (flags.get("alphaMode") is None and palette[key][5] < 1):
                mat_obj["alphaMode"] = "BLEND"
                mat_obj["pbrMetallicRoughness"]["baseColorFactor"][3] = float(palette[key][5])
            if flags.get("doubleSided"):
                mat_obj["doubleSided"] = True
        else:
            mat = writer.material(key, color=[165, 169, 174], metallic=0.0, roughness=0.8)
        # Individual material views and reusable modules must already have the same optical properties as assembly.
        if stage in ("mat", "maps") and (optics := finish_layers.optics(palette[key])):
            writer.materials[mat].setdefault("extensions", {}).update(optics)
        corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        if compact:
            face_corners = atlas.pop().reshape(-1, 3)
        else:
            face_corners = np.tile(corners[CORNERS], (len(q) // 2, 1)) if atlas else np.tile(corners, (len(q), 1))
        channels = {
            "POSITION": writer.array(q.reshape(-1, 3), "VEC3", True),
            "NORMAL": writer.array(normals.reshape(-1, 3), "VEC3"),
            "_AS_FACE": writer.array(face_corners, "VEC3"),
        }
        if stage != "shape":
            channels["TEXCOORD_0"] = writer.array(charts.reshape(-1, 2), "VEC2")
            channels["TANGENT"] = writer.array(tangents.reshape(-1, 4), "VEC4")
        if atlas:
            uv1 = atlas[0].reshape(-1, 2)
            channels["TEXCOORD_1"] = writer.array(uv1, "VEC2")
            if layer:
                if layer.get("albedo") and layer.get("weathered"):
                    channels["COLOR_0"] = writer.array(np.ones((len(uv1), 3), np.float32), "VEC3")
                else:
                    x, y = np.clip((uv1 * layer["side"]).astype(int), 0, layer["side"] - 1).T
                    channels["COLOR_0"] = writer.array(np.clip(layer["tint"][y, x], 0.0, 1.0), "VEC3")
        if atlas or compact:
            indices = np.arange(len(q) * 3)
        else:
            indices = (np.arange(len(q))[:, None] * 4 + [0, 1, 2, 0, 2, 3]).ravel()
        primitive = {"attributes": channels, "indices": writer.array(indices, "SCALAR"), "material": mat}
        # Material boundaries belong to the same closed mesh and pivot.
        writer.primitives.append(primitive)
    if writer.textures:
        doc.update(
            images=writer.images,
            textures=writer.textures,
            samplers=[{"wrapS": 10497, "wrapT": 10497, "minFilter": 9987, "magFilter": 9729}],
        )
    if layer:
        doc["samplers"].append({"wrapS": 33071, "wrapT": 33071, "minFilter": 9987, "magFilter": 9729})
    return _write_maps(doc, writer)
