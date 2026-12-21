"""Same-camera render comparisons of the exported LODs, including tangent-space maps.

The four geometry checks in stage_quality stay independent of this check.
We use the selected mesh primitives, samplers, world transforms and materials
from each file. Fixed cameras come from LOD0, never a per-level reframing.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .delivery_audit import _instances, _mapping
from .draft_views import _sample, _texture
from .inspection_rays import Inspector
from .motion_edit import _load_glb, _read_accessor
from .quality_render import _unit
from .solid_bake import _mix

VIEWS = (
    ("front", 0, 0),
    ("right", 90, 0),
    ("top", 0, 90),
    ("back", 180, 5),
    ("threeQuarter", 45, 32),
    ("reverse", -135, 24),
)


class _Channels:
    """Additional visible samples from the normal, roughness, metal and emission maps."""

    def __init__(self, path, scene, side):
        doc = _load_glb(path)
        g = doc.gltf
        images = {}
        self.parts = []
        for _, node, world, _ in _instances(g):
            linear = world[:3, :3]
            for raw in g["meshes"][node["mesh"]]["primitives"]:
                if raw.get("mode", 4) not in (4, 5, 6):
                    continue
                part, _ = scene.parts[len(self.parts)]
                mat = g["materials"][raw["material"]] if "material" in raw else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                channels = {}

                def binding(info, *, raw=raw, part=part, channels=channels):
                    if not info:
                        return None
                    tex = g["textures"][info["index"]]
                    src = tex["source"]
                    if src not in images:
                        images[src] = _texture(doc, src, max_side=side)
                        if sum(x.nbytes for x in images.values()) > 256 * 1024**2:
                            raise ValueError("LOD material samples exceed memory limit")
                    uv, _, scale, offset, rotation = _mapping(
                        doc, raw, len(part.points), part.indices, info, channels
                    )
                    c, s = np.cos(rotation), np.sin(rotation)
                    uv = (uv * scale) @ [[c, s], [-s, c]] + offset
                    sampler = g["samplers"][tex["sampler"]] if "sampler" in tex else {}
                    return SimpleNamespace(image=images[src], sampler=sampler, uv=uv.astype(np.float32))

                normal = binding(mat.get("normalTexture"))
                tangent = None
                if normal is not None:
                    tangent = _read_accessor(doc, raw["attributes"]["TANGENT"], "VEC4").astype(np.float32)
                    tangent[:, :3] = _unit(tangent[:, :3] @ linear.T)
                    tangent[:, 3] *= np.sign(np.linalg.det(linear))
                factors = np.array([pbr.get("roughnessFactor", 1.0), pbr.get("metallicFactor", 1.0)])
                emission = np.asarray(mat.get("emissiveFactor", [0.0, 0.0, 0.0]), dtype=float)
                emission *= (
                    mat.get("extensions", {})
                    .get("KHR_materials_emissive_strength", {})
                    .get("emissiveStrength", 1.0)
                )
                self.parts.append(
                    (
                        normal,
                        tangent,
                        (mat.get("normalTexture") or {}).get("scale", 1.0),
                        binding(pbr.get("metallicRoughnessTexture")),
                        factors,
                        emission,
                        binding(mat.get("emissiveTexture")),
                    )
                )
        if len(self.parts) != len(scene.parts):
            raise ValueError("LOD primitive inventory differs from the visible scene")

    def __call__(self, index, tri, weights, vectors, keep, draw):
        normal, tangent, scale, orm, factors, emission, lights = self.parts[index]

        def read(slot):
            return _sample(slot, _mix(slot.uv[tri], weights))[:, :3]

        if orm is not None:
            self.pbr[draw, :2] = read(orm)[keep, 1:3] * factors
        else:
            self.pbr[draw, :2] = factors
        if lights is not None:
            srgb = read(lights)[keep]
            emission = emission * np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        self.pbr[draw, 2:] = emission / (1 + emission)
        if normal is None:
            return vectors
        shading = _unit(vectors)
        frame = _mix(tangent[tri], weights)
        t = frame[:, :3]
        t = _unit(t - shading * (t * shading).sum(1, keepdims=True))
        b = np.cross(shading, t) * np.sign(frame[:, 3:])
        q = 2 * read(normal) - 1
        return (t * q[:, 0:1] + b * q[:, 1:2]) * scale + shading * q[:, 2:3]


def _measure(first, second):
    a, pa = first
    b, pb = second
    mask_a = a.rgba[:, :, 3] > 0
    mask_b = b.rgba[:, :, 3] > 0
    mask = mask_a & mask_b
    hits = int(mask.sum())
    if not hits:
        raise ValueError("no shared visible pixels across LODs")
    delta = np.abs(a.rgba[mask].astype(np.float32) - b.rgba[mask]) / 255.0
    dot = (a.normal[mask] * b.normal[mask]).sum(1)
    angles = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    pbr = np.abs(pa[mask] - pb[mask])
    metrics = {
        "silhouetteIoUPct": 100 * hits / int(np.count_nonzero(mask_a | mask_b)),
        "meanColorShift": delta[:, :3].mean(),
        "meanAlphaShift": delta[:, 3].mean(),
        "meanNormalDeg": angles.mean(),
        "normalJumpPct": 100 * np.mean(angles > 30),
        "meanSurfaceShift": pbr.mean(0).max(),
        "visiblePixels": hits,
    }
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("non-finite LOD measurements")
    return {k: round(float(v), 5) if k != "visiblePixels" else v for k, v in metrics.items()}


def compare(paths, settings, check=lambda: None, *, size=192, output=None):
    """Check both the immediate transition and total drift from LOD0."""
    rows = []
    failures = []
    cameras = {}
    first = previous = None
    limits = {
        "meanColorShift": settings["maxMeanColorShift"],
        "meanAlphaShift": settings["maxMeanAlphaShift"],
        "meanNormalDeg": settings["maxMeanNormalDeg"],
        "normalJumpPct": settings["maxNormalJumpPct"],
        "meanSurfaceShift": settings["maxMeanSurfaceShift"],
    }
    if len(paths) < 2:
        raise ValueError("no LOD transitions to measure")
    for level, path in enumerate(paths):
        check()
        # Inspection mips sample the delivery file at four times the test
        # viewport width. Only the read-only observer uses these mips.
        side = min(1024, 4 * size)
        scene = Inspector(path, authoring=True, texture_side=side)
        surface = _Channels(path, scene, side)
        current = {}
        for name, az, el in VIEWS:
            check()
            if not level:
                cameras[name] = scene.orbit(az, el)
            surface.pbr = np.zeros((size * size, 5), np.float32)
            frame = scene.project(cameras[name], size=size, surface=surface)
            current[name] = (frame, surface.pbr.reshape(size, size, 5))
            if output:
                from PIL import Image

                output.mkdir(exist_ok=True, parents=True)
                Image.fromarray(frame.rgba).save(output / f"lod{level}_{name}.png")
                normal = np.clip(frame.normal * 127.5 + 127.5, 0, 255).astype(np.uint8)
                Image.fromarray(normal).save(output / f"lod{level}_{name}_normal.png")
            for base, ref in ([(level - 1, previous)] if level else []) + ([(0, first)] if level > 1 else []):
                data = _measure(ref[name], current[name])
                failed = [k for k, limit in limits.items() if data[k] > limit]
                if data["silhouetteIoUPct"] < settings["minSilhouetteIoUPct"]:
                    failed.append("silhouetteIoUPct")
                if failed:
                    failures.append(f"LOD{base}→{level} {name}: " + ", ".join(f"{k}={data[k]}" for k in failed))
                rows.append({"from": base, "to": level, "view": name, **data, "failed": failed})
        if not level:
            first = current
        previous = current
        del surface, scene
    return {
        "size": size,
        "views": [v[0] for v in VIEWS],
        "rows": rows,
        "passed": not failures,
        "failures": failures,
    }
