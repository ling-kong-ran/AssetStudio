"""Recognise verified, repeating detail maps and measure their UV footprints.

A wrapping sampler alone does not identify a tiling material. Ordinary UV
atlases frequently use glTF's default wrap mode, and still need padding.
"""

from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image


def base_coordinate(doc, primitive):
    """Inspect the coordinate set the renderer actually uses for albedo."""
    slot = primitive.get("material")
    if not isinstance(slot, int) or not 0 <= slot < len(doc.gltf.get("materials", [])):
        return "TEXCOORD_0"
    pbr = doc.gltf["materials"][slot].get("pbrMetallicRoughness") or {}
    info = pbr.get("baseColorTexture") or {}
    transform = (info.get("extensions") or {}).get("KHR_texture_transform") or {}
    index = transform.get("texCoord", info.get("texCoord", 0))
    return f"TEXCOORD_{index}"


class TileSets:
    def __init__(self, doc):
        self.doc = doc
        self.checked = {}
        self.sets = {}
        self.atlases = {}
        self.atlas_errors = []
        self._seen = set()
        self._images = {}

    def _baked_image(self, index, side, digest):
        texture = self.doc.gltf["textures"][index]
        sampler = self.doc.gltf["samplers"][texture["sampler"]]
        if any(sampler.get(axis) != 33071 for axis in ("wrapS", "wrapT")):
            return False
        source = texture["source"]
        if source not in self._images:
            entry = self.doc.gltf["images"][source]
            view = self.doc.gltf["bufferViews"][entry["bufferView"]]
            offset = view.get("byteOffset", 0)
            raw = memoryview(self.doc.bin_data)[offset : offset + view["byteLength"]]
            if view["buffer"] != 0 or len(raw) != view["byteLength"]:
                return False
            with Image.open(BytesIO(raw)) as image:
                image.verify()
                self._images[source] = (image.size, hashlib.sha256(raw).hexdigest())
        return self._images[source] == ((side, side), digest)

    def _inspect(self, material):
        """Verify the bound maps, repeat sampler and generator parameters together."""
        from .solid_surfaces import finish_maps, validate_palette

        doc = self.doc
        try:
            mat = doc.gltf["materials"][material]
            desc = mat.get("extras", {}).get("studioTile")
            bake = mat.get("extras", {}).get("studioBake")
            if not desc or (mat.get("occlusionTexture") and not bake) or mat.get("emissiveTexture"):
                return False
            pbr = mat["pbrMetallicRoughness"]
            params = validate_palette({"tile": desc["parameters"]})["tile"]
            color, rough, metal, profile, _, _, variance = params[:7]
            expected = finish_maps(color, rough, metal, profile, variance, desc["size"])
            maps = [pbr["baseColorTexture"], pbr["metallicRoughnessTexture"], mat["normalTexture"]]
            if bake:
                # Every projected channel is clamped and bound to the
                # independently measured secondary atlas.
                if (
                    bake.get("texCoord") != 1
                    or not 64 <= bake["size"] <= 4096
                    or maps[1] != mat.get("occlusionTexture")
                    or maps[1] == maps[2]
                ):
                    return False
                for i in (1, 2):
                    slot = maps[i]
                    if (
                        slot.get("texCoord") != 1
                        or slot.get("extensions")
                        or not self._baked_image(slot["index"], bake["size"], desc["maps"][i])
                    ):
                        return False
                if "albedo" in bake:
                    slot = maps[0]
                    return bool(
                        slot.get("texCoord") == 1
                        and not slot.get("extensions")
                        and slot not in maps[1:]
                        and hashlib.sha256(expected[0]).hexdigest() == desc["maps"][0]
                        and self._baked_image(slot["index"], bake["size"], bake["albedo"])
                    )
                maps, expected = maps[:1], expected[:1]
            for slot, png in zip(maps, expected, strict=True):
                if slot.get("texCoord", 0) != 0 or slot.get("extensions"):
                    return False
                texture = doc.gltf["textures"][slot["index"]]
                sampler = doc.gltf["samplers"][texture["sampler"]]
                if any(sampler.get(axis, 10497) != 10497 for axis in ("wrapS", "wrapT")):
                    return False
                source = doc.gltf["images"][texture["source"]]
                view = doc.gltf["bufferViews"][source["bufferView"]]
                if view["buffer"] != 0 or view["byteLength"] != len(png):
                    return False
                offset = view.get("byteOffset", 0)
                raw = memoryview(doc.bin_data)[offset : offset + len(png)]
                if hashlib.sha256(raw).digest() != hashlib.sha256(png).digest():
                    return False
        except (ValueError, ArithmeticError, TypeError, IndexError, KeyError, AttributeError, OSError, SyntaxError):
            return False
        return True

    def add(self, image_id, primitive, uv, faces):
        """A tiled image shared with an atlas must retain the stricter atlas checks."""
        m = primitive.get("material")
        if not isinstance(m, int) or m < 0 or image_id < 0:
            return
        if m not in self.checked:
            self.checked[m] = self._inspect(m)
        mat = self.doc.gltf["materials"][m]
        bake = mat.get("extras", {}).get("studioBake")
        if bake:
            if not self.checked[m] or "TEXCOORD_1" not in primitive["attributes"]:
                self.atlas_errors.append("missing or changed bake atlas binding")
                self.sets[image_id] = False
                return
            from .motion_edit import _read_accessor

            second = _read_accessor(self.doc, primitive["attributes"]["TEXCOORD_1"], "VEC2")
            if len(second) != len(uv) or not np.isfinite(second).all() or second.min() < 0 or second.max() > 1:
                self.atlas_errors.append("invalid UV1 coordinates")
                self.sets[image_id] = False
                return
            key = (mat["normalTexture"]["index"], mat["occlusionTexture"]["index"], bake["size"])
            tri = second[faces]
            # Exclude only true replicas (same per-face coordinates and
            # prototype identity). A different surface still competes for space.
            proto = primitive.get("extras", {}).get("studioUVPrototype")
            signature = (
                key,
                proto,
                hashlib.sha256(
                    np.sort(tri.view("V" + str(tri.dtype.itemsize * 2)).reshape(-1, 3), axis=1).tobytes()
                ).digest(),
            )
            if not proto or signature not in self._seen:
                self.atlases.setdefault(key, []).append(tri)
                self._seen.add(signature)
            if "albedo" in bake:
                # An albedo atlas is never entitled to periodic UV exemptions.
                self.sets[image_id] = False
                return
        if not self.checked[m] or not self.sets.get(image_id, True):
            self.sets[image_id] = False
            return
        # Paired triangles of a quad must not fold back across their diagonal.
        # This test is independent of which way the part was mirrored.
        t = uv[faces]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        areas = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        pairs = np.flatnonzero(
            (faces[:-1, 0] == faces[1:, 0]) & ((faces[:-1, 2] == faces[1:, 1]) | (faces[:-1, 1] == faces[1:, 2]))
        )
        self.sets[image_id] = bool(
            np.all(areas[pairs] * areas[pairs + 1] > 0)
            and np.all(np.abs(areas) > 1e-13)
            and np.max(np.abs(t)) < 2048
        )

    def __contains__(self, image_id):
        return self.sets.get(image_id, False)

    def measure_bakes(self, cfg):
        from .delivery_diagnostics import _rasterize_uv_triangles
        from .stage_quality import _measure_island_padding, _uv_island_ids

        rows = []
        for (_, _, side), batch in self.atlases.items():
            tri = np.concatenate(batch).astype(np.float64)
            a, b = (tri[:, 1:] - tri[:, :1]).transpose(1, 0, 2)
            area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            groups = np.full(len(tri), -1, dtype=np.int32)
            result = _rasterize_uv_triangles(tri, min(1024, side), group_ids=groups)
            covered = int(result["coverage"].sum())
            pct = 100 * float(result["overlap_accidental"].sum()) / max(1, covered)
            fraction = covered / result["coverage"].size
            required = max(2.0, float(cfg.get("minPaddingPxAt1024", 2.0)) * side / 1024)
            gap, close = _measure_island_padding(tri, _uv_island_ids(tri), groups, side, required)
            ok = bool(
                (area > 1e-14).all()
                and pct <= cfg.get("maxOverlapAreaPct", 0.5)
                and fraction >= cfg.get("minPackingEfficiency", 0.4)
                and gap >= required * 0.5
                and close <= cfg.get("maxCloseBorderPct", 5.0)
            )
            rows.append(
                {
                    "side": side,
                    "triangles": len(tri),
                    "overlapPct": round(pct, 4),
                    "packingPct": round(fraction * 100, 2),
                    "paddingPx": gap,
                    "closeBorderPct": close,
                    "ok": ok,
                }
            )
        return rows


def raster_tile(triangles, size, *, values=None, flat_mask=None):
    """Measure the union on a periodic domain, including UVs outside [0,1].

    Work in descending area order. Large faces often fully cover the tile.
    Retain real coverage and reuse counts; a thin strip covering 10% still
    reports 10% utilization even when it repeats a thousand times.
    """
    import cv2

    hits = np.zeros((size, size), np.uint8)
    scalar = np.zeros((size, size), np.float32) if values is not None else None
    flat = np.zeros_like(hits) if flat_mask is not None else None
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    origin = np.floor(triangles.mean(axis=1))
    offsets = triangles - origin[:, None, :]
    limit = np.floor(offsets.min(axis=1)).astype(int)
    high = np.ceil(offsets.max(axis=1)).astype(int)
    tested = 0
    saturated = False
    for done, i in enumerate(np.argsort(-area)):
        if saturated and scalar is None and flat is not None and not flat_mask[i]:
            continue
        low_x, low_y = limit[i]
        hi_x, hi_y = high[i]
        if tested - done > 500_000:  # one tile for every triangle is the least, whatever the size of the mesh
            raise ValueError("the UVs repeat the texture too many times over to be measured")
        # Start at the centroid, including for very large polygons.
        xs = sorted(range(low_x, hi_x), key=abs)
        ys = sorted(range(low_y, hi_y), key=abs)
        for y in ys:
            for x in xs:
                tested += 1
                poly = np.rint(((offsets[i] - [x, y]) * size - 0.5) * 16).astype(np.int32)
                left, top = np.maximum(poly.min(0) // 16, 0)
                right, bottom = np.minimum(poly.max(0) // 16 + 2, size)
                if right <= left or bottom <= top:
                    continue
                sl = np.s_[top:bottom, left:right]
                mask = np.zeros((bottom - top, right - left), np.uint8)
                poly -= np.array([left, top], np.int32) * 16
                cv2.fillConvexPoly(mask, poly, 1, shift=4)
                cv2.add(hits[sl], mask, dst=hits[sl])
                if flat is not None and flat_mask[i]:
                    flat[sl] |= mask
                if scalar is not None:
                    np.maximum(scalar[sl], mask * float(values[i]), out=scalar[sl])
                if tested <= 8 or tested % 64 == 0:
                    saturated = saturated or hits.min() >= 2
                    if saturated and (flat is None or flat.all()) and scalar is None:
                        break
            else:
                continue
            break
        else:
            continue
        break
    out = {"coverage": hits > 0, "overlap_shared": hits > 1, "overlap_accidental": np.zeros_like(hits, dtype=bool)}
    if flat is not None:
        out["flat_interior"] = flat > 0
    if scalar is not None:
        out["scalar_map"] = scalar
    return out
