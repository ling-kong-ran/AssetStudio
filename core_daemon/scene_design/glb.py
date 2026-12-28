"""Writes the model file of a set: arrays, pictures, materials and nodes of one GLB. And what engines need in every model."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ..workflow import shape
from .. import glb_file
from ..workflow.edits import read_glb_bytes, write_glb_bytes

COMPONENT = {"i1": 5120, "u1": 5121, "i2": 5122, "u2": 5123, "u4": 5125, "f4": 5126}
KIND = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
VERTICES, INDICES = 34962, 34963
SHINES = "KHR_materials_emissive_strength"  # in cd/m2 for the materials of a set; a model of the library keeps its own number
ATTRIBUTES = {"position": "POSITION", "normal": "NORMAL", "uv": "TEXCOORD_0", "uv1": "TEXCOORD_1", "color": "COLOR_0"}


class Glb:
    def __init__(self) -> None:
        self.doc: dict[str, Any] = {"asset": {"version": "2.0", "generator": "AssetStudio"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": []}
        self.data = bytearray()
        self.textures: dict[bytes, int] = {}

    def _add(self, key: str, entry: dict[str, Any]) -> int:
        self.doc.setdefault(key, []).append(entry)
        return len(self.doc[key]) - 1

    def view(self, raw: bytes, **about: Any) -> int:
        self.data += bytes(-len(self.data) % 4)
        self.data += raw
        return self._add("bufferViews", {"buffer": 0, "byteOffset": len(self.data) - len(raw), "byteLength": len(raw), **about})

    def accessor(self, rows: np.ndarray, *, target: int | None = None, normalized: bool = False, extent: bool = False) -> int:
        rows = np.ascontiguousarray(rows)
        width = rows.shape[1] if rows.ndim == 2 else 1
        entry = {"bufferView": self.view(rows.astype(rows.dtype.newbyteorder("<")).tobytes(), **({"target": target} if target else {})),
                 "componentType": COMPONENT[rows.dtype.str[1:]], "count": len(rows), "type": KIND[width]}
        if normalized:
            entry["normalized"] = True
        if extent:
            entry |= {"min": rows.min(0).tolist(), "max": rows.max(0).tolist()}
        return self._add("accessors", entry)

    def primitive(self, material: int, faces: np.ndarray, **rows: np.ndarray) -> dict[str, Any]:
        """`rows` by the names of ATTRIBUTES. Whole numbers stand for 0 to 1."""
        faces = faces.reshape(-1).astype("u4" if len(rows["position"]) > 0xFFFF else "u2")
        attributes = {}
        for name, values in rows.items():
            whole = values.dtype.kind == "u"
            attributes[ATTRIBUTES[name]] = self.accessor(values if whole else values.astype("f4"), target=VERTICES, normalized=whole, extent=name == "position")
        return {"attributes": attributes, "indices": self.accessor(faces, target=INDICES), "material": material}

    def picture(self, raw: bytes, mime: str) -> dict[str, int]:
        """A repeating texture, as a material names it. The same picture is in the file once."""
        if not self.doc.get("samplers"):
            self._add("samplers", {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        name = hashlib.sha256(raw).digest()
        if name not in self.textures:
            image = self._add("images", {"bufferView": self.view(raw), "mimeType": mime})
            self.textures[name] = self._add("textures", {"sampler": 0, "source": image})
        return {"index": self.textures[name]}

    def material(self, **about: Any) -> int:
        return self._add("materials", about)

    def node(self, name: str, primitives: list[dict[str, Any]], **about: Any) -> None:
        node = self._add("nodes", {"name": name, "mesh": self._add("meshes", {"name": name, "primitives": primitives}), **about})
        self.doc["scenes"][0]["nodes"].append(node)

    def uses(self, extension: str) -> None:
        if extension not in self.doc.setdefault("extensionsUsed", []):
            self.doc["extensionsUsed"].append(extension)

    def bytes(self) -> bytes:
        return write_glb_bytes(glb_file.Document({**self.doc, "buffers": [{"byteLength": len(self.data) + -len(self.data) % 4}]}, bytes(self.data), True, []))


def with_normals(raw: bytes) -> bytes:
    """The model with normals on the triangles that come without: flat ones, as the format says and the app draws them. Engines make round
    ones of their own."""
    doc = read_glb_bytes(raw)
    bare = [part for mesh in doc.gltf.get("meshes", []) for part in mesh["primitives"] if part.get("mode", 4) == 4 and "NORMAL" not in part["attributes"]]
    for part in bare:
        points = shape._read_accessor(doc, part["attributes"]["POSITION"], "VEC3")
        order = shape._read_accessor_raw(doc, part.pop("indices"), "SCALAR")[0] if "indices" in part else np.arange(len(points))
        order = order[:len(order) // 3 * 3]

        def add(rows: np.ndarray, **about: Any) -> int:
            doc.gltf["accessors"].append({**about, "bufferView": shape._append_buffer_view(doc, np.ascontiguousarray(rows).tobytes(), target=VERTICES), "count": len(rows)})
            return len(doc.gltf["accessors"]) - 1

        # Every triangle gets corners of its own.
        for rows in (part["attributes"], *part.get("targets", [])):
            for name, index in rows.items():
                values, about = shape._read_accessor_raw(doc, index)
                rows[name] = add(values[order], **{key: value for key, value in about.items() if key != "byteOffset"})
        a, b, c = np.moveaxis(points[order].reshape(-1, 3, 3), 1, 0)
        across = np.cross(b - a, c - a)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-30)
        part["attributes"]["NORMAL"] = add(np.repeat(across, 3, 0).astype("<f4"), componentType=COMPONENT["f4"], type="VEC3")
    return write_glb_bytes(doc) if bare else raw
