"""Small self-contained models as GLB bytes, and the tools to build and read them without the code under test."""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Callable

import numpy as np


def sample_glb():
    vertices = struct.pack("<9f",-0.5,0,0, 0.5,0,0, 0,1,0)
    times = struct.pack("<2f",0,1)
    translations = struct.pack("<6f",0,0,0, 0.25,0,0)
    data = vertices + times + translations
    scene = {
        "asset":{"version":"2.0","generator":"AssetStudio integration fixture"},
        "scenes":[{"nodes":[0]}],"scene":0,"nodes":[{"name":"Signal","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"name":"Jade","pbrMetallicRoughness":{"baseColorFactor":[0.1,0.8,0.5,1]}}],
        "animations":[{"name":"signal-rise","channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],
                       "samplers":[{"input":1,"output":2}]}],
        "buffers":[{"byteLength":len(data)}],
        "bufferViews":[{"buffer":0,"byteLength":36,"byteOffset":0},{"buffer":0,"byteLength":8,"byteOffset":36},
                       {"buffer":0,"byteLength":24,"byteOffset":44}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},
                     {"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                     {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
    }
    raw = json.dumps(scene, separators=(",",":")).encode()
    raw += b" " * (-len(raw) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28+len(raw)+len(data),len(raw),b"JSON")
            + raw + struct.pack("<I4s",len(data),b"BIN\0")+data)


def conversion(model: Path, *, materials_apart: bool = False) -> dict:
    """What import_glb.py would say of a model: what each material is called in Blender, where every name is there once, and which one it is."""
    names: dict[str, int] = {}
    for row in _split_glb(model.read_bytes())[0]["materials"] if materials_apart else ():
        again = sum(name.partition(".0")[0] == row["name"] for name in names)
        names[row["name"] + f".{again:03d}" * bool(again)] = row["extras"]["assetstudio_material"]
    return {"materialNames": names} if materials_apart else {}


def _split_glb(data: bytes) -> tuple[dict, bytes]:
    assert len(data) >= 20 and data[:4] == b"glTF", "not a valid GLB"
    version, total_len, chunk_len, chunk_type = struct.unpack("<III4s", data[4:20])
    assert version == 2 and chunk_type == b"JSON" and 20 + chunk_len <= total_len <= len(data)
    doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    assert isinstance(doc, dict)
    return doc, data[20 + chunk_len : total_len]


def assert_glb_matches_except_licence(
    exported: bytes,
    source: bytes,
    expected_licence: str,
    expected_licence_until: str | None = None,
) -> None:
    """Assert `exported` is identical to `source` except for `asset.extras.assetstudio` licence fields,
    and that `source` itself carries no licence mark."""
    exp_doc, exp_tail = _split_glb(exported)
    src_doc, src_tail = _split_glb(source)

    src_asset = src_doc.get("asset") or {}
    src_extras = src_asset.get("extras") if isinstance(src_asset.get("extras"), dict) else {}
    src_ns = src_extras.get("assetstudio") if isinstance(src_extras.get("assetstudio"), dict) else {}
    assert "licence" not in src_ns and "licenceUntil" not in src_ns

    exp_extras = (exp_doc.get("asset") or {}).get("extras")
    assert isinstance(exp_extras, dict) and isinstance(exp_extras.get("assetstudio"), dict)
    exp_ns = exp_extras["assetstudio"]
    assert exp_ns.pop("licence", None) == expected_licence
    assert exp_ns.pop("licenceUntil", None) == expected_licence_until
    if not exp_ns and "assetstudio" not in src_extras:
        exp_extras.pop("assetstudio", None)
    if not exp_extras and "extras" not in src_asset:
        exp_doc["asset"].pop("extras", None)

    assert exp_doc == src_doc
    assert exp_tail == src_tail


# ---------------------------------------------------------------- building and reading models byte by byte

_NAMES = {"pos": "POSITION", "normals": "NORMAL", "uvs": "TEXCOORD_0"}
_TYPES = {5121: np.dtype("u1"), 5123: np.dtype("<u2"), 5125: np.dtype("<u4"), 5126: np.dtype("<f4")}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def pack_glb(gltf: dict, data: bytes) -> bytes:
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    data = bytes(data) + bytes(-len(data) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def unpack_glb(raw: bytes) -> tuple[dict, bytes]:
    """The glTF document and the binary chunk, which must fill the file exactly."""
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert raw[:8] == struct.pack("<4sI", b"glTF", 2) and struct.unpack_from("<I", raw, 8)[0] == len(raw)
    assert kind == b"JSON" and size % 4 == 0
    length, kind = struct.unpack_from("<I4s", raw, 20 + size)
    data = raw[28 + size:]
    assert kind == b"BIN\0" and length == len(data) and length % 4 == 0
    return json.loads(raw[20:20 + size]), data


class GlbBuilder:
    """Collects arrays in one buffer, in the order they are added, and packs them with a glTF document."""

    def __init__(self) -> None:
        self.data, self.views, self.accessors = bytearray(), [], []

    def view(self, raw: bytes, **extra) -> int:
        self.data.extend(bytes(-len(self.data) % 4))
        self.views.append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw), **extra})
        self.data.extend(raw)
        return len(self.views) - 1

    def accessor(self, values, view: int | None = None, **extra) -> int:
        """Floats are stored as float32 and signed integers as uint16; `view` takes data that is already there."""
        array = np.asarray(values)
        array = array.astype({"f": "<f4", "i": "<u2"}.get(array.dtype.kind, array.dtype))
        width = array.shape[1] if array.ndim == 2 else 1
        entry = {"bufferView": self.view(array.tobytes()) if view is None else view,
                 "componentType": next(code for code, dtype in _TYPES.items() if dtype == array.dtype),
                 "count": len(array), "type": next(kind for kind, w in _WIDTHS.items() if w == width), **extra}
        if width == 3:
            entry.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def primitive(self, mesh: dict, **extra) -> dict:
        """`mesh` holds `pos` and `faces`, and optionally `normals` and `uvs`."""
        return {"attributes": {name: self.accessor(mesh[key]) for key, name in _NAMES.items() if key in mesh},
                "indices": self.accessor(np.asarray(mesh["faces"]).reshape(-1)), **extra}

    def pack(self, nodes: list[dict], primitives: list[dict], **gltf) -> bytes:
        """One mesh per primitive; the nodes nobody has as a child are the roots."""
        children = {child for node in nodes for child in node.get("children", ())}
        return pack_glb({
            "asset": {"version": "2.0"}, "scene": 0, "nodes": nodes,
            "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in children]}],
            "meshes": [{"primitives": [primitive]} for primitive in primitives],
            "accessors": self.accessors, "bufferViews": self.views, "buffers": [{"byteLength": len(self.data)}], **gltf,
        }, self.data)


def read_accessor(gltf: dict, data: bytes, index: int) -> np.ndarray:
    entry = gltf["accessors"][index]
    view = gltf["bufferViews"][entry["bufferView"]]
    dtype, width = _TYPES[entry["componentType"]], _WIDTHS[entry["type"]]
    rows = np.ndarray((entry["count"], width), dtype, data, view.get("byteOffset", 0) + entry.get("byteOffset", 0),
                      (view.get("byteStride", dtype.itemsize * width), dtype.itemsize)).copy()
    return rows[:, 0] if width == 1 else rows


def quaternion(axis: tuple[float, float, float], degrees: float) -> list[float]:
    half = math.radians(degrees) / 2
    return [*(np.asarray(axis) / np.linalg.norm(axis) * math.sin(half)).tolist(), math.cos(half)]


def rotation(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def world_matrix(gltf: dict, name: str) -> np.ndarray:
    nodes = gltf["nodes"]
    index = next(i for i, node in enumerate(nodes) if node.get("name") == name)
    world = np.eye(4)
    while index is not None:
        node, local = nodes[index], np.eye(4)
        if "matrix" in node:
            local = np.reshape(node["matrix"], (4, 4)).T
        else:
            local[:3, :3] = rotation(node.get("rotation", [0, 0, 0, 1])) * node.get("scale", [1, 1, 1])
            local[:3, 3] = node.get("translation", [0, 0, 0])
        world = local @ world
        index = next((i for i, other in enumerate(nodes) if index in other.get("children", ())), None)
    return world


def placed(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def read_mesh(raw: bytes, name: str) -> dict[str, np.ndarray]:
    """The first primitive of a node: `pos`, `faces`, `normals`, `uvs`, and its points in model space as `world`."""
    gltf, data = unpack_glb(raw)
    node = next(n for n in gltf["nodes"] if n.get("name") == name)
    primitive = gltf["meshes"][node["mesh"]]["primitives"][0]
    mesh = {key: read_accessor(gltf, data, primitive["attributes"][attribute]).astype(float)
            for key, attribute in _NAMES.items() if attribute in primitive["attributes"]}
    mesh["faces"] = read_accessor(gltf, data, primitive["indices"]).astype(int).reshape(-1, 3)
    mesh["world"] = placed(world_matrix(gltf, name), mesh["pos"])
    return mesh


# ---------------------------------------------------------------- a tube on a chain of bones


def hard_weights(y: float) -> list[float]:
    """Each segment follows its own bone; the cuts sit exactly at the joint heights 1 and 2."""
    bone = 0 if y < 1.0 - 1e-6 else 1 if y < 2.0 - 1e-6 else 2
    return [1.0 if b == bone else 0.0 for b in range(3)]


def skinned_tube(weights: Callable[[float], list[float]] | None = hard_weights, *,
                 names: tuple[str, ...] = ("base", "mid", "tip"), heights: tuple[float, ...] = (0.0, 1.0, 2.0),
                 along: str = "y", second_arm: bool = False) -> bytes:
    """An 8-sided tube of radius 0.5 and height 3; with `weights` it is skinned to a chain of bones at `heights`.
    `along="x"` lays the whole thing down on the x axis; `second_arm` adds a copy at x = -4 with its own bones named
    `<name>_other`."""
    ring, rings, bones, copies = 8, 25, len(heights), 2 if second_arm else 1
    verts = np.array([[0.5 * math.cos(2 * math.pi * i / ring), r * 0.125, 0.5 * math.sin(2 * math.pi * i / ring)]
                      for r in range(rings) for i in range(ring)])
    faces = np.array([tri for r in range(rings - 1) for i in range(ring) for a, b in [(r * ring + i, r * ring + (i + 1) % ring)]
                      for tri in ([a, b, b + ring], [a, b + ring, a + ring])])
    swap = [1, 0, 2] if along == "x" else [0, 1, 2]
    offsets = [np.array([-4.0 * n, 0, 0]) for n in range(copies)]
    glb, nodes = GlbBuilder(), []
    tube = glb.primitive({"pos": np.concatenate([verts + offset for offset in offsets])[:, swap],
                          "faces": np.concatenate([faces + len(verts) * n for n in range(copies)])})
    if weights is None:
        return glb.pack([{"name": "tube", "mesh": 0}], [tube])
    up, inverse = np.eye(3)[swap][1], []
    for arm, offset in enumerate(offsets):
        for b, height in enumerate(heights):
            start = offset[swap] + up * height if b == 0 else up * (height - heights[b - 1])
            node = {"name": names[b] + ("_other" if arm else ""), "translation": start.tolist()}
            if b + 1 < bones:
                node["children"] = [len(nodes) + 1]
            nodes.append(node)
            world = np.eye(4)
            world[3, :3] = -(offset[swap] + up * height)  # inverse of a translation, column-major
            inverse.append(world.reshape(-1))
    columns = 8 if bones > 4 else 4
    spare = [0] * (columns - bones)
    joints = np.array([[arm * bones + b for b in range(bones)] + spare for arm in range(copies) for _ in verts], dtype="u1")
    shares = np.array([weights(float(y)) + spare for _ in range(copies) for y in verts[:, 1]], dtype=float)
    for n in range(columns // 4):
        tube["attributes"][f"JOINTS_{n}"] = glb.accessor(joints[:, 4 * n:4 * n + 4])
        tube["attributes"][f"WEIGHTS_{n}"] = glb.accessor(shares[:, 4 * n:4 * n + 4])
    skin = {"joints": list(range(len(nodes))), "inverseBindMatrices": glb.accessor(np.array(inverse))}
    return glb.pack([*nodes, {"name": "tube", "mesh": 0, "skin": 0}], [tube], skins=[skin])
