"""Models of the library dealt out over the ground: one copy of each in the file, and a list of the places where it stands."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..i18n import tr
from ..motion_edit import _read_accessor
from ..store import Problem, Store
from ..workflow.edits import _GlbDoc, read_glb_bytes, write_glb_bytes
from . import bounds
from .glb import Glb
from .relief import Relief, waves

INSTANCES = "EXT_mesh_gpu_instancing"
LARGEST_PICTURE = 1024  # points along an edge; what is dealt out is small in the picture
MANY = 3_000_000  # triangles
TRIES = 16  # places that are tried for each copy
NEIGHBOURS = 6
KEPT = {"NORMAL": "normal", "TEXCOORD_0": "uv", "TEXCOORD_1": "uv1", "COLOR_0": "color"}


def put(glb: Glb, name: str, store: Store, row: dict[str, Any], land: Relief) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Adds one row of `spread`: the names of its nodes, its lowest and highest corner, and how many triangles it shows."""
    title = store.asset(row["asset"])["name"]
    if store.is_protected(row["asset"]):
        raise Problem(422, tr("模型 {name} 受授权保护，不能散布到布景里；可以把它作为角色放进场景", name=title), code="PROTECTED_ASSET")
    model = bounds.Model(store.read_asset_bytes(row["asset"]))
    low, high = model.box()
    foot = np.array([(low[0] + high[0]) / 2, low[1] + row["sink"] * (high[1] - low[1]), (low[2] + high[2]) / 2])
    place, turn, size = _deal(row, land, max(high[0] - low[0], high[2] - low[2]) / 2)
    instances = {"attributes": {"TRANSLATION": glb.accessor(place.astype("f4")), "ROTATION": glb.accessor(turn.astype("f4")),
                                "SCALE": glb.accessor(np.repeat(size[:, None], 3, 1).astype("f4"))}}
    glb.uses(INSTANCES)
    names, triangles, copied = [], 0, {}
    for i, (primitive, position, normal, faces) in enumerate(_primitives(model)):
        rows = {"position": position - foot, "normal": normal}
        for key in ("TEXCOORD_0", "TEXCOORD_1", "COLOR_0"):
            if key in primitive["attributes"]:
                values = _read_accessor(model.doc, primitive["attributes"][key])
                rows[KEPT[key]] = np.asarray(values, "f4")
        material = _material(glb, model, primitive.get("material"), copied, title)
        names.append(f"{name}-{i}")
        glb.node(names[-1], [glb.primitive(material, faces, **rows)], extensions={INSTANCES: instances})
        triangles += len(faces) * len(place)
    reach = np.linalg.norm(np.maximum(np.abs(low - foot), np.abs(high - foot)))
    return names, (place - reach * size[:, None]).min(0), (place + reach * size[:, None]).max(0), triangles


def _primitives(model: bounds.Model):
    """The triangles of a model as it stands in its file: its primitive, points, normals and faces."""
    world, _ = model.pose(None, np.zeros(1))
    moved = np.stack([world[0, node] @ inverse for node, inverse in model.movers])
    placed = model.placed(None, np.zeros(1))[0]
    gltf, start = model.doc.gltf, 0
    for node in model.order:
        if "mesh" not in model.nodes[node]:
            continue
        for primitive in gltf["meshes"][model.nodes[node]["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            count = gltf["accessors"][primitive["attributes"]["POSITION"]]["count"]
            here = slice(start, start + count)
            start += count
            faces = _read_accessor(model.doc, primitive["indices"], "SCALAR").astype(int) if "indices" in primitive else np.arange(count)
            faces, position = faces.reshape(-1, 3), placed[here]
            mover = moved[model.joints[here][np.arange(count), model.weights[here].argmax(1)]][:, :3, :3]
            if (np.linalg.det(mover) < 0).mean() > 0.5:
                faces = faces[:, ::-1]
            if "NORMAL" in primitive["attributes"]:
                normal = np.einsum("nji,nj->ni", np.linalg.pinv(mover), _read_accessor(model.doc, primitive["attributes"]["NORMAL"], "VEC3"))
            else:
                corners = position[faces]
                normal = np.zeros_like(position)
                np.add.at(normal, faces.reshape(-1), np.repeat(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), 3, 0))
            yield primitive, position, normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12), faces


def _material(glb: Glb, model: bounds.Model, index: int | None, copied: dict, title: str) -> int:
    """The material with its pictures. Extensions stay out: not every engine reads them."""
    if index is None:
        return glb.material(pbrMetallicRoughness={"metallicFactor": 0, "roughnessFactor": 1})
    if ("material", index) in copied:
        return copied["material", index]
    source = model.doc.gltf["materials"][index]

    def picture(about):
        texture = model.doc.gltf["textures"][about["index"]]
        if "source" not in texture:
            raise Problem(422, tr("模型 {name} 有一张贴图的格式不是 PNG 或 JPEG，不能散布到布景里", name=title), code="SCENE_SET")
        if ("image", texture["source"]) not in copied:
            copied["image", texture["source"]] = glb.picture(*_image(model.doc, texture["source"]))
        return {**{k: v for k, v in about.items() if k != "extensions"}, **copied["image", texture["source"]]}

    made = {}
    for key, value in source.items():
        if key.endswith("Texture"):
            made[key] = picture(value)
        elif key == "pbrMetallicRoughness":
            made[key] = {k: picture(v) if k.endswith("Texture") else v for k, v in value.items() if k != "extensions"}
        elif key not in ("extensions", "extras"):
            made[key] = value
    copied["material", index] = glb.material(**made)
    return copied["material", index]


def _image(doc, index: int) -> tuple[bytes, str]:
    image = doc.gltf["images"][index]
    view = doc.gltf["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    raw, mime = bytes(doc.bin_data[start:start + view["byteLength"]]), image["mimeType"]
    with Image.open(io.BytesIO(raw)) as picture:
        if max(picture.size) <= LARGEST_PICTURE:
            return raw, mime
        picture.thumbnail((LARGEST_PICTURE, LARGEST_PICTURE), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        picture.save(out, "PNG" if mime == "image/png" else "JPEG", **({} if mime == "image/png" else {"quality": 90}))
        return out.getvalue(), mime


def _deal(row: dict[str, Any], land: Relief, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places, turns [x, y, z, w] and sizes."""
    rng = np.random.default_rng(row["seed"])
    count = row["count"]
    size = row["size"][0] * (row["size"][1] / row["size"][0]) ** rng.random(count)
    size = -np.sort(-size)
    at = _places(row, radius * size, rng)
    turn = rng.uniform(0, 2 * math.pi, count)
    turned = np.stack([np.zeros(count), np.sin(turn / 2), np.zeros(count), np.cos(turn / 2)], -1)
    if row["align"]:
        rise = land.slopes(at, np.maximum(radius * size, 0.01))
        up = np.column_stack([-rise[:, 0], np.ones(count), -rise[:, 1]])
        up /= np.linalg.norm(up, axis=1, keepdims=True)
        lean = np.column_stack([up[:, 2], np.zeros(count), -up[:, 0], 1 + up[:, 1]])  # from straight up to `up`
        lean /= np.linalg.norm(lean, axis=1, keepdims=True)
        turned = _then(lean, turned)
    return np.column_stack([at[:, 0], land.height(at), at[:, 1]]), turned, size


def _places(row: dict[str, Any], radius: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """[x, z] of circles with these radii, large ones first. They keep clear of one another as long as there is room: small ones
    find it between the large ones."""
    (inner, outer), gather = row["area"], row["gather"]
    group = max((outer - inner) / 4, 4 * radius[0])
    at, kind = np.empty((len(radius), 2)), np.floor(np.log2(radius[0] / radius) + 1e-9)
    settled: list[tuple[cKDTree, np.ndarray]] = []  # circles of about one size have only a few neighbours that matter

    def touches(spot, own, tree, others, earlier=None):
        far, which = tree.query(spot, k=min(NEIGHBOURS, len(others)))
        far, which = far.reshape(len(spot), -1), which.reshape(len(spot), -1)
        hits = far < own[:, None] + others[which]
        return (hits if earlier is None else hits & (which < earlier[:, None])).any(1)

    for one in np.unique(kind):
        left, here = np.flatnonzero(kind == one), []
        for _ in range(TRIES):
            far, way = np.sqrt(rng.uniform(inner**2, outer**2, len(left))), rng.uniform(0, 2 * math.pi, len(left))
            spot = np.column_stack([far * np.cos(way), far * np.sin(way)])
            at[left] = spot
            wanted = 1 - gather * (1 - np.clip(waves(spot, group, row["seed"]) / 0.5, 0, 1))
            free = rng.random(len(left)) < wanted
            for tree, others in (*settled, *here):
                free &= ~touches(spot, radius[left], tree, others)
            free &= ~touches(spot, radius[left], cKDTree(spot), radius[left], np.arange(len(left)))
            if free.any():
                here.append((cKDTree(spot[free]), radius[left[free]]))
            left = left[~free]
            if not len(left):
                break
        chosen = kind == one
        settled.append((cKDTree(at[chosen]), radius[chosen]))
    return at


def _then(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Turn b first, then a."""
    v = a[:, 3:] * b[:, :3] + b[:, 3:] * a[:, :3] + np.cross(a[:, :3], b[:, :3])
    return np.column_stack([v, a[:, 3] * b[:, 3] - (a[:, :3] * b[:, :3]).sum(1)])


def with_copies(raw: bytes) -> bytes:
    """The same model with a node of its own for every copy, for programs that do not know INSTANCES."""
    doc = read_glb_bytes(raw)
    gltf = doc.gltf
    if INSTANCES not in gltf.get("extensionsUsed", ()):
        return raw
    nodes, roots, known = [], [], {}

    def rows(index):
        if index not in known:
            entry = gltf["accessors"][index]
            start, width = gltf["bufferViews"][entry["bufferView"]]["byteOffset"], int(entry["type"][3])
            known[index] = np.frombuffer(doc.bin_data, "<f4", entry["count"] * width, start).reshape(-1, width).tolist()
        return known[index]

    for node in gltf["nodes"]:
        given = node.get("extensions", {}).get(INSTANCES)
        copies = [{}] if given is None else [
            {"name": f"{node['name']}-{i}", "translation": t, "rotation": r, "scale": s}
            for i, (t, r, s) in enumerate(zip(*(rows(given["attributes"][k]) for k in ("TRANSLATION", "ROTATION", "SCALE"))))]
        for copy in copies:
            roots.append(len(nodes))
            nodes.append({**{k: v for k, v in node.items() if k != "extensions"}, **copy})
    used = [e for e in gltf["extensionsUsed"] if e != INSTANCES]
    made = {**gltf, "nodes": nodes, "scenes": [{"nodes": roots}]}
    made.pop("extensionsUsed")
    return write_glb_bytes(_GlbDoc({**made, **({"extensionsUsed": used} if used else {})}, doc.bin_data, True, []))
