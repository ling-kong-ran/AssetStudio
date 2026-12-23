"""Builds the two built-in mannequins (bridges/mannequins/{female,male}_mannequin.glb) from the MHR body model.

MHR (Momentum Human Rig, https://github.com/facebookresearch/MHR) is Copyright (c) Meta Platforms, Inc. and affiliates,
Apache License 2.0. Download `mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip` of release v1.2.2 and run

    python scripts/build_mannequins.py <folder with the two archives>

What is changed from the original: one body shape per figure, scaled to its height; the 127 joints are merged into the
bones of the `assetstudio_mannequin` skeleton standard (core_daemon/motion_edit.py) with at most four weights per
vertex; a plain clay material. The result depends on nothing but the archives and this file.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "bridges" / "mannequins"
ARCHIVES = {
    "mhr-assets-v1-common.zip": ("rig.npz", "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724"),
    "mhr-assets-v1-lod1.zip": ("lod1.npz", "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e"),
}
# Identity components of the model (0-19 body, 20-39 head) in standard deviations, height in metres, clay colour.
FIGURES = {
    "female": {"shape": {0: -1.6, 1: 1.25, 20: -1.7, 25: -0.9}, "height": 1.68, "color": [0.82, 0.79, 0.77, 1.0]},
    "male": {"shape": {0: -1.5, 1: -1.2, 2: -0.8, 21: 0.5, 22: 0.7}, "height": 1.78, "color": [0.74, 0.78, 0.82, 1.0]},
}

UP, FRONT = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])


def skeleton() -> dict[str, dict]:
    """bone -> its parent, the MHR joint it sits on, the joint it points at, and which way its Z axis faces."""
    bones: dict[str, dict] = {}

    def add(name: str, parent: str | None, joint: str, to: str, facing) -> None:
        bones[name] = {"parent": parent, "joint": joint, "to": to, "facing": facing}

    add("Hips", None, "root", "c_spine1", FRONT)
    add("Spine", "Hips", "c_spine1", "c_spine2", FRONT)
    add("Spine1", "Spine", "c_spine2", "c_spine3", FRONT)
    add("Spine2", "Spine1", "c_spine3", "c_neck", FRONT)
    add("Neck", "Spine2", "c_neck", "c_head", FRONT)
    add("Head", "Neck", "c_head", "c_head_null", FRONT)
    add("jaw", "Head", "c_jaw", "c_jaw_null", UP)
    for side, s, p in (("Left", ".L", "l_"), ("Right", ".R", "r_")):
        add(f"{side}UpLeg", "Hips", p + "upleg", p + "lowleg", FRONT)
        add(f"{side}Leg", f"{side}UpLeg", p + "lowleg", p + "foot", FRONT)
        add(f"{side}Foot", f"{side}Leg", p + "foot", p + "ball", UP)
        add(f"{side}ToeBase", f"{side}Foot", p + "ball", p + "ball", UP)
        add(f"{side}Shoulder", "Spine2", p + "clavicle", p + "uparm", FRONT)
        add(f"{side}Arm", f"{side}Shoulder", p + "uparm", p + "lowarm", FRONT)
        add(f"{side}ForeArm", f"{side}Arm", p + "lowarm", p + "wrist", FRONT)
        add(f"{side}Hand", f"{side}ForeArm", p + "wrist", p + "middle1", "back of the hand")
        add(f"palm.04{s}", f"{side}Hand", p + "pinky0", p + "pinky1", "back of the hand")
        for finger, bone, parent in (("thumb", "thumb", f"{side}Hand"), ("index", "f_index", f"{side}Hand"),
                                     ("middle", "f_middle", f"{side}Hand"), ("ring", "f_ring", f"{side}Hand"),
                                     ("pinky", "f_pinky", f"palm.04{s}")):
            for i in (1, 2, 3):
                add(f"{bone}.0{i}{s}", parent if i == 1 else f"{bone}.0{i - 1}{s}", f"{p}{finger}{i}",
                    f"{p}{finger}{i + 1}" if i < 3 else f"{p}{finger}_null", "back of the hand")
    return bones


def load(folder: Path) -> dict[str, np.ndarray]:
    data: dict[str, np.ndarray] = {}
    for archive, (member, digest) in ARCHIVES.items():
        raw = (folder / archive).read_bytes()
        found = hashlib.sha256(raw).hexdigest()
        if found != digest:
            raise SystemExit(f"{archive}: sha256 is {found}, expected {digest}")
        with np.load(BytesIO(zipfile.ZipFile(BytesIO(raw)).read(member)), allow_pickle=False) as arrays:
            for name in arrays.files:
                if name != "corrective_blendshapes":  # 650 MB, for posed bodies only
                    data[name] = arrays[name]
    return data


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    (x1, y1, z1, w1), (x2, y2, z2, w2) = a, b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = np.cross(q[:3], v)
    return v + 2 * (q[3] * c + np.cross(q[:3], c))


def joints(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Where the model's joints are in its rest pose."""
    names = [str(n) for n in data["joint_names"]]
    at, turn = np.zeros((len(names), 3)), np.zeros((len(names), 4))
    for i, parent in enumerate(data["joint_parents"]):
        q = data["joint_prerotations"][i].astype(float)
        q /= np.linalg.norm(q)
        t = data["joint_offsets"][i].astype(float)
        at[i] = t if parent < 0 else at[parent] + rotate(turn[parent], t)
        turn[i] = q if parent < 0 else quat_mul(turn[parent], q)
    return dict(zip(names, at))


def frame(direction: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """Rotation with Y along the bone and Z as close to `facing` as that allows."""
    y = direction / np.linalg.norm(direction)
    z = facing - y * (facing @ y)
    if np.linalg.norm(z) < 1e-3:
        raise ValueError("the bone points the way it should face")
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], axis=1)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m.trace()]]) / 3)
    q = vectors[:, values.argmax()]
    return q if q[3] >= 0 else -q


def build(data: dict[str, np.ndarray], gender: str) -> bytes:
    figure = FIGURES[gender]
    verts = data["base_shape"].astype(float)
    for component, amount in figure["shape"].items():
        verts = verts + amount * data["shape_vectors"][component]
    faces = data["faces"].astype(int)
    scale = figure["height"] / (verts[:, 1].max() - verts[:, 1].min())
    ground = np.array([0.0, verts[:, 1].min(), 0.0])
    verts = (verts - ground) * scale
    at = {name: (p - ground) * scale for name, p in joints(data).items()}

    bones = skeleton()
    order = list(bones)
    names = [str(n) for n in data["joint_names"]]
    # A joint without a bone of its own (twist helpers, tongue, eyes) belongs to the nearest one above it.
    owner_of = {spec["joint"]: order.index(bone) for bone, spec in bones.items()}
    owner = np.zeros(len(names), int)
    for i, name in enumerate(names):
        parent = data["joint_parents"][i]
        owner[i] = owner_of[name] if name in owner_of else (owner[parent] if parent >= 0 else 0)

    world: dict[str, np.ndarray] = {}
    for bone, spec in bones.items():
        facing = spec["facing"]
        if isinstance(facing, str):
            p = spec["joint"][:2]
            across, along = at[p + "pinky1"] - at[p + "index1"], at[p + "middle1"] - at[p + "wrist"]
            facing = np.cross(across, along) * (1 if p == "r_" else -1)
        direction = at[spec["to"]] - at[spec["joint"]]
        if not direction.any():
            direction = FRONT  # the toes: nothing beyond them
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = frame(direction, facing), at[spec["joint"]]
        world[bone] = m

    weights = np.zeros((len(verts), len(order)))
    for k in range(data["skin_indices"].shape[1]):
        np.add.at(weights, (np.arange(len(verts)), owner[data["skin_indices"][:, k]]), data["skin_weights"][:, k])
    top = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    top_weights = np.take_along_axis(weights, top, axis=1)
    top_weights /= top_weights.sum(axis=1, keepdims=True)
    top = np.where(top_weights > 0, top, 0)

    normals = np.zeros_like(verts)
    corner = verts[faces]
    face_normals = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    # One vertex per (position, texture coordinate) pair.
    pairs, index = np.unique(np.stack([faces.ravel(), data["texcoord_faces"].ravel()], axis=1), axis=0, return_inverse=True)
    v, uv = pairs[:, 0], data["texcoords"][pairs[:, 1]] * [1, -1] + [0, 1]

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "scripts/build_mannequins.py",
                  "copyright": "MHR (c) Meta Platforms, Inc. and affiliates, Apache-2.0; modified, see LICENSE-MHR.txt"},
        "scene": 0, "scenes": [{"nodes": [0]}], "bufferViews": [], "accessors": [],
        "materials": [{"name": f"StudioClay_{gender.capitalize()}", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": figure["color"], "metallicFactor": 0.04, "roughnessFactor": 0.4}}],
    }
    blob = bytearray()

    def accessor(array: np.ndarray, kind: str, component: int, target: int | None = None, bounds: bool = False) -> int:
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        blob.extend(array.tobytes())
        blob.extend(b"\0" * (-len(blob) % 4))
        gltf["bufferViews"].append(view)
        entry = {"bufferView": len(gltf["bufferViews"]) - 1, "componentType": component, "count": len(array), "type": kind}
        if bounds:
            entry |= {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist()}
        gltf["accessors"].append(entry)
        return len(gltf["accessors"]) - 1

    f4 = np.float32
    attributes = {
        "POSITION": accessor(verts[v].astype(f4), "VEC3", 5126, 34962, True),
        "NORMAL": accessor(normals[v].astype(f4), "VEC3", 5126, 34962),
        "TEXCOORD_0": accessor(uv.astype(f4), "VEC2", 5126, 34962),
        "JOINTS_0": accessor(top[v].astype(np.uint8), "VEC4", 5121, 34962),
        "WEIGHTS_0": accessor(top_weights[v].astype(f4), "VEC4", 5126, 34962),
    }
    triangles = accessor(index.reshape(-1).astype(np.uint16), "SCALAR", 5123, 34963)
    inverse = np.stack([np.linalg.inv(world[b]).T for b in order]).astype(f4).reshape(-1, 16)
    skin = {"joints": [i + 2 for i in range(len(order))], "skeleton": 2, "inverseBindMatrices": accessor(inverse, "MAT4", 5126)}

    nodes: list[dict] = [{"name": "Mannequin", "children": [1, 2]}, {"name": "Body", "mesh": 0, "skin": 0}]
    for bone in order:
        parent = bones[bone]["parent"]
        local = world[bone] if parent is None else np.linalg.inv(world[parent]) @ world[bone]
        node = {"name": bone, "translation": [round(float(x), 7) for x in local[:3, 3]],
                "rotation": [round(float(x), 7) for x in mat_to_quat(local[:3, :3])]}
        kids = [i + 2 for i, b in enumerate(order) if bones[b]["parent"] == bone]
        if kids:
            node["children"] = kids
        nodes.append(node)
    gltf |= {"nodes": nodes, "skins": [skin], "buffers": [{"byteLength": len(blob)}],
             "meshes": [{"name": "Body", "primitives": [{"attributes": attributes, "indices": triangles, "material": 0}]}]}
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    data = load(Path(sys.argv[1]))
    for gender in FIGURES:
        path = OUT / f"{gender}_mannequin.glb"
        path.write_bytes(build(data, gender))
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
