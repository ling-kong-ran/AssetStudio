"""A model that has every kind of surface a delivery must keep: pictures for colour, metal and roughness, bumps, shade and glow, one
surface to see through, one seen from both sides, two of one name, one without a name, one with colours of its points, one that
says something no engine shows, and a part that has no material at all."""
from __future__ import annotations

import io

import numpy as np
from glb_fixture import GlbBuilder
from PIL import Image

from core_daemon.workflow.edits import read_glb_bytes, write_glb_bytes
from core_daemon.workflow.shape import _append_buffer_view

COLORS = np.array([[[200, 40, 30], [40, 170, 60]], [[40, 70, 200], [230, 200, 40]]], "u1")
NAMES = ["Painted", "Glass", "Leaf", "Twin", "Twin", None, ' "Velvet": 1/2.', "Dyed", "Packed"]  # one of them is no name for a file


def png(rows: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.kron(rows, np.ones((32, 32, 1), "u1"))).save(out, "PNG")
    return out.getvalue()


def ball(rings: int = 12, around: int = 24) -> dict:
    v, u = np.meshgrid(np.linspace(0, 1, rings + 1), np.linspace(0, 1, around + 1), indexing="ij")
    up, turn = v * np.pi, u * 2 * np.pi
    normals = np.stack([np.sin(up) * np.sin(turn), np.cos(up), np.sin(up) * np.cos(turn)], -1).reshape(-1, 3)
    at = np.arange(rings)[:, None] * (around + 1) + np.arange(around)
    faces = np.stack([at, at + around + 1, at + around + 2, at, at + around + 2, at + 1], -1).reshape(-1, 3)
    return {"pos": normals * .45, "normals": normals, "uvs": np.stack([u, v], -1).reshape(-1, 2), "faces": faces}


def pane() -> dict:
    """Looks along -z: from the front only its hidden side can be seen."""
    return {"pos": np.array([[-.4, -.4, 0], [.4, -.4, 0], [.4, .4, 0], [-.4, .4, 0]]), "normals": np.array([[0, 0, -1.]] * 4),
            "uvs": np.array([[0, 1.], [1, 1], [1, 0], [0, 0]]), "faces": np.array([[0, 2, 1], [0, 3, 2]])}


def worn_glb(*, tint=(1, 1, 1), paint: np.ndarray = COLORS, without: tuple[int, ...] = (), bone: bool = False) -> bytes:
    """Nine balls and panes in three rows. `tint` and `paint`: another version of the first material; `without`: parts that are left out;
    `bone`: all of them hang on one."""
    build = GlbBuilder()
    leaf = np.concatenate([COLORS, np.array([[[255], [0]], [[255], [255]]], "u1")], -1)
    images = [png(rows) for rows in (
        paint,
        np.array([[[0, 40, 255], [0, 230, 255]], [[0, 40, 0], [0, 230, 0]]], "u1"),  # nothing, roughness, metal
        np.array([[[128, 128, 255], [180, 128, 230]], [[128, 180, 230], [128, 128, 255]]], "u1"),
        np.array([[[255, 0, 0], [60, 0, 0]], [[60, 0, 0], [255, 0, 0]]], "u1"),  # shade is red alone
        np.array([[[0, 0, 0], [255, 120, 0]], [[0, 0, 0], [0, 0, 0]]], "u1"),
        leaf,
        np.array([[[255, 60, 200], [90, 200, 200]], [[90, 200, 0], [255, 60, 0]]], "u1"))]  # shade, roughness, metal
    use = lambda at: {"index": at}
    materials = [
        {"name": "Painted", "pbrMetallicRoughness": {"baseColorTexture": use(0), "baseColorFactor": [*tint, 1], "metallicRoughnessTexture": use(1)},
         "normalTexture": use(2), "occlusionTexture": use(3), "emissiveTexture": use(4), "emissiveFactor": [1, 1, 1]},
        {"name": "Glass", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [.2, .6, 1, .35], "metallicFactor": 0, "roughnessFactor": .1}},
        {"name": "Leaf", "alphaMode": "MASK", "alphaCutoff": .4, "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": use(5), "metallicFactor": 0, "roughnessFactor": .8}},
        {"name": "Twin", "pbrMetallicRoughness": {"baseColorFactor": [.8, .05, .05, 1], "metallicFactor": 0, "roughnessFactor": .5}},
        {"name": "Twin", "pbrMetallicRoughness": {"baseColorFactor": [.05, .1, .8, 1], "metallicFactor": 0, "roughnessFactor": .5}},
        {"pbrMetallicRoughness": {"baseColorFactor": [.9, .7, .3, 1], "metallicFactor": 1, "roughnessFactor": .2}},
        {"name": NAMES[6], "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [1, .5, .5]}}, "pbrMetallicRoughness": {"baseColorFactor": [.4, .05, .3, 1], "metallicFactor": 0}},
        {"name": "Dyed", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": .6}},
        {"name": "Packed", "pbrMetallicRoughness": {"baseColorTexture": use(0), "metallicRoughnessTexture": use(6), "metallicFactor": .5, "roughnessFactor": .5}, "occlusionTexture": {**use(6), "strength": .5}}]
    sphere = ball()
    dye = np.ones((len(sphere["pos"]), 4), "f4")
    dye[:, :3] = np.where(sphere["pos"][:, 1:2] > 0, (.9, .1, .1), (.1, .9, .1))

    def part(shape, material=None, **more):
        made = build.primitive(shape) | ({} if material is None else {"material": material})
        if bone:
            count = len(shape["pos"])
            more |= {"JOINTS_0": build.accessor(np.zeros((count, 4), "u1")), "WEIGHTS_0": build.accessor(np.tile([1., 0, 0, 0], (count, 1)))}
        return {**made, "attributes": {**made["attributes"], **more}}

    half = {**sphere, "faces": sphere["faces"][:len(sphere["faces"]) // 2]}, {**sphere, "faces": sphere["faces"][len(sphere["faces"]) // 2:]}
    meshes = {"Painted Ball": [part(sphere, 0)], "Glass Ball": [part(sphere, 1)], "Leaf Pane": [part(pane(), 2)], "Twins": [part(half[0], 3), part(half[1], 4)], "Nameless": [part(sphere, 5)],
              "Velvet Ball": [part(sphere, 6)], "Dyed Ball": [part(sphere, 7, COLOR_0=build.accessor(dye))], "Packed Ball": [part(sphere, 8)], "Bare Ball": [part(sphere)]}
    kept = [(at, name) for at, name in enumerate(meshes) if at not in without]
    nodes = [{"name": name, "mesh": place, "translation": [at % 3 - 1, 1 - at // 3, 0]} for place, (at, name) in enumerate(kept)]
    hangs = {}
    if bone:
        nodes = [{**node, "skin": 0} for node in nodes] + [{"name": "Bone"}]
        hangs = {"skins": [{"joints": [len(nodes) - 1]}]}
    views = [build.view(raw) for raw in images]
    return build.pack(nodes, [], **hangs, meshes=[{"name": name, "primitives": meshes[name]} for _, name in kept], materials=materials, extensionsUsed=["KHR_materials_sheen"],
                      textures=[{"source": at} for at in range(len(images))], images=[{"bufferView": view, "mimeType": "image/png"} for view in views])


def with_ktx2(raw: bytes) -> bytes:
    """The model with its first picture as KTX2, too, which glTF lets stand beside the PNG for programs that cannot read it."""
    doc = read_glb_bytes(raw)
    doc.gltf["images"].append({"bufferView": _append_buffer_view(doc, b"\xabKTX 20\xbb\r\n\x1a\n" + bytes(68)), "mimeType": "image/ktx2"})
    doc.gltf["textures"][0]["extensions"] = {"KHR_texture_basisu": {"source": len(doc.gltf["images"]) - 1}}
    doc.gltf["extensionsUsed"].append("KHR_texture_basisu")
    return write_glb_bytes(doc)


def placed(at: np.ndarray, *, scale=(1, 1), offset=(0, 0), rotation=0) -> np.ndarray:
    """Where KHR_texture_transform puts places on a picture, as its text says it: moved after turned after scaled."""
    cos, sin = np.cos(rotation), np.sin(rotation)
    return np.asarray(at) * scale @ np.array([[cos, sin], [-sin, cos]]).T + offset


def placed_glb(*, worked_in: bool) -> bytes:
    """Panes with an F on them that every picture shows, each picture laid in its own way: by what the material says of it, or `worked_in`,
    with the places that come of that in UV sets of the mesh, one for each. Both have to look the same."""
    build = GlbBuilder()
    letter = np.zeros((16, 16), bool)
    letter[2:14, 4:7] = letter[2:5, 4:12] = letter[7:10, 4:10] = True
    x, y = np.gradient(letter.astype(float), axis=1), np.gradient(letter.astype(float), axis=0)
    slope = np.stack([-x, y, np.full_like(x, .5)], -1)
    pictures = {
        "color": np.where(letter[..., None], (240, 220, 60, 0), (60, 110, 190, 255)), "metal": np.stack([0 * letter + 255, np.where(letter, 60, 230), np.where(letter, 255, 0)], -1),
        "bumps": np.rint((slope / np.linalg.norm(slope, axis=-1, keepdims=True) * .5 + .5) * 255), "shade": np.stack([np.where(letter, 30, 255)] * 3, -1), "glow": np.where(letter[..., None], (255, 90, 0), (0, 0, 0))}
    pictures["hollow"] = np.concatenate([255 - pictures["bumps"][..., :2], pictures["bumps"][..., 2:]], -1)
    keys = {"color": ("pbrMetallicRoughness", "baseColorTexture"), "metal": ("pbrMetallicRoughness", "metallicRoughnessTexture"), "bumps": (None, "normalTexture"), "shade": (None, "occlusionTexture"),
            "glow": (None, "emissiveTexture")}
    turned, small, second = dict(rotation=.7, scale=(1.5, 1.2), offset=(.2, .4)), dict(scale=(2, 3), offset=(.1, .6)), dict(uv=1)
    panes = [  # what each picture says of its place; `uv`: the UV set it lies on
        {"color": turned}, {"bumps": small}, {"bumps": {**turned, **second}}, {"metal": turned}, {"shade": {**small, **second}, "color": small}, {"glow": {**turned, **second}},
        {"color": small, "metal": second, "bumps": {**second, "rotation": -2.1}, "shade": {**second, "rotation": -2.1}}, {"color": {**turned, **second}, "holes": True}, {"bumps": {**small, "scale": (-2, 3)}, "behind": True}]
    front = pane()
    front |= {"normals": -front["normals"], "faces": front["faces"][:, ::-1]}
    sets = [front["uvs"], front["uvs"][:, ::-1] * .5 + .3]
    materials, meshes, nodes = [], [], []
    for index, lies in enumerate(panes):
        holes, behind = lies.pop("holes", False), lies.pop("behind", False)
        about = {"name": f"Pane {index}", "pbrMetallicRoughness": {"metallicFactor": int("metal" in lies), "roughnessFactor": 1 if "metal" in lies else .6}, **({"emissiveFactor": [1, 1, 1]} if "glow" in lies else {}),
                 **({"alphaMode": "MASK"} if holes else {}), **({"doubleSided": True} if behind and not worked_in else {})}
        uvs = []
        for name, said in lies.items():
            where = {key: value for key, value in said.items() if key != "uv"}
            uvs.append(placed(sets[said.get("uv", 0)], **where))
            group, key = keys[name]
            # The side that is turned away has all of its normals turned around.
            shown = list(pictures).index("hollow" if name == "bumps" and behind and worked_in else name)
            (about[group] if group else about)[key] = {"index": shown, **({"texCoord": len(uvs) - 1} if worked_in else {"texCoord": said.get("uv", 0), "extensions": {"KHR_texture_transform": where}})}
        shape = front | ({"normals": -front["normals"]} if behind and not worked_in else {}) | ({"faces": front["faces"][:, ::-1]} if behind and not worked_in else {})
        used = uvs if worked_in else sets
        attributes = {f"TEXCOORD_{at}": build.accessor(np.asarray(row, "f4")) for at, row in enumerate(used)}
        part = build.primitive({**shape, "uvs": used[0]})
        meshes.append({"name": about["name"], "primitives": [{**part, "material": index, "attributes": {**part["attributes"], **attributes}}]})
        nodes.append({"name": about["name"], "mesh": index, "translation": [index % 3 - 1, 1 - index // 3, 0]})
        materials.append(about)
    # What a shadow falls on.
    wall = {**front, "pos": front["pos"] * 5 + [0, 0, -.5]}
    materials.append({"name": "Wall", "pbrMetallicRoughness": {"baseColorFactor": [.6, .6, .6, 1], "metallicFactor": 0}})
    meshes.append({"name": "Wall", "primitives": [build.primitive(wall) | {"material": len(panes)}]})
    nodes.append({"name": "Wall", "mesh": len(panes)})
    views = []
    for rows in pictures.values():
        Image.fromarray(np.kron(rows, np.ones((16, 16, 1))).astype("u1")).save(out := io.BytesIO(), "PNG")
        views.append(build.view(out.getvalue()))
    return build.pack(nodes, [], meshes=meshes, materials=materials, extensionsUsed=["KHR_texture_transform"], textures=[{"source": at} for at in range(len(views))],
                      images=[{"bufferView": view, "mimeType": "image/png"} for view in views])
