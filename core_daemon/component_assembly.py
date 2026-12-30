"""Fit independent static GLBs to assembly-space boxes in glTF Y-up metres."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .delivery_audit import _INPUT_ERRORS, _geometry, _get, _image, _instances
from .glb_file import Spool
from .motion_edit import _get_buffer_bytes, _load_glb, _read_accessor
from .multiview_glb import _GLB
from .store import Problem, inspect_glb_meta


class _AssemblyBuffer(_GLB):
    """Share byte-identical glTF arrays across occurrences, including UVs. The data grows in a file, not in memory.

    Keep the accessor itself private to its primitive. Operations such as a
    local UV edit can then replace its bufferView without affecting a sibling.
    """

    def __init__(self, spool: Spool):
        super().__init__()
        self.data = spool
        self._blocks = {}

    def view(self, data, **extra):
        if "target" not in extra or len(data) < 256:
            return super().view(data, **extra)
        key = (tuple(sorted(extra.items())), len(data), hashlib.sha256(data).digest())
        if key not in self._blocks:
            self._blocks[key] = super().view(data, **extra)
        return self._blocks[key]


def _vector(value, field):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(type(v) not in (int, float) for v in value)
    ):
        raise ValueError(f"{field} 需要三个数值，单位为米")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or (field == "sizeYUp" and np.any(result <= 0)):
        raise ValueError(f"{field} 必须是有限数值，尺寸必须大于零")
    return result


def _texture_slots(obj):
    # Includes PBR, normal, emissive, occlusion and KHR_materials_* slots.
    # Application extras are opaque, even if a field happens to end in Texture.
    for key, value in obj.items():
        if key.endswith("Texture"):
            yield value
        elif key != "extras" and isinstance(value, dict):
            yield from _texture_slots(value)


def _check_buffers(doc):
    # Reject references into padding or a neighbouring buffer even if the backing
    # BIN chunk is large enough for a read. The accessor reader checks strides.
    buffers = doc.gltf["buffers"]
    for index, buffer in enumerate(buffers):
        length = buffer["byteLength"]
        if type(length) is not int or not 0 < length <= len(_get_buffer_bytes(doc, index)):
            raise ValueError("组件缓冲区长度无效")
    for view in doc.gltf["bufferViews"]:
        limit = _get(buffers, view["buffer"])["byteLength"]
        start, length = view.get("byteOffset", 0), view["byteLength"]
        if (
            type(start) is not int
            or type(length) is not int
            or start < 0
            or length <= 0
            or start + length > limit
        ):
            raise ValueError("组件缓冲区视图越界")
    for accessor in doc.gltf["accessors"]:
        if "bufferView" in accessor:
            _get(doc.gltf["bufferViews"], accessor["bufferView"])


def _palette_key(doc):
    """Node subsets exported from one textured master often carry identical tables."""
    src = doc.gltf
    if not src.get("images"):
        return None
    keys = ("materials", "textures", "samplers", "images", "extensionsUsed", "extensionsRequired")
    digest = hashlib.sha256(json.dumps(
        {key: src.get(key) for key in keys}, sort_keys=True, allow_nan=False
    ).encode())
    for image in src["images"]:
        if "bufferView" in image:
            view = _get(src["bufferViews"], image["bufferView"])
            data = _get_buffer_bytes(doc, view["buffer"])
            start = view.get("byteOffset", 0)
            payload = memoryview(data)[start : start + view["byteLength"]]
            digest.update(hashlib.sha256(payload).digest())
    return digest.digest()


def _share_surface_library(doc, result, writer, resources):
    """Unify matching *subsets* of a shared procedural palette across modules.

    Compare the actual image bytes and the complete bindings after remapping.
    Never alias materials just because they have the same display name.
    """
    from .tile_uv import TileSets

    src = doc.gltf
    tiles = TileSets(doc)
    if (src.get("asset", {}).get("generator") != "AssetStudio Solids"
            or not src.get("materials") or src.get("extensionsRequired")
            or set(src.get("extensionsUsed", [])) - {"KHR_materials_emissive_strength", "KHR_materials_transmission",
                                                     "KHR_materials_ior", "KHR_materials_clearcoat", "KHR_materials_volume"}
            or any(t.get("extensions") for t in src.get("textures", []))
            or not all(tiles._inspect(i) for i in range(len(src["materials"])))):
        return None
    for name in src.get("extensionsUsed", []):
        if name not in result.setdefault("extensionsUsed", []):
            result["extensionsUsed"].append(name)

    def intern(table, value, data=None):
        row = dict(value)
        if data is not None:
            row.pop("bufferView")
        key = (table, json.dumps(row, sort_keys=True, allow_nan=False),
               hashlib.sha256(data).digest() if data is not None else None)
        if key in resources:
            return resources[key]
        rows = result.setdefault(table, [])
        index = len(rows)
        if data is not None:
            row["bufferView"] = writer.view(data)
        if table == "materials":
            name = re.sub(r"[^A-Za-z0-9_]", "_", row["name"])
            used = {m["name"].casefold() for m in rows}
            while name.casefold() in used:
                name = f"M_{index}_{name}"
            row["name"] = name
        elif table in ("textures", "images"):
            row["name"] = f"{table}_{index}"
        rows.append(row)
        resources[key] = index
        return index

    samplers = [intern("samplers", sampler) for sampler in src["samplers"]]
    images = []
    for i, image in enumerate(src["images"]):
        view = _get(src["bufferViews"], image["bufferView"])
        start = view.get("byteOffset", 0)
        raw = memoryview(_get_buffer_bytes(doc, view["buffer"]))[start:start+view["byteLength"]]
        # _check_buffers checked the range for this document. Sources
        # commonly share the same palette or even one atlas across 12
        # materials. Decode it fully once per assembly, regardless of name.
        signature=("decoded",hashlib.sha256(raw).digest())
        if signature not in resources:
            resources[signature]=_image(doc,i)
        images.append(intern("images", image, raw))
    textures = [
        intern("textures", {**t, "source": _get(images, t["source"]), "sampler": _get(samplers, t["sampler"])})
        for t in src["textures"]
    ]
    materials = []
    for mat in src["materials"]:
        for slot in _texture_slots(mat):
            slot["index"] = _get(textures, slot["index"])
        materials.append(intern("materials", mat))
    return materials


def _copy_resources(doc, result, writer):
    """Rebase each reference against its own document before concatenating tables."""
    src = doc.gltf
    for field in ("extensionsUsed", "extensionsRequired"):
        for ext in src.get(field, []):
            if ext == "KHR_mesh_quantization":  # All output vertex channels are float32.
                continue
            if ext.startswith("KHR_materials_") or ext in (
                "KHR_texture_transform",
                "EXT_texture_webp",
                "EXT_texture_avif",
            ):
                if ext not in result.setdefault(field, []):
                    result[field].append(ext)
            elif field == "extensionsRequired":
                raise ValueError(f"组件包含不支持的必需扩展 {ext}")

    offsets = {key: len(result.get(key, [])) for key in ("images", "textures", "samplers", "materials")}

    def rebase(item, field, table):
        _get(src[table], item[field])
        item[field] += offsets[table]

    for index, image in enumerate(src.get("images", [])):
        # Asset importers can create separate files keyed by the image name.
        suffix = re.sub(r"[^A-Za-z0-9_]", "_", image.get("name") or "Image")[:64]
        image["name"] = f"Img_{offsets['images'] + index}_{suffix}"
        _image(doc, index)  # Check image bounds and decodability before copying.
        if "uri" in image:
            if "bufferView" in image:
                raise ValueError("GLB 贴图来源重复")
            header, data = image.pop("uri").split(",", 1)
            image["mimeType"] = header[5:].split(";")[0]
            raw = base64.b64decode(data, validate=True)
        else:
            view = _get(src["bufferViews"], image["bufferView"])
            start = view.get("byteOffset", 0)
            data = _get_buffer_bytes(doc, view["buffer"])
            raw = memoryview(data)[start : start + view["byteLength"]]
        if image["mimeType"] not in (
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/avif",
        ):
            raise ValueError("组件贴图格式无效")
        image["bufferView"] = writer.view(raw)

    for index, texture in enumerate(src.get("textures", [])):
        suffix = re.sub(r"[^A-Za-z0-9_]", "_", texture.get("name") or "Map")[:64]
        texture["name"] = f"Tex_{offsets['textures'] + index}_{suffix}"
        if "sampler" in texture:
            rebase(texture, "sampler", "samplers")
        sources = [texture] if "source" in texture else []
        for ext, spec in texture.get("extensions", {}).items():
            if ext not in ("EXT_texture_webp", "EXT_texture_avif"):
                raise ValueError(f"组件包含不支持的贴图扩展 {ext}")
            sources.append(spec)
        if not sources:
            raise ValueError("GLB 贴图缺少图像来源")
        for source in sources:
            rebase(source, "source", "images")
    names = {mat["name"].casefold() for mat in result.get("materials", [])}
    for i, material in enumerate(src.get("materials", [])):
        # Unique asset names also let the Unreal importer target vertex paint slots.
        name = re.sub(r"[^A-Za-z0-9_]", "_", material.get("name") or "Material")
        while name.casefold() in names:
            name = f"M_{offsets['materials'] + i}_{name}"
        material["name"] = name
        names.add(name.casefold())
        for slot in _texture_slots(material):
            rebase(slot, "index", "textures")
    for key in offsets:
        if src.get(key):
            result.setdefault(key, []).extend(src[key])
    return offsets["materials"]


def _restore_tangents(points, faces, attrs, linear, uv_key):
    """Repair only missing tangent frames, using the UV derivatives of incident faces.

    Points are already in world space. Recover the authored object-space
    derivatives so the existing placement transform applies exactly once.
    """
    tangents = attrs.get("TANGENT")
    if tangents is None:
        return
    broken = np.all(tangents[:, :3] == 0, axis=1)
    if not broken.any() or uv_key not in attrs or "NORMAL" not in attrs:
        return  # _place still rejects invalid frames without supporting data.
    adjacent = faces[broken[faces].any(axis=1)]
    xy = attrs[uv_key][adjacent].astype(float)
    uv = xy[:, 1:] - xy[:, :1]
    delta = np.linalg.det(uv)
    valid = np.abs(delta) > 1e-14
    if not valid.any() or np.linalg.slogdet(linear)[0] == 0:
        return
    adjacent = adjacent[valid]
    xyz = points[adjacent].astype(float)
    edges = (xyz[:, 1:] - xyz[:, :1]) @ np.linalg.inv(linear).T
    basis = np.linalg.solve(uv[valid], edges)
    weights = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    # Avoid averaging opposite UV orientations or crossing a split vertex.
    # Use the largest supported face when several share a damaged corner.
    for row in np.argsort(-weights, kind="stable"):
        tangent, bitangent = basis[row]
        for idx in adjacent[row]:
            if not broken[idx]:
                continue
            n = attrs["NORMAL"][idx]
            if not np.any(n):
                continue
            n = n / np.linalg.norm(n)
            t = tangent - n * np.dot(n, tangent)
            length = np.linalg.norm(t)
            handed = np.sign(np.dot(np.cross(n, t), bitangent))
            if length > 0 and handed and np.isfinite(length) and np.isfinite(handed):
                tangents[idx, :3] = t / length
                tangents[idx, 3] = handed
                broken[idx] = False


def _surfaces(doc, material_offset, selected=None):
    """Collect referenced vertices only. The active scene can instance the same mesh."""
    surfaces = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    triangles = 0
    instances = []
    found = set()
    for _, node, world, _ in _instances(doc.gltf):
        if selected:
            name = node.get("name")
            if name not in selected:
                continue
            if name in found:
                raise ValueError(f"源模型存在重复节点名称 {name}")
            found.add(name)
        mesh = _get(doc.gltf["meshes"], node["mesh"])
        if "skin" in node or not mesh["primitives"]:
            raise ValueError("组件包含蒙皮或空网格")
        start = len(surfaces)
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4 or prim.get("targets") or prim.get("extensions"):
                raise ValueError("组件需要无压缩、无变形目标的静态三角形网格")
            points, faces = _geometry(doc, prim, world)
            triangles += len(faces)
            used, indices = np.unique(faces, return_inverse=True)
            attrs = {}
            for key, index in prim["attributes"].items():
                _get(doc.gltf["accessors"], index)
                if key == "POSITION":
                    continue
                values = _read_accessor(doc, index)
                # Face-local quad/triangle charts are dimensionless. They pass
                # unchanged through placement and survive mirrored winding.
                widths = {"NORMAL": (3,), "TANGENT": (4,), "_AS_FACE": (3,)}.get(key)
                if re.fullmatch(r"TEXCOORD_[0-9]+", key):
                    widths = (2,)
                elif re.fullmatch(r"COLOR_[0-9]+", key):
                    widths = (3, 4)
                if (
                    not widths
                    or len(values) != len(points)
                    or values.ndim != 2
                    or values.shape[1] not in widths
                ):
                    raise ValueError(f"组件顶点通道无效或不受支持：{key}")
                attrs[key] = values[used]
            material = None
            uv_key = "TEXCOORD_0"
            if "material" in prim:
                mat = _get(doc.gltf["materials"], prim["material"])
                for slot in _texture_slots(mat):
                    transform = slot.get("extensions", {}).get("KHR_texture_transform", {})
                    channel = transform.get("texCoord", slot.get("texCoord", 0))
                    if type(channel) is not int or f"TEXCOORD_{channel}" not in attrs:
                        raise ValueError("组件材质缺少对应的贴图 UV 通道")
                normal_map = mat.get("normalTexture") or {}
                transform = normal_map.get("extensions", {}).get("KHR_texture_transform", {})
                uv_key = "TEXCOORD_" + str(transform.get("texCoord", normal_map.get("texCoord", 0)))
                material = (_get(material_offset, prim["material"]) if isinstance(material_offset, list)
                            else prim["material"] + material_offset)
            points = points[used]
            _restore_tangents(points, indices.reshape(-1, 3), attrs, world[:3, :3], uv_key)
            low = np.minimum(low, points.min(axis=0))
            high = np.maximum(high, points.max(axis=0))
            surfaces.append((points, indices.reshape(-1, 3), attrs, world[:3, :3], material))
        instances.append((node.get("name"), world[:3, 3].copy(), surfaces[start:]))
    if selected and found != set(selected):
        raise ValueError(f"源模型缺少节点 {sorted(set(selected) - found)}")
    if not surfaces or np.any(high <= low):
        raise ValueError("组件缺少可见网格或包围盒有零尺寸，无法适配三维尺寸")
    return surfaces, low, high, instances, triangles


def _unit(values):
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("组件存在零长度法线或切线")
    return values / lengths


def _rot_y_matrix(deg: float) -> np.ndarray:
    rad = np.deg2rad(float(deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def placement_rotation(p):
    """Intrinsic yaw, pitch and roll. Positive rotation follows the right-hand rule."""
    angles=[p.get(key,0.) for key in ("rotationYDeg","rotationXDeg","rotationZDeg")]
    if any(type(a) not in (float,int) or not np.isfinite(a) for a in angles):
        raise ValueError("placement angles must be finite degrees")
    yaw,pitch,roll=angles
    matrix=_rot_y_matrix(yaw)
    if pitch:
        c,s=np.cos(np.radians(pitch)),np.sin(np.radians(pitch))
        matrix=matrix@np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if roll:
        c,s=np.cos(np.radians(roll)),np.sin(np.radians(roll))
        matrix=matrix@np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return matrix


def placement_basis(place):
    """Map an offset in fractions of local full extents to a world displacement in metres."""
    scale = np.array(place["sizeYUp"], dtype=float)
    if place.get("mirrorX"):
        scale[0] *= -1
    return placement_rotation(place) * scale


def operation_displacement(place, frame):
    """Map world millimetres to local operation percentage points, at the current envelope fit."""
    fitted = placement_basis(place) * np.asarray(frame["scale"], dtype=float)
    # One percentage point travels 1/100 of the fitted extent in metres.
    return (np.linalg.inv(fitted) * (100 / 1000)).tolist()


def _place(writer, surfaces, origin, scale, offset, size, rotation_y_deg: float = 0.0, *, batchable=(),rotation=None):
    primitives = []
    batches = {}
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    rot = rotation
    if rot is None and abs(float(rotation_y_deg))>1.e-9:
        rot=_rot_y_matrix(rotation_y_deg)
    for points, faces, attrs, linear, material in surfaces:
        scaled = (points - origin) * scale
        if rot is not None:
            local = (scaled @ rot.T + offset).astype("<f4")
            unrot = (scaled + offset).astype("<f4")
            low = np.minimum(low, unrot.min(axis=0))
            high = np.maximum(high, unrot.max(axis=0))
            transform = (rot * scale[None, :]) @ linear
        else:
            local = (scaled + offset).astype("<f4")
            low = np.minimum(low, local.min(axis=0))
            high = np.maximum(high, local.max(axis=0))
            transform = scale[:, None] * linear
        a, b, c = local[faces].astype(float).transpose(1, 0, 2)
        if np.any(np.all(np.cross(b - a, c - a) == 0, axis=1)):
            raise ValueError("组件含退化三角面，请检查网格、尺寸和轴心")
        sign = np.linalg.slogdet(transform)[0]
        if sign == 0:
            raise ValueError("组件节点变换不可逆")
        if sign < 0:
            faces = faces[:, [0, 2, 1]]
        channels = {"POSITION": local}
        for key, values in attrs.items():
            # Row vectors. Normals use the inverse transpose, tangent vectors
            # follow the forward transform and change handedness on reflection.
            if key == "NORMAL":
                values = _unit(values @ np.linalg.inv(transform))
            elif key == "TANGENT":
                xyz = _unit(values[:, :3] @ transform.T)
                values = np.column_stack((xyz, values[:, 3] * sign))
            channels[key] = values
        # Match draw calls only inside a placement, after world transforms.
        # Keep all seam vertices, preserve the order of transparent primitives.
        layout = tuple(sorted((key, value.shape[1]) for key, value in channels.items()))
        group = (material, layout, None if material in batchable else len(batches))
        batches.setdefault(group, []).append((channels, faces))

    for (material, layout, _), group in batches.items():
        channels = {}
        for key, width in layout:
            channel = np.concatenate([values[key] for values, _ in group]) if len(group) > 1 else group[0][0][key]
            channels[key] = writer.array(channel, f"VEC{width}", key == "POSITION")
        offset_index, indices = 0, []
        for values, faces in group:
            indices.append(faces.ravel() + offset_index)
            offset_index += len(values["POSITION"])
        prim = {
            "attributes": channels,
            "indices": writer.array(np.concatenate(indices), "SCALAR"),
        }
        if material is not None:
            prim["material"] = material
        primitives.append(prim)
    rounding = 0.0
    if size is None:
        # Validate the transformed extent of the individual node, not the
        # whole group's box. A flat node inside a solid group is valid.
        lower = np.min([s[0].min(axis=0) for s in surfaces], axis=0)
        upper = np.max([s[0].max(axis=0) for s in surfaces], axis=0)
        size = (upper - lower) * np.abs(scale)
        rounding = float(size.max()) * 1e-12
    if not np.allclose(high - low, size, atol=rounding, rtol=1e-5):
        raise ValueError("轴心偏移过大，GLB 顶点精度不足以保留目标尺寸")
    return primitives


def bind_assembly_joints(gltf: dict, specs: dict | None):
    """Build a GLB node hierarchy from rest-space pivots without moving any surface.

    The assembly writer bakes orientation and signed scale into vertices.
    Only translations live on the nodes, so the rest-frame axis is unchanged.
    """
    if not specs:
        return
    from . import joints

    nodes = gltf["nodes"]
    names = {n["name"]: i for i, n in enumerate(nodes)}
    roots = gltf["scenes"][gltf.get("scene", 0)]["nodes"]
    if (len(names) != len(nodes) or set(roots) != set(range(len(nodes)))
            or any(any(key in n for key in ("matrix", "rotation", "scale", "children")) for n in nodes)):
        raise ValueError("expected the flat output of the assembly writer")
    records = joints.declare(specs, list(names))
    world = np.asarray([n["translation"] for n in nodes], float)
    children = set()
    for record in records:
        idx = names[record["name"]]
        parent = record.get("parent")
        if parent:
            host = names[parent]
            nodes[host].setdefault("children", []).append(idx)
            nodes[idx]["translation"] = (world[idx] - world[host]).tolist()
            children.add(idx)
        attrs = {k: record[k] for k in ("type", "axis", "declaredRange") if k in record}
        nodes[idx].setdefault("extras", {})["studioJoint"] = attrs
    roots[:] = [idx for idx in roots if idx not in children]


def _assemble(items, output, spool, joint_specs=None):
    if not isinstance(items, list) or not items:
        raise ValueError("请提供非空的组件列表")
    nodes, meshes, components, warnings = [], [], [], []
    pieces = [[] for _ in items]
    sources, names = {}, set()
    for i, item in enumerate(items):
        name = item["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("组件 id 仅支持英文字母、数字和下划线，不能以数字开头")
        if name.casefold() in names:
            raise ValueError(f"组件 id 重复：{name}")
        names.add(name.casefold())
        source = Path(item["path"]).resolve()
        if source == output.resolve():
            raise ValueError("装配结果不能覆盖源组件")
        center = _vector(item["centerYUp"], "centerYUp")
        size = _vector(item["sizeYUp"], "sizeYUp")
        pivot = _vector(item.get("pivotYUp", item["centerYUp"]), "pivotYUp")
        mirror = item.get("mirrorX", False)
        if type(mirror) is not bool:
            raise ValueError("mirrorX 必须为布尔值")
        rot_y = item.get("rotationYDeg", 0.0)
        if type(rot_y) not in (int, float) or not np.isfinite(rot_y):
            raise ValueError("rotationYDeg 必须为有限数值")
        rot_y = float(rot_y)
        placement_rotation(item)
        if type(item.get("preserveNodes", False)) is not bool:
            raise ValueError("preserveNodes 必须为布尔值")
        components.append(
            {
                "id": name,
                "name": name,
                "centerYUp": center.tolist(),
                "sizeYUp": size.tolist(),
                "pivotYUp": pivot.tolist(),
                "mirrorX": mirror,
                **({"rotationYDeg": rot_y} if abs(rot_y) > 1e-9 else {}),
                **{key:float(item[key]) for key in ("rotationXDeg","rotationZDeg") if item.get(key)},
            }
        )
        selected = item.get("sourceNodes", [])
        if (
            not isinstance(selected, list)
            or not all(isinstance(v, str) and v for v in selected)
            or len(selected) != len(set(selected))
        ):
            raise ValueError("sourceNodes 需要互不重复的节点名")
        sources.setdefault((source, tuple(selected)), []).append((i, center, size, pivot, mirror, rot_y))

    writer = _AssemblyBuffer(spool)
    gltf = {
        "asset": {"version": "2.0", "generator": "AssetStudio Component Assembly"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": nodes,
        "meshes": meshes,
        "bufferViews": writer.views,
        "accessors": writer.accessors,
    }
    palettes, resources = {}, {}
    for (source, selected), placements in sources.items():
        inspect_glb_meta(source)
        doc = _load_glb(source)
        if doc.gltf.get("skins") or doc.gltf.get("animations"):
            raise ValueError("仅支持未绑定骨骼、无动画的静态 GLB")
        _check_buffers(doc)
        palette = _palette_key(doc)
        if palette in palettes:
            offset = palettes[palette]
        else:
            offset = _share_surface_library(doc, gltf, writer, resources)
            if offset is None:
                offset = _copy_resources(doc, gltf, writer)
            if palette is not None:
                palettes[palette] = offset
        surfaces, low, high, instances, triangles = _surfaces(doc, offset, selected)
        count = len(instances)
        for i, center, size, pivot, mirror, rot_y in placements:
            scale = size / (high - low)
            if mirror:
                scale[0] *= -1
            origin = (low + high) / 2
            ident = components[i]["id"]
            rot=placement_rotation(items[i])
            if items[i].get("preserveNodes"):
                # Fit once in assembly space. Mesh offsets are relative to
                # each original origin, including for mirrored placements.
                for index, (raw, local_pivot, group) in enumerate(instances):
                    suffix = re.sub(r"[^A-Za-z0-9_]", "_", raw or f"Mesh_{index}")
                    if suffix[0].isdigit():
                        suffix = "N_" + suffix
                    name = f"{ident}__{suffix}" if items[i].get("prefixNodes", True) else suffix
                    delta = (local_pivot - origin) * scale
                    joint = center + delta @ rot.T
                    primitives = _place(writer, group, local_pivot, scale, np.zeros(3), None,rotation=rot)
                    pieces[i].append((name, joint, primitives, raw))
            else:
                batchable = set()
                if items[i].get("batchOpaque"):
                    batchable = {j for j, mat in enumerate(gltf.get("materials", []))
                                 if mat.get("alphaMode", "OPAQUE") == "OPAQUE"
                                 and "KHR_materials_transmission" not in mat.get("extensions", {})}
                primitives = _place(writer, surfaces, origin, scale, center - pivot, size,rotation=rot,
                                    batchable=batchable)
                pieces[i].append((ident, pivot, primitives, None))
            if len(placements) > 1:
                # Identify only copies of this source primitive, never all
                # geometry using the same image or material.
                for group_index, (_, _, placed, _) in enumerate(pieces[i]):
                    for primitive_index, primitive in enumerate(placed):
                        primitive.setdefault("extras", {})["studioUVPrototype"] = (
                            f"{placements[0][0]}:{group_index}:{primitive_index}"
                        )
            components[i].update(
                sourceMeshCount=count,
                sourceSizeYUp=(high - low).tolist(),
                triangles=triangles,
            )
            if count > 1 and not items[i].get("preserveNodes"):
                warnings.append(f"{ident} 的 {count} 个源网格节点已合并为一个独立组件。")
        # The next source is read into memory before this name is given to it.
        del doc, surfaces, instances
    exported = set()
    for component, group in zip(components, pieces, strict=True):
        component["nodes"] = []
        for name, joint, primitives, source_name in group:
            if name.casefold() in exported:
                raise ValueError(f"保留的网格节点重名，请调整源节点命名：{name}")
            exported.add(name.casefold())
            gltf["scenes"][0]["nodes"].append(len(nodes))
            nodes.append({"name": name, "mesh": len(meshes), "translation": joint.tolist()})
            meshes.append({"name": name, "primitives": primitives})
            component["nodes"].append({"name": name, "sourceName": source_name, "pivotYUp": joint.tolist()})
    bind_assembly_joints(gltf, joint_specs)
    gltf["buffers"] = [{"byteLength": len(writer.data)}]
    spool.finish(gltf)
    return {"components": components, "warnings": warnings}


def assemble_components(items: list[dict], output: Path, *, joint_specs: dict | None = None) -> dict:
    """Fit each group together, optionally retaining separate source mesh pivots."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=output.parent) as folder, np.errstate(over="raise", divide="raise", invalid="raise"):
            temporary = Path(folder) / "assembly.glb"
            with Spool(temporary) as spool:
                report = _assemble(items, output, spool, joint_specs)
            inspect_glb_meta(temporary)
            temporary.replace(output)
            return report
    except _INPUT_ERRORS as exc:
        raise Problem(422, f"无法装配组件：{exc}") from exc
