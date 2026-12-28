"""Triangles travel with the effect, just like images. Never look up a library id on playback.

One snapshot per id. The payload is little-endian float32 positions, normals, optional UVs
and uint32 triangle indices, in that order. Optional poses are pairs of position and
normal arrays in the same vertex order. `at` says which `shape.pose` each of them is, when more were recorded than the
script listed; without it they are 1, 2, ... The design model only reads the ids and counts.
"""

from __future__ import annotations

import base64
import binascii
import hashlib

import numpy as np

from ..formats import SpecError, keys_of
from ..store import Problem
from . import albedo, curves, particles


def used(graph):
    """All places that explicitly ask for a mesh, including solids used as particles and body stand-ins."""
    design = graph.get("design")
    bodies = design.get("bodies") if isinstance(design, dict) else None
    if isinstance(bodies, dict):
        for name, body in bodies.items():
            shape = body.get("shape") if isinstance(body, dict) else None
            if isinstance(shape, dict) and shape.get("type") == "asset":
                yield f"design.bodies.{name}.shape", shape
    if isinstance(graph.get("layers"), list):
        for i, layer in enumerate(graph["layers"]):
            if not isinstance(layer, dict):
                continue
            draw = layer.get("draw")
            for path, shape in (("shape", layer.get("shape")), ("draw.shape", draw.get("shape") if isinstance(draw, dict) else None)):
                if isinstance(shape, dict) and shape.get("type") == "asset":
                    yield f"layers[{i}].{path}", shape


def include(graph, target):
    """Keep precisely the snapshots referenced by a component, including the shared body preview."""
    held = graph.get("meshes", {})
    selected = {key: held[key] for _, s in used(target) if isinstance(key := s.get("asset"), str) and key in held}
    if selected:
        target["meshes"] = selected
    else:
        target.pop("meshes", None)


_BASE = ("vertices", "indices", "uv", "data")


def merged(left, right):
    """Unify independently requested channels only for identical, complete base triangles."""
    out = dict(left)
    for key, mesh in right.items():
        if key in out:
            previous = out[key]
            if not isinstance(previous, dict) or not isinstance(mesh, dict):
                raise SpecError(f"meshes.{key}", "网格需要对象")
            for field in set(_BASE) | (previous.keys() & mesh.keys()):
                if field not in previous or field not in mesh or previous[field] != mesh[field]:
                    raise SpecError(f"meshes.{key}.{field}", "同一编号的内嵌网格不同，无法合并到同一组三角面")
            mesh = {**previous, **mesh}
        out[key] = mesh
    return out


def _coloured(graph):
    for layer in graph.get("layers", ()) if isinstance(graph.get("layers"), list) else ():
        if albedo.requested(layer):
            shape = albedo.shape_of(layer)
            if isinstance(shape, dict) and shape.get("type") == "asset" and isinstance(shape.get("asset"), str):
                yield shape["asset"]


def attached(store, graph, *, pinned=None):
    """Complete references in an incoming design once. Existing snapshots have priority over later library changes."""
    if not isinstance(graph, dict) or not isinstance(graph.get("meshes", {}), dict):
        return graph
    held = dict(graph.get("meshes", {}))
    coloured = set(_coloured(graph))
    posed = {s["asset"] for _, s in used(graph) if s.get("pose") is not None and isinstance(s.get("asset"), str)}
    for path, shape in used(graph):
        key = shape.get("asset")
        if not isinstance(key, str) or not key.strip():
            raise SpecError(f"{path}.asset", "模型编号需要非空文字")
        existing = held.get(key)
        if key not in held or (isinstance(existing, dict) and (
                (key in coloured and "surfaces" not in existing) or (key in posed and "poses" not in existing))):
            if store is None:
                raise SpecError(f"{path}.asset", f"没有内嵌网格 {key}，需要从素材库载入")
            try:
                selected = snapshot(store, key, colours=key in coloured, poses=key in posed, expected=(pinned or {}).get(key))
                held = merged(held, {key: selected})
            except (Problem, ValueError, IndexError, KeyError, TypeError, OSError, OverflowError) as exc:
                raise SpecError(f"{path}.asset", f"模型 {key} 无法用作特效网格：{exc}") from exc
    return {**graph, "meshes": held} if held else graph


def snapshot(store, key, *, colours=False, poses=False, expected=None):
    """Keep only requested surface data, without paths, scripts, skins or library dependencies."""
    from ..motion_edit import _read_accessor
    from ..scene_design import bounds
    from ..workflow import procs

    info = store.asset(key)
    if info.get("protected") or info.get("originPresets"):
        raise ValueError("受授权保护的模型不能提取到可单独交付的特效里")
    data = store.read_asset_bytes(key, purpose="internal")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("模型与任务中指定的版本不同，请重新选择或复核")
    model = bounds.Model(data)
    if model.bare:
        raise ValueError("模型含有点或线，特效网格只接收三角面")
    count = sum(faces.size for _, _, faces in model.parts)
    particles.fits(f"meshes.{key}", (len(model.points) * 8 + count,))
    points, normals, uvs, triangles = [], [], [], []
    offset = 0
    uv = all("TEXCOORD_0" in p["attributes"] for p, _, _ in model.parts)
    for p, position, normal, faces in bounds.primitives(model):
        procs.check_stop()
        points.append(position)
        normals.append(normal)
        if uv:
            coord = np.asarray(_read_accessor(model.doc, p["attributes"]["TEXCOORD_0"], "VEC2"), dtype=np.float32).copy()
            coord[:, 1] = 1 - coord[:, 1]  # glTF has the top row at zero, effect surfaces have it at one
            uvs.append(coord)
        triangles.append(faces.reshape(-1) + offset)
        offset += len(position)
    if not offset or not count:
        raise ValueError("模型没有三角面")
    raw = b"".join(np.asarray(row, "<f4").tobytes() for row in (*points, *normals, *uvs))
    raw += b"".join(np.asarray(row, "<u4").tobytes() for row in triangles)
    result = {"vertices": offset, "indices": count, "uv": uv, "data": base64.b64encode(raw).decode("ascii")}
    if colours:
        result["surfaces"] = albedo.read(model, key)
    if poses:
        counts = {len(targets) for _, _, targets, _ in model.morphs}
        if not counts:
            raise ValueError("没有形态键。shape.pose 需要 glTF 形态键，或由 Blender 的 asset(objects, frames=...) 记录形变")
        if len(counts) != 1:
            raise ValueError(f"同一 pose 编号作用于所有含形态键的图元，当前数量不一致：{sorted(counts)}")
        total, = counts
        particles.fits(f"meshes.{key}.poses", (total, 2, offset, 3), len(raw))
        values = np.empty((total, 2, offset, 3), "<f4")
        for number in range(total):
            procs.check_stop()
            start = 0
            for _, position, normal, _ in bounds.primitives(model, target=number):
                end = start + len(position)
                values[number, 0, start:end] = position
                values[number, 1, start:end] = normal
                start = end
        result["poses"] = {"count": total, "data": base64.b64encode(values).decode("ascii")}
        noted = model.doc.gltf.get("extras")
        if isinstance(noted, dict) and "assetStudioPoses" in noted:
            result["poses"]["at"] = noted["assetStudioPoses"]
            _marks(result["poses"], f"meshes.{key}.poses")
    return result


def dimensions(store, key, sha256):
    """The reviewed library version in file coordinates. Do not put binary geometry or local paths in a prompt."""
    from ..scene_design import bounds

    info = store.check_asset_access(key)
    if info.get("protected") or info.get("originPresets"):
        raise ValueError("受授权保护的模型不能提取到可单独交付的特效里")
    data = store.read_asset_bytes(key, purpose="internal")
    if not sha256 or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("素材库模型与已复核版本不同，需要重新复核")
    model = bounds.Model(data)
    if model.bare or not model.parts:
        raise ValueError("特效网格需要三角面")
    xyz = model.placed(None, np.zeros(1))[0]
    return {"assetId": key, "sha256": sha256, "min": xyz.min(0).tolist(), "max": xyz.max(0).tolist(),
            "vertices": len(xyz), "triangles": sum(faces.size for _, _, faces in model.parts) // 3,
            "uv": all("TEXCOORD_0" in p["attributes"] for p, _, _ in model.parts)}


def _decode(path, data, total, held):
    particles.fits(path, (total,), held)
    try:
        if not isinstance(data, str) or len(data) != (total * 4 + 2) // 3 * 4:
            raise ValueError
        raw = base64.b64decode(data, validate=True)
        if len(raw) != total * 4:
            raise ValueError
    except (binascii.Error, ValueError) as exc:
        raise SpecError(f"{path}.data", f"需要 {total * 4} 字节的网格数据（Base64）") from exc
    return raw


def _marks(poses, where):
    """The `shape.pose` of every stored shape, the file pose first."""
    count = poses["count"]
    if type(count) is not int or count < 1:
        raise SpecError(f"{where}.count", "形态键数量需要正整数")
    at = poses.get("at")
    if at is None:
        return np.arange(count + 1.0)
    if not isinstance(at, list) or len(at) != count or any(type(v) not in (int, float) for v in at):
        raise SpecError(f"{where}.at", f"需要 {count} 个数字，依次说明每个形态键对应的 pose")
    marks = np.array([0, *at], float)
    if not np.isfinite(marks).all() or (np.diff(marks) <= 0).any():
        raise SpecError(f"{where}.at", "形态键对应的 pose 需要从大于 0 起逐个增大")
    return marks


def paced(graph):
    """The design with every `shape.pose` counted in stored shapes, which is how players read them. Straight pieces of a curve stay
    straight: it gets a key wherever the stored shapes begin to follow each other at another distance."""
    def counted(value, marks):
        def stored(v):
            return float(np.interp(v, marks, np.arange(len(marks))))

        if not isinstance(value, list):
            return stored(value)
        gaps = np.diff(marks)
        bends = marks[1:-1][~np.isclose(gaps[1:], gaps[:-1])]
        out = []
        for (t, v), (then, end) in zip(value, value[1:]):
            out.append([t, stored(v)])
            crossed = bends[(bends > min(v, end)) & (bends < max(v, end))]
            for bend in crossed if v < end else crossed[::-1]:
                out.append([t + (then - t) * float((bend - v) / (end - v)), stored(bend)])
        return [*out, [value[-1][0], stored(value[-1][1])]]

    def of(shape):
        poses = graph["meshes"][shape["asset"]]["poses"]
        return {**shape, "pose": counted(shape["pose"], _marks(poses, f"meshes.{shape['asset']}.poses"))}

    def moves(shape):
        return isinstance(shape, dict) and shape.get("type") == "asset" and shape.get("pose") is not None

    layers = []
    for layer in graph["layers"]:
        if moves(layer.get("shape")):
            layer = {**layer, "shape": of(layer["shape"])}
        if moves((layer.get("draw") or {}).get("shape")):
            layer = {**layer, "draw": {**layer["draw"], "shape": of(layer["draw"]["shape"])}}
        layers.append(layer)
    return {**graph, "layers": layers}


def unpack_poses(mesh, path, held=0):
    where, poses = f"{path}.poses", mesh["poses"]
    keys_of(poses, ("count", "data", "at"), ("count", "data"), where)
    _marks(poses, where)
    count, vertices = poses["count"], mesh["vertices"]
    raw = _decode(where, poses["data"], count * vertices * 6, held)
    data = np.frombuffer(raw, "<f4").reshape(count, 2, vertices, 3)
    if not np.isfinite(data).all():
        raise SpecError(f"{where}.data", "形态键的坐标和法线需要有限数字")
    return data


def unpack(mesh, path, held=0):
    keys_of(mesh, (*_BASE, "surfaces", "poses"), _BASE, path)
    n, count, uv, data = (mesh[k] for k in _BASE)
    if type(n) is not int or n < 3 or type(count) is not int or count < 3 or count % 3 or type(uv) is not bool:
        raise SpecError(path, "vertices 至少为 3，indices 是三角面索引总数，须为 3 的正整数倍，uv 为布尔值")
    if "surfaces" in mesh:
        albedo.check(mesh["surfaces"], f"{path}.surfaces", count)
    total = n * (8 if uv else 6) + count
    raw = _decode(path, data, total, held)
    floats = np.frombuffer(raw, "<f4", total - count)
    idx = np.frombuffer(raw, "<u4", count, len(raw) - count * 4)
    if not np.isfinite(floats).all() or idx.max() >= n:
        raise SpecError(f"{path}.data", "网格坐标必须是有限数字，三角面索引不能超出顶点范围")
    p = floats[:n * 3].reshape(-1, 3)
    if not np.any(np.ptp(p.astype(float), axis=0)):
        raise SpecError(f"{path}.data", "模型的所有顶点都在同一个位置")
    return p, floats[n * 3:n * 6].reshape(-1, 3), floats[n * 6:].reshape(-1, 2) if uv else None, idx


def single_copy(layer, copy, path):
    """A particular instance with an identity throughout the phase, even if it is not drawn."""
    if layer["kind"] != "mesh" or layer["shape"]["type"] != "asset":
        raise SpecError(path, "需要指定形体为 asset 的网格图层")
    if layer.get("source"):
        raise SpecError(path, "由事件生成的实例没有固定的副本编号")
    if layer.get("repeat"):
        count = layer["repeat"]["count"]
        if type(copy) is not int or not 0 <= copy < count:
            raise SpecError(f"{path}.copy", f"需要指定副本编号，范围为 0 到 {count - 1}")
    elif copy is not None:
        raise SpecError(f"{path}.copy", "没有 repeat 的图层不使用副本编号")


def check(graph):
    held, size = graph.get("meshes", {}), 0
    if not isinstance(held, dict):
        raise SpecError("meshes", "需要按模型编号索引的对象")
    for key, mesh in held.items():
        if not isinstance(key, str) or not key.strip():
            raise SpecError("meshes", "模型编号需要非空文字")
        size += sum(array.nbytes for array in unpack(mesh, f"meshes.{key}", size) if array is not None)
        if "poses" in mesh:
            size += unpack_poses(mesh, f"meshes.{key}", size).nbytes
    for key in _coloured(graph):
        if key in held and "surfaces" not in held[key]:
            raise SpecError(f"meshes.{key}.surfaces", "未嵌入这个模型的材质底色，需要从同版素材中读取")
    for path, shape in used(graph):
        key = shape.get("asset")
        if not isinstance(key, str) or key not in held:
            raise SpecError(f"{path}.asset", f"没有内嵌网格 {key}，需要从素材库载入")
        if (pose := shape.get("pose")) is not None:
            if "poses" not in held[key]:
                raise SpecError(f"{path}.pose", f"没有为网格 {key} 嵌入形态键，需要从同版素材中读取")
            last = _marks(held[key]["poses"], f"meshes.{key}.poses")[-1]
            if curves.highest(pose) > last:
                raise SpecError(f"{path}.pose", f"网格 {key} 的 pose 可用范围是 0 到 {last:g}")
        if not held[key]["uv"] and shape.get("projection") != "cylindrical":
            raise SpecError(f"{path}.projection", "模型没有完整的 TEXCOORD_0。请提供 UV，或指定 cylindrical 生成圆柱投影")
    layers = {l["id"]: l for l in graph["layers"]}
    for i, layer in enumerate(graph["layers"]):
        if not (pin := layer.get("pin")):
            continue
        where = f"layers[{i}].pin"
        target = layers.get(layer.get("follow"))
        if target is None:
            raise SpecError(where, "使用 pin 时需要用 follow 指定网格图层")
        single_copy(target, pin.get("copy"), where)
        asset = target["shape"]["asset"]
        if pin["asset"] != asset:
            raise SpecError(f"{where}.asset", f"跟随的图层使用网格 {asset}，请重新确认要绑定的网格和顶点")
        count = held[asset]["vertices"]
        if pin["vertex"] >= count:
            raise SpecError(f"{where}.vertex", f"网格 {asset} 的顶点编号范围为 0 到 {count - 1}")
