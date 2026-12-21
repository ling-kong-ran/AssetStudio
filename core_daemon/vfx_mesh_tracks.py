"""Read the editable workshop's 3D surface buffers, with no projection or camera bake.

The studio and native packages consume all seven animated values per vertex.
A portable glTF reader gets indexed morph geometry and the same surface cells.
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .i18n import tr
from .store import MAX_GLB_BYTES, Problem

MAX_SAMPLES = 4_800_000
MAX_VERTICES = 110_000


@dataclass
class Sample:
    positions: np.ndarray
    state: np.ndarray
    opacity: float
    burst: float


@dataclass
class Track:
    index: int
    mode: int
    order: int
    uv: np.ndarray
    indices: np.ndarray
    frames: dict[int, Sample] = field(default_factory=dict)


class _NoWorkflow:
    def check_cancelled(self):
        pass


def _array(payload, dtype, n, dim):
    a = np.frombuffer(base64.b64decode(payload, validate=True), dtype=dtype)
    if a.size != n * dim or not np.isfinite(a).all():
        raise ValueError(tr("特效网格数据无效"))
    return a.reshape((n, dim))


def _collect(graph, color, ctx):
    from .workflow.vfx_steps.render import stage

    tracks = {}
    vertices = [0] * len(graph["layers"])
    count = 0
    with stage(graph, color, ctx) as capture:
        for f in range(graph["design"]["frames"]):
            for key, result in capture.geometry(f, vertices).items():
                index, n, faces = int(key), result["vertices"], result["count"]
                count += n
                if count > MAX_SAMPLES or n > MAX_VERTICES:
                    raise Problem(413, tr("特效网格动画超出容量，请减少粒子数量或缩短时长"))
                if not 0 <= index < len(vertices) or n < 3 or not 0 < faces <= 6 * n or faces % 3:
                    raise ValueError(tr("特效网格数据无效"))
                if index not in tracks:
                    tracks[index] = Track(
                        index, result["mode"], result["order"], np.empty((0, 2)), np.empty(0)
                    )
                track = tracks[index]
                if vertices[index] < n:
                    track.uv = _array(result["uv"], "<f4", n, 2)
                    track.indices = _array(result["indices"], "<u4", faces, 1)
                    if int(track.indices.max()) >= n:
                        raise ValueError(tr("特效网格数据无效"))
                    vertices[index] = n
                track.frames[f] = Sample(
                    _array(result["positions"], "<f4", n, 3),
                    _array(result["state"], "<f4", n, 4),
                    result["opacity"],
                    result["burst"],
                )
    if not tracks:
        raise Problem(422, tr("找不到可烘焙的可见图层"))
    return sorted(tracks.values(), key=lambda t: (t.order, t.index))


def read(graph, color):
    from . import vfx_design
    from .workflow import gates

    vfx_design.validate(graph)
    if not graph.get("materialAtlas") or not all(l.get("medium") for l in graph["layers"]):
        raise Problem(422, tr("材质图层缺少可重放的运动数据"))
    try:
        ctx = gates.context()
    except RuntimeError:
        ctx = _NoWorkflow()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _collect(graph, color, ctx)
    # Sync Playwright needs its own event loop when used from an async export handler.
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(_collect, graph, color, ctx).result()


def channel(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear(color):
    return [channel(v) for v in bytes.fromhex(color[1:])]


def _buffer(doc, values, integer=False, bounds=False):
    data = np.ascontiguousarray(values, dtype="<u4" if integer else "<f4")
    if len(doc.bytes) + data.nbytes > MAX_GLB_BYTES - 2 * 1024 * 1024:
        raise Problem(413, tr("烘焙的动画超过 GLB 容量，请分段导出特效"))
    view = doc.add("bufferViews", {"buffer": 0, "byteOffset": len(doc.bytes), "byteLength": data.nbytes})
    doc.bytes.extend(data.tobytes())
    value = {
        "bufferView": view,
        "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[data.shape[1]],
        "componentType": 5125 if integer else 5126,
        "count": len(data),
    }
    if bounds:
        value.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
    return doc.add("accessors", value)


def _texture(doc, graph, slot):
    from .vfx_textures import PNG_DATA_URL, decode_image_base64

    if slot == 12:
        slot = 1
    if slot in (9, 10, 14):
        slot = 1
    if slot in (0, 1, 2, 3, 13):
        # A portable approximation of the luminous and absorbing materials. The original
        # lossless cells and complete parameters remain in scene extras for re-editing.
        with Image.open(io.BytesIO(decode_image_base64(graph["materialAtlas"]["url"]))) as atlas:
            x, y = (slot % 2) * 512, (slot // 2) * 512
            rgb = (
                np.asarray(
                    atlas.convert("RGB")
                    if slot == 13
                    else atlas.convert("RGB").crop((x, y, x + 512, y + 512)),
                    dtype=np.float32,
                )
                / 255
            )
        value = np.max(rgb, axis=2)
        a = np.clip((value - 0.037) / (0.25 if slot == 0 else 0.19), 0, 1)
        a *= np.sqrt(value)
        if slot == 3:
            a *= 0.37
        rgb = np.minimum(1, rgb / np.maximum(a[..., None], 0.12) ** 0.63)
    elif slot in (4, 7, 8):
        v, u = np.mgrid[0:128, 0:128].astype(np.float32) / 127 * 2 - 1
        if slot == 8:
            a = 0.25 * np.exp(-4.5 * (u * u + v * v))
        else:
            a = np.exp(-(12 if slot == 4 else 28) * u * u)
            if slot == 4:
                a *= np.maximum(0, (1 - v * v))
        rgb = np.ones((128, 128, 3), np.float32)
    else:
        return None
    rgba = np.dstack((rgb, a))
    data = io.BytesIO()
    Image.fromarray((255 * np.clip(rgba, 0, 1)).astype(np.uint8)).save(data, format="PNG")
    url = PNG_DATA_URL + base64.b64encode(data.getvalue()).decode("ascii")
    return doc.layer_texture({"url": url, "label": f"Surface {slot}"}, 1)


def _uv(track, graph, sample):
    uv = track.uv.copy()
    if track.mode == 0:
        info = graph["materialAtlas"].get("features", {})
        a, scale = info.get("angle", 0), 1 + 0.06 * info.get("elongation", 0)
        c, s = math.cos(a) * scale, math.sin(a) * scale
        uv = (uv - 0.5) @ np.array([[c, s], [-s, c]]) + 0.5
    if track.mode == 13:
        shells = np.rint(sample.state[:, 2]).astype(int)
        # The die flag is +10. Both undersides and contour strips use
        # their own face tile and share its static registered UVs.
        shells = np.mod(shells, 10)
        plates = np.where(shells > 0, (shells - 1) % 3 + 1, 0)
        cells = np.asarray(((1, 0), (0, 1), (0, 0), (1, 1)), dtype=np.float32)
        uv[:] = 0.5 * (np.clip(uv, 0.01, 0.99) + cells[plates])
    if track.mode == 12:
        uv[:, 0] = 0.046 + 0.89 * np.clip(np.mod(sample.state[:, 2], 2), 0, 1)
    if track.mode == 1:
        mirror = np.mod(sample.state[:, 2] * 0.72, 1) < 0.45
        uv[mirror, 0] = 1 - uv[mirror, 0]
    uv[:, 1] = 1 - uv[:, 1]
    return np.clip(uv, 0, 1)


def _positions(track, sample, radius):
    xyz = np.zeros((len(track.uv), 3), dtype=np.float32)
    if sample is None:
        return xyz
    n = len(sample.positions)
    xyz[:n] = sample.positions
    # Shrink complete disconnected surfaces around their own center for fades.
    # This preserves a stable index buffer while a stream changes active counts.
    if track.mode in (4, 5, 6, 7, 3, 11):
        stride = {4: 8, 5: 35, 6: 70, 7: 8, 3: 117, 11: 45}[track.mode]
        if n % stride == 0:
            sub = xyz[:n].reshape(-1, stride, 3)
            opacity = np.clip(sample.state[::stride, 1] * sample.opacity, 0, 1)
            center = sub.mean(axis=1, keepdims=True)
            sub[:] = center + (sub - center) * np.sqrt(opacity)[:, None, None]
    return xyz * radius


def build(doc, root, graph, color, start, intensity, tracks=None):
    from .vfx_export import FRAMES

    d = graph["design"]
    tracks = read(graph, color) if tracks is None else tracks
    extensions = doc.doc.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in extensions:
        extensions.append("KHR_materials_unlit")
    textures = {}
    for track in tracks:
        if track.mode == 10:
            track = _volume_surface(track, graph)
        layer = graph["layers"][track.index]
        slot = track.mode
        if slot not in textures:
            textures[slot] = _texture(doc, graph, slot)
        if not any(f + start < FRAMES for f in track.frames):
            continue
        sample = max(track.frames.values(), key=lambda s: len(s.positions))
        shade = linear(layer.get("tint", color))
        if slot in (0, 1, 2, 9, 10, 13, 14):
            shade = [min(1, 0.79 + 0.45 * c) for c in shade]
        if slot == 6:
            shade = [min(0.99, 0.17 + c) for c in shade]
        name = layer["name"]
        opacity = max(f.opacity for f in track.frames.values())
        material = doc.material(name, shade, min(1, opacity * intensity), textures[slot])
        if slot not in (5, 11):
            doc.doc["materials"][material]["extensions"] = {"KHR_materials_unlit": {}}
        uv = _uv(track, graph, sample)
        # glTF targets are deltas. Use the first visible frame as a valid mesh in
        # static readers and animate by selecting exactly one target per frame.
        exemplar = _positions(track, sample, d["radius"])
        primitive = {
            "attributes": {"POSITION": _buffer(doc, exemplar, bounds=True), "TEXCOORD_0": _buffer(doc, uv)},
            "indices": _buffer(doc, track.indices, integer=True),
            "material": material,
            "targets": [],
        }
        keys = {}
        timeline = []
        for f in range(FRAMES):
            idx = f - start
            if idx >= 0 and d["loop"]:
                idx %= d["frames"]
            if idx not in track.frames:
                idx = -1
            if idx not in keys:
                keys[idx] = len(keys)
                delta = _positions(track, track.frames.get(idx), d["radius"]) - exemplar
                primitive["targets"].append({"POSITION": _buffer(doc, delta, bounds=True)})
            timeline.append(keys[idx])
        weights = np.zeros((FRAMES, len(keys)), np.float32)
        weights[np.arange(FRAMES), timeline] = 1
        mesh = doc.add(
            "meshes",
            {
                "name": name,
                "primitives": [primitive],
                "weights": weights[0].tolist(),
                "extras": {"layer": layer["id"], "mode": layer["medium"]["mode"]},
            },
        )
        node = doc.node(name, parent=root, mesh=mesh)
        doc.anim["channels"].append(
            {"target": {"node": node, "path": "weights"}, "sampler": len(doc.anim["samplers"])}
        )
        doc.anim["samplers"].append(
            {"input": doc.clock, "output": _buffer(doc, weights.reshape(-1, 1)), "interpolation": "STEP"}
        )


def _volume_surface(track, graph):
    """Transmitting front and back isosurfaces for viewers without a ray marcher.

    The original ellipsoid basis is read from the very same animation as the
    native volumes. Recovering axes from the sampled rings also keeps edits to
    position, orientation, width and growth intact.
    """
    from .vfx_textures import decode_image_base64

    n, stride = 46, 33 * 21
    count = len(track.uv) // stride
    if not count or count * stride != len(track.uv):
        raise ValueError(tr("特效网格数据无效"))
    with Image.open(io.BytesIO(decode_image_base64(graph["materialAtlas"]["url"]))) as atlas:
        im = atlas.convert("RGB").crop((512, 0, 1024, 512)).resize((n, n), Image.Resampling.LANCZOS)
        heat = np.asarray(im, dtype=np.float32)[::-1].max(axis=2).reshape(-1) / 255
    y, x = np.mgrid[0:n, 0:n].reshape(2, -1).astype(np.float32) / (n - 1)
    edge = np.maximum(0, 1 - ((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.31)
    radius = 0.35 * heat**0.53 * np.sqrt(edge)
    local = np.column_stack(((x - 0.5) / 0.57, (y - 0.5) / 0.57, radius))
    basis = np.vstack((local, local * [1, 1, -1])).astype(np.float32)
    k = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).reshape(-1, 1)
    tri = (k + np.array([0, 1, n, 1, n + 1, n])).reshape(-1, 3)
    indices = np.vstack((tri, tri[:, ::-1] + n * n))
    result = Track(
        track.index,
        track.mode,
        track.order,
        np.tile(np.column_stack((x, y)), (count * 2, 1)),
        np.concatenate([indices + i * 2 * n * n for i in range(count)]).astype(np.uint32).reshape(-1, 1),
    )
    for f, sample in track.frames.items():
        shells = sample.positions.reshape(-1, 21, 33, 3)
        coords = []
        for shell in shells:
            ox = (shell[10, 0] + shell[10, 16]) / 2
            axes = np.vstack((shell[10, 0] - ox, shell[20, 0] - ox, shell[10, 24] - ox))
            coords.append(basis @ axes + ox)
        xyz = np.concatenate(coords)
        result.frames[f] = Sample(xyz, np.empty((0, 4)), sample.opacity, sample.burst)
    return result
