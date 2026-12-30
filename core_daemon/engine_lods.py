"""Offline static GLB reduction, with shared geometric edges but separate UV/normal charts."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import HalfspaceIntersection, QhullError

from .delivery_audit import _geometry, _get, _instances
from .motion_edit import _get_buffer_bytes, _load_glb, _read_accessor, _save_glb
from .multiview_glb import _GLB
from .i18n import tr
from .store import Problem
from .workflow import procs


def _hull(points):
    """Enclose the original local mesh with 26 support planes, including thin/open surfaces."""
    directions = np.array([d for d in product((-1, 0, 1), repeat=3) if any(d)], dtype=float)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    extent = np.ptp(points, axis=0).max()
    if extent == 0:
        raise ValueError(tr("输入网格没有有效的空间范围"))
    local = (points - center) / extent
    support = (local @ directions.T).max(axis=0) + 1e-4
    hull = HalfspaceIntersection(np.column_stack((directions, -support)), local.mean(axis=0))
    vertices = np.unique(hull.intersections.round(10), axis=0)
    if not np.isfinite(vertices).all() or len(vertices) < 4:
        raise ValueError(tr("无法计算有效的局部凸碰撞体"))
    return (vertices * extent + center).tolist()


def _cross(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    if points.shape[1] == 2:
        du, dv = (b - a).T
        eu, ev = (c - a).T
        return du * ev - dv * eu
    return np.cross(b - a, c - a)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _quadrics(points, faces):
    """Area-weighted plane error. Boundary and crease planes protect open rims and corners."""
    normal = _cross(points, faces)
    area = np.linalg.norm(normal, axis=1)
    if np.any(area == 0):
        raise ValueError(tr("输入存在零面积三角形，请先修复源网格"))
    normal /= area[:, None]
    q = np.zeros((len(points), 4, 4))

    def add(vertices, normals, weights):
        plane = np.column_stack((normals, -_dot(normals, points[vertices[:, 0]])))
        outer = np.einsum("ij,ik,i->ijk", plane, plane, weights)
        for ids in vertices.T:
            np.add.at(q, ids, outer)

    add(faces, normal, area / area.mean())
    pairs = np.sort(np.stack((faces, np.roll(faces, 1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    keys = pairs[:, 0] * len(points) + pairs[:, 1]
    order = np.argsort(keys)
    _, first, counts = np.unique(keys[order], return_index=True, return_counts=True)
    left, right = order[first], order[first + counts - 1]
    hard = (counts != 2) | (_dot(normal[left // 3], normal[right // 3]) < 0.75)
    edges = pairs[left[hard]]
    along = points[edges[:, 0]] - points[edges[:, 1]]
    across = np.cross(along, normal[left[hard] // 3])
    across /= np.linalg.norm(across, axis=1)[:, None]
    add(edges, across, np.full(len(edges), 12.0))
    # A corner shared by multiple hard edges must survive, even when the target
    # is tiny. On open, flat panels this keeps rectangles from becoming triangles.
    degree = np.bincount(edges.ravel(), minlength=len(points))
    tangent = np.zeros_like(points)
    along /= np.linalg.norm(along, axis=1)[:, None]
    np.add.at(tangent, edges[:, 0], along)
    np.add.at(tangent, edges[:, 1], -along)
    corners = (degree > 2) | ((degree == 2) & (_dot(tangent, tangent) > 0.8))
    return q, corners


def _crease_normals(points, triangles):
    """Smooth geometry across UV cuts without joining its render vertices."""
    normal = _cross(points, triangles)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    # Connect two corners only if they share an actual manifold edge and
    # the angle is shallow. Point contact alone is not a smoothing group.
    corners = np.arange(triangles.size).reshape(-1, 3)
    edge = np.stack([corners, np.roll(corners, -1, axis=1)], axis=-1).reshape(-1, 2)
    welded = triangles.ravel()[edge]
    flip = welded[:, 0] > welded[:, 1]
    edge[flip] = edge[flip, ::-1]
    a, b = triangles.ravel()[edge].T
    key = a * len(points) + b
    order = np.argsort(key)
    _, first, count = np.unique(key[order], return_index=True, return_counts=True)
    start = first[count == 2]
    left, right = order[start], order[start + 1]
    smooth = (flip[left] != flip[right]) & (_dot(normal[left // 3], normal[right // 3]) > 0.80)
    src, dst = edge[left[smooth]].ravel(), edge[right[smooth]].ravel()
    graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(triangles.size,) * 2)
    n, groups = connected_components(graph, directed=False)
    acc = np.zeros((n, 3))
    np.add.at(acc, groups, np.repeat(normal, 3, axis=0))
    length = np.linalg.norm(acc, axis=1)
    _, first = np.unique(groups, return_index=True)
    vectors = np.where(
        length[:, None] > 1e-9, acc / np.maximum(length[:, None], 1e-9), normal[first // 3]
    )
    return vectors, groups.reshape(-1, 3)


class _Mesh:
    """Each contraction moves a geometric vertex to a neighbour already in the source.

    A geometric vertex can have multiple render vertices. Every copy must travel along
    an edge on its own chart, so material IDs, tangent frames and UV seams stay separate.
    """

    def __init__(self, doc, mesh, *, omit_unused_uv=False, rebuild_normals=False):
        self.omit_unused_uv = omit_unused_uv
        self.rebuild_normals = rebuild_normals
        self.smooth_charts = False
        self.attributes = []
        faces, groups, positions = [], [], []
        self.starts = [0]
        for i, prim in enumerate(mesh["primitives"]):
            if prim.get("mode", 4) != 4 or prim.get("targets") or prim.get("extensions"):
                raise ValueError(tr("LOD 需要无压缩、无变形目标的静态三角形图元"))
            points, triangles = _geometry(doc, prim, np.eye(4))
            attrs = {"POSITION": points}
            for key, index in prim["attributes"].items():
                if key == "POSITION":
                    continue
                if omit_unused_uv and (key.startswith("TEXCOORD_") or key == "TANGENT"):
                    continue
                if rebuild_normals and key in ("NORMAL", "TANGENT"):
                    continue
                if not key.startswith(("TEXCOORD_", "COLOR_")) and key not in ("NORMAL", "TANGENT"):
                    raise ValueError(tr("请先烘焙或移除不支持的顶点通道 {key}", key=key))
                values = _read_accessor(doc, index)
                if values.ndim != 2 or len(values) != len(points) or values.shape[1] not in (2, 3, 4):
                    raise ValueError(tr("无效的顶点通道 {key}", key=key))
                attrs[key] = values
            # Unindexed triangle soup often contains identical render vertices.
            _, first, remap = np.unique(
                np.hstack(list(attrs.values()))[triangles.ravel()],
                axis=0,
                return_index=True,
                return_inverse=True,
            )
            first = triangles.ravel()[first]
            attrs = {k: v[first] for k, v in attrs.items()}
            self.attributes.append(attrs)
            positions.append(attrs["POSITION"])
            faces.append(remap.reshape(-1, 3) + self.starts[-1])
            groups.append(np.full(len(triangles), i))
            self.starts.append(self.starts[-1] + len(first))
        self.faces = np.vstack(faces)
        self.groups = np.concatenate(groups)
        self.raw = np.vstack(positions)
        points, weld = np.unique(self.raw, axis=0, return_inverse=True)
        self.weld = weld.ravel()
        self.hull = _hull(points)
        self.points = (points - points.mean(axis=0)) / np.ptp(points, axis=0).max()
        self.q, self.corners = _quadrics(self.points, self.weld[self.faces])
        if rebuild_normals:
            # A bevel can label every vertex on a part as a "corner".
            # Preserve the exterior extents and let the accumulated plane
            # error protect other creases, including open borders.
            self.corners[:] = False
            self.corners[np.r_[self.points.argmax(0), self.points.argmin(0)]] = True
        self.normals = np.vstack([a.get("NORMAL", np.zeros_like(a["POSITION"])) for a in self.attributes])
        self.homogeneous = np.column_stack((self.points, np.ones(len(points))))
        self.uvs = []
        for key in sorted({k for attrs in self.attributes for k in attrs if k.startswith("TEXCOORD_")}):
            self.uvs.append(
                np.vstack([a.get(key, np.zeros((len(a["POSITION"]), 2))) for a in self.attributes])
            )
        a, b, c = self.faces.T
        indices = np.r_[a, b], np.r_[b, c]
        graph = csr_matrix((np.ones(2 * len(a)), indices), shape=(len(self.raw),) * 2)
        _, self.chart = connected_components(graph, directed=False)
        self._exhausted = False
        self.blocked = np.array([], dtype=np.int64)

    def _candidates(self):
        n, r = len(self.points), len(self.raw)
        a, b = self.faces.ravel(), np.roll(self.faces, 1, axis=1).ravel()
        # Keep only directed geometric edges whose source has a unique destination
        # for each active render copy. This also prevents crossing a material seam.
        u, v = divmod(np.unique(np.r_[a * r + b, b * r + a]), r)
        key = self.weld[u] * n + self.weld[v]
        edges, inv, count = np.unique(key, return_inverse=True, return_counts=True)
        src, dst = divmod(edges, n)
        copies = np.bincount(self.weld[np.unique(a)], minlength=n)
        valid = (count == copies[src]) & ~self.corners[src]
        _, unique_copies = np.unique(u * n + self.weld[v], return_index=True)
        valid &= np.bincount(inv[unique_copies], minlength=len(src)) == count
        inc = np.bincount(np.searchsorted(edges, self.weld[a] * n + self.weld[b]), minlength=len(src))
        inc += inc[np.searchsorted(edges, dst * n + src)]
        boundary = np.bincount(src[inc != 2], minlength=n)
        valid &= (inc <= 2) & ((boundary[src] == 0) | ((boundary[src] == 2) & (inc == 1)))
        valid &= ~np.isin(edges, self.blocked)
        # Link condition: no extra shared neighbours that would create pinches.
        graph = csr_matrix((np.ones(len(src), dtype=np.int32), (src, dst)), shape=(n, n))
        # Avoid a quadratic expansion on large triangle fans.
        degree = np.diff(graph.indptr)
        valid &= (degree[src] <= 128) & (degree[dst] <= 128)
        left, right = graph[src[valid]], graph[dst[valid]]
        valid[valid] = np.asarray(left.multiply(right).sum(axis=1)).ravel() == inc[valid]

        ids = np.flatnonzero(valid)
        delta = self.points[src[ids]] - self.points[dst[ids]]
        dest = self.homogeneous[dst[ids]]
        error = np.einsum("ij,ijk,ik->i", dest, self.q[src[ids]], dest)
        # Slight deterministic variation breaks ties in flat regular grids.
        cost = np.maximum(error, 0) + _dot(delta, delta) * (1e-3 + (edges[ids] * 7919 % 101) * 1e-6)
        rank = np.argsort(cost)
        if self.omit_unused_uv or self.rebuild_normals:
            # Consider only the cheapest small batch before updating quadrics.
            # Exhausting every independent edge in one pass also contracts
            # high-error edges on parts which are already at their minimum.
            rank = rank[cost[rank] < 0.04][: max(10, len(a) // 20)]
        ordered = ids[rank]
        return u, v, inv, src, dst, inc, ordered, graph

    def _step(self, target, min_cos):
        procs.check_stop()
        u, v, inv, src, dst, inc, ordered, graph = self._candidates()
        if not len(ordered):
            # Neither a different normal threshold nor a smaller face budget
            # can add an edge to an empty, unfiltered candidate set. A blocked
            # edge, however, can become legal on the next angular pass.
            self._exhausted = not self.blocked.size
            return False
        # No two moved vertices may share a face. Independent proposals can be
        # checked against the original geometry together and invalid ones undone.
        n = len(self.points)
        chosen = np.zeros(len(src), dtype=bool)
        locked = np.zeros(n, dtype=bool)
        remaining = len(self.faces) - target
        for edge in ordered:
            s, d = src[edge], dst[edge]
            if locked[s] or locked[d]:
                continue
            chosen[edge] = True
            locked[s] = locked[d] = True
            locked[graph.indices[graph.indptr[s] : graph.indptr[s + 1]]] = True
            remaining -= inc[edge]
            if remaining <= 0:
                break

        def apply():
            mask = chosen[inv]
            mapping = np.arange(len(self.raw))
            mapping[u[mask]] = v[mask]
            new = mapping[self.faces]
            weld = self.weld[new]
            removed = (weld == np.roll(weld, 1, axis=1)).any(axis=1)
            return new, removed

        new, removed = apply()
        changed = (new != self.faces).any(axis=1) & ~removed
        before, after = self.faces[changed], new[changed]
        normal, next_normal = _cross(self.raw, before), _cross(self.raw, after)
        bad = _dot(normal, next_normal) <= min_cos * np.sqrt(
            _dot(normal, normal) * _dot(next_normal, next_normal)
        )
        bad |= (np.einsum("ij,ikj->ik", next_normal, self.normals[after]) < 0).any(axis=1)
        for uv in self.uvs:
            prev, post = _cross(uv, before), _cross(uv, after)
            bad |= (prev != 0) & (prev * post <= 0)
        # The edge link count alone can miss a tetrahedron collapsing into
        # coincident opposite faces. Test the proposed batch before committing.
        x, y, z = np.sort(self.weld[new], axis=1).T
        keys = (x * n + y) * n + z
        _, ids, counts = np.unique(keys, return_inverse=True, return_counts=True)
        bad |= counts[ids[changed]] > 1
        rejected = np.zeros(n, dtype=bool)
        rejected[self.weld[before[bad]]] = True
        # Never remove even a single disconnected island of a material.
        chart = self.chart[self.faces[:, 0]]
        lost = np.bincount(chart[~removed], minlength=len(self.raw)) == 0
        rejected[self.weld[self.faces[lost[chart]]]] = True
        failed = chosen & rejected[src]
        self.blocked = np.r_[self.blocked, src[failed] * n + dst[failed]]
        if failed.any():
            chosen[failed] = False
            new, removed = apply()
        self.q[dst[chosen]] += self.q[src[chosen]]
        self.faces, self.groups = new[~removed], self.groups[~removed]
        return True

    def reduce(self, target):
        # A contraction can flatten an authored crease without inverting a
        # triangle. Prefer smaller changes in geometric normals at every LOD.
        # Retry rejected edges only if the target still has not been met.
        for limit in (20, 35, 55, 69):
            if self._exhausted or len(self.faces) <= target:
                break
            self.blocked = np.array([], dtype=np.int64)
            min_cos = np.cos(np.radians(limit))
            while len(self.faces) > target and self._step(target, min_cos):
                pass

    def write(self, writer, mesh):
        smooth = self.rebuild_normals or self.smooth_charts
        if smooth:
            normals, corners = _crease_normals(self.points, self.weld[self.faces])
        for i, prim in enumerate(mesh["primitives"]):
            selected = self.groups == i
            local = self.faces[selected] - self.starts[i]
            if smooth:
                # Share a geometric normal across a smooth seam, but retain
                # every distinct material, vertex colour and UV coordinate.
                pairs = np.column_stack([local.ravel(), corners[selected].ravel()])
                unique, indices = np.unique(pairs, axis=0, return_inverse=True)
                used, normal_ids = unique.T
            else:
                used, indices = np.unique(local, return_inverse=True)
            if not len(used):
                raise ValueError(tr("简化丢失了材质图元"))
            prim["attributes"] = {}
            attrs = {k: v[used] for k, v in self.attributes[i].items()}
            if smooth:
                attrs.pop("TANGENT", None)
                attrs["NORMAL"] = normals[normal_ids]
            for key, values in attrs.items():
                prim["attributes"][key] = writer.array(
                    values, "VEC" + str(values.shape[1]), key == "POSITION"
                )
            prim["indices"] = writer.array(indices.ravel(), "SCALAR")


def measure_triangles(path, target, check):
    """Dry-run the existing constrained edge reducer on each shared mesh once.

    No vertex buffers on disk are rewritten. Seams, disconnected islands and
    protected corners can require more faces than the platform's guide.
    """
    try:
        doc = _load_glb(path)
        counts = Counter(node["mesh"] for _, node, _, _ in _instances(doc.gltf))
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise Problem(422, str(exc)) from exc
    meshes = {}
    for i in counts:
        check()
        try:
            desc = _get(doc.gltf["meshes"], i)
            for primitive in desc["primitives"]:
                primitive["attributes"].pop("_AS_FACE", None)
            meshes[i] = _Mesh(doc, desc)
        except (ValueError, IndexError, KeyError, TypeError) as exc:
            raise Problem(422, str(exc)) from exc
    total = sum(len(meshes[i].faces) * copies for i, copies in counts.items())
    if not total:
        raise Problem(422, tr("模型中没有可见网格"))
    if total > target:
        for mesh in meshes.values():
            check()
            mesh.reduce(max(1, round(target * len(mesh.faces) / total)))
    measured = sum(len(meshes[i].faces) * copies for i, copies in counts.items())
    return {"maxTriangles": measured}


def _encode(doc, meshes, path):
    result = deepcopy(doc)
    # Do not expose stale vertex/face and projection counts as LOD measurements.
    extras = result.gltf.get("extras")
    if isinstance(extras, dict) and "assetStudioMultiview" in extras:
        extras["assetStudioSourceMultiview"] = extras.pop("assetStudioMultiview")
    writer = _GLB()
    for mesh, descriptor in zip(meshes, result.gltf["meshes"]):
        mesh.write(writer, descriptor)
    for image in result.gltf.get("images", []):
        if "bufferView" in image:
            view = _get(doc.gltf["bufferViews"], image["bufferView"])
            data = _get_buffer_bytes(doc, view["buffer"])
            offset, size = view.get("byteOffset", 0), view["byteLength"]
            if offset < 0 or size <= 0 or offset + size > len(data):
                raise ValueError(tr("GLB 贴图数据越界"))
            image["bufferView"] = writer.view(data[offset : offset + size])
        elif not image.get("uri", "").startswith("data:image/"):
            raise ValueError(tr("请先嵌入所有外部贴图"))
    result.bin_data = writer.data
    result.gltf.update(
        buffers=[{"byteLength": len(writer.data)}], bufferViews=writer.views, accessors=writer.accessors
    )
    _save_glb(result, path)


def _editor_compatible(gltf, visible_count):
    """Match the shared Unity / Unreal import contract, regardless of authoring tool."""
    nodes = gltf.get("nodes", [])
    if not nodes or len(nodes) != visible_count or len(nodes) != len(gltf.get("meshes", [])):
        return False
    if any("uri" in part for k in ("buffers", "images") for part in gltf.get(k, [])):
        return False
    names, meshes = set(), set()
    for node in nodes:
        if set(node) & {"children", "matrix", "rotation", "scale", "skin", "weights"}:
            return False
        name = node.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
            return False
        pos = node.get("translation", [0, 0, 0])
        if not isinstance(pos, list) or len(pos) != 3 or not all(
            type(v) in (int, float) and math.isfinite(v) for v in pos
        ):
            return False
        index = node.get("mesh")
        if type(index) is not int or not 0 <= index < len(nodes):
            return False
        names.add(name.casefold())
        meshes.add(index)
    return len(names) == len(meshes) == len(nodes)


def _lod_channels(gltf, mesh):
    """Only relax attributes that are provably unused by this mesh's materials."""
    scalar_or_colour = {"KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_materials_clearcoat"}
    if set(gltf.get("extensionsRequired", [])) - scalar_or_colour:
        return False, False
    textured = False
    for prim in mesh["primitives"]:
        if "material" not in prim:
            continue
        mat = _get(gltf["materials"], prim["material"])
        extensions = mat.get("extensions", {})
        coat = extensions.get("KHR_materials_clearcoat", {})
        if set(extensions) - scalar_or_colour or "normalTexture" in mat or "clearcoatNormalTexture" in coat:
            return False, False
        pbr = mat.get("pbrMetallicRoughness", {})
        if any(k.endswith("Texture") for block in (mat, pbr, coat) for k in block):
            textured = True
    return not textured, True


def _redistribute_far_lod(meshes, counts, eligible, target):
    """Recover unused reduction capacity in small steps, without relaxing chart rules."""
    remaining = sum(len(meshes[i].faces) * n for i, n in counts.items()) - target
    active = {i: len(meshes[i].faces) for i in eligible}
    # Bound cumulative extra reduction per mesh. Tiny disconnected parts or
    # UV islands may be at their floor already. Retire them after a stalled
    # pass so they cannot consume all the retries.
    for percent in (10, 20, 30):
        for i in sorted(active, key=lambda k: -len(meshes[k].faces) * counts[k]):
            if remaining <= 0:
                return
            current = len(meshes[i].faces)
            capacity = current - max(1, active[i] - active[i] * percent // 100)
            spare = min(capacity, (remaining + counts[i] - 1) // counts[i])
            if spare <= 0:
                continue
            meshes[i].reduce(current - spare)
            reduced = current - len(meshes[i].faces)
            remaining -= reduced * counts[i]
            if reduced < spare:
                del active[i]


def _build(source, folder, budget, include_colliders):
    doc = _load_glb(source)
    gltf = doc.gltf
    if gltf.get("skins") or gltf.get("animations"):
        raise ValueError(tr("暂仅支持静态 GLB，请在绑定骨骼和动画前生成 LOD"))
    if any(
        "bufferView" not in image and not image.get("uri", "").startswith("data:image/")
        for image in gltf.get("images", [])
    ):
        raise ValueError(tr("请先嵌入所有外部贴图"))
    # The retopology bridge stores per-polygon coordinates to count quads
    # after tessellation. They are invalid after an edge collapse. Strip only
    # this bookkeeping attribute on the in-memory copy, never on the master.
    stripped = False
    for descriptor in gltf["meshes"]:
        for primitive in descriptor["primitives"]:
            if primitive["attributes"].pop("_AS_FACE", None) is not None:
                stripped = True
    meshes = [_Mesh(doc, mesh) for mesh in gltf["meshes"]]
    counts = Counter()
    collider_parts = []
    for index, node, world, _ in _instances(gltf):
        mesh = _get(meshes, node["mesh"])
        counts[node["mesh"]] += 1
        collider_parts.append(
            dict(
                nodeIndex=index,
                name=node.get("name") or f"Mesh_{index}",
                localPoints=mesh.raw,
                faces=mesh.faces,
                worldMatrix=world,
            )
        )
    if not counts:
        raise ValueError(tr("当前场景没有可见的网格"))
    visible_count = len(collider_parts)
    from .collider_decomp import build_model_colliders

    if include_colliders:
        colliders, collider_decomp = build_model_colliders(collider_parts)

    def total():
        return sum(len(meshes[i].faces) * copies for i, copies in counts.items())

    original = total()
    face_counts = {i: len(meshes[i].faces) for i in counts}
    channels = {i: _lod_channels(gltf, gltf["meshes"][i]) for i in counts}
    lods, warnings = [], []
    for level in range(3):
        target = max(1, min(budget, original) // (2**level)) if level else budget
        if level == 2 and any(m.omit_unused_uv for m in meshes):
            # Restart from the source. The endpoint of a previous reduction
            # may already have lost edges needed to distribute the new budget.
            for i in counts:
                if meshes[i].omit_unused_uv:
                    meshes[i] = _Mesh(doc, gltf["meshes"][i], omit_unused_uv=True, rebuild_normals=True)
            warnings.append(tr("LOD2 按简化后的几何重新计算了部分纯色网格法线，保留硬边和材质分区。"))
        ratio = min(1, target / total())
        for i in counts:
            mesh = meshes[i]
            mesh.reduce(max(1, int(len(mesh.faces) * ratio)))
        # Some charts are too small to reduce. Redistribute their remaining cost.
        for i in sorted(counts, key=lambda k: -len(meshes[k].faces)):
            excess = total() - target
            if excess <= 0:
                break
            meshes[i].reduce(max(1, len(meshes[i].faces) - (excess + counts[i] - 1) // counts[i]))
        if total() > target and any(clear_uv for clear_uv, _ in channels.values()):
            # A colour-only mesh can still carry a separate UV and tangent
            # chart on every polygon. Such charts leave no collapsible edge.
            # Keep the original LOD when possible. Only discard unreferenced
            # channels of the non-textured nodes, even in a mixed assembly.
            changed = False
            fallback_ratio = target / total()
            for i in counts:
                old = meshes[i]
                if not channels[i][0] or old.omit_unused_uv or not old.uvs or total() <= target:
                    continue
                proposal = _Mesh(doc, gltf["meshes"][i], omit_unused_uv=True)
                proposal.reduce(max(1, int(len(old.faces) * fallback_ratio)))
                if len(proposal.faces) < len(old.faces):
                    meshes[i] = proposal
                    changed = True
            if changed:
                for i in sorted(counts, key=lambda k: -len(meshes[k].faces)):
                    excess = total() - target
                    if excess <= 0:
                        break
                    meshes[i].reduce(max(1, len(meshes[i].faces) - (excess + counts[i] - 1) // counts[i]))
                warnings.append(
                    tr("从 LOD{level} 起，部分纯色网格已移除材质未引用的 UV 和切线，保留法线、顶点色和材质分区。", level=level)
                )
        if level == 2 and total() > target:
            # Split normals and tangents can turn a continuous texture chart
            # into per-face islands. Start over from the original to prevent
            # over-reducing a neighbouring part to cover another's shortfall.
            # Never alter tangent space if a material could sample it.
            revised = {}
            for i in counts:
                clear_uv, can_rebuild = channels[i]
                if clear_uv or not can_rebuild or not meshes[i].uvs:
                    continue
                limit = max(1, face_counts[i] * target // original)
                candidate = _Mesh(doc, gltf["meshes"][i], rebuild_normals=True)
                candidate.reduce(limit)
                if len(candidate.faces) <= max(limit, len(meshes[i].faces)):
                    revised[i] = candidate
            saved = sum((len(meshes[i].faces) - len(m.faces)) * counts[i] for i, m in revised.items())
            if saved > 0:
                for i, candidate in revised.items():
                    meshes[i] = candidate
                # Some charts cannot reach their individual allocations.
                # Spend the remaining error budget on cheaper edges only.
                _redistribute_far_lod(meshes, counts, revised, target)
                warnings.append(tr("LOD2 部分网格按硬边重算法线，移除未使用的切线，保留贴图、UV 和材质边界。"))
        triangles = total()
        if triangles > target:
            message = tr("LOD{level} 在保留部件和材质边界后仍需 {triangles} 面，目标为 {target} 面", level=level, triangles=triangles, target=target)
            if level == 0:
                raise Problem(422, message, code="LOD0_OVER_BUDGET")
            warnings.append(message)
        name = f"lod{level}.glb"
        path = folder / name
        if original == triangles and stripped:
            _save_glb(doc, path)
        elif original == triangles:
            shutil.copyfile(source, path)
        else:
            for i in counts:
                mesh = meshes[i]
                mesh.smooth_charts = (
                    level > 0 and channels[i] == (False, True)
                    and len(mesh.faces) < face_counts[i]
                    and any("TANGENT" in a for a in mesh.attributes)
                )
            _encode(doc, meshes, path)
        check = _load_glb(path)
        if check.gltf["nodes"] != gltf["nodes"] or check.gltf.get("materials") != gltf.get("materials"):
            raise ValueError(tr("LOD 读回时节点或 PBR 材质出现变化"))
        actual = sum(
            len(_geometry(check, p, np.eye(4))[1]) * copies
            for i, copies in counts.items()
            for p in check.gltf["meshes"][i]["primitives"]
        )
        if actual != triangles:
            raise ValueError(tr("LOD 读回面数异常"))
        lods.append(
            dict(level=level, file=name, triangles=actual, target=target, withinBudget=actual <= target)
        )
    from .stage_quality import check_collision, check_lods

    lod_paths = [folder / lv["file"] for lv in lods]
    base_tris = max(1, lods[0]["triangles"])
    target_ratios = [1.0 if i == 0 else min(1.0, lv["target"] / float(base_tris)) for i, lv in enumerate(lods)]
    lod_quality = check_lods(lod_paths, target_ratios)
    if not lod_quality["passed"]:
        for defect in lod_quality["defects"]:
            if not defect.startswith("ratio_accuracy:"):
                warnings.append(tr("LOD 质量检查未通过：{defect}", defect=defect))
    report = dict(
        budget=budget, sourceTriangles=original, lods=lods,
        warnings=warnings, editorCompatible=_editor_compatible(gltf, visible_count),
        lodQuality=lod_quality,
    )
    if not include_colliders:
        return report
    (folder / "colliders.json").write_text(
        json.dumps({"colliders": colliders}, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    collision_quality = check_collision(source, colliders)
    if collider_decomp.get("decomposedParts"):
        warnings.append(
            tr(
                "碰撞体已对开口/凹陷部件（{parts}）进行多块凸分解，共 {pieces}/{max_pieces} 块，剩余溢出体积 {overshoot}%。",
                parts=", ".join(collider_decomp["decomposedParts"]),
                pieces=collider_decomp["pieceCount"],
                max_pieces=collider_decomp["maxPieces"],
                overshoot=collision_quality["metrics"]["overshootPct"],
            )
        )
    if not collision_quality["passed"]:
        for defect in collision_quality["defects"]:
            warnings.append(tr("碰撞体质量检查未通过：{defect}", defect=defect))
    return {**report, "colliders": colliders, "collisionQuality": collision_quality,
            "colliderDecomposition": collider_decomp}


def build_engine_lods(
    source: Path, out_dir: Path, *, budget: int, include_colliders: bool = True
) -> dict:
    """Build static engine meshes. Graph callers generate colliders in their own node."""
    source, out_dir = Path(source), Path(out_dir)
    names = ["lod0.glb", "lod1.glb", "lod2.glb"]
    if include_colliders:
        names.append("colliders.json")
    if type(budget) is not int or budget <= 0:
        raise Problem(422, tr("LOD 三角面预算需要正整数"))
    if any((out_dir / name).resolve() == source.resolve() for name in names):
        raise Problem(422, tr("LOD 输出不能覆盖源模型"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as tmp:
        folder = Path(tmp)
        try:
            report = _build(source, folder, budget, include_colliders)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ArithmeticError,
            QhullError,
        ) as exc:
            raise Problem(422, tr("无法生成引擎 LOD：{exc}", exc=exc)) from exc
        for name in names:
            (folder / name).replace(out_dir / name)
        return report
