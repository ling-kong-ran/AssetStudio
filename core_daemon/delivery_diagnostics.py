"""Color-coded UV, face-orientation, texel-density, overlap and normal-map audits & diagnostic images.

Pure NumPy + Pillow implementation used by `core_daemon/delivery_audit.py`.
Writes compact 1024x1024 PNG diagnostic maps next to a delivered GLB when `diagnostics_dir` is given.
"""

from __future__ import annotations

import base64
import math
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .motion_edit import _get_buffer_bytes, _read_accessor
from .stage_quality import load_stage_thresholds

# Load UV thresholds from core_daemon/data/game_budgets.json so product & tests share one source of truth.
_UV_CFG = load_stage_thresholds("uv")
UV_ANGLE_RATIO_LIMIT = float(_UV_CFG.get("angleStretchRatioLimit", 2.5))
UV_ANGLE_P95_FAIL = float(_UV_CFG.get("maxAngleStretchP95", 3.0))
UV_ANGLE_AREA_PCT_FAIL = float(_UV_CFG.get("maxAngleStretchAboveLimitPct", 10.0))
UV_AREA_P95_FAIL = float(_UV_CFG.get("maxAreaDistortionP95", 2.5))
TEXEL_DENSITY_RATIO_FAIL = float(_UV_CFG.get("maxTexelDensityP90P10Ratio", 2.5))
UV_OVERLAP_PCT_FAIL = float(_UV_CFG.get("maxOverlapAreaPct", 0.5))

# - Normal map sanity: flat bevel-free interior surfaces should stay within 5 degrees of (128,128,255);
#   B < 128 (pointing into surface) and unbaked (0,0,0) interior texels must be <= 0.5%.
NORMAL_FLAT_DEV_DEG = 5.0
NORMAL_FLAT_DEV_PCT_FAIL = 5.0
NORMAL_LOW_BLUE_PCT_FAIL = 0.5
NORMAL_UNBAKED_PCT_FAIL = 0.5

DIAG_SIZE = 1024


def _heat_lut() -> np.ndarray:
    """256x3 uint8 blue -> cyan -> green -> yellow -> red heat palette."""
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array([
        [36, 92, 230],    # blue (ideal / none)
        [40, 200, 220],   # cyan
        [68, 204, 96],    # green
        [242, 212, 48],   # yellow
        [232, 48, 48],    # red (heavy / bad)
    ], dtype=np.float32)
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(xs, stops, colors[:, ch])), 0, 255).astype(np.uint8)
    return lut


_HEAT_LUT = _heat_lut()


def _decode_raw_image(doc, image_index: int) -> Image.Image | None:
    gltf = doc.gltf
    images = gltf.get("images") or []
    if not (0 <= image_index < len(images)):
        return None
    desc = images[image_index]
    if "bufferView" in desc:
        view = gltf["bufferViews"][desc["bufferView"]]
        data = _get_buffer_bytes(doc, view["buffer"])
        off = view.get("byteOffset", 0)
        raw = memoryview(data)[off:off + view["byteLength"]]
    else:
        uri = desc.get("uri", "")
        _, _, payload = uri.partition(",")
        if not payload:
            return None
        raw = base64.b64decode(payload, validate=True)
    im = Image.open(BytesIO(raw))
    im.load()
    if im.mode.startswith("I;16"):
        im = im.point(lambda x: x / 257)
    return im.convert("RGB")


def _extract_base_image_idx(doc, prim) -> int:
    if "material" not in prim:
        return -1
    mat = doc.gltf["materials"][prim["material"]]
    pbr = mat.get("pbrMetallicRoughness", {})
    bt = pbr.get("baseColorTexture")
    if not bt:
        return -1
    tex = doc.gltf["textures"][bt["index"]]
    src = tex.get("source")
    if src is None:
        ext = tex.get("extensions", {})
        src = (ext.get("EXT_texture_webp") or ext.get("EXT_texture_avif") or {}).get("source")
    return int(src) if src is not None else -1


def _extract_base_image_size(doc, prim, size_cache: dict[int, tuple[int, int]] | None = None) -> tuple[int, int]:
    if "material" not in prim:
        return (1024, 1024)
    mat = doc.gltf["materials"][prim["material"]]
    pbr = mat.get("pbrMetallicRoughness", {})
    bt = pbr.get("baseColorTexture")
    if not bt:
        return (1024, 1024)
    tex = doc.gltf["textures"][bt["index"]]
    src = tex.get("source")
    if src is None:
        ext = tex.get("extensions", {})
        src = (ext.get("EXT_texture_webp") or ext.get("EXT_texture_avif") or {}).get("source")
    if src is None:
        return (1024, 1024)
    if size_cache is not None and src in size_cache:
        return size_cache[src]
    im = _decode_raw_image(doc, src)
    sz = im.size if im is not None else (1024, 1024)
    if size_cache is not None:
        size_cache[src] = sz
    return sz


def _parities(count, left, right, same):
    """The shell each triangle belongs to, and whether it winds like the first triangle of that shell (0) or not (1)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    ones = np.ones(len(left), dtype=np.uint8)
    _, shell = connected_components(csr_matrix((ones, (left, right)), shape=(count, count)), directed=False)
    # One search tree over all shells: an extra node leads to the first triangle of each.
    root, first = count, np.unique(shell, return_index=True)[1]
    rows = np.concatenate([left, np.full(len(first), root)])
    graph = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, np.concatenate([right, first]))), shape=(count + 1,) * 2)
    parent = breadth_first_order(graph, root, directed=False)[1][:count].astype(np.int64)
    # Winding against the parent, looked up by the pair of triangles.
    key = np.minimum(left, right) * count + np.maximum(left, right)
    order = np.argsort(key, kind="stable")
    parity = np.zeros(count + 1, dtype=bool)
    child = np.flatnonzero(parent != root)
    wanted = np.minimum(child, parent[child]) * count + np.maximum(child, parent[child])
    parity[child] = ~same[order[np.searchsorted(key[order], wanted)]]
    # Each round doubles the distance over which the windings are summed.
    parent = np.append(parent, root)
    while (parent != root).any():
        parity ^= parity[parent]
        parent = parent[parent]
    return shell, parity[:count].astype(np.int8)


def _check_face_orientation(points: np.ndarray, faces: np.ndarray, normals: np.ndarray | None) -> tuple[np.ndarray, bool]:
    """Return (is_inward_per_face[F], is_closed_part) for one mesh primitive/node.

    Uses welded half-edge connectivity to detect closed components and dual-graph parity + signed volume
    to find any inward-facing triangles on closed shells. Also flags triangles whose geometric normal
    explicitly opposes their vertex normals on open shells.
    """
    n_faces = len(faces)
    if n_faces == 0:
        return np.zeros(0, dtype=bool), False

    span = float(np.ptp(points, axis=0).max())
    eps = max(span * 1e-5, 1e-6)
    _, weld = np.unique(np.rint(points / eps).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    wfaces = weld[faces]
    n_w = int(weld.max()) + 1

    # Build directed half-edges (u, v, tri)
    e01 = wfaces[:, [0, 1]]
    e12 = wfaces[:, [1, 2]]
    e20 = wfaces[:, [2, 0]]
    he = np.vstack([e01, e12, e20])
    tri_id = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    valid = he[:, 0] != he[:, 1]
    he = he[valid]
    tri_id = tri_id[valid]

    lo = np.minimum(he[:, 0], he[:, 1])
    hi = np.maximum(he[:, 0], he[:, 1])
    # direction = 0 if u < v else 1
    direction = (he[:, 0] > he[:, 1]).astype(np.int8)
    key = lo * n_w + hi
    order = np.argsort(key)
    key_s = key[order]
    _, starts, counts = np.unique(key_s, return_index=True, return_counts=True)

    # Edges between two different triangles, and whether both sides wind the same way.
    # Consistent winding runs along a shared edge in opposite directions.
    pairs = starts[counts == 2]
    ia, ib = order[pairs], order[pairs + 1]
    other = tri_id[ia] != tri_id[ib]
    ia, ib = ia[other], ib[other]
    open_edge = np.zeros(n_faces, dtype=bool)
    open_edge[tri_id[order[np.repeat(counts != 2, counts)]]] = True

    shell, parity = _parities(n_faces, tri_id[ia], tri_id[ib], direction[ia] != direction[ib])

    # Signed volume of each triangle relative to the mesh centroid for stability
    p = points - points.mean(axis=0)
    p0, p1, p2 = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    tri_vol6 = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    tri_area = 0.5 * np.linalg.norm(cross, axis=1)

    closed = (np.bincount(shell) >= 4) & (np.bincount(shell, open_edge) == 0)
    # Flip the parity-1 triangles to match parity 0. A closed shell without volume follows the larger area.
    sign = np.where(parity == 0, 1.0, -1.0)
    volume = np.bincount(shell, sign * tri_vol6)
    outward = np.where(np.abs(volume) > 1e-12, volume <= 0, np.bincount(shell, sign * tri_area) < 0)
    inward = closed[shell] & (parity != outward[shell])
    if normals is not None and not closed.all():
        # Open shell: flag triangles whose winding strongly opposes exported vertex normals
        fn = cross / np.maximum(2 * tri_area[:, None], 1e-12)
        vn = normals[faces].mean(axis=1)
        vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        inward |= ~closed[shell] & (np.einsum("ij,ij->i", fn, vn) < -0.2)
    any_closed = bool(closed.any())

    return inward, any_closed


def _near_angled(centres: np.ndarray, normals: np.ndarray, asked: np.ndarray, radius: float, cosine: float) -> np.ndarray:
    """Of the `asked` triangles, those with another one nearer than `radius` whose normal has a dot product below `cosine`.

    Whole blocks of neighbouring triangles are compared first, by their boxes and by the widest angle between their
    normals. Only blocks that this does not decide are compared triangle by triangle, the nearest ones first.
    """
    from scipy.spatial import cKDTree

    found = np.zeros(len(centres), dtype=bool)
    if not asked.any():
        return found
    # The number of block pairs and the work for one pair both stay in proportion to the triangles.
    size = max(32, int(math.sqrt(len(centres)) / 8))
    tree = cKDTree(centres, leafsize=size)
    nodes, starts = [tree.tree], []
    while nodes:
        node = nodes.pop()
        if node.split_dim == -1:
            starts.extend(range(node.start_idx, node.end_idx, size))
        else:
            nodes += (node.lesser, node.greater)
    starts = np.sort(starts)
    # A block with fewer triangles has its last one several times.
    ends = np.append(starts[1:], len(centres))
    blocks = tree.indices[np.minimum(starts[:, None] + np.arange(size), ends[:, None] - 1)]
    low, high = centres[blocks].min(axis=1), centres[blocks].max(axis=1)
    axis = normals[blocks].mean(axis=1)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    spread = np.arccos(np.clip(np.einsum("bti,bi->bt", normals[blocks], axis).min(axis=1), -1.0, 1.0))
    limit = math.acos(cosine) - 1e-6

    active, pairs = np.flatnonzero(asked[blocks].any(axis=1)), max(1, 2_000_000 // (size * size))
    for start in range(0, len(active), 256):
        rows, todo = active[start:start + 256], {}
        gap = np.maximum(0.0, np.maximum(low[None] - high[rows, None], low[rows, None] - high[None]))
        away = np.einsum("abi,abi->ab", gap, gap)
        angle = np.arccos(np.clip(axis[rows] @ axis.T, -1.0, 1.0)) + spread[rows, None] + spread[None]
        for row, distance, possible in zip(rows, away, (away < radius * radius) & (angle > limit)):
            near = np.flatnonzero(possible)
            if len(near):
                todo[int(row)] = near[np.argsort(distance[near], kind="stable")]
        turn = 0
        while todo:
            rows = np.fromiter(todo, dtype=np.int64, count=len(todo))
            others = np.array([todo[row][turn] for row in rows])
            for at in range(0, len(rows), pairs):
                one, two = blocks[rows[at:at + pairs]], blocks[others[at:at + pairs]]
                delta = centres[one][:, :, None] - centres[two][:, None]
                inside = np.einsum("abci,abci->abc", delta, delta) < radius * radius
                angled = np.einsum("abi,aci->abc", normals[one], normals[two]) < cosine
                found[one[(inside & angled).any(axis=2)]] = True
            turn += 1
            left = (asked[blocks[rows]] & ~found[blocks[rows]]).any(axis=1)
            todo = {int(row): todo[int(row)] for row in rows[left] if len(todo[int(row)]) > turn}
    return found & asked


def _triangle_uv_metrics(
    points: np.ndarray,
    faces: np.ndarray,
    areas: np.ndarray,
    uv: np.ndarray,
    tex_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-face (angle_ratio[F], tpm[F], valid_mask[F]) in closed form without per-face SVD.

    For Jacobian J from 2D orthonormal tangent plane to UV pixel space:
      ||J||_F^2 = s1^2 + s2^2, |det J| = s1 * s2
      => s1/s2 + s2/s1 = ||J||_F^2 / |det J| = K >= 2
      => angle_ratio = s1/s2 = 0.5 * (K + sqrt(max(0, K^2 - 4))) >= 1.0
    """
    n_faces = len(faces)
    angle_ratio = np.ones(n_faces, dtype=np.float64)
    tpm = np.zeros(n_faces, dtype=np.float64)
    valid = np.zeros(n_faces, dtype=bool)
    if n_faces == 0:
        return angle_ratio, tpm, valid

    w_px, h_px = float(tex_size[0]), float(tex_size[1])
    px = np.column_stack([uv[:, 0] * w_px, uv[:, 1] * h_px])

    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    p, q, r = px[faces[:, 0]], px[faces[:, 1]], px[faces[:, 2]]
    du, dv = (q - p)[:, 0], (q - p)[:, 1]
    eu, ev = (r - p)[:, 0], (r - p)[:, 1]
    uv_area2 = np.abs(du * ev - dv * eu)  # 2 * UV area in px^2

    ok = (areas > 1e-12) & (uv_area2 > 1e-10)
    if not ok.any():
        return angle_ratio, tpm, valid

    valid[ok] = True
    # Texels per metre = sqrt(uv_area_px2 / area_m2) = sqrt((0.5 * uv_area2) / areas)
    tpm[ok] = np.sqrt((0.5 * uv_area2[ok]) / areas[ok])

    # Frobenius norm squared of world-to-UV inverse Jacobian:
    # From delivery_audit._stretched_area identity: ||J_inv||_F^2 / |det J_inv| = ||J||_F^2 / |det J| = r + 1/r
    e1 = b[ok] - a[ok]
    e2 = c[ok] - a[ok]
    sq = (
        np.sum((e1 * ev[ok, None] - e2 * dv[ok, None]) ** 2, axis=1)
        + np.sum((e1 * eu[ok, None] - e2 * du[ok, None]) ** 2, axis=1)
    )
    denom = np.maximum(uv_area2[ok] * 2.0 * areas[ok], 1e-18)
    k = np.maximum(2.0, sq / denom)
    angle_ratio[ok] = 0.5 * (k + np.sqrt(np.maximum(0.0, k * k - 4.0)))
    return angle_ratio, tpm, valid


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, pct: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    total = float(cdf[-1])
    if total <= 0.0:
        return float(np.percentile(v, pct))
    target = (pct / 100.0) * total
    idx = int(np.searchsorted(cdf, target, side="left"))
    return float(v[min(idx, len(v) - 1)])


class _UVGroups:
    """Share matching triangle footprints across copies without hiding overlaps within one copy."""

    def __init__(self):
        self.offsets = {}
        self.next_id = 0

    def ids(self, primitive, explicit, triangles):
        prototype = (primitive.get("extras") or {}).get("studioUVPrototype")
        if isinstance(prototype, str) and prototype:
            # Mirroring reverses the vertex winding. Require the exact same
            # UV coordinates and face order, even after mesh repair or LOD.
            order = np.lexsort((triangles[:, :, 1], triangles[:, :, 0]), axis=1)
            canonical = np.take_along_axis(triangles, order[:, :, None], axis=1)
            key = (prototype, canonical.tobytes())
            if key not in self.offsets:
                self.offsets[key] = self.next_id
                self.next_id += len(triangles)
            return np.arange(len(triangles), dtype=np.int32) + self.offsets[key]
        if not explicit:
            return np.full(len(triangles), -1, dtype=np.int32)
        key = str(explicit)
        if key not in self.offsets:
            self.offsets[key] = self.next_id
            self.next_id += 1
        return np.full(len(triangles), self.offsets[key], dtype=np.int32)


def _rasterize_uv_triangles(
    uv_tris: np.ndarray,
    size: int,
    *,
    values: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    flat_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Rasterize UV triangles (T, 3, 2) onto (size, size) grids with strict interior pixel-center test.

    Returns:
      - coverage: bool (H, W)
      - overlap_accidental: bool (H, W)  (>=2 triangles not in the same shared group)
      - overlap_shared: bool (H, W)      (>=2 triangles in the same shared group)
      - scalar_map: float32 (H, W) if `values` is provided
      - flat_interior: bool (H, W) if `flat_mask` is provided
    """
    w=int(size)
    px=np.asarray(np.asarray(uv_tris)*w,dtype=np.float64)
    if not np.isfinite(px).all():
        raise ValueError("non-finite UV triangle")
    n=len(px)
    # These indices are into the input, never a pixel count. Keep the
    # first and last hits in original triangle order across chunk boundaries.
    first=np.full(w*w,n,np.int32)
    last=np.full(w*w,-1,np.int32) if values is not None else None
    accidental=np.zeros(w*w,bool)
    shared=np.zeros(w*w,bool)
    flat=np.zeros(w*w,bool) if flat_mask is not None else None
    groups=np.asarray(group_ids,np.int64) if group_ids is not None else None
    if n>16 and last is None and flat is None and (groups is None or np.all(groups==groups[0])):
        # Repeated instances of a single material need at most two hits.
        raw=np.ascontiguousarray(px).reshape(-1,6).view('V48').reshape(-1)
        order=np.argsort(raw,kind="stable")
        matches=raw[order[2:]]==raw[order[:-2]]
        keep=np.ones(n,bool)
        keep[order[2:][matches]]=False
        px=px[keep]
        if groups is not None:
            groups=groups[keep]
    if len(px):
        _raster_hits(px,w,first,last,accidental,shared,groups,flat,flat_mask)
    res={"coverage":(first<n).reshape(w,w),"overlap_accidental":accidental.reshape(w,w),
         "overlap_shared":shared.reshape(w,w)}
    if last is not None:
        scalar=np.zeros(w*w,np.float32)
        valid=last>=0
        scalar[valid]=np.asarray(values)[last[valid]]
        res["scalar_map"]=scalar.reshape(w,w)
    if flat is not None:
        res["flat_interior"]=flat.reshape(w,w)
    return res


# Pixels in a face's box from which it gets its own grid, and the pixels of one band of that grid.
_WIDE_PIXELS=2048
_WIDE_BAND=32768


def _raster_hits(px,w,first,last,accidental,shared,groups,flat,flat_mask):
    """Vectorized strict barycentric test. Bound scratch even on a full-page face."""
    a,b,c=px.transpose(1,0,2)
    ax,ay=(b[:,1]-c[:,1]),(c[:,0]-b[:,0])
    bx,by=(c[:,1]-a[:,1]),(a[:,0]-c[:,0])
    det=ax*(a[:,0]-c[:,0])+ay*(a[:,1]-c[:,1])
    # Pixel centres, +Y down. No rasterizer edge convention: both sides
    # of a shared UV border must pass precisely the same strict test.
    lower=np.clip(np.ceil(px.min(1)-.5),0,w).astype(np.int64)
    upper=np.clip(np.floor(px.max(1)-.5)+1,0,w).astype(np.int64)
    width,height=np.maximum(upper-lower,0).T
    sizes=np.where(abs(det)<1.e-9,0,width*height)
    if flat is not None:
        flat_mask=np.asarray(flat_mask,bool)
    # A face with a large box is tested on its own pixel grid: same arithmetic, without an index per pixel.
    # Faces keep their order, because a pixel's first hit has to be known before the later ones are judged.
    face=0
    for wide in np.append(np.flatnonzero(sizes>=_WIDE_PIXELS),len(sizes)):
        if wide>face:
            _raster_packed(slice(face,wide),sizes,lower,width,c,(ax,ay,bx,by,det),
                           w,first,last,accidental,shared,groups,flat,flat_mask)
        if wide<len(sizes):
            _raster_wide(wide,lower[wide],upper[wide],c[wide],(ax[wide],ay[wide],bx[wide],by[wide],det[wide]),
                         w,first,last,accidental,shared,groups,flat,flat_mask)
        face=wide+1


def _raster_wide(face,lower,upper,corner,edges,w,first,last,accidental,shared,groups,flat,flat_mask):
    """One face with a large box, in bands of rows small enough to stay in the processor cache."""
    ax,ay,bx,by,det=edges
    u=np.arange(lower[0],upper[0])+.5-corner[0]
    rows=max(1,_WIDE_BAND//len(u))
    px,qx=ax*u,bx*u
    for top in range(lower[1],upper[1],rows):
        v=(np.arange(top,min(top+rows,upper[1]))+.5-corner[1])[:,None]
        p=(px+ay*v)/det
        q=(qx+by*v)/det
        inside=(p>1.e-4)&(q>1.e-4)&(1.-p-q>1.e-4)
        area=(slice(top,top+len(v)),slice(lower[0],upper[0]))
        def page(cells):
            return cells.reshape(w,w)[area]
        seen=page(first)
        extra=inside&(seen<face)
        np.copyto(seen,face,where=inside&~extra)
        if groups is None or groups[face]<0:
            page(accidental)[extra]=True
        else:
            same=groups[seen[extra]]==groups[face]
            page(shared)[extra]|=same
            page(accidental)[extra]|=~same
        if last is not None:
            np.copyto(page(last),face,where=inside)
        if flat is not None and flat_mask[face]:
            page(flat)[inside]=True


def _raster_packed(faces,sizes,lower,width,c,edges,w,first,last,accidental,shared,groups,flat,flat_mask):
    """A run of small faces, packed into shared arrays of bounded size."""
    ax,ay,bx,by,det=edges
    base=faces.start
    sizes=sizes[faces]
    end=sizes.cumsum()
    total=int(end[-1]) if len(end) else 0
    for start in range(0,total,196608):
        stop=min(start+196608,total)
        offset=np.arange(start,stop)
        lo,hi=np.searchsorted(end,[start,stop-1],side="right")
        counts=sizes[lo:hi+1].copy()
        counts[0]-=start-(end[lo]-sizes[lo])
        counts[-1]-=end[hi]-stop
        tri=np.repeat(np.arange(lo,hi+1),counts)
        local=offset-(end[tri]-sizes[tri])
        tri+=base
        gx=lower[tri,0]+local%width[tri]
        gy=lower[tri,1]+local//width[tri]
        u=gx+.5-c[tri,0]
        v=gy+.5-c[tri,1]
        p=(ax[tri]*u+ay[tri]*v)/det[tri]
        q=(bx[tri]*u+by[tri]*v)/det[tri]
        inside=(p>1.e-4)&(q>1.e-4)&(1.-p-q>1.e-4)
        if not inside.any():
            continue
        ids=(gy[inside]*w+gx[inside]).astype(np.intp)
        hit=tri[inside].astype(np.int32)
        np.minimum.at(first,ids,hit)
        extra=first[ids]!=hit
        if groups is None:
            accidental[ids[extra]]=True
        else:
            gid=groups[hit]
            same=(gid>=0)&(gid==groups[first[ids]])
            shared[ids[extra&same]]=True
            accidental[ids[extra&~same]]=True
        if last is not None:
            np.maximum.at(last,ids,hit)
        if flat is not None:
            flat[ids[flat_mask[hit]]]=True


def _erode_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable binary erosion by Chebyshev square radius."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[1:-1, 1:-1]
            & p[:-2, 1:-1] & p[2:, 1:-1]
            & p[1:-1, :-2] & p[1:-1, 2:]
            & p[:-2, :-2] & p[:-2, 2:]
            & p[2:, :-2] & p[2:, 2:]
        )
        if not out.any():
            break
    return out


def _draw_footer_bar(img: Image.Image, text: str, legend: list[tuple[tuple[int, int, int], str]]) -> Image.Image:
    """Attach a crisp dark legend footer to a diagnostic image (total height stays <= 1024)."""
    w, h = img.size
    bar_h = 40
    body = img.resize((w, h - bar_h), Image.Resampling.BILINEAR) if h > bar_h else img
    canvas = Image.new("RGB", (w, h), (18, 20, 24))
    canvas.paste(body, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, h - bar_h, w, h], fill=(18, 20, 24))
    draw.line([(0, h - bar_h), (w, h - bar_h)], fill=(60, 64, 72), width=1)
    draw.text((12, h - bar_h + 12), text, fill=(235, 238, 245))
    x = w - 12
    for color, label in reversed(legend):
        tw = len(label) * 6 + 24
        x -= tw
        if x < w // 2:
            break
        draw.rectangle([x, h - bar_h + 13, x + 12, h - bar_h + 25], fill=color, outline=(220, 220, 220))
        draw.text((x + 16, h - bar_h + 12), label, fill=(210, 215, 224))
    return canvas


def _render_face_orientation_sheet(
    all_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
    inward_pct: float,
    passed: bool,
) -> None:
    """Render a 2x2 orthographic/3/4 z-buffered face-orientation diagnostic (blue=outward, red=inward)."""
    cell = (DIAG_SIZE - 40) // 2  # 492
    pts_all = np.vstack([p for p, _, _ in all_parts])
    lo, hi = pts_all.min(axis=0), pts_all.max(axis=0)
    ctr = 0.5 * (lo + hi)
    span = float(max(np.linalg.norm(hi - lo), 1e-5))

    # Camera views in glTF Y-up space: (label, right, up, forward_into_screen)
    def _basis(fwd):
        f = np.asarray(fwd, dtype=np.float64)
        f /= np.linalg.norm(f)
        up_ref = np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.95 else np.array([0.0, 0.0, -1.0])
        r = np.cross(up_ref, f)
        r /= np.linalg.norm(r)
        u = np.cross(f, r)
        return r, u, f

    views = [
        ("Front", _basis([0.0, 0.0, -1.0])),
        ("Back", _basis([0.0, 0.0, 1.0])),
        ("3/4 Front", _basis([-0.55, -0.35, -0.76])),
        ("3/4 Back", _basis([0.55, -0.35, 0.76])),
    ]
    grid = Image.new("RGB", (DIAG_SIZE, DIAG_SIZE - 40), (24, 26, 30))

    for vi, (vlabel, (rx, ry, rz)) in enumerate(views):
        zbuf = np.full((cell, cell), np.inf, dtype=np.float32)
        col = np.full((cell, cell, 3), (26, 28, 34), dtype=np.uint8)
        scale = 0.85 * cell / span
        cx = cy = 0.5 * cell
        light = np.array([0.35, 0.55, 0.75], dtype=np.float64)
        light /= np.linalg.norm(light)

        for pts, faces, is_inward in all_parts:
            rel = pts - ctr
            sx = (rel @ rx) * scale + cx
            sy = cy - (rel @ ry) * scale
            sz = rel @ rz  # smaller = closer to camera? Wait: forward_into_screen means larger sz is farther
            p0, p1, p2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            fn_l = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = fn / np.maximum(fn_l, 1e-12)
            # Shading intensity in camera frame
            fn_cam = np.column_stack([fn @ rx, fn @ ry, -(fn @ rz)])
            shade = np.clip(0.35 + 0.65 * np.abs(fn_cam @ light), 0.3, 1.0)

            for ti in range(len(faces)):
                f = faces[ti]
                xs_t = sx[f]
                ys_t = sy[f]
                zs_t = sz[f]
                x0 = max(0, int(math.floor(xs_t.min())))
                x1 = min(cell - 1, int(math.ceil(xs_t.max())))
                y0 = max(0, int(math.floor(ys_t.min())))
                y1 = min(cell - 1, int(math.ceil(ys_t.max())))
                if x1 < x0 or y1 < y0:
                    continue
                det = (ys_t[1] - ys_t[2]) * (xs_t[0] - xs_t[2]) + (xs_t[2] - xs_t[1]) * (ys_t[0] - ys_t[2])
                if abs(det) < 1e-6:
                    continue
                gx, gy = np.meshgrid(
                    np.arange(x0, x1 + 1, dtype=np.float64) + 0.5,
                    np.arange(y0, y1 + 1, dtype=np.float64) + 0.5,
                )
                w0 = ((ys_t[1] - ys_t[2]) * (gx - xs_t[2]) + (xs_t[2] - xs_t[1]) * (gy - ys_t[2])) / det
                w1 = ((ys_t[2] - ys_t[0]) * (gx - xs_t[2]) + (xs_t[0] - xs_t[2]) * (gy - ys_t[2])) / det
                w2 = 1.0 - w0 - w1
                ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not ins.any():
                    continue
                yy, xx = np.nonzero(ins)
                ry_i = y0 + yy
                rx_i = x0 + xx
                z_val = (w0[ins] * zs_t[0] + w1[ins] * zs_t[1] + w2[ins] * zs_t[2]).astype(np.float32)
                closer = z_val < zbuf[ry_i, rx_i]
                if not closer.any():
                    continue
                ry_c = ry_i[closer]
                rx_c = rx_i[closer]
                zbuf[ry_c, rx_c] = z_val[closer]
                base = np.array([235.0, 52.0, 52.0]) if is_inward[ti] else np.array([56.0, 134.0, 238.0])
                rgb = np.clip(np.rint(base * shade[ti]), 0, 255).astype(np.uint8)
                col[ry_c, rx_c] = rgb

        tile = Image.fromarray(col, mode="RGB")
        tdraw = ImageDraw.Draw(tile)
        tdraw.text((10, 8), vlabel, fill=(220, 225, 235))
        gx_off = (vi % 2) * (DIAG_SIZE // 2) + ((DIAG_SIZE // 2 - cell) // 2)
        gy_off = (vi // 2) * cell
        grid.paste(tile, (gx_off, gy_off))

    status = "PASS" if passed else "FAIL"
    out = _draw_footer_bar(
        grid.resize((DIAG_SIZE, DIAG_SIZE), Image.Resampling.BILINEAR),
        f"Face Orientation [{status}] | inward: {inward_pct:.2f}%",
        [((56, 134, 238), "Outward"), ((235, 52, 52), "Inward/Flipped")],
    )
    out.save(out_path, format="PNG", optimize=True)


def run_color_audits(
    doc,
    prim_records: list[dict[str, Any]],
    hard_edges_inside_uv: int,
    *,
    diagnostics_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, str] | None]:
    """Compute the 6 color-readable audit checks and optionally write 5 diagnostic PNG images.

    `prim_records` is a list of dicts collected during `_audit`:
      {
        "points": (V, 3), "faces": (F, 3), "areas": (F,), "normals": (V, 3) | None,
        "uv": (V, 2) | None, "normal_binding": (image_index, normal_uv) | None,
        "prim": dict, "node_extras": dict, "mesh_extras": dict,
      }
    """
    diag_dir = Path(diagnostics_dir) if diagnostics_dir is not None else None
    if diag_dir is not None:
        diag_dir.mkdir(parents=True, exist_ok=True)

    # 1. Face orientation across all parts
    total_faces = 0
    inward_total = 0
    closed_inward = 0
    closed_parts = 0
    orient_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # 2 & 3. UV stretch & texel density across all UV-mapped faces
    all_angle_ratios: list[np.ndarray] = []
    all_tpms: list[np.ndarray] = []
    all_areas_uv: list[np.ndarray] = []
    all_uv_tris: list[np.ndarray] = []
    all_group_ids: list[np.ndarray] = []
    all_set_ids: list[np.ndarray] = []
    all_flat_mask: list[np.ndarray] = []
    all_edge_uv_segments: list[np.ndarray] = []

    from .tile_uv import TileSets, raster_tile

    uv_groups = _UVGroups()
    tile_sets = TileSets(doc)
    img_size_cache: dict[int, tuple[int, int]] = {}
    set_normal_idx: dict[int, int] = {}
    atlas_normals: dict[int, list] = {}
    primary_normal_img_idx: int | None = None
    primary_tex_size = (1024, 1024)
    if prim_records:
        all_min = np.min([r["points"].min(axis=0) for r in prim_records if len(r["points"])], axis=0)
        all_max = np.max([r["points"].max(axis=0) for r in prim_records if len(r["points"])], axis=0)
        scene_longest = float(np.max(all_max - all_min))
    else:
        scene_longest = 1.0

    for rec in prim_records:
        pts = rec["points"]
        faces = rec["faces"]
        areas = rec["areas"]
        normals = rec["normals"]
        uv = rec["uv"]
        prim = rec["prim"]

        is_inward, is_closed = _check_face_orientation(pts, faces, normals)
        n_f = len(faces)
        total_faces += n_f
        n_inw = int(is_inward.sum())
        inward_total += n_inw
        if is_closed:
            closed_parts += 1
            closed_inward += n_inw
        orient_parts.append((pts, faces, is_inward))

        if uv is None or n_f == 0:
            continue

        tex_sz = _extract_base_image_size(doc, prim, img_size_cache)
        set_img_idx = _extract_base_image_idx(doc, prim)
        tile_sets.add(set_img_idx, prim, uv, faces)
        # The material audit records bad optional bindings. Do not reopen
        # a missing channel or substitute the base UVs for a broken map.
        normal_binding = rec.get("normal_binding")
        if normal_binding is not None:
            n_idx_p, normal_uv = normal_binding
            same_layout = np.array_equal(normal_uv, uv)
            if same_layout:
                set_normal_idx.setdefault(set_img_idx, n_idx_p)
            if primary_normal_img_idx is None:
                primary_normal_img_idx = n_idx_p
        if tex_sz[0] > primary_tex_size[0]:
            primary_tex_size = tex_sz

        ang_r, tpm_f, valid_f = _triangle_uv_metrics(pts, faces, areas, uv, tex_sz)
        if valid_f.any():
            all_angle_ratios.append(ang_r[valid_f])
            all_tpms.append(tpm_f[valid_f])
            all_areas_uv.append(areas[valid_f])
            uv_t = uv[faces[valid_f]]
            all_uv_tris.append(uv_t)
            all_set_ids.append(np.full(len(uv_t), set_img_idx, dtype=np.int32))

            # Shared UV group identifier (set by Item 3 via extras.sharedUVGroup on node or mesh)
            extras = {**(rec.get("mesh_extras") or {}), **(rec.get("node_extras") or {})}
            all_group_ids.append(uv_groups.ids(rec["prim"], extras.get("sharedUVGroup"), uv_t))

            # Flat, bevel-free face mask for normal map sanity:
            # 1) Low vertex-normal spread (< 2 deg) -> planar triangle
            # 2) Not a narrow strip / thin wall / welded fillet within 3*bevel_radius of a non-coplanar face of the same mesh
            if normals is not None:
                vf_n = normals[faces[valid_f]]
                vf_n = vf_n / np.maximum(np.linalg.norm(vf_n, axis=2, keepdims=True), 1e-12)
                d01 = np.einsum("ij,ij->i", vf_n[:, 0], vf_n[:, 1])
                d12 = np.einsum("ij,ij->i", vf_n[:, 1], vf_n[:, 2])
                d20 = np.einsum("ij,ij->i", vf_n[:, 2], vf_n[:, 0])
                cos2 = math.cos(math.radians(2.0))
                flat_f = (d01 > cos2) & (d12 > cos2) & (d20 > cos2)
            else:
                flat_f = np.ones(len(uv_t), dtype=bool)
            if flat_f.any():
                # Exclude flat triangles whose centroid is within 3.5 * bevel_radius of a non-coplanar face in the same mesh
                v_faces = faces[valid_f]
                tri_pts = pts[v_faces]
                ctrs = tri_pts.mean(axis=1)
                fn = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
                fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                mesh_span = float(np.ptp(pts, axis=0).max())
                bevel_r = float(np.clip(0.004 * max(mesh_span, scene_longest), 0.0012, 0.012))
                flat_f &= ~_near_angled(ctrs, fn, flat_f, 3.5 * bevel_r, 0.96)
            all_flat_mask.append(flat_f)
            if normal_binding is not None and not same_layout:
                atlas_normals.setdefault(n_idx_p, []).append((normal_uv[faces[valid_f]], flat_f))

            # Collect UV island border edges for uv_layout.png visualization
            if diag_dir is not None:
                # Edges that appear only once in quantized UV space are island border edges!
                quv = np.rint(uv[faces[valid_f]] * 10000.0).astype(np.int64)
                e0 = np.stack([quv[:, 0], quv[:, 1]], axis=1)
                e1 = np.stack([quv[:, 1], quv[:, 2]], axis=1)
                e2 = np.stack([quv[:, 2], quv[:, 0]], axis=1)
                edges_q = np.vstack([e0, e1, e2])
                edges_f = np.vstack([
                    np.stack([uv_t[:, 0], uv_t[:, 1]], axis=1),
                    np.stack([uv_t[:, 1], uv_t[:, 2]], axis=1),
                    np.stack([uv_t[:, 2], uv_t[:, 0]], axis=1),
                ])
                # Canonical order of endpoints per edge
                swap = (edges_q[:, 0, 0] > edges_q[:, 1, 0]) | (
                    (edges_q[:, 0, 0] == edges_q[:, 1, 0]) & (edges_q[:, 0, 1] > edges_q[:, 1, 1])
                )
                canon = np.where(swap[:, None, None], edges_q[:, ::-1, :], edges_q).reshape(-1, 4)
                _, idx_u, cnt_u = np.unique(canon, axis=0, return_index=True, return_counts=True)
                all_edge_uv_segments.append(edges_f[idx_u[cnt_u == 1]])

    # --- Summarize Check 1: Face orientation ---
    inward_pct = round(100.0 * inward_total / max(1, total_faces), 4)
    face_passed = closed_inward == 0
    face_check = {
        "passed": face_passed,
        "inwardTrianglePct": inward_pct,
        "inwardTriangles": inward_total,
        "closedInwardTriangles": closed_inward,
        "closedParts": closed_parts,
    }

    # --- Summarize Check 2 & 3: UV stretch & Texel density ---
    if all_angle_ratios:
        ang_all = np.concatenate(all_angle_ratios)
        tpm_all = np.concatenate(all_tpms)
        area_all = np.concatenate(all_areas_uv)
        uv_tris_all = np.concatenate(all_uv_tris, axis=0)
        grp_all = np.concatenate(all_group_ids)
        set_all = np.concatenate(all_set_ids)
        flat_all = np.concatenate(all_flat_mask)

        p10_tpm = _weighted_percentile(tpm_all, area_all, 10.0)
        p50_tpm = _weighted_percentile(tpm_all, area_all, 50.0)
        p90_tpm = _weighted_percentile(tpm_all, area_all, 90.0)
        mean_tpm = float(np.sum(tpm_all * area_all) / max(float(area_all.sum()), 1e-12))
        density_ratio = float(p90_tpm / max(p10_tpm, 1e-6))

        area_ratios = np.maximum(tpm_all / max(p50_tpm, 1e-6), max(p50_tpm, 1e-6) / np.maximum(tpm_all, 1e-6))
        p95_ang = _weighted_percentile(ang_all, area_all, 95.0)
        p95_area = _weighted_percentile(area_ratios, area_all, 95.0)
        above_lim_pct = float(100.0 * area_all[ang_all > UV_ANGLE_RATIO_LIMIT].sum() / max(float(area_all.sum()), 1e-12))

        uv_stretch_passed = (
            (p95_ang <= UV_ANGLE_P95_FAIL)
            and (above_lim_pct <= UV_ANGLE_AREA_PCT_FAIL)
            and (p95_area <= UV_AREA_P95_FAIL)
        )
        texel_density_passed = (p10_tpm > 0.0) and (density_ratio <= TEXEL_DENSITY_RATIO_FAIL)
    else:
        ang_all = tpm_all = area_all = np.zeros(0)
        uv_tris_all = np.zeros((0, 3, 2))
        grp_all = np.zeros(0, dtype=np.int32)
        set_all = np.zeros(0, dtype=np.int32)
        flat_all = np.zeros(0, dtype=bool)
        p10_tpm = p50_tpm = p90_tpm = mean_tpm = density_ratio = 0.0
        p95_ang = p95_area = above_lim_pct = 0.0
        uv_stretch_passed = True
        texel_density_passed = False

    uv_stretch_check = {
        "passed": uv_stretch_passed,
        "p95AngleRatio": round(p95_ang, 3),
        "p95AreaRatio": round(p95_area, 3),
        "angleRatioLimit": UV_ANGLE_RATIO_LIMIT,
        "aboveAngleLimitAreaPct": round(above_lim_pct, 2),
    }
    texel_density_check = {
        "passed": texel_density_passed,
        "p10": round(p10_tpm, 1),
        "p50": round(p50_tpm, 1),
        "p90": round(p90_tpm, 1),
        "mean": round(mean_tpm, 1),
        "p90ToP10Ratio": round(density_ratio, 2),
    }

    # --- Summarize Check 4: UV overlaps (evaluated per texture set so multi-set atlases never falsely collide) ---
    per_set_rasters: dict[int, dict[str, np.ndarray]] = {}
    if len(uv_tris_all):
        uniq_sets = [int(s) for s in np.unique(set_all)]
        cov_px = acc_px = shr_px = 0
        for sid in uniq_sets:
            sm = set_all == sid
            if sid in tile_sets:
                r_s = raster_tile(uv_tris_all[sm], DIAG_SIZE,
                                  values=ang_all[sm] if diag_dir is not None and sid==uniq_sets[0] else None,
                                  flat_mask=flat_all[sm] if sid in set_normal_idx else None)
            else:
                r_s = _rasterize_uv_triangles(
                    uv_tris_all[sm], DIAG_SIZE, values=ang_all[sm], group_ids=grp_all[sm], flat_mask=flat_all[sm]
                )
            per_set_rasters[sid] = r_s
            cov_px += int(r_s["coverage"].sum())
            acc_px += int(r_s["overlap_accidental"].sum())
            shr_px += int(r_s["overlap_shared"].sum())
        r_stretch = per_set_rasters[uniq_sets[0]]
        cov = r_stretch["coverage"]
        acc_pct = round(100.0 * acc_px / max(1, cov_px), 3)
        shr_pct = round(100.0 * shr_px / max(1, cov_px), 3)
    else:
        r_stretch = None
        cov = np.zeros((DIAG_SIZE, DIAG_SIZE), dtype=bool)
        acc_pct = 0.0
        shr_pct = 0.0

    overlaps_passed = acc_pct <= UV_OVERLAP_PCT_FAIL
    overlaps_check = {
        "passed": overlaps_passed,
        "overlapAreaPct": acc_pct,
        "sharedIslandAreaPct": shr_pct,
        "limitPct": UV_OVERLAP_PCT_FAIL,
    }

    # --- Summarize Check 5: Hard edges inside UV islands ---
    hard_edges_check = {
        "passed": int(hard_edges_inside_uv) == 0,
        "count": int(hard_edges_inside_uv),
    }

    # --- Summarize Check 6: Normal map sanity (evaluated per texture set against each set's own normalTexture) ---
    nrm_im = _decode_raw_image(doc, primary_normal_img_idx) if primary_normal_img_idx is not None else None
    n_int_tot = n_unb_tot = n_lowb_tot = n_flat_tot = n_fdev_tot = 0
    has_any_nrm = False
    def normal_rasters():
        for sid,raster in per_set_rasters.items():
            if sid in set_normal_idx:
                yield set_normal_idx[sid],raster
        for image,items in atlas_normals.items():
            coords,flat=zip(*items)
            uv=np.concatenate(coords)
            mask=np.concatenate(flat)
            # All copies sample this same normal texture. For this check
            # only coverage and the union of flat regions are relevant.
            if len(uv)>256:
                key=np.ascontiguousarray(uv).reshape(-1,6).view(f"V{6*uv.itemsize}").ravel()
                _,idx,back=np.unique(key,return_index=True,return_inverse=True)
                merged=np.zeros(len(idx),bool)
                np.logical_or.at(merged,back.ravel(),mask)
                uv,mask=uv[idx],merged
            yield image,_rasterize_uv_triangles(uv,DIAG_SIZE,flat_mask=mask)

    for n_idx_s, r_s in normal_rasters():
        im_s = nrm_im if n_idx_s == primary_normal_img_idx else _decode_raw_image(doc, n_idx_s)
        if im_s is None or not r_s["coverage"].any():
            continue
        has_any_nrm = True
        nrm_1024 = im_s.resize((DIAG_SIZE, DIAG_SIZE), Image.Resampling.BILINEAR)
        nrm_arr = np.asarray(nrm_1024, dtype=np.float32)
        interior = _erode_binary(r_s["coverage"], 2)
        if not interior.any():
            interior = r_s["coverage"]
        n_int_tot += int(interior.sum())
        n_unb_tot += int((interior & (nrm_arr[:, :, 0] < 4.0) & (nrm_arr[:, :, 1] < 4.0) & (nrm_arr[:, :, 2] < 4.0)).sum())
        n_lowb_tot += int((interior & (nrm_arr[:, :, 2] < 128.0)).sum())
        flat_int = _erode_binary(r_s["flat_interior"], 8)
        nf = int(flat_int.sum())
        if nf > 0:
            vec = (nrm_arr[flat_int] / 255.0) * 2.0 - 1.0
            vlen = np.linalg.norm(vec, axis=1)
            nz = np.clip(vec[:, 2] / np.maximum(vlen, 1e-6), -1.0, 1.0)
            dev_deg = np.degrees(np.arccos(nz))
            n_flat_tot += nf
            n_fdev_tot += int((dev_deg > NORMAL_FLAT_DEV_DEG).sum())

    if has_any_nrm and n_int_tot > 0:
        unbaked_pct = round(100.0 * n_unb_tot / max(1, n_int_tot), 3)
        low_blue_pct = round(100.0 * n_lowb_tot / max(1, n_int_tot), 3)
        flat_dev_pct = round(100.0 * n_fdev_tot / max(1, n_flat_tot), 3) if n_flat_tot > 0 else 0.0
        normal_passed = (
            low_blue_pct <= NORMAL_LOW_BLUE_PCT_FAIL
            and unbaked_pct <= NORMAL_UNBAKED_PCT_FAIL
            and flat_dev_pct <= NORMAL_FLAT_DEV_PCT_FAIL
        )
        normal_check = {
            "passed": normal_passed,
            "hasNormalMap": True,
            "flatDeviationPct": flat_dev_pct,
            "flatDeviationDegThreshold": NORMAL_FLAT_DEV_DEG,
            "lowBluePct": low_blue_pct,
            "unbakedPct": unbaked_pct,
        }
    else:
        normal_check = {
            "passed": True,
            "hasNormalMap": False,
            "flatDeviationPct": 0.0,
            "flatDeviationDegThreshold": NORMAL_FLAT_DEV_DEG,
            "lowBluePct": 0.0,
            "unbakedPct": 0.0,
        }

    color_checks = {
        "passed": bool(
            face_check["passed"]
            and uv_stretch_check["passed"]
            and texel_density_check["passed"]
            and overlaps_check["passed"]
            and hard_edges_check["passed"]
            and normal_check["passed"]
        ),
        "faceOrientation": face_check,
        "uvStretch": uv_stretch_check,
        "texelDensity": texel_density_check,
        "uvOverlaps": overlaps_check,
        "hardEdgesInsideIslands": hard_edges_check,
        "normalMapSanity": normal_check,
    }

    # --- Optional Diagnostic Images (1024x1024 PNGs) ---
    diag_paths: dict[str, str] | None = None
    if diag_dir is not None:
        diag_paths = {}

        # 1. face_orientation.png
        fo_path = diag_dir / "face_orientation.png"
        if orient_parts:
            _render_face_orientation_sheet(orient_parts, fo_path, inward_pct, face_passed)
        else:
            Image.new("RGB", (DIAG_SIZE, DIAG_SIZE), (24, 26, 30)).save(fo_path, format="PNG")
        diag_paths["face_orientation"] = str(fo_path)

        # 2. uv_stretch.png
        us_path = diag_dir / "uv_stretch.png"
        canvas = np.full((DIAG_SIZE, DIAG_SIZE, 3), (20, 22, 26), dtype=np.uint8)
        if r_stretch is not None and cov.any():
            # Map angle_ratio 1.0 -> 0 (blue), 4.0 -> 1 (red)
            t = np.clip((r_stretch["scalar_map"] - 1.0) / 3.0, 0.0, 1.0)
            idx = np.clip(np.rint(t * 255.0), 0, 255).astype(np.int32)
            canvas[cov] = _HEAT_LUT[idx[cov]]
        us_img = _draw_footer_bar(
            Image.fromarray(canvas, mode="RGB"),
            f"UV Stretch [{'PASS' if uv_stretch_passed else 'FAIL'}] | p95={p95_ang:.2f}x >{UV_ANGLE_RATIO_LIMIT}x={above_lim_pct:.1f}%",
            [((36, 92, 230), "1.0x"), ((68, 204, 96), "2.5x"), ((232, 48, 48), ">=4.0x")],
        )
        us_img.save(us_path, format="PNG", optimize=True)
        diag_paths["uv_stretch"] = str(us_path)

        # 3. texel_density.png
        td_path = diag_dir / "texel_density.png"
        canvas_td = np.full((DIAG_SIZE, DIAG_SIZE, 3), (20, 22, 26), dtype=np.uint8)
        if len(uv_tris_all) and p50_tpm > 0:
            r_td = _rasterize_uv_triangles(uv_tris_all, DIAG_SIZE, values=tpm_all)
            cov_td = r_td["coverage"]
            # Map log2(tpm / p50) from [-2.0 (0.25x), +1.0 (2.0x)] -> [0 (blue), 1 (red)]
            ratio_log = np.log2(np.maximum(r_td["scalar_map"], 1e-3) / max(p50_tpm, 1e-3))
            t = np.clip((ratio_log + 2.0) / 3.0, 0.0, 1.0)
            idx = np.clip(np.rint(t * 255.0), 0, 255).astype(np.int32)
            canvas_td[cov_td] = _HEAT_LUT[idx[cov_td]]
        td_img = _draw_footer_bar(
            Image.fromarray(canvas_td, mode="RGB"),
            f"Texel Density [{'PASS' if texel_density_passed else 'FAIL'}] | p10={p10_tpm:.0f} p50={p50_tpm:.0f} p90={p90_tpm:.0f} ratio={density_ratio:.2f}",
            [((36, 92, 230), "0.25x"), ((68, 204, 96), "1.0x"), ((232, 48, 48), ">=2.0x")],
        )
        td_img.save(td_path, format="PNG", optimize=True)
        diag_paths["texel_density"] = str(td_path)

        # 4. uv_layout.png (islands + border seams + shared islands + accidental overlaps)
        ul_path = diag_dir / "uv_layout.png"
        canvas_ul = np.full((DIAG_SIZE, DIAG_SIZE, 3), (18, 20, 24), dtype=np.uint8)
        if r_stretch is not None:
            canvas_ul[cov] = (62, 92, 134)
            canvas_ul[r_stretch["overlap_shared"]] = (232, 198, 56)
            canvas_ul[r_stretch["overlap_accidental"]] = (238, 46, 46)
        ul_pil = Image.fromarray(canvas_ul, mode="RGB")
        if all_edge_uv_segments:
            segs = np.concatenate(all_edge_uv_segments, axis=0) * DIAG_SIZE
            draw = ImageDraw.Draw(ul_pil)
            for s in segs:
                draw.line([(float(s[0, 0]), float(s[0, 1])), (float(s[1, 0]), float(s[1, 1]))], fill=(195, 228, 255), width=1)
        ul_img = _draw_footer_bar(
            ul_pil,
            f"UV Layout [{'PASS' if overlaps_passed and hard_edges_check['passed'] else 'FAIL'}] | overlap={acc_pct:.2f}% shared={shr_pct:.2f}% hardInUV={hard_edges_inside_uv}",
            [((62, 92, 134), "Island"), ((195, 228, 255), "Border"), ((232, 198, 56), "Shared"), ((238, 46, 46), "Overlap")],
        )
        ul_img.save(ul_path, format="PNG", optimize=True)
        diag_paths["uv_layout"] = str(ul_path)

        # 5. normal_map.png
        nm_path = diag_dir / "normal_map.png"
        if nrm_im is not None:
            nm_base = nrm_im.resize((DIAG_SIZE, DIAG_SIZE), Image.Resampling.BILINEAR)
            nm_txt = (
                f"Normal Map [{'PASS' if normal_check['passed'] else 'FAIL'}] | "
                f"flatDev={normal_check['flatDeviationPct']:.2f}% lowB={normal_check['lowBluePct']:.2f}% unbaked={normal_check['unbakedPct']:.2f}%"
            )
        else:
            nm_base = Image.new("RGB", (DIAG_SIZE, DIAG_SIZE), (128, 128, 255))
            nm_txt = "Normal Map [N/A] | no normalTexture in GLB"
        nm_img = _draw_footer_bar(
            nm_base,
            nm_txt,
            [((128, 128, 255), "Flat (128,128,255)")],
        )
        nm_img.save(nm_path, format="PNG", optimize=True)
        diag_paths["normal_map"] = str(nm_path)

    return color_checks, diag_paths
