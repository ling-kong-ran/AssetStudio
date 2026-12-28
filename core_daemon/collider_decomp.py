"""Approximate convex collider decomposition for meshes with openings or concavities.

Strategy:
  1. Start with one bounded convex hull per mesh instance (<= maxVerticesPerPiece, <= maxFacesPerPiece).
  2. Measure exact overshoot empty volume via `manifold3d` against the visual solid union.
  3. While overshoot exceeds `maxOvershootVolumeRatio` and total pieces < `maxPieces`:
     - Pick the piece with the largest empty volume (hull volume minus visual volume).
     - Split by connected mesh components first (using minimum-added-volume agglomerative
       clustering when a part has many small components so the piece budget is spent wisely).
     - When a single connected component still overshoots, run approximate convex decomposition
       by clipping its triangles with candidate axis-aligned and PCA-aligned splitting planes
       and picking the cut that minimizes `vol(hull(left)) + vol(hull(right))`.
  4. Every triangle is clipped exactly along splitting planes so 100% of visual geometry stays
     contained inside the union of its convex hull pieces (0 protrusion).
  5. For a tagged rigid frame that still exceeds the piece budget, try fitting
     within the configured collision skin. Preserve all motion witnesses and
     require independently measured solid coverage of at least 99.5%.
"""
from __future__ import annotations

from itertools import count, product
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from .stage_quality import load_stage_thresholds
from .workflow import procs

_DOP26_DIRS = np.array([d for d in product((-1, 0, 1), repeat=3) if any(d)], dtype=np.float64)
_DOP26_DIRS /= np.linalg.norm(_DOP26_DIRS, axis=1, keepdims=True)
_DOP14_DIRS = np.array(
    [d for d in product((-1, 0, 1), repeat=3) if sum(abs(v) for v in d) in (1, 3)],
    dtype=np.float64,
)
_DOP14_DIRS /= np.linalg.norm(_DOP14_DIRS, axis=1, keepdims=True)


def _hull_face_count(hull: ConvexHull) -> int:
    eq_q = np.rint(hull.equations * 1e4).astype(np.int64)
    return int(len(np.unique(eq_q, axis=0)))


def _dop_hull(
    points: np.ndarray,
    directions: np.ndarray,
    *,
    basis: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int, int]:
    """Compute a strictly convex k-DOP enclosing `points`.

    Returns `(world_vertices, volume, n_verts, n_poly_faces)`.
    Optional orthonormal 3x3 `basis` aligns the k-DOP with the point cloud's principal axes.
    """
    pts = np.asarray(points, dtype=np.float64)
    work = pts @ basis if basis is not None else pts
    lo = work.min(axis=0)
    hi = work.max(axis=0)
    center = 0.5 * (lo + hi)
    span = hi - lo
    extent = float(span.max())
    if extent <= 1e-12:
        raise ValueError("Degenerate point set with zero extent")

    local = (work - center) / extent
    support = (local @ directions.T).max(axis=0) + 1e-4
    interior = local.mean(axis=0)
    hs = HalfspaceIntersection(np.column_stack((directions, -support)), interior)
    raw_inter = hs.intersections
    if not np.isfinite(raw_inter).all() or len(raw_inter) < 4:
        raise ValueError("k-DOP intersection produced fewer than 4 vertices")
    # Deduplicate coincident intersection points without rounding away coplanarity precision
    _, first_idx = np.unique(np.rint(raw_inter * 1e8).astype(np.int64), axis=0, return_index=True)
    verts = raw_inter[first_idx]
    if len(verts) < 4:
        raise ValueError("k-DOP deduplication produced fewer than 4 vertices")
    world_v = verts * extent + center
    if basis is not None:
        world_v = world_v @ basis.T
    ch = ConvexHull(world_v)
    return world_v[ch.vertices], float(ch.volume), len(ch.vertices), _hull_face_count(ch)


def _pca_basis(points: np.ndarray) -> np.ndarray:
    """Return a 3x3 right-handed orthonormal PCA basis whose columns are principal directions."""
    centered = points - points.mean(axis=0)
    cov = (centered.T @ centered) / max(1, len(points))
    _, vecs = np.linalg.eigh(cov)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] *= -1.0
    return vecs


def _support_hull(points: np.ndarray, max_verts: int, max_faces: int) -> tuple[np.ndarray, float] | None:
    """Enclose with actual support planes. Add the planes cutting away the largest errors first."""
    xyz=points
    centre=xyz.mean(0)
    basis=_pca_basis(xyz)
    size=np.ptp(xyz@basis,axis=0)
    if size.min()<size.max()*1.e-6:
        return None
    local=((xyz-centre)@basis)/size
    hull=ConvexHull(local)
    planes=hull.equations
    ids=np.unique(np.round(planes,6),axis=0,return_index=True)[1]
    planes=planes[ids]
    # Euler bounds V <= 2*(F-2) for a 3-D polyhedron with F clipping planes.
    limit=min((max_verts+4)//2,max_faces)
    if limit<8:
        return None
    dirs=np.vstack((np.eye(3),-np.eye(3)))
    slab=(local@dirs.T).max(0)+1.e-5
    current=np.column_stack((dirs,-slab))
    for _ in range(limit-len(current)+1):
        raw=HalfspaceIntersection(current,np.zeros(3)).intersections
        if len(current)>=limit or len(raw)>max_verts:
            break
        outside=raw@planes[:,:3].T+planes[:,3]
        np.maximum(outside,0,out=outside)
        priority=np.einsum("ij,ij->j",outside,outside)
        index=int(priority.argmax())
        if priority[index]<1.e-7:
            break
        current=np.vstack((current,planes[index]-[0.,0.,0.,1.e-6]))
    x=(raw*size)@basis.T+centre
    surface=ConvexHull(x)
    if len(surface.vertices)<=max_verts and _hull_face_count(surface)<=max_faces:
        return x[surface.vertices],float(surface.volume)
    return None


def bounded_convex_hull(
    points: np.ndarray,
    *,
    max_verts: int = 64,
    max_faces: int = 64,
) -> tuple[np.ndarray, float]:
    """Compute the tightest valid convex hull enclosing `points` within vertex & face budgets.

    Returns `(hull_vertices[V, 3], volume)`. Always strictly convex, strictly within
    `max_verts` and `max_faces` (with a small quantization safety margin), and encloses 100% of `points`.
    """
    pts = np.asarray(points, dtype=np.float64)
    best_verts: np.ndarray | None = None
    best_vol = float("inf")
    # Keep a small safety margin against world-transform equation quantization drift
    face_cap = max(6, max_faces - 4)

    support = None
    # 1. Try exact ConvexHull first (tightest possible fit when within V/F budgets)
    if len(pts) >= 4:
        try:
            ch = ConvexHull(pts)
            support = pts[ch.vertices]
            n_v = len(support)
            n_f = _hull_face_count(ch)
            if n_v <= max_verts and n_f <= face_cap and ch.volume > 1e-12:
                best_verts = pts[ch.vertices]
                best_vol = float(ch.volume)
        except QhullError:
            pass

    if best_verts is not None:
        return best_verts, best_vol

    # 2. Try axis-aligned and PCA-aligned 26-DOP, then 14-DOP if thin-sheet quantization exceeds face_cap
    bases: list[np.ndarray | None] = [None]
    if len(pts) >= 4:
        try:
            bases.append(_pca_basis(pts))
        except Exception:
            pass

    for dirs in (_DOP26_DIRS, _DOP14_DIRS):
        for basis in bases:
            try:
                v, vol, nv, nf = _dop_hull(pts, dirs, basis=basis)
                if nv <= max_verts and nf <= face_cap and vol < best_vol:
                    best_verts, best_vol = v, vol
            except Exception:
                continue
        if best_verts is not None:
            break

    # Thin tilted forms and asymmetric clusters have poor fixed-direction
    # bounds. Compare by actual volume, subject to the same safety limits.
    if support is not None and len(pts) >= 30:
        try:
            adaptive = _support_hull(support, max_verts, face_cap)
            if adaptive is not None and adaptive[1] < best_vol:
                best_verts, best_vol = adaptive
        except (QhullError, ValueError, np.linalg.LinAlgError):
            pass

    if best_verts is None:
        # Guaranteed 8-vertex, 6-face oriented bounding box (PCA-aligned or axis-aligned)
        for basis in reversed(bases):
            work = pts @ basis if basis is not None else pts
            lo, hi = work.min(axis=0), work.max(axis=0)
            pad = max(1e-4, float((hi - lo).max()) * 1e-4)
            lo = lo - pad
            hi = hi + pad
            box_v = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
            if basis is not None:
                box_v = box_v @ basis.T
            vol = float(np.prod(hi - lo))
            if vol < best_vol:
                best_verts, best_vol = box_v, vol

    return best_verts, best_vol


def _fast_hull_vol(points: np.ndarray) -> float:
    """Fast approximate convex hull volume for scoring candidate splits/merges."""
    if len(points) < 4:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        lo, hi = points.min(axis=0), points.max(axis=0)
        return float(np.prod(np.maximum(hi - lo, 1e-5)))


def _connected_triangle_components(pts: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a triangle mesh into geometrically connected components (welded at 1e-5 * span)."""
    if len(faces) == 0:
        return []
    span = float(max(np.ptp(pts, axis=0).max(), 1e-6))
    eps = max(span * 1e-5, 1e-6)
    _, inv = np.unique(np.rint(pts / eps).astype(np.int64), axis=0, return_inverse=True)
    wf = inv.ravel()[faces]
    n_w = int(wf.max()) + 1
    e0 = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2]])
    e1 = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0]])
    g = csr_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(n_w, n_w))
    n_comp, v_lbl = connected_components(g, directed=False)
    if n_comp <= 1:
        return [(pts, faces)]

    f_lbl = v_lbl[wf[:, 0]]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for ci in range(n_comp):
        sel = f_lbl == ci
        if not sel.any():
            continue
        sub_f = faces[sel]
        used, remap = np.unique(sub_f, return_inverse=True)
        out.append((pts[used], remap.reshape(-1, 3)))
    return out


def _cluster_components_split(
    components: list[dict[str, Any]],
    *,
    max_clusters: int,
) -> list[list[dict[str, Any]]] | None:
    """Group multiple connected components into `2..max_clusters` tight clusters by minimizing added hull volume.

    Uses greedy agglomerative merging (start with each component as a cluster, repeatedly merge the pair
    with smallest `vol(hull(A U B)) - (vol(A) + vol(B))`). Stops merging when cluster count <= `max_clusters`
    and the cheapest remaining merge would add significant empty volume (e.g., sealing an opening).
    """
    n = len(components)
    if n < 2 or max_clusters < 2:
        return None

    # Initialize one cluster per component
    clusters: list[dict[str, Any]] = []
    for index, c in enumerate(components):
        cpts = c["hull_pts"]
        clusters.append({
            "id": index,
            "items": [c],
            "pts": cpts,
            "vol": float(c["hull_vol"]),
            "lo": cpts.min(axis=0),
            "hi": cpts.max(axis=0),
        })

    total_base_vol = sum(cl["vol"] for cl in clusters)
    # Merge threshold: allow essentially free merges (e.g. touching trims/brackets) once within budget,
    # stop before merging across an actual opening (where added empty volume > 3% of component sum).
    free_merge_tol = max(1e-5, 0.03 * total_base_vol)

    # Unchanged pairs have the same ordered hull points after other merges.
    # Cache just the scalar cost by stable id, never the shifting list index
    # or a large merged point cloud for every possible pair.
    cost_cache: dict[tuple[int, int], float] = {}
    new_ids = count(n)

    def _pair_cost(ia: int, ib: int) -> tuple[float, np.ndarray, float]:
        ca, cb = clusters[ia], clusters[ib]
        comb = np.vstack([ca["pts"], cb["pts"]])
        try:
            ch = ConvexHull(comb)
            mvol = float(ch.volume)
            mpts = comb[ch.vertices]
        except QhullError:
            lo = np.minimum(ca["lo"], cb["lo"])
            hi = np.maximum(ca["hi"], cb["hi"])
            mvol = float(np.prod(np.maximum(hi - lo, 1e-5)))
            mpts = comb
        added = max(0.0, mvol - (ca["vol"] + cb["vol"]))
        return added, mpts, mvol

    # Fast AABB distance prefilter so even 60 components merge in < 50ms
    while len(clusters) > 2:
        procs.check_stop()
        m = len(clusters)
        best_pair: tuple[int, int] | None = None
        best_added = float("inf")
        best_data: tuple[np.ndarray, float] | None = None

        # Compute AABB gap matrix to evaluate exact hull cost only on closest pairs (plus any overlapping pairs)
        los = np.array([c["lo"] for c in clusters])
        his = np.array([c["hi"] for c in clusters])
        cand_pairs: list[tuple[float, int, int]] = []
        for i in range(m):
            gap = np.maximum(0.0, np.maximum(los[i] - his[i + 1 :], los[i + 1 :] - his[i]))
            dists = np.linalg.norm(gap, axis=1)
            for off, d in enumerate(dists):
                cand_pairs.append((float(d), i, i + 1 + off))
        cand_pairs.sort(key=lambda t: t[0])
        # Check all touching/overlapping pairs + top 48 nearest pairs
        limit = max(48, sum(1 for t in cand_pairs if t[0] <= 1e-3))
        retained = {}
        for _, ia, ib in cand_pairs[:limit]:
            key = (clusters[ia]["id"], clusters[ib]["id"])
            added = cost_cache.get(key)
            data = None
            if added is None:
                added, mpts, mvol = _pair_cost(ia, ib)
                data = mpts, mvol
            retained[key] = added
            if added < best_added:
                best_added = added
                best_pair = (ia, ib)
                best_data = data
                if added == 0:
                    break  # Costs are non-negative and ties keep the first pair.

        if best_pair is None:
            break
        # Once within max_clusters, stop merging if the cheapest remaining merge adds real empty space
        if len(clusters) <= max_clusters and best_added > free_merge_tol:
            break

        ia, ib = best_pair
        if best_data is None:
            _, mpts, mvol = _pair_cost(ia, ib)
        else:
            mpts, mvol = best_data
        ca, cb = clusters[ia], clusters[ib]
        merged = {
            "id": next(new_ids),
            "items": ca["items"] + cb["items"],
            "pts": mpts,
            "vol": mvol,
            "lo": np.minimum(ca["lo"], cb["lo"]),
            "hi": np.maximum(ca["hi"], cb["hi"]),
        }
        # Keep the order of all untouched clusters, including equal-distance pairs.
        clusters.pop(ib)
        clusters[ia] = merged
        cost_cache = retained

    return [cl["items"] for cl in clusters]


def _clip_triangles_by_plane(
    pts: np.ndarray,
    faces: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
    """Clip a triangle mesh cleanly along plane `n . x = offset`.

    Returns `((left_pts, left_faces), (right_pts, right_faces))` where every triangle is
    either assigned intact or exactly split at the plane so union of the two halves covers
    100% of the input triangles with zero protrusion.
    """
    sd = pts @ normal - offset
    tol = 1e-7
    tri_sd = sd[faces]  # (F, 3)

    all_neg = np.all(tri_sd <= tol, axis=1)
    all_pos = np.all(tri_sd >= -tol, axis=1) & ~all_neg
    straddle = ~all_neg & ~all_pos

    neg_tris_list: list[np.ndarray] = []
    pos_tris_list: list[np.ndarray] = []
    neg_verts_extra: list[np.ndarray] = []
    pos_verts_extra: list[np.ndarray] = []

    if all_neg.any():
        neg_tris_list.append(faces[all_neg])
    if all_pos.any():
        pos_tris_list.append(faces[all_pos])

    if straddle.any():
        st_f = faces[straddle]
        st_s = tri_sd[straddle]
        base_n = len(pts)
        base_p = len(pts)
        # Vectorized clip: classify each straddling triangle by whether 1 vertex is on neg side or 1 is on pos side
        neg_cnt = (st_s < 0.0).sum(axis=1)
        new_neg_t: list[list[int]] = []
        new_pos_t: list[list[int]] = []
        for idx_s in range(len(st_f)):
            f = st_f[idx_s]
            s = st_s[idx_s]
            if neg_cnt[idx_s] == 1:
                # 1 vertex on neg side (v0), 2 on pos side (v1, v2)
                k = int(np.argmin(s))
                v0, v1, v2 = int(f[k]), int(f[(k + 1) % 3]), int(f[(k + 2) % 3])
                s0, s1, s2 = float(s[k]), float(s[(k + 1) % 3]), float(s[(k + 2) % 3])
                t01 = s0 / (s0 - s1)
                t02 = s0 / (s0 - s2)
                p01 = pts[v0] + t01 * (pts[v1] - pts[v0])
                p02 = pts[v0] + t02 * (pts[v2] - pts[v0])
                in1, in2 = base_n, base_n + 1
                base_n += 2
                neg_verts_extra.extend([p01, p02])
                new_neg_t.append([v0, in1, in2])

                ip1, ip2 = base_p, base_p + 1
                base_p += 2
                pos_verts_extra.extend([p01, p02])
                new_pos_t.append([ip1, v1, v2])
                new_pos_t.append([ip1, v2, ip2])
            else:
                # 1 vertex on pos side (v0), 2 on neg side (v1, v2)
                k = int(np.argmax(s))
                v0, v1, v2 = int(f[k]), int(f[(k + 1) % 3]), int(f[(k + 2) % 3])
                s0, s1, s2 = float(s[k]), float(s[(k + 1) % 3]), float(s[(k + 2) % 3])
                t01 = s0 / (s0 - s1)
                t02 = s0 / (s0 - s2)
                p01 = pts[v0] + t01 * (pts[v1] - pts[v0])
                p02 = pts[v0] + t02 * (pts[v2] - pts[v0])
                ip1, ip2 = base_p, base_p + 1
                base_p += 2
                pos_verts_extra.extend([p01, p02])
                new_pos_t.append([v0, ip1, ip2])

                in1, in2 = base_n, base_n + 1
                base_n += 2
                neg_verts_extra.extend([p01, p02])
                new_neg_t.append([in1, v1, v2])
                new_neg_t.append([in1, v2, in2])

        if new_neg_t:
            neg_tris_list.append(np.asarray(new_neg_t, dtype=np.int64))
        if new_pos_t:
            pos_tris_list.append(np.asarray(new_pos_t, dtype=np.int64))

    def _compact(tris_l: list[np.ndarray], extra_v: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
        if not tris_l:
            return None
        all_t = np.vstack(tris_l)
        if len(all_t) == 0:
            return None
        full_p = np.vstack([pts, np.asarray(extra_v, dtype=np.float64)]) if extra_v else pts
        used, remap = np.unique(all_t, return_inverse=True)
        sub_p = full_p[used]
        if len(sub_p) < 4:
            return None
        return sub_p, remap.reshape(-1, 3)

    return _compact(neg_tris_list, neg_verts_extra), _compact(pos_tris_list, pos_verts_extra)


def _components_hull_vol(pts: np.ndarray, faces: np.ndarray) -> float:
    """Sum of convex hull volumes of connected components (detects U/archway splits that disconnect two bars)."""
    comps = _connected_triangle_components(pts, faces)
    if len(comps) <= 1:
        return _fast_hull_vol(pts)
    return sum(_fast_hull_vol(cp) for cp, _ in comps)


def _best_plane_split(
    pts: np.ndarray,
    faces: np.ndarray,
    parent_hull_vol: float,
    *,
    vis_vol_est: float = 0.0,
    min_gain_ratio: float = 0.08,
    allow_loop_bisect: bool = False,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Find the best axis/PCA cutting plane that minimizes `vol(hull(left)) + vol(hull(right))`.

    Scores each half using connected-component hull volume so cutting across a U-shape or archway
    recognizes the opening immediately. For closed genus>=1 loops (e.g. rectangular doorway frames)
    where no single plane drops volume on cut 1, optionally falls back to a loop-breaking bisection.
    """
    if len(faces) < 4 or parent_hull_vol <= 1e-12:
        return None

    # Build candidate normal directions: world axes + PCA axes (deduplicated)
    raw_dirs: list[np.ndarray] = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    try:
        pca = _pca_basis(pts)
        for k in range(3):
            raw_dirs.append(pca[:, k])
    except Exception:
        pass

    dirs: list[np.ndarray] = []
    for d in raw_dirs:
        n = d / max(float(np.linalg.norm(d)), 1e-12)
        if all(abs(float(np.dot(n, prev))) < 0.96 for prev in dirs):
            dirs.append(n)

    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    centroids = (a + b + c) / 3.0

    best_vol_sum = parent_hull_vol * (1.0 - min_gain_ratio)
    best_split: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    best_bisect: tuple[float, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None

    for normal in dirs:
        proj_v = pts @ normal
        p_min, p_max = float(proj_v.min()), float(proj_v.max())
        span = p_max - p_min
        if span <= 1e-5:
            continue

        # Candidate offsets: dense uniform fractions + centroid quantiles (hits thin-frame opening edges)
        proj_c = centroids @ normal
        raw_offs = [
            p_min + span * f for f in (0.12, 0.18, 0.25, 0.35, 0.50, 0.65, 0.75, 0.82, 0.88)
        ] + [float(np.quantile(proj_c, q)) for q in (0.20, 0.50, 0.80)]
        raw_offs.sort()
        offsets: list[float] = []
        for off in raw_offs:
            if off <= p_min + 0.03 * span or off >= p_max - 0.03 * span:
                continue
            if not offsets or abs(off - offsets[-1]) > 0.025 * span:
                offsets.append(off)

        for off in offsets:
            procs.check_stop()
            left, right = _clip_triangles_by_plane(pts, faces, normal, off)
            if left is None or right is None:
                continue
            lv = _components_hull_vol(left[0], left[1])
            rv = _components_hull_vol(right[0], right[1])
            if lv + rv < best_vol_sum:
                best_vol_sum = lv + rv
                best_split = (left, right)
            # Track cleanest midpoint bisection along longest span to open closed genus>=1 loops
            if allow_loop_bisect and abs((off - p_min) / span - 0.5) < 0.08:
                if best_bisect is None or span > best_bisect[0]:
                    best_bisect = (span, left, right)

    if best_split is None:
        if allow_loop_bisect and best_bisect is not None and parent_hull_vol > max(1e-9, 1.35 * vis_vol_est):
            best_split = (best_bisect[1], best_bisect[2])
        else:
            return None

    return [best_split[0], best_split[1]]


def _exact_overshoot_ratio(vis_union, piece_hulls_world: list[np.ndarray], visual_vol: float) -> float:
    """Compute exact empty overshoot volume / visual_vol via manifold3d (matches `check_collision`)."""
    import manifold3d as md

    from .stage_quality import _hull_to_manifold

    col_solids = []
    sum_vol = 0.0
    for pts in piece_hulls_world:
        try:
            hull, _, _, solid = _hull_to_manifold(pts)
            sum_vol += float(hull.volume)
            if solid.status() == md.Error.NoError and solid.volume() > 0:
                col_solids.append(solid)
        except Exception:
            continue
    if not col_solids:
        return 0.0
    col_union = (
        col_solids[0]
        if len(col_solids) == 1
        else md.Manifold.batch_boolean(col_solids, md.OpType.Add)
    )
    if col_union.status() != md.Error.NoError:
        return max(0.0, sum_vol - visual_vol) / max(visual_vol, 1e-9)
    if vis_union is not None:
        diff = col_union - vis_union
        if diff.status() == md.Error.NoError:
            return float(diff.volume()) / max(visual_vol, 1e-9)
    return max(0.0, float(col_union.volume()) - visual_vol) / max(visual_vol, 1e-9)


def _cluster_rigid(pieces,maximum,max_vertices,max_faces):
    """Merge nearby, explicitly static hulls only, in the retained node's frame."""
    import heapq
    if len(pieces)<=maximum or not any(p.get("rigidGroup") for p in pieces):
        return pieces
    rows={i:p for i,p in enumerate(pieces)}
    vertices=np.vstack([p["hullWorld"] for p in pieces])
    span=float(np.ptp(vertices,axis=0).max())
    from .rigid_proxy import witnesses
    probes=witnesses(pieces)
    queue=[]
    def occupied(verts):
        if not len(probes):
            return np.zeros(0,bool)
        planes=ConvexHull(verts).equations
        return np.max(probes@planes[:,:3].T+planes[:,3],axis=1)<-span*1e-5
    def consider(i,j):
        a,b=rows[i],rows[j]
        if not a.get("rigidGroup") or a["rigidGroup"]!=b.get("rigidGroup"):
            return
        av,bv=a["hullWorld"],b["hullWorld"]
        gap=np.maximum(0,np.maximum(av.min(0),bv.min(0))-np.minimum(av.max(0),bv.max(0)))
        dist=np.linalg.norm(gap)
        if dist>.055*span:
            return
        vol=_fast_hull_vol(np.vstack([av,bv]))
        added=max(0,vol-a["hullVol"]-b["hullVol"])
        if added>.035*span**3:
            return
        cost=added+.03*vol+.06*span**2*dist
        heapq.heappush(queue,(float(cost),i,j))
    for i in rows:
        procs.check_stop()
        for j in range(i):
            consider(j,i)
    next_key=len(rows)
    while len(rows)>maximum and queue:
        procs.check_stop()
        _,i,j=heapq.heappop(queue)
        if i not in rows or j not in rows:
            continue
        a,b=rows[i],rows[j]
        # Use original extreme vertices, not the previous enclosing proxies.
        # Repeated outer approximations accumulate avoidable empty space.
        samples=np.vstack([a["support"],b["support"]])
        hull,_=bounded_convex_hull(samples,max_verts=max_vertices,max_faces=max_faces)
        if len(probes):
            try:
                if (occupied(hull)&~(occupied(a["hullWorld"])|occupied(b["hullWorld"]))).any():
                    continue
            except QhullError:
                continue
        if b["hullVol"]>a["hullVol"]:
            a,b=b,a
        world=a["worldMatrix"]
        try:
            local=np.linalg.solve(world[:3,:3],(hull-world[:3,3]).T).T
        except np.linalg.LinAlgError:
            continue
        del rows[i],rows[j]
        result={**a,"hullWorld":hull,"hullLocal":local,"hullVol":_fast_hull_vol(hull),
                "canSplitComponents":False,"canSplitPlane":False,"support":samples,
                "members":a["members"]+b["members"],"visVolEst":a["visVolEst"]+b["visVolEst"]}
        rows[next_key]=result
        for other in rows:
            if other!=next_key:
                consider(other,next_key)
        next_key+=1
    return list(rows.values())


def build_model_colliders(
    parts_info: list[dict[str, Any]],
    *,
    thresholds: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build convex colliders for every mesh instance, decomposing parts with openings within budgets.

    Each item in `parts_info` must contain:
      - `nodeIndex`: int
      - `name`: str
      - `localPoints`: np.ndarray (V, 3)
      - `faces`: np.ndarray (F, 3)
      - `worldMatrix`: np.ndarray (4, 4)

    Returns `(colliders_list, decomp_summary)`.
    """
    import manifold3d as md

    from .mesh_clearance import _solid

    cfg = {**load_stage_thresholds("collision"), **(thresholds or {})}
    max_pieces = int(cfg.get("maxPieces", 32))
    max_verts = int(cfg.get("maxVerticesPerPiece", 64))
    max_faces = int(cfg.get("maxFacesPerPiece", 64))
    max_overshoot = float(cfg.get("maxOvershootVolumeRatio", 0.60))

    # Build visual solids & initial 1-piece-per-part entries in world space + local space
    vis_solids = []
    all_world_pts = []
    # Active pieces: each piece represents one convex hull belonging to one part
    active_pieces: list[dict[str, Any]] = []

    for pinfo in parts_info:
        procs.check_stop()
        local_pts = np.asarray(pinfo["localPoints"], dtype=np.float64)
        faces = np.asarray(pinfo["faces"], dtype=np.int64)
        world = np.asarray(pinfo["worldMatrix"], dtype=np.float64)
        world_pts = local_pts @ world[:3, :3].T + world[:3, 3]
        all_world_pts.append(world_pts)

        p_solid = _solid(world_pts, faces)
        if p_solid is not None:
            vis_solids.append(p_solid)
            p_vis_vol = float(p_solid.volume())
        else:
            lo, hi = world_pts.min(axis=0), world_pts.max(axis=0)
            p_vis_vol = float(np.prod(np.maximum(hi - lo, 1e-5)))

        # Compute initial single convex hull in local space, then transform to world for volume
        hull_local, _ = bounded_convex_hull(local_pts, max_verts=max_verts, max_faces=max_faces)
        hull_world = hull_local @ world[:3, :3].T + world[:3, 3]
        hull_vol_w = _fast_hull_vol(hull_world)

        group=pinfo.get("rigidGroup")
        support=hull_world
        if group and len(parts_info)>max_pieces:
            try:
                support=world_pts[ConvexHull(world_pts).vertices]
            except QhullError:
                pass
        active_pieces.append({
            "rigidGroup":group, "support":support, "members":[str(pinfo["name"])],
            "nodeIndex": int(pinfo["nodeIndex"]),
            "partName": str(pinfo["name"]),
            "worldMatrix": world,
            "localPts": local_pts,
            "faces": faces,
            "visVolEst": p_vis_vol,
            "hullLocal": hull_local,
            "hullWorld": hull_world,
            "hullVol": hull_vol_w,
            "canSplitComponents": True,
            "canSplitPlane": True,
            "depth": 0,
        })

    if not active_pieces:
        return [], {"decomposedParts": [], "pieceCount": 0, "overshootPct": 0.0}

    vis_union = None
    if vis_solids:
        vis_union = (
            vis_solids[0]
            if len(vis_solids) == 1
            else md.Manifold.batch_boolean(vis_solids, md.OpType.Add)
        )
        if vis_union.status() != md.Error.NoError or vis_union.volume() <= 0:
            vis_union = None
    if vis_union is not None:
        visual_vol = float(vis_union.volume())
    else:
        stacked = np.vstack(all_world_pts)
        visual_vol = float(np.prod(np.maximum(stacked.max(axis=0) - stacked.min(axis=0), 1e-6)))

    original=active_pieces
    active_pieces=_cluster_rigid(original,max_pieces,max_verts,max_faces)
    frame=None
    if len(active_pieces)>max_pieces and len(vis_solids)==len(original) and vis_union is not None:
        from .rigid_proxy import fit_frame
        extent=float(np.ptp(np.vstack(all_world_pts),axis=0).max())
        frame=fit_frame(original,cfg,vis_union,visual_vol,extent,vis_solids)

    def _cur_overshoot() -> float:
        return _exact_overshoot_ratio(vis_union, [p["hullWorld"] for p in active_pieces], visual_vol)

    if frame is not None:
        active_pieces,overshoot,_=frame
    else:
        overshoot = _cur_overshoot()
    decomposed_parts: set[str] = set()

    # Iteratively decompose the highest-empty-volume piece until overshoot <= limit or piece budget reached
    max_iters = max(0, max_pieces - len(active_pieces)) + 16
    for _ in range(max_iters):
        procs.check_stop()
        if overshoot <= max_overshoot:
            break
        remaining_budget = max_pieces - len(active_pieces)
        if remaining_budget <= 0:
            break

        # Select splittable piece with largest excess empty volume
        best_idx = -1
        best_empty = 0.0
        for i, pc in enumerate(active_pieces):
            if not (pc["canSplitComponents"] or pc["canSplitPlane"]):
                continue
            empty_est = max(0.0, pc["hullVol"] - pc["visVolEst"])
            if empty_est > best_empty:
                best_empty = empty_est
                best_idx = i

        if best_idx < 0 or best_empty <= 1e-6:
            break

        pc = active_pieces[best_idx]
        world = pc["worldMatrix"]
        new_sub_meshes: list[tuple[np.ndarray, np.ndarray]] | None = None

        # Step A: Try splitting by connected components first
        if pc["canSplitComponents"]:
            pc["canSplitComponents"] = False
            comps = _connected_triangle_components(pc["localPts"], pc["faces"])
            if len(comps) > 1:
                # Cap how many pieces this one split consumes so other overshooting parts also get budget
                other_excess = sum(
                    1
                    for j, o in enumerate(active_pieces)
                    if j != best_idx
                    and (o["canSplitComponents"] or o["canSplitPlane"])
                    and max(0.0, o["hullVol"] - o["visVolEst"]) > 0.10 * best_empty
                )
                part_max_k = max(2, min(len(comps), remaining_budget + 1 - min(other_excess * 2, max(0, remaining_budget - 2))))
                comp_dicts = []
                for cpts, cfaces in comps:
                    c_w = cpts @ world[:3, :3].T + world[:3, 3]
                    try:
                        ch = ConvexHull(c_w)
                        cv = float(ch.volume)
                        ch_pts = c_w[ch.vertices]
                    except QhullError:
                        lo, hi = c_w.min(axis=0), c_w.max(axis=0)
                        cv = float(np.prod(np.maximum(hi - lo, 1e-5)))
                        ch_pts = c_w
                    comp_dicts.append({"pts": cpts, "faces": cfaces, "hull_pts": ch_pts, "hull_vol": cv})

                grouped = _cluster_components_split(comp_dicts, max_clusters=part_max_k)

                if grouped and len(grouped) >= 2:
                    merged_subs: list[tuple[np.ndarray, np.ndarray]] = []
                    for grp in grouped:
                        p_l, f_l = [], []
                        off = 0
                        for item in grp:
                            p_l.append(item["pts"])
                            f_l.append(item["faces"] + off)
                            off += len(item["pts"])
                        merged_subs.append((np.vstack(p_l), np.vstack(f_l)))
                    # Accept only if total hull volume actually dropped meaningfully
                    new_vol_sum = sum(
                        _fast_hull_vol(sp @ world[:3, :3].T + world[:3, 3])
                        for sp, _ in merged_subs
                    )
                    if new_vol_sum < 0.95 * pc["hullVol"]:
                        new_sub_meshes = merged_subs

        # Step B: If connected-component split didn't apply (single connected piece), run plane-cut ACD
        if new_sub_meshes is None and pc["canSplitPlane"]:
            if pc["depth"] >= 5:
                pc["canSplitPlane"] = False
            else:
                # Run plane split in local space (volumes scale by |det(world[:3,:3])|)
                det_w = max(abs(float(np.linalg.det(world[:3, :3]))), 1e-12)
                local_vol = _fast_hull_vol(pc["localPts"])
                local_vis_est = pc["visVolEst"] / det_w
                split_res = _best_plane_split(
                    pc["localPts"],
                    pc["faces"],
                    local_vol,
                    vis_vol_est=local_vis_est,
                    min_gain_ratio=0.08,
                    allow_loop_bisect=(pc["depth"] == 0 and remaining_budget >= 3),
                )
                if split_res is None:
                    pc["canSplitPlane"] = False
                else:
                    new_sub_meshes = split_res

        if not new_sub_meshes or len(new_sub_meshes) < 2:
            continue

        # Respect global piece budget strictly
        if len(active_pieces) - 1 + len(new_sub_meshes) > max_pieces:
            pc["canSplitComponents"] = False
            pc["canSplitPlane"] = False
            continue

        # Distribute visual volume estimate proportionally by triangle surface area
        sub_areas = []
        for sp, sf in new_sub_meshes:
            a, b, c = sp[sf[:, 0]], sp[sf[:, 1]], sp[sf[:, 2]]
            sub_areas.append(float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()))
        tot_area = max(sum(sub_areas), 1e-12)

        replacement: list[dict[str, Any]] = []
        for (sp, sf), area_i in zip(new_sub_meshes, sub_areas):
            h_loc, _ = bounded_convex_hull(sp, max_verts=max_verts, max_faces=max_faces)
            h_w = h_loc @ world[:3, :3].T + world[:3, 3]
            h_vol = _fast_hull_vol(h_w)
            # Estimate sub-piece visual volume (capped by its own hull volume)
            vis_est = min(h_vol, pc["visVolEst"] * (area_i / tot_area))
            replacement.append({
                "nodeIndex": pc["nodeIndex"],
                "partName": pc["partName"],
                "worldMatrix": world,
                "localPts": sp,
                "faces": sf,
                "visVolEst": vis_est,
                "hullLocal": h_loc,
                "hullWorld": h_w,
                "hullVol": h_vol,
                # Clipped halves of an archway/U-frame may now be disconnected components!
                "canSplitComponents": True,
                "canSplitPlane": (pc["depth"] + 1) < 5,
                "depth": pc["depth"] + 1,
            })

        active_pieces[best_idx : best_idx + 1] = replacement
        decomposed_parts.add(pc["partName"])
        overshoot = _cur_overshoot()

    # Format final colliders list preserving exact single-piece naming when a part was not split
    counts_by_node: dict[int, int] = {}
    for pc in active_pieces:
        counts_by_node[pc["nodeIndex"]] = counts_by_node.get(pc["nodeIndex"], 0) + 1

    seen_by_node: dict[int, int] = {}
    colliders: list[dict[str, Any]] = []
    for pc in active_pieces:
        ni = pc["nodeIndex"]
        pname = pc["partName"]
        n_for_part = counts_by_node[ni]
        k = seen_by_node.get(ni, 0)
        seen_by_node[ni] = k + 1
        cname = pname if n_for_part == 1 else f"{pname}_hull{k:02d}"
        entry: dict[str, Any] = {
            "nodeIndex": ni,
            "name": cname,
            "type": "convex",
            "points": pc["hullLocal"].tolist(),
            "matrix": pc["worldMatrix"].T.ravel().tolist(),
        }
        if n_for_part > 1:
            entry["part"] = pname
        if len(pc.get("members",[]))>1:
            entry["members"]=pc["members"]
        colliders.append(entry)

    return colliders, {
        "decomposedParts": sorted(decomposed_parts),
        "pieceCount": len(colliders),
        "maxPieces": max_pieces,
        "overshootPct": round(overshoot * 100.0, 2),
        "limitPct": round(max_overshoot * 100.0, 2),
        "withinLimit": overshoot <= max_overshoot and len(colliders)<=max_pieces,
        "mergedStatic": [p["members"] for p in colliders if p.get("members")],
        **({"rigidFit":frame[2]} if frame else {}),
    }
