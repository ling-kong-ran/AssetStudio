"""Safe, look-preserving GLB geometry repair prior to delivery refusal.

Repairs only defects that can be fixed without altering visible silhouette or shading:
  1. Apply non-unit node scale / shear / negative scale (baking linear scale into mesh
     vertices, transforming normals/tangents, flipping winding on negative determinant,
     pushing parent scale down to children while preserving world transforms and pivots).
     Singular / zero-scale transforms are left untouched so the post-check refuses them.
  2. Merge vertices within a small distance (snapping near-coincident 3D positions while
     preserving UV seams and hard normals, collapsing sliver/degenerate faces).
  3. Remove degenerate and duplicate faces (preferring neighbor-consistent winding).
  4. Remove interior faces enclosed by a closed outer shell (verified via generalized
     winding number so visible exterior geometry such as non-manifold fins is never deleted).
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .delivery_audit import _geometry, _get
from .draft_views import _matrix as _node_matrix
from .i18n import tr
from .motion_edit import _dump_glb, _get_buffer_bytes, _load_glb, _read_accessor
from .multiview_glb import _GLB
from .stage_quality import _analyze_part_topology, _decompose_linear, load_stage_thresholds


def _generalized_winding_number(queries: np.ndarray, pts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Exact generalized winding number W(q) for each query point against oriented triangle mesh.

    For a closed outward shell, W(q) ~= +1 strictly inside (-1 if inward), and ~= 0 outside.
    """
    if len(queries) == 0 or len(faces) == 0:
        return np.zeros(len(queries), dtype=np.float64)
    a = pts[faces[:, 0]]  # (F, 3)
    b = pts[faces[:, 1]]
    c = pts[faces[:, 2]]
    out = np.zeros(len(queries), dtype=np.float64)
    # Chunk queries to keep memory bounded even on large meshes
    for qi, q in enumerate(queries):
        va = a - q
        vb = b - q
        vc = c - q
        la = np.linalg.norm(va, axis=1)
        lb = np.linalg.norm(vb, axis=1)
        lc = np.linalg.norm(vc, axis=1)
        num = np.einsum("ij,ij->i", va, np.cross(vb, vc))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", va, vb) * lc
            + np.einsum("ij,ij->i", vb, vc) * la
            + np.einsum("ij,ij->i", vc, va) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        out[qi] = float(omega.sum()) / (4.0 * np.pi)
    return out


def _weld_vertices(pts: np.ndarray, weld_eps: float) -> tuple[np.ndarray, np.ndarray, int]:
    _, first_idx, weld = np.unique(
        np.rint(pts / weld_eps).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    weld = weld.ravel()
    return pts[first_idx], weld, len(first_idx)


def _find_degenerate_and_duplicate_masks(
    pts: np.ndarray,
    faces: np.ndarray,
    *,
    deg_rel_eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify degenerate faces and duplicate faces (keeping neighbor-consistent copy on opposite-winding duplicates)."""
    n_f = len(faces)
    deg_mask = np.zeros(n_f, dtype=bool)
    dup_mask = np.zeros(n_f, dtype=bool)
    if n_f == 0 or len(pts) == 0:
        return deg_mask, dup_mask

    span = float(max(np.ptp(pts, axis=0).max(), 1e-6))
    area_eps = max(1e-12, deg_rel_eps * (span * span))
    edge_eps = max(1e-8, 1e-6 * span)
    weld_eps = max(span * 1e-5, 1e-6)

    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    deg_mask = (areas <= area_eps) | ~np.isfinite(areas)
    deg_mask |= (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    # Also collapse faces whose 3D vertex positions became identical (e.g. after merge_vertices)
    deg_mask |= (
        np.all(a == b, axis=1)
        | np.all(b == c, axis=1)
        | np.all(c == a, axis=1)
    )

    _, weld, n_w = _weld_vertices(pts, weld_eps)
    wtris = weld[faces]

    live = np.flatnonzero(~deg_mask)
    if len(live) == 0:
        return deg_mask, dup_mask

    sorted_v = np.sort(wtris[live], axis=1)
    fkeys = (sorted_v[:, 0] * n_w + sorted_v[:, 1]) * n_w + sorted_v[:, 2]
    order = np.argsort(fkeys)
    skeys = fkeys[order]
    _, starts, counts = np.unique(skeys, return_index=True, return_counts=True)

    dup_groups = np.flatnonzero(counts > 1)
    if len(dup_groups) == 0:
        return deg_mask, dup_mask

    # Build directed half-edge set from non-duplicate faces so when a duplicate group contains
    # opposite windings, we keep the copy consistent with surrounding manifold faces.
    dup_face_set: set[int] = set()
    for gi in dup_groups:
        s0, cnt = int(starts[gi]), int(counts[gi])
        for k in range(cnt):
            dup_face_set.add(int(live[order[s0 + k]]))

    neighbor_directed: set[tuple[int, int]] = set()
    for fi in live:
        fii = int(fi)
        if fii in dup_face_set:
            continue
        u, v, w = int(wtris[fii, 0]), int(wtris[fii, 1]), int(wtris[fii, 2])
        neighbor_directed.add((u, v))
        neighbor_directed.add((v, w))
        neighbor_directed.add((w, u))

    for gi in dup_groups:
        s0, cnt = int(starts[gi]), int(counts[gi])
        members = [int(live[order[s0 + k]]) for k in range(cnt)]
        best_fi = members[0]
        best_score = -1
        for fi in members:
            u, v, w = int(wtris[fi, 0]), int(wtris[fi, 1]), int(wtris[fi, 2])
            # Opposite directed half-edge in neighbor indicates consistent orientation
            score = (
                int((v, u) in neighbor_directed)
                + int((w, v) in neighbor_directed)
                + int((u, w) in neighbor_directed)
            )
            if score > best_score:
                best_score = score
                best_fi = fi
        for fi in members:
            if fi != best_fi:
                dup_mask[fi] = True

    return deg_mask, dup_mask


def _find_enclosed_interior_mask(
    pts: np.ndarray,
    faces: np.ndarray,
    *,
    deg_rel_eps: float = 1e-10,
) -> np.ndarray:
    """Find interior faces strictly enclosed by a closed outer shell.

    Handles both:
      (a) Interior partition walls attached along non-manifold edges inside a closed shell.
      (b) Disconnected open/non-manifold interior fragments enclosed inside a closed shell.
    Never flags exterior visible faces (e.g., an external non-manifold fin).
    """
    n_f = len(faces)
    interior_mask = np.zeros(n_f, dtype=bool)
    if n_f < 4 or len(pts) < 4:
        return interior_mask

    span = float(max(np.ptp(pts, axis=0).max(), 1e-6))
    weld_eps = max(span * 1e-5, 1e-6)
    _, weld, n_w = _weld_vertices(pts, weld_eps)
    wtris = weld[faces]
    a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centroids = (a + b + c) / 3.0

    # Pass A: Manifold patches bounded solely by non-manifold edges (zero boundary edges)
    e01 = np.sort(wtris[:, [0, 1]], axis=1)
    e12 = np.sort(wtris[:, [1, 2]], axis=1)
    e20 = np.sort(wtris[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    face_of_e = np.tile(np.arange(n_f, dtype=np.int64), 3)
    ekey = all_e[:, 0] * n_w + all_e[:, 1]
    e_ord = np.argsort(ekey)
    ekey_s = ekey[e_ord]
    _, e_starts, e_counts = np.unique(ekey_s, return_index=True, return_counts=True)

    nm_edge_keys = set(ekey_s[e_starts[e_counts > 2]].tolist())
    bdy_edge_keys = set(ekey_s[e_starts[e_counts == 1]].tolist())

    if nm_edge_keys:
        m_adj: list[list[int]] = [[] for _ in range(n_f)]
        for mi in np.flatnonzero(e_counts == 2):
            s0 = int(e_starts[mi])
            fa = int(face_of_e[e_ord[s0]])
            fb = int(face_of_e[e_ord[s0 + 1]])
            if fa != fb:
                m_adj[fa].append(fb)
                m_adj[fb].append(fa)

        f_ekeys = [(int(ekey[i]), int(ekey[i + n_f]), int(ekey[i + 2 * n_f])) for i in range(n_f)]
        edge_valence = {int(ekey_s[e_starts[i]]): int(e_counts[i]) for i in np.flatnonzero(e_counts > 2)}

        vis = np.zeros(n_f, dtype=bool)
        patches: list[tuple[list[int], float, set[int]]] = []
        for start in range(n_f):
            if vis[start]:
                continue
            comp = [start]
            vis[start] = True
            q = deque([start])
            touches_bdy = False
            patch_nm: set[int] = set()
            while q:
                u = q.popleft()
                for ek in f_ekeys[u]:
                    if ek in bdy_edge_keys:
                        touches_bdy = True
                    elif ek in nm_edge_keys:
                        patch_nm.add(ek)
                for nb in m_adj[u]:
                    if not vis[nb]:
                        vis[nb] = True
                        q.append(nb)
                        comp.append(nb)
            if patch_nm and not touches_bdy:
                patches.append((comp, float(areas[comp].sum()), patch_nm))

        if len(patches) >= 2:
            patches.sort(key=lambda item: item[1])
            total_area = sum(p[1] for p in patches)
            rem_val = dict(edge_valence)
            cand_mask = np.zeros(n_f, dtype=bool)
            cand_comps: list[tuple[list[int], dict[int, int]]] = []
            for comp, p_area, patch_nm in patches[:-1]:
                if p_area >= 0.45 * total_area:
                    continue
                edge_hits: dict[int, int] = {}
                for fi in comp:
                    for ek in f_ekeys[fi]:
                        if ek in patch_nm:
                            edge_hits[ek] = edge_hits.get(ek, 0) + 1
                if all(rem_val.get(ek, 0) - cnt >= 2 for ek, cnt in edge_hits.items()):
                    for ek, cnt in edge_hits.items():
                        rem_val[ek] = rem_val.get(ek, 0) - cnt
                    cand_mask[comp] = True
                    cand_comps.append((comp, edge_hits))

            if cand_comps:
                # Verify enclosure against the remaining outer shell via generalized winding number.
                shell_faces = faces[~cand_mask]
                if len(shell_faces) >= 4:
                    for comp, _ in cand_comps:
                        q_pts = centroids[comp]
                        wn = np.abs(_generalized_winding_number(q_pts, pts, shell_faces))
                        # Strictly enclosed faces have |W| ~= 1.0 (threshold 0.5 cleanly separates inside vs outside)
                        if float(np.median(wn)) >= 0.5:
                            interior_mask[comp] = True

    # Pass B: Disconnected interior fragments (with open boundary or non-manifold edges)
    # strictly enclosed inside a closed manifold outer component.
    live_ids = np.flatnonzero(~interior_mask)
    if len(live_ids) >= 5:
        ltris = wtris[live_ids]
        le = np.vstack([
            np.sort(ltris[:, [0, 1]], axis=1),
            np.sort(ltris[:, [1, 2]], axis=1),
            np.sort(ltris[:, [2, 0]], axis=1),
        ])
        lface = np.tile(np.arange(len(live_ids), dtype=np.int64), 3)
        lkey = le[:, 0] * n_w + le[:, 1]
        lo = np.argsort(lkey)
        lks = lkey[lo]
        _, ls, lc = np.unique(lks, return_index=True, return_counts=True)

        # Build full edge-sharing connected components among remaining faces
        adj_r: list[int] = []
        adj_c: list[int] = []
        for s0, cnt in zip(ls, lc):
            if cnt >= 2:
                f0 = int(lface[lo[s0]])
                for k in range(1, int(cnt)):
                    fk = int(lface[lo[s0 + k]])
                    adj_r.append(f0)
                    adj_c.append(fk)
        n_l = len(live_ids)
        if adj_r:
            g = csr_matrix((np.ones(len(adj_r), dtype=np.int8), (adj_r, adj_c)), shape=(n_l, n_l))
            n_comp, comp_lbl = connected_components(g, directed=False)
        else:
            n_comp, comp_lbl = n_l, np.arange(n_l, dtype=np.int32)

        if n_comp >= 2:
            # Classify each component as closed manifold vs defective (has boundary/non-manifold edges)
            comp_bad = np.zeros(n_comp, dtype=bool)
            for s0, cnt in zip(ls, lc):
                if cnt != 2:
                    for k in range(int(cnt)):
                        comp_bad[comp_lbl[int(lface[lo[s0 + k]])]] = True

            closed_comps = [ci for ci in range(n_comp) if not comp_bad[ci]]
            bad_comps = [ci for ci in range(n_comp) if comp_bad[ci]]
            if closed_comps and bad_comps:
                # Check if any defective component lies strictly inside any larger closed component
                for bci in bad_comps:
                    b_local = np.flatnonzero(comp_lbl == bci)
                    b_global = live_ids[b_local]
                    b_pts = centroids[b_global]
                    b_min, b_max = b_pts.min(axis=0), b_pts.max(axis=0)
                    for cci in closed_comps:
                        c_local = np.flatnonzero(comp_lbl == cci)
                        if len(c_local) < 4:
                            continue
                        c_global = live_ids[c_local]
                        c_faces = faces[c_global]
                        c_verts = pts[np.unique(c_faces)]
                        if np.any(b_min < c_verts.min(axis=0) - 1e-5) or np.any(b_max > c_verts.max(axis=0) + 1e-5):
                            continue
                        wn = np.abs(_generalized_winding_number(b_pts, pts, c_faces))
                        if np.all(wn >= 0.5):
                            interior_mask[b_global] = True
                            break

    return interior_mask


def _try_merge_vertices_by_distance(
    pts: np.ndarray,
    faces: np.ndarray,
    merge_dist: float,
    deg_rel_eps: float,
) -> tuple[np.ndarray, int]:
    """Snap near-coincident 3D vertex positions within `merge_dist` if it heals geometry without regressing topology.

    Returns (updated_pts, merged_cluster_reduction_count). Preserves per-vertex UV/normal slots by only
    snapping 3D coordinates to cluster centroids (leaving attribute arrays untouched).
    """
    if len(pts) < 3 or len(faces) == 0 or merge_dist <= 0:
        return pts, 0

    span = float(max(np.ptp(pts, axis=0).max(), 1e-6))
    eff_dist = max(1e-6, min(float(merge_dist), span * 1e-3))

    # Deduplicate exact 3D positions first so identical UV/hard-normal splits aren't counted as merges
    uniq_pts, inv = np.unique(pts, axis=0, return_inverse=True)
    inv = inv.ravel()
    n_u = len(uniq_pts)
    if n_u < 2:
        return pts, 0

    tree = cKDTree(uniq_pts)
    pairs = tree.query_pairs(r=eff_dist, output_type="ndarray")
    if len(pairs) == 0:
        return pts, 0

    g = csr_matrix(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        shape=(n_u, n_u),
    )
    n_comp, labels = connected_components(g, directed=False)
    n_merged = n_u - n_comp
    if n_merged <= 0:
        return pts, 0

    # Compute cluster centroid for each connected component
    sums = np.zeros((n_comp, 3), dtype=np.float64)
    counts = np.bincount(labels, minlength=n_comp)
    np.add.at(sums, labels, uniq_pts)
    centroids = sums / np.maximum(counts[:, None], 1)

    proposed_pts = pts.copy()
    changed_u = counts[labels] > 1
    if not changed_u.any():
        return pts, 0
    proposed_pts[changed_u[inv]] = centroids[labels[inv[changed_u[inv]]]]

    # Verify merge improves or maintains clean topology (after dropping degenerate & duplicate faces)
    topo_before = _analyze_part_topology(pts, faces, None, deg_rel_eps=deg_rel_eps)
    deg_a, dup_a = _find_degenerate_and_duplicate_masks(proposed_pts, faces, deg_rel_eps=deg_rel_eps)
    live_a = faces[~deg_a & ~dup_a]
    if len(live_a) == 0:
        return pts, 0
    topo_after = _analyze_part_topology(proposed_pts, live_a, None, deg_rel_eps=deg_rel_eps)

    nm_b, bdy_b = len(topo_before["nonManifoldEdges"]), len(topo_before["boundaryEdges"])
    nm_a, bdy_a = len(topo_after["nonManifoldEdges"]), len(topo_after["boundaryEdges"])
    deg_b = int(topo_before["degenerateMask"].sum())
    dup_b = int(topo_before["duplicateMask"].sum())

    # Reject if merge creates new non-manifold edges or new boundary holes
    if nm_a > nm_b or bdy_a > bdy_b:
        return pts, 0
    # Accept if it actually healed a crack/non-manifold edge/degenerate face/near-duplicate face
    improved = (
        (bdy_a < bdy_b)
        or (nm_a < nm_b)
        or (int(deg_a.sum()) > 0 and (len(live_a) < len(faces) or deg_b > 0))
        or (int(dup_a.sum()) > dup_b)
    )
    if not improved:
        return pts, 0

    return proposed_pts, int(n_merged)


def _needs_repair(doc) -> bool:
    """Fast pre-check: returns True if the GLB has any node-scale or topology defect worth attempting to repair."""
    gltf = doc.gltf
    nodes_all = gltf.get("nodes") or []
    if gltf.get("scenes"):
        roots = _get(gltf["scenes"], gltf.get("scene", 0)).get("nodes", [])
    else:
        children = {c for n in nodes_all for c in n.get("children", [])}
        roots = [i for i in range(len(nodes_all)) if i not in children]

    sp_cfg = load_stage_thresholds("scalePivots")
    unit_tol = float(sp_cfg.get("unitScaleTol", 0.001))
    shear_tol = float(sp_cfg.get("maxShear", 0.001))
    topo_cfg = load_stage_thresholds("topology")
    deg_eps = float(topo_cfg.get("degenerateAreaRelEps", 1e-10))

    stack = [(i, np.eye(4)) for i in reversed(roots)]
    visited = set()
    while stack:
        idx, parent = stack.pop()
        if idx in visited:
            continue
        visited.add(idx)
        node = _get(nodes_all, idx)
        local = _node_matrix(node)
        world = parent @ local
        for mat in (local[:3, :3], world[:3, :3]):
            scales, det, shear = _decompose_linear(mat)
            if float(np.max(np.abs(scales - 1.0))) > unit_tol or det <= 0.0 or shear > shear_tol:
                return True
        if "mesh" in node:
            mesh = _get(gltf["meshes"], node["mesh"])
            pts_l, f_l = [], []
            off = 0
            for prim in mesh.get("primitives", []):
                if prim.get("mode", 4) not in (4, 5, 6):
                    continue
                pts, faces = _geometry(doc, prim, world)
                if len(faces) == 0:
                    continue
                pts_l.append(pts)
                f_l.append(faces + off)
                off += len(pts)
            if f_l:
                p_all = np.vstack(pts_l).astype(np.float64)
                f_all = np.vstack(f_l).astype(np.int64)
                span_p = float(max(np.ptp(p_all, axis=0).max(), 1e-6))
                area_eps_p = max(1e-12, deg_eps * (span_p * span_p))
                a, b, c = p_all[f_all[:, 0]], p_all[f_all[:, 1]], p_all[f_all[:, 2]]
                has_zero_area = bool((0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) <= area_eps_p).any())
                topo = _analyze_part_topology(p_all, f_all, None, deg_rel_eps=deg_eps)
                # Count boundary edges on all faces with exact welded coords so valid tiny-edge faces
                # do not spuriously appear as open holes.
                _, w_all, nw_all = _weld_vertices(p_all, max(span_p * 1e-5, 1e-6))
                wt_all = w_all[f_all]
                live_wt = wt_all[(wt_all[:, 0] != wt_all[:, 1]) & (wt_all[:, 1] != wt_all[:, 2]) & (wt_all[:, 2] != wt_all[:, 0])]
                has_real_bdy = False
                if len(live_wt):
                    e_all = np.vstack([
                        np.sort(live_wt[:, [0, 1]], axis=1),
                        np.sort(live_wt[:, [1, 2]], axis=1),
                        np.sort(live_wt[:, [2, 0]], axis=1),
                    ])
                    _, e_cnt = np.unique(e_all[:, 0] * nw_all + e_all[:, 1], return_counts=True)
                    has_real_bdy = bool((e_cnt == 1).any())
                if (
                    has_zero_area
                    or topo["duplicateMask"].any()
                    or topo["interiorMask"].any()
                    or len(topo["nonManifoldEdges"]) > 0
                    or has_real_bdy
                ):
                    return True
        for ch in reversed(node.get("children", [])):
            stack.append((ch, world))
    return False


def _format_repair_notice(entry: dict[str, Any]) -> str:
    rtype = entry["type"]
    part = entry["part"]
    if rtype == "apply_node_scale":
        return tr(
            "自动修复 · 部件 {part}：已应用非单位节点缩放 {scale}",
            part=part,
            scale=entry["originalScale"],
        )
    if rtype == "merge_vertices":
        return tr(
            "自动修复 · 部件 {part}：已按 {dist}m 阈值合并 {count} 处临近顶点",
            part=part,
            dist=entry["mergeDistanceMeters"],
            count=entry["mergedVertices"],
        )
    if rtype == "remove_degenerate_faces":
        return tr(
            "自动修复 · 部件 {part}：已移除 {count} 个退化三角面",
            part=part,
            count=entry["count"],
        )
    if rtype == "remove_duplicate_faces":
        return tr(
            "自动修复 · 部件 {part}：已移除 {count} 个重复三角面",
            part=part,
            count=entry["count"],
        )
    if rtype == "remove_interior_faces":
        return tr(
            "自动修复 · 部件 {part}：已移除封闭外壳内的 {count} 个内部面",
            part=part,
            count=entry["count"],
        )
    return tr("自动修复 · 部件 {part}：{rtype}", part=part, rtype=rtype)


def repair_glb_geometry(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    merge_dist: float | None = None,
) -> dict[str, Any]:
    """Attempt safe, look-preserving repairs on a static GLB.

    If no repairable defects exist (or nothing could be safely repaired), does not rewrite
    the file and returns `repaired=False` with `path=str(src_path)`.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    doc = _load_glb(src)
    gltf = doc.gltf

    # Do not mutate animated/skinned/GPU-instanced assets here
    if gltf.get("skins") or gltf.get("animations"):
        return {"repaired": False, "path": str(src), "repairs": [], "notices": []}
    if any(
        "EXT_mesh_gpu_instancing" in (n.get("extensions") or {})
        for n in (gltf.get("nodes") or [])
    ):
        return {"repaired": False, "path": str(src), "repairs": [], "notices": []}
    if not _needs_repair(doc):
        return {"repaired": False, "path": str(src), "repairs": [], "notices": []}

    sp_cfg = load_stage_thresholds("scalePivots")
    unit_tol = float(sp_cfg.get("unitScaleTol", 0.001))
    shear_tol = float(sp_cfg.get("maxShear", 0.001))
    topo_cfg = load_stage_thresholds("topology")
    deg_eps = float(topo_cfg.get("degenerateAreaRelEps", 1e-10))
    eff_merge_cfg = float(merge_dist if merge_dist is not None else topo_cfg.get("repairMergeDistanceMeters", 0.0001))

    result_doc = deepcopy(doc)
    rgltf = result_doc.gltf
    nodes_all = rgltf.get("nodes") or []
    meshes_all = rgltf.get("meshes") or []
    if rgltf.get("scenes"):
        roots = _get(rgltf["scenes"], rgltf.get("scene", 0)).get("nodes", [])
    else:
        children = {c for n in nodes_all for c in n.get("children", [])}
        roots = [i for i in range(len(nodes_all)) if i not in children]

    repairs: list[dict[str, Any]] = []
    mesh_bake: dict[int, np.ndarray] = {}
    mesh_part_name: dict[int, str] = {}
    mesh_use_count: dict[int, int] = {}
    for n in nodes_all:
        if "mesh" in n:
            mi = int(n["mesh"])
            mesh_use_count[mi] = mesh_use_count.get(mi, 0) + 1

    # ------------------------------------------------------------------
    # Step 1: Apply node scale top-down (preserving world pivots & transforms)
    # ------------------------------------------------------------------
    # Keep track of original mesh index for each (possibly cloned) mesh so we decode from `doc`
    mesh_orig_idx: dict[int, int] = {i: i for i in range(len(meshes_all))}
    claimed_meshes: set[int] = set()

    def _visit_scale(node_idx: int, s_in: np.ndarray, visited_nodes: set[int]) -> None:
        if node_idx in visited_nodes:
            return
        visited_nodes.add(node_idx)
        node = _get(nodes_all, node_idx)
        name = node.get("name") or f"Node_{node_idx}"
        local = _node_matrix(node)
        local_scales, local_det, local_shear = _decompose_linear(local[:3, :3])
        comb_L = s_in @ local[:3, :3]
        comb_t = s_in @ local[:3, 3]
        scales, det, shear = _decompose_linear(comb_L)

        # Singular / zero scale cannot be repaired safely without destroying geometry
        if float(scales.min()) < 1e-6 or abs(det) < 1e-12:
            return

        s_in_non_id = not np.allclose(s_in, np.eye(3), atol=1e-7)
        node_bad = (
            float(np.max(np.abs(local_scales - 1.0))) > unit_tol
            or local_det <= 0.0
            or local_shear > shear_tol
        )
        comb_bad = (
            float(np.max(np.abs(scales - 1.0))) > unit_tol
            or det <= 0.0
            or shear > shear_tol
            or s_in_non_id
        )

        next_s = np.eye(3, dtype=np.float64)
        if comb_bad:
            if np.max(np.abs(comb_L - np.diag(np.diag(comb_L)))) < 1e-7:
                # Diagonal scale/reflection with no rotation: keep node rotation identity
                R = np.eye(3, dtype=np.float64)
                S_bake = comb_L.copy()
            else:
                U, _, Vt = np.linalg.svd(comb_L)
                R = U @ Vt
                if float(np.linalg.det(R)) < 0.0:
                    U[:, -1] *= -1.0
                    R = U @ Vt
                S_bake = R.T @ comb_L

            node.pop("matrix", None)
            node.pop("scale", None)
            if float(np.linalg.norm(comb_t)) > 1e-9 or "translation" in node:
                node["translation"] = [float(v) for v in comb_t]
            if float(np.max(np.abs(R - np.eye(3)))) > 1e-6:
                quat = Rotation.from_matrix(R).as_quat()
                node["rotation"] = [float(v) for v in quat]
            else:
                node.pop("rotation", None)

            if node_bad:
                repairs.append({
                    "type": "apply_node_scale",
                    "part": name,
                    "originalScale": [round(float(v), 4) for v in local_scales],
                    "det": round(float(local_det), 4),
                    "shear": round(float(local_shear), 4),
                })
            next_s = S_bake

        if "mesh" in node:
            mi = int(node["mesh"])
            if comb_bad and mi in claimed_meshes:
                # Clone mesh descriptor so baking scale into this instance does not alter siblings
                new_mi = len(meshes_all)
                meshes_all.append(deepcopy(meshes_all[mi]))
                mesh_orig_idx[new_mi] = mesh_orig_idx[mi]
                node["mesh"] = new_mi
                mi = new_mi
            claimed_meshes.add(mi)
            mesh_part_name.setdefault(mi, name)
            if comb_bad:
                mesh_bake[mi] = next_s

        for ch in node.get("children", []):
            _visit_scale(ch, next_s, visited_nodes)

    vis_s: set[int] = set()
    for r in roots:
        _visit_scale(r, np.eye(3, dtype=np.float64), vis_s)

    # ------------------------------------------------------------------
    # Step 2-4: Per-mesh decode, scale bake, vertex merge, duplicate & interior removal
    # ------------------------------------------------------------------
    repaired_meshes_data: dict[int, list[dict[str, Any]]] = {}
    any_mesh_changed = bool(mesh_bake)

    for mi, mdesc in enumerate(meshes_all):
        orig_mi = mesh_orig_idx[mi]
        orig_mesh = doc.gltf["meshes"][orig_mi]
        part_name = mesh_part_name.get(mi) or mdesc.get("name") or f"Mesh_{mi}"
        prims_decoded: list[dict[str, Any]] = []
        unsupported = False
        for pi, prim in enumerate(orig_mesh.get("primitives", [])):
            if prim.get("mode", 4) not in (4, 5, 6) or prim.get("targets") or prim.get("extensions"):
                unsupported = True
                break
            pos, faces = _geometry(doc, prim, np.eye(4))
            pos = pos.astype(np.float64)
            faces = faces.astype(np.int64)
            attrs: dict[str, np.ndarray] = {"POSITION": pos}
            for key, acc_idx in prim["attributes"].items():
                if key == "POSITION":
                    continue
                vals = _read_accessor(doc, acc_idx)
                if vals.ndim != 2 or len(vals) != len(pos):
                    unsupported = True
                    break
                attrs[key] = vals.astype(np.float64)
            if unsupported:
                break
            prims_decoded.append({
                "prim_index": pi,
                "prim_desc": deepcopy(prim),
                "attrs": attrs,
                "faces": faces,
            })

        if unsupported or not prims_decoded:
            return {"repaired": False, "path": str(src), "repairs": [], "notices": []}

        # Bake node scale matrix into mesh geometry if applicable
        if mi in mesh_bake:
            S_bake = mesh_bake[mi]
            det_s = float(np.linalg.det(S_bake))
            inv_t = np.linalg.inv(S_bake).T
            for pd in prims_decoded:
                pd["attrs"]["POSITION"] = pd["attrs"]["POSITION"] @ S_bake.T
                if "NORMAL" in pd["attrs"]:
                    nrm = pd["attrs"]["NORMAL"] @ inv_t.T
                    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
                    pd["attrs"]["NORMAL"] = np.where(nlen > 1e-12, nrm / np.maximum(nlen, 1e-12), pd["attrs"]["NORMAL"])
                if "TANGENT" in pd["attrs"]:
                    tan = pd["attrs"]["TANGENT"].copy()
                    txyz = tan[:, :3] @ S_bake.T
                    tlen = np.linalg.norm(txyz, axis=1, keepdims=True)
                    tan[:, :3] = np.where(tlen > 1e-12, txyz / np.maximum(tlen, 1e-12), tan[:, :3])
                    if det_s < 0.0:
                        tan[:, 3] *= -1.0
                    pd["attrs"]["TANGENT"] = tan
                if det_s < 0.0:
                    pd["faces"] = pd["faces"][:, [0, 2, 1]]

        # Combine primitives for unified geometric topology repair
        starts = [0]
        pos_list, faces_list, prim_of_face_list = [], [], []
        for pi, pd in enumerate(prims_decoded):
            n_v = len(pd["attrs"]["POSITION"])
            pos_list.append(pd["attrs"]["POSITION"])
            faces_list.append(pd["faces"] + starts[-1])
            prim_of_face_list.append(np.full(len(pd["faces"]), pi, dtype=np.int64))
            starts.append(starts[-1] + n_v)
        all_pos = np.vstack(pos_list)
        all_faces = np.vstack(faces_list)
        prim_of_face = np.concatenate(prim_of_face_list)

        if len(all_faces) == 0:
            repaired_meshes_data[mi] = prims_decoded
            continue

        # Check whether topology on this mesh needs repair
        span0 = float(max(np.ptp(all_pos, axis=0).max(), 1e-6))
        area_eps0 = max(1e-12, deg_eps * (span0 * span0))
        a0, b0, c0 = all_pos[all_faces[:, 0]], all_pos[all_faces[:, 1]], all_pos[all_faces[:, 2]]
        has_zero_area0 = bool((0.5 * np.linalg.norm(np.cross(b0 - a0, c0 - a0), axis=1) <= area_eps0).any())
        topo0 = _analyze_part_topology(all_pos, all_faces, None, deg_rel_eps=deg_eps)
        has_topo_issue = bool(
            has_zero_area0
            or topo0["duplicateMask"].any()
            or topo0["interiorMask"].any()
            or len(topo0["nonManifoldEdges"]) > 0
            or len(topo0["boundaryEdges"]) > 0
        )

        mesh_changed = mi in mesh_bake
        if has_topo_issue:
            # Step 2: Merge vertices by a small distance
            merged_pos, n_merged = _try_merge_vertices_by_distance(all_pos, all_faces, eff_merge_cfg, deg_eps)
            if n_merged > 0:
                all_pos = merged_pos
                span_m = float(max(np.ptp(all_pos, axis=0).max(), 1e-6))
                used_dist = max(1e-6, min(eff_merge_cfg, span_m * 1e-3))
                repairs.append({
                    "type": "merge_vertices",
                    "part": part_name,
                    "mergedVertices": n_merged,
                    "mergeDistanceMeters": round(used_dist, 6),
                })
                mesh_changed = True
                # Propagate snapped positions back into each primitive's POSITION array
                for pi, pd in enumerate(prims_decoded):
                    pd["attrs"]["POSITION"] = all_pos[starts[pi] : starts[pi + 1]]

            # Step 3: Remove degenerate and duplicate faces
            deg_mask, dup_mask = _find_degenerate_and_duplicate_masks(all_pos, all_faces, deg_rel_eps=deg_eps)
            n_deg = int(deg_mask.sum())
            n_dup = int(dup_mask.sum())
            keep_mask = ~deg_mask & ~dup_mask
            if (n_deg > 0 or n_dup > 0) and keep_mask.any():
                all_faces = all_faces[keep_mask]
                prim_of_face = prim_of_face[keep_mask]
                if n_deg > 0:
                    repairs.append({"type": "remove_degenerate_faces", "part": part_name, "count": n_deg})
                if n_dup > 0:
                    repairs.append({"type": "remove_duplicate_faces", "part": part_name, "count": n_dup})
                mesh_changed = True

            # Step 4: Remove interior faces enclosed by a closed shell (iteratively up to 3 passes)
            total_int_removed = 0
            for _ in range(3):
                int_mask = _find_enclosed_interior_mask(all_pos, all_faces, deg_rel_eps=deg_eps)
                n_int = int(int_mask.sum())
                if n_int == 0 or int_mask.all():
                    break
                all_faces = all_faces[~int_mask]
                prim_of_face = prim_of_face[~int_mask]
                total_int_removed += n_int
            if total_int_removed > 0:
                repairs.append({"type": "remove_interior_faces", "part": part_name, "count": total_int_removed})
                mesh_changed = True

            # Split surviving faces back into per-primitive local face arrays
            if mesh_changed:
                new_prims: list[dict[str, Any]] = []
                for pi, pd in enumerate(prims_decoded):
                    sel = prim_of_face == pi
                    if not sel.any():
                        continue
                    local_f = all_faces[sel] - starts[pi]
                    used, reindexed = np.unique(local_f, return_inverse=True)
                    pd["attrs"] = {k: v[used] for k, v in pd["attrs"].items()}
                    pd["faces"] = reindexed.reshape(-1, 3)
                    new_prims.append(pd)
                if new_prims:
                    prims_decoded = new_prims

        if mesh_changed:
            any_mesh_changed = True
        repaired_meshes_data[mi] = prims_decoded

    if not any_mesh_changed or not repairs:
        return {"repaired": False, "path": str(src), "repairs": [], "notices": []}

    # ------------------------------------------------------------------
    # Step 5: Re-encode repaired GLB preserving all images, materials, textures, samplers, extras
    # ------------------------------------------------------------------
    writer = _GLB()
    for mi, mdesc in enumerate(meshes_all):
        new_prim_descs = []
        for pd in repaired_meshes_data[mi]:
            pdesc = pd["prim_desc"]
            pdesc["mode"] = 4
            pdesc["attributes"] = {}
            for key, vals in pd["attrs"].items():
                pdesc["attributes"][key] = writer.array(
                    vals, f"VEC{vals.shape[1]}", key == "POSITION"
                )
            pdesc["indices"] = writer.array(pd["faces"].ravel(), "SCALAR")
            new_prim_descs.append(pdesc)
        mdesc["primitives"] = new_prim_descs

    for image in rgltf.get("images", []):
        if "bufferView" in image:
            view = _get(doc.gltf["bufferViews"], image["bufferView"])
            data = _get_buffer_bytes(doc, view["buffer"])
            offset, size = view.get("byteOffset", 0), view["byteLength"]
            image["bufferView"] = writer.view(data[offset : offset + size])

    result_doc.bin_data = writer.data
    rgltf.update(
        buffers=[{"byteLength": len(writer.data)}],
        bufferViews=writer.views,
        accessors=writer.accessors,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(_dump_glb(result_doc))

    notices = [_format_repair_notice(r) for r in repairs]
    return {
        "repaired": True,
        "path": str(dst),
        "repairs": repairs,
        "notices": notices,
    }
