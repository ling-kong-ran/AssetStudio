"""Per-stage quality checks for the 3D model delivery pipeline.

All numeric thresholds are read from `core_daemon/data/game_budgets.json` under `stageQuality`.
Each stage check returns a structured dict:
  {
    "stage": "<name>",
    "passed": bool,
    "checks": [
      {"name": str, "passed": bool, "value": float | int | str, "threshold": str, "detail": str},
      ...
    ],
    "metrics": {...},
    "defects": [str, ...],
  }
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .motion_edit import _load_glb


def load_stage_thresholds(stage: str | None = None) -> dict[str, Any]:
    """Read `stageQuality` thresholds from `core_daemon/data/game_budgets.json`."""
    p = Path(__file__).resolve().parent / "data" / "game_budgets.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    sq = dict(data.get("stageQuality") or {})
    if stage is None:
        return sq
    return dict(sq.get(stage) or {})


def _decompose_linear(mat3: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (axis_scales[3], determinant, max_column_shear) of a 3x3 linear transform."""
    cols = mat3.T  # shape (3, 3), each row is a transformed basis vector
    scales = np.linalg.norm(cols, axis=1)
    det = float(np.linalg.det(mat3))
    normed = cols / np.maximum(scales[:, None], 1e-12)
    dots = [
        abs(float(np.dot(normed[0], normed[1]))),
        abs(float(np.dot(normed[1], normed[2]))),
        abs(float(np.dot(normed[2], normed[0]))),
    ]
    return scales, det, max(dots)


def _point_to_aabb_distance(point: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    clamped = np.minimum(np.maximum(point, lo), hi)
    return float(np.linalg.norm(point - clamped))


def _point_to_line_distance(point: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> float:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return float(np.linalg.norm(point - origin))
    ax = ax / n
    rel = point - origin
    perp = rel - float(np.dot(rel, ax)) * ax
    return float(np.linalg.norm(perp))


def check_scale_and_pivots(
    glb_path: str | Path,
    *,
    expected_engine: str = "gltf",
    joints: list[dict[str, Any]] | dict[str, dict[str, Any]] | None = None,
    expected_longest: float | None = None,
    expected_tallest_axis: str | None = None,
    require_grounded: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 1: Verify metre scale, unit node transforms, up/forward axis expectations, and part pivots.

    Works directly on a glTF/GLB file using the same scene-graph traversal as `delivery_audit`.
    """
    from .delivery_audit import _geometry, _get, _instances

    cfg = {**load_stage_thresholds("scalePivots"), **(thresholds or {})}
    unit_tol = float(cfg.get("unitScaleTol", 0.001))
    shear_tol = float(cfg.get("maxShear", 0.001))
    ground_tol = float(cfg.get("groundContactTolMeters", 0.05))
    pivot_abs_tol = float(cfg.get("pivotBoxAbsTolMeters", 0.05))
    pivot_rel_tol = float(cfg.get("pivotBoxRelTol", 0.25))
    pivot_axis_tol = float(cfg.get("pivotAxisTolMeters", 0.02))
    engine_axes = cfg.get("engineAxes") or {}

    doc = _load_glb(Path(glb_path))
    gltf = doc.gltf

    # Inspect every node in the active scene (including non-mesh parent nodes) for non-unit scale / shear.
    nodes_all = gltf.get("nodes") or []
    if gltf.get("scenes"):
        roots = _get(gltf["scenes"], gltf.get("scene", 0)).get("nodes", [])
    else:
        children = {c for n in nodes_all for c in n.get("children", [])}
        roots = [i for i in range(len(nodes_all)) if i not in children]

    non_unit_nodes: list[dict[str, Any]] = []
    max_scale_err = 0.0
    max_shear_seen = 0.0
    any_negative_det = False

    from .draft_views import _matrix as _node_matrix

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
        name = node.get("name") or f"Node_{idx}"

        for space, mat in (("local", local[:3, :3]), ("world", world[:3, :3])):
            scales, det, shear = _decompose_linear(mat)
            s_err = float(np.max(np.abs(scales - 1.0)))
            max_scale_err = max(max_scale_err, s_err)
            max_shear_seen = max(max_shear_seen, shear)
            if det < 0:
                any_negative_det = True
            if s_err > unit_tol or det <= 0 or shear > shear_tol:
                non_unit_nodes.append({
                    "name": name,
                    "space": space,
                    "scale": [round(float(v), 5) for v in scales],
                    "det": round(det, 5),
                    "shear": round(shear, 5),
                })
                break

        for ch in reversed(node.get("children", [])):
            stack.append((ch, world))

    # Inspect mesh instances for world bounds and part pivots.
    part_rows: list[dict[str, Any]] = []
    scene_lo = np.full(3, np.inf)
    scene_hi = np.full(3, -np.inf)

    for idx, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        part_lo = np.full(3, np.inf)
        part_hi = np.full(3, -np.inf)
        has_pts = False
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            used = pts[np.unique(faces)]
            part_lo = np.minimum(part_lo, used.min(axis=0))
            part_hi = np.maximum(part_hi, used.max(axis=0))
            has_pts = True
        if not has_pts:
            continue
        scene_lo = np.minimum(scene_lo, part_lo)
        scene_hi = np.maximum(scene_hi, part_hi)
        part_size = part_hi - part_lo
        part_longest = float(part_size.max())
        pivot = world[:3, 3].astype(np.float64)
        box_dist = _point_to_aabb_distance(pivot, part_lo, part_hi)
        box_limit = max(pivot_abs_tol, pivot_rel_tol * part_longest)
        name = node.get("name") or mesh.get("name") or f"Mesh_{idx}"
        part_rows.append({
            "name": name,
            "pivot": [round(float(v), 5) for v in pivot],
            "boundsMin": [round(float(v), 5) for v in part_lo],
            "boundsMax": [round(float(v), 5) for v in part_hi],
            "partLongest": round(part_longest, 5),
            "pivotToBoxDist": round(box_dist, 5),
            "pivotBoxLimit": round(box_limit, 5),
            "pivotOutsideBox": box_dist > box_limit,
        })

    if not part_rows:
        raise ValueError("GLB has no renderable mesh geometry for scale/pivot check")

    size = scene_hi - scene_lo
    longest = float(size.max())
    min_y = float(scene_lo[1])
    tallest_idx = int(np.argmax(size))
    tallest_axis = ("X", "Y", "Z")[tallest_idx]

    # Joint pivot-on-axis checks when joint specs are provided
    joint_map: dict[str, dict[str, Any]] = {}
    if isinstance(joints, dict):
        joint_map = {k: dict(v) for k, v in joints.items()}
    elif isinstance(joints, list):
        for r in joints:
            if isinstance(r, dict) and r.get("name"):
                joint_map[str(r["name"])] = dict(r)

    pivot_axis_violations: list[dict[str, Any]] = []
    worst_axis_dist = 0.0
    for row in part_rows:
        jspec = joint_map.get(row["name"])
        if not jspec or jspec.get("type") not in ("hinge", "spin"):
            continue
        origin = jspec.get("origin")
        axis = jspec.get("axis")
        if origin is None or axis is None:
            continue
        if isinstance(axis, str):
            ax_vec = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}.get(axis.upper())
        else:
            ax_vec = list(axis)
        if not ax_vec:
            continue
        d_axis = _point_to_line_distance(
            np.asarray(row["pivot"], dtype=np.float64),
            np.asarray(origin, dtype=np.float64),
            np.asarray(ax_vec, dtype=np.float64),
        )
        row["pivotToJointAxisDist"] = round(d_axis, 5)
        worst_axis_dist = max(worst_axis_dist, d_axis)
        if d_axis > pivot_axis_tol:
            pivot_axis_violations.append({
                "name": row["name"],
                "pivot": row["pivot"],
                "jointOrigin": list(origin),
                "distanceMeters": round(d_axis, 5),
                "limitMeters": pivot_axis_tol,
            })

    # Also check shared-origin collapse for multi-part models where parts are away from world origin
    bad_box_pivots = [r for r in part_rows if r["pivotOutsideBox"]]
    worst_box_dist = max((r["pivotToBoxDist"] for r in part_rows), default=0.0)

    # Build structured checks
    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    # 1. Unit scale & no shear / reflection
    unit_ok = (len(non_unit_nodes) == 0) and (not any_negative_det)
    checks.append({
        "name": "unit_scale",
        "passed": unit_ok,
        "value": round(max(max_scale_err, max_shear_seen), 5),
        "threshold": f"|s-1|<={unit_tol}, shear<={shear_tol}, det>0",
        "detail": (
            "all nodes unit scale"
            if unit_ok
            else f"{len(non_unit_nodes)} node(s) non-unit/sheared/negative: "
            + ", ".join(f"{n['name']}({n['scale']})" for n in non_unit_nodes[:4])
        ),
    })
    if not unit_ok:
        defects.append(checks[-1]["detail"])

    # 2. The size that was asked for. An object can have any size, so without one there is nothing to hold it to.
    metre_ok, metre_thr = True, "any size"
    if expected_longest is not None and expected_longest > 0:
        metre_ok = abs(longest - expected_longest) / expected_longest <= 0.05
        metre_thr = f"{expected_longest:.3f}m ±5%"
    checks.append({
        "name": "metre_bounds",
        "passed": metre_ok,
        "value": round(longest, 4),
        "threshold": metre_thr,
        "detail": f"longest={longest:.4f}m, size={[round(float(v), 4) for v in size]}",
    })
    if not metre_ok:
        defects.append(f"longest extent {longest:.4f}m outside {metre_thr}")

    # 3. Up-axis & ground contact (+Y up in glTF)
    eng_spec = engine_axes.get(expected_engine.lower(), engine_axes.get("gltf", {"up": "+Y", "forward": "-Z"}))
    ground_ok = (abs(min_y) <= ground_tol) if require_grounded else True
    axis_ok = True
    if expected_tallest_axis is not None:
        axis_ok = (tallest_axis == expected_tallest_axis.upper())
    up_ok = ground_ok and axis_ok
    up_detail_parts = [f"min_y={min_y:.4f}m", f"tallest={tallest_axis}", f"target={expected_engine}({eng_spec.get('up')}/{eng_spec.get('forward')})"]
    if not ground_ok:
        up_detail_parts.append(f"off-ground |min_y|>{ground_tol}m")
    if not axis_ok:
        up_detail_parts.append(f"expected tallest {expected_tallest_axis}, got {tallest_axis}")
    checks.append({
        "name": "axes_and_grounding",
        "passed": up_ok,
        "value": round(abs(min_y), 4),
        "threshold": f"|min_y|<={ground_tol}m" + (f", tallest={expected_tallest_axis}" if expected_tallest_axis else ""),
        "detail": "; ".join(up_detail_parts),
    })
    if not up_ok:
        defects.append("; ".join(up_detail_parts))

    # 4. Part pivots (proximity to part bounds & joint turn axis)
    pivots_ok = (len(bad_box_pivots) == 0) and (len(pivot_axis_violations) == 0)
    worst_pivot_metric = round(max(worst_box_dist, worst_axis_dist), 4)
    piv_detail_parts = []
    if bad_box_pivots:
        piv_detail_parts.append(
            "outside part bounds: "
            + ", ".join(f"{r['name']}({r['pivotToBoxDist']:.3f}m>{r['pivotBoxLimit']:.3f}m)" for r in bad_box_pivots[:4])
        )
    if pivot_axis_violations:
        piv_detail_parts.append(
            "off joint axis: "
            + ", ".join(f"{v['name']}({v['distanceMeters']:.3f}m>{v['limitMeters']:.3f}m)" for v in pivot_axis_violations[:4])
        )
    checks.append({
        "name": "part_pivots",
        "passed": pivots_ok,
        "value": worst_pivot_metric,
        "threshold": f"box_dist<=max({pivot_abs_tol}m,{pivot_rel_tol:.0%}*len), axis_dist<={pivot_axis_tol}m",
        "detail": "all part pivots within bounds/axes" if pivots_ok else "; ".join(piv_detail_parts),
    })
    if not pivots_ok:
        defects.append(checks[-1]["detail"])

    return {
        "stage": "scale_pivots",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "boundsMin": [round(float(v), 5) for v in scene_lo],
            "boundsMax": [round(float(v), 5) for v in scene_hi],
            "size": [round(float(v), 5) for v in size],
            "longestMeters": round(longest, 5),
            "minY": round(min_y, 5),
            "tallestAxis": tallest_axis,
            "maxScaleError": round(max_scale_err, 5),
            "maxShear": round(max_shear_seen, 5),
            "anyNegativeDet": any_negative_det,
            "nonUnitNodes": non_unit_nodes,
            "partCount": len(part_rows),
            "parts": part_rows,
            "pivotAxisViolations": pivot_axis_violations,
            "expectedEngine": expected_engine,
            "engineConvention": eng_spec,
        },
    }


def _closed_winding(points, faces, welded, edge_order):
    """Reuse proven degree-two edges. Fall back on any winding ambiguity."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    count = len(faces)
    # Half-edges were stacked as 01, 12, 20 in the valence pass.
    direction = (welded < np.roll(welded, -1, axis=1)).T.ravel()
    left, right = edge_order[::2], edge_order[1::2]
    if np.any(direction[left] == direction[right]):
        return None
    # Consistent winding gives one parity per connected shell. Use face
    # adjacency so two shells touching only at a point stay independent.
    adjacency = csr_matrix(
        (np.ones(len(left), dtype=np.uint8), (left % count, right % count)), shape=(count, count)
    )
    _, shells = connected_components(adjacency, directed=False)
    if np.bincount(shells).min() < 4:
        return None
    a, b, c = (points - points.mean(axis=0))[faces].transpose(1, 0, 2)
    contributions = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = np.bincount(shells, contributions)
    noise = np.bincount(shells, np.abs(contributions)) * 1e-10
    if not np.isfinite(volume).all() or np.any(np.abs(volume) <= 1e-12 + noise):
        return None
    return volume[shells] < 0


def _analyze_part_topology(
    points: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None,
    *,
    deg_rel_eps: float = 1e-10,
) -> dict[str, Any]:
    """Analyze one mesh part's welded triangle topology and return defect masks for checks & overlays."""
    from collections import Counter, deque

    from .delivery_diagnostics import _check_face_orientation

    n_f = len(faces)
    if n_f == 0 or len(points) == 0:
        return {
            "triangles": 0,
            "degenerateMask": np.zeros(0, dtype=bool),
            "duplicateMask": np.zeros(0, dtype=bool),
            "interiorMask": np.zeros(0, dtype=bool),
            "inwardMask": np.zeros(0, dtype=bool),
            "boundaryEdges": np.zeros((0, 2), dtype=np.int64),
            "nonManifoldEdges": np.zeros((0, 2), dtype=np.int64),
            "weldedPoints": np.zeros((0, 3), dtype=np.float64),
            "isClosed": False,
        }

    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    span = float(max(np.ptp(pts, axis=0).max(), 1e-6))
    area_eps = max(1e-12, deg_rel_eps * (span * span))
    edge_eps = max(1e-8, 1e-6 * span)

    # 1. Degenerate / zero-area / collapsed-edge faces
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    l0 = np.linalg.norm(b - a, axis=1)
    l1 = np.linalg.norm(c - b, axis=1)
    l2 = np.linalg.norm(a - c, axis=1)
    min_edge = np.minimum(np.minimum(l0, l1), l2)
    degenerate_mask = (areas <= area_eps) | (min_edge <= edge_eps) | ~np.isfinite(areas)

    # Weld vertices geometrically (so UV/hard-edge splits don't look like open boundaries)
    weld_eps = max(span * 1e-5, 1e-6)
    quantized = np.rint(pts / weld_eps).astype(np.int64)
    # Each dimension spans <= 100001 grid cells by construction. A
    # 60-bit scalar preserves lexicographic order without sorting records.
    shifted = quantized - quantized.min(axis=0)
    if shifted.min() >= 0 and shifted.max() < 1 << 20:
        keys = shifted @ np.array([1 << 40, 1 << 20, 1], np.int64)
        _, first_idx, weld = np.unique(keys, return_index=True, return_inverse=True)
    else:
        _, first_idx, weld = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    wpts = pts[first_idx]
    wtris = weld[tris]
    n_w = len(wpts)

    # Faces that collapse after welding are also degenerate
    degenerate_mask |= (wtris[:, 0] == wtris[:, 1]) | (wtris[:, 1] == wtris[:, 2]) | (wtris[:, 2] == wtris[:, 0])

    # 2. Duplicate faces (same 3 welded vertices appearing > 1 time among non-degenerate faces)
    duplicate_mask = np.zeros(n_f, dtype=bool)
    live_ids = np.flatnonzero(~degenerate_mask)
    if len(live_ids):
        sorted_v = np.sort(wtris[live_ids], axis=1)
        fkeys = (sorted_v[:, 0] * n_w + sorted_v[:, 1]) * n_w + sorted_v[:, 2]
        order = np.argsort(fkeys)
        skeys = fkeys[order]
        is_dup = np.zeros(len(skeys), dtype=bool)
        is_dup[1:] = skeys[1:] == skeys[:-1]
        if is_dup.any():
            duplicate_mask[live_ids[order[is_dup]]] = True

    # Work on unique, non-degenerate faces for edge valence, interior partitions, and orientation
    unique_ids = np.flatnonzero(~degenerate_mask & ~duplicate_mask)
    interior_mask = np.zeros(n_f, dtype=bool)
    boundary_edges_w = np.zeros((0, 2), dtype=np.int64)
    non_manifold_edges_w = np.zeros((0, 2), dtype=np.int64)

    if len(unique_ids):
        utris = wtris[unique_ids]
        e01 = np.sort(utris[:, [0, 1]], axis=1)
        e12 = np.sort(utris[:, [1, 2]], axis=1)
        e20 = np.sort(utris[:, [2, 0]], axis=1)
        all_e = np.vstack([e01, e12, e20])
        face_of_e = np.tile(np.arange(len(unique_ids), dtype=np.int64), 3)
        ekey = all_e[:, 0] * n_w + all_e[:, 1]
        e_ord = np.argsort(ekey)
        ekey_s = ekey[e_ord]
        _, e_starts, e_counts = np.unique(ekey_s, return_index=True, return_counts=True)

        # Map each unique edge to its incident unique-face indices
        nm_edge_keys = set(ekey_s[e_starts[e_counts > 2]].tolist())
        bdy_edge_keys = set(ekey_s[e_starts[e_counts == 1]].tolist())

        # 3. Interior partition faces: face patches bounded solely by non-manifold edges (zero boundary edges)
        # whose removal lowers their bounding edges toward valence 2 and whose area is smaller than the shell.
        # A patch that has two faces at every one of its edges is closed on its own: a separate solid that touches
        # another one along an edge. Neither its faces nor the edges where only such solids meet are defects.
        if nm_edge_keys:
            # Build manifold-only adjacency (edges with count == 2) among unique_ids
            m_adj: list[list[int]] = [[] for _ in range(len(unique_ids))]
            man_idx = np.flatnonzero(e_counts == 2)
            for mi in man_idx:
                s0 = int(e_starts[mi])
                fa = int(face_of_e[e_ord[s0]])
                fb = int(face_of_e[e_ord[s0 + 1]])
                if fa != fb:
                    m_adj[fa].append(fb)
                    m_adj[fb].append(fa)

            # Precompute edge keys per face
            f_ekeys = [
                (int(ekey[i]), int(ekey[i + len(unique_ids)]), int(ekey[i + 2 * len(unique_ids)]))
                for i in range(len(unique_ids))
            ]
            # Edge count lookup for non-manifold edges
            edge_valence = {int(ekey_s[e_starts[i]]): int(e_counts[i]) for i in np.flatnonzero(e_counts > 2)}

            vis = np.zeros(len(unique_ids), dtype=bool)
            patches: list[tuple[list[int], float, set[int], bool]] = []
            solid = np.zeros(len(unique_ids), dtype=bool)
            for start in range(len(unique_ids)):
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
                    at_edge = Counter(ek for fi in comp for ek in f_ekeys[fi] if ek in patch_nm)
                    if all(count == 2 for count in at_edge.values()):
                        solid[comp] = True
                        continue
                    p_area = float(areas[unique_ids[comp]].sum())
                    patches.append((comp, p_area, patch_nm, touches_bdy))

            # Identify interior partitions: when multiple closed-boundary patches meet along nm edges,
            # smaller patches whose centroids lie strictly inside the bounding box of the enclosing shell
            # (and whose removal leaves remaining valence >= 2 on all bounding edges) are interior walls!
            if len(patches) >= 2:
                # Sort ascending by area; keep largest outer shell patches, flag smaller internal partitions
                patches.sort(key=lambda item: item[1])
                total_shell_area = sum(p[1] for p in patches)
                rem_val = dict(edge_valence)
                for comp, p_area, patch_nm, _ in patches[:-1]:
                    if p_area >= 0.45 * total_shell_area:
                        continue
                    # Check removing this patch leaves every bounding nm edge with valence >= 2
                    edge_hits: dict[int, int] = {}
                    for fi in comp:
                        for ek in f_ekeys[fi]:
                            if ek in patch_nm:
                                edge_hits[ek] = edge_hits.get(ek, 0) + 1
                    if all(rem_val.get(ek, 0) - cnt >= 2 for ek, cnt in edge_hits.items()):
                        for ek, cnt in edge_hits.items():
                            rem_val[ek] = rem_val.get(ek, 0) - cnt
                        interior_mask[unique_ids[comp]] = True

        # Recompute remaining non-manifold & boundary edges on clean (non-interior, non-dup) surface
        clean_ids = np.flatnonzero(~degenerate_mask & ~duplicate_mask & ~interior_mask)
        if len(clean_ids):
            ctris = wtris[clean_ids]
            ce = np.vstack([
                np.sort(ctris[:, [0, 1]], axis=1),
                np.sort(ctris[:, [1, 2]], axis=1),
                np.sort(ctris[:, [2, 0]], axis=1),
            ])
            ckey = ce[:, 0] * n_w + ce[:, 1]
            c_ord = np.argsort(ckey)
            _, c_starts, c_counts = np.unique(ckey[c_ord], return_index=True, return_counts=True)
            bdy_i = c_ord[c_starts[c_counts == 1]]
            nm_i = c_ord[c_starts[c_counts > 2]]
            if nm_edge_keys and solid.any():
                # Edges where every face belongs to a solid that is closed on its own.
                of_solid = np.zeros(n_f, dtype=bool)
                of_solid[unique_ids[solid]] = True
                owners = np.tile(of_solid[clean_ids], 3)[c_ord]
                alone = np.logical_and.reduceat(owners, c_starts)
                nm_i = c_ord[c_starts[(c_counts > 2) & ~alone]]
            boundary_edges_w = ce[bdy_i]
            non_manifold_edges_w = ce[nm_i]

    # 4. Inward face orientation (evaluated on non-degenerate, non-duplicate, non-interior faces)
    inward_mask = np.zeros(n_f, dtype=bool)
    eval_ids = np.flatnonzero(~degenerate_mask & ~duplicate_mask & ~interior_mask)
    is_closed = False
    if len(eval_ids):
        inw_sub = None
        if len(eval_ids) == n_f and (e_counts == 2).all():
            inw_sub = _closed_winding(pts, tris, wtris, e_ord)
        if inw_sub is None:
            inw_sub, is_closed = _check_face_orientation(pts, tris[eval_ids], normals)
        else:
            is_closed = True
        inward_mask[eval_ids] = inw_sub

    return {
        "triangles": n_f,
        "degenerateMask": degenerate_mask,
        "duplicateMask": duplicate_mask,
        "interiorMask": interior_mask,
        "inwardMask": inward_mask,
        "boundaryEdges": boundary_edges_w,
        "nonManifoldEdges": non_manifold_edges_w,
        "weldedPoints": wpts,
        "isClosed": bool(is_closed and len(boundary_edges_w) == 0 and len(non_manifold_edges_w) == 0),
    }


def check_topology(
    glb_path: str | Path,
    *,
    category: str | None = None,
    platform: str = "pc",
    max_triangles: int | None = None,
    high_poly: bool = False,
    require_closed: bool = True,
    polygon_face_sizes: list[int] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 2: Topology checks (closure, non-manifold, duplicate, interior, degenerate, inward normals, n-gons, budget)."""
    from .deliver import resolve_budget
    from .delivery_audit import _geometry, _get, _instances
    from .motion_edit import _read_accessor

    cfg = {**load_stage_thresholds("topology"), **(thresholds or {})}
    tri_limit: int | None = None
    if not high_poly and (max_triangles is not None or category is not None):
        if max_triangles is not None:
            tri_budget = int(max_triangles)
        else:
            budget = resolve_budget(category, platform)
            tri_budget = int(budget["maxTriangles"])
        overrun_pct = float(cfg.get("maxBudgetOverrunPct", 0.0))
        tri_limit = int(math.floor(tri_budget * (1.0 + overrun_pct / 100.0)))

    max_nm = int(cfg.get("maxNonManifoldEdges", 0))
    max_bdy = int(cfg.get("maxBoundaryEdgesWhenClosed", 0))
    max_dup = int(cfg.get("maxDuplicateFaces", 0))
    max_int = int(cfg.get("maxInteriorFaces", 0))
    max_deg = int(cfg.get("maxDegenerateFaces", 0))
    deg_eps = float(cfg.get("degenerateAreaRelEps", 1e-10))
    max_inw = int(cfg.get("maxInwardFaces", 0))
    max_ngons = int(cfg.get("maxNgonFaces", 0))

    doc = _load_glb(Path(glb_path))
    gltf = doc.gltf

    total_tris = 0
    total_nm = 0
    total_bdy = 0
    total_dup = 0
    total_int = 0
    total_deg = 0
    total_inw = 0
    part_summaries: list[dict[str, Any]] = []

    materials = gltf.get("materials") or []
    for idx, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        pts_list, faces_list, nrm_list = [], [], []
        off = 0
        has_all_nrm = True
        all_double_sided_cutout = True
        has_any_prim = False
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            has_any_prim = True
            mi = prim.get("material")
            mat = materials[mi] if isinstance(mi, int) and 0 <= mi < len(materials) else {}
            if not (bool(mat.get("doubleSided")) and str(mat.get("alphaMode") or "OPAQUE").upper() == "MASK"):
                all_double_sided_cutout = False
            pts_list.append(pts)
            faces_list.append(faces + off)
            if "NORMAL" in prim["attributes"]:
                nv = _read_accessor(doc, prim["attributes"]["NORMAL"], "VEC3")
                if len(nv) == len(pts):
                    nrm_list.append(nv @ np.linalg.pinv(world[:3, :3]))
                else:
                    has_all_nrm = False
            else:
                has_all_nrm = False
            off += len(pts)
        if not faces_list:
            continue
        pts_all = np.vstack(pts_list)
        faces_all = np.vstack(faces_list)
        nrm_all = np.vstack(nrm_list) if (has_all_nrm and len(nrm_list) == len(pts_list)) else None

        topo = _analyze_part_topology(pts_all, faces_all, nrm_all, deg_rel_eps=deg_eps)
        n_t = topo["triangles"]
        n_nm = len(topo["nonManifoldEdges"])
        n_bdy = len(topo["boundaryEdges"])
        n_dup = int(topo["duplicateMask"].sum())
        n_int = int(topo["interiorMask"].sum())
        n_deg = int(topo["degenerateMask"].sum())
        n_inw = int(topo["inwardMask"].sum())
        # Open double-sided MASK cutout cards (e.g. foliage with transferred normals) render both sides.
        if not require_closed and not topo["isClosed"] and has_any_prim and all_double_sided_cutout:
            n_inw = 0

        total_tris += n_t
        total_nm += n_nm
        total_bdy += n_bdy
        total_dup += n_dup
        total_int += n_int
        total_deg += n_deg
        total_inw += n_inw

        name = node.get("name") or mesh.get("name") or f"Mesh_{idx}"
        part_summaries.append({
            "name": name,
            "triangles": n_t,
            "nonManifoldEdges": n_nm,
            "boundaryEdges": n_bdy,
            "duplicateFaces": n_dup,
            "interiorFaces": n_int,
            "degenerateFaces": n_deg,
            "inwardFaces": n_inw,
            "isClosed": topo["isClosed"],
        })

    # N-gon check: GLB stores triangles, while pre-export Blender/polygon meshes pass `polygon_face_sizes`
    # or embed `extras.ngonCount`.
    ngon_count = 0
    if polygon_face_sizes is not None:
        ngon_count = sum(1 for k in polygon_face_sizes if int(k) > 4)
    else:
        for m in gltf.get("meshes") or []:
            ex = m.get("extras")
            if isinstance(ex, dict) and isinstance(ex.get("ngonCount"), int):
                ngon_count += int(ex["ngonCount"])

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    add_check(
        "closed_watertight",
        (total_bdy <= max_bdy) if require_closed else True,
        total_bdy,
        f"<= {max_bdy}" if require_closed else "open allowed",
        f"{total_bdy} open boundary edge(s)",
    )
    add_check(
        "non_manifold_edges",
        total_nm <= max_nm,
        total_nm,
        f"<= {max_nm}",
        f"{total_nm} non-manifold edge(s)",
    )
    add_check(
        "interior_faces",
        total_int <= max_int,
        total_int,
        f"<= {max_int}",
        f"{total_int} interior partition face(s)",
    )
    add_check(
        "duplicate_faces",
        total_dup <= max_dup,
        total_dup,
        f"<= {max_dup}",
        f"{total_dup} duplicate face(s)",
    )
    add_check(
        "degenerate_faces",
        total_deg <= max_deg,
        total_deg,
        f"<= {max_deg}",
        f"{total_deg} degenerate/zero-area face(s)",
    )
    add_check(
        "outward_normals",
        total_inw <= max_inw,
        total_inw,
        f"<= {max_inw}",
        f"{total_inw} inward-facing triangle(s)",
    )
    add_check(
        "no_ngons",
        ngon_count <= max_ngons,
        ngon_count,
        f"<= {max_ngons}",
        f"{ngon_count} n-gon face(s) (>4 verts)",
    )
    if not high_poly and tri_limit is not None:
        scope_label = f" ({category}/{platform})" if category else ""
        add_check(
            "triangle_budget",
            total_tris <= tri_limit,
            total_tris,
            f"<= {tri_limit}{scope_label}",
            f"{total_tris} triangles vs budget {tri_limit}",
        )

    return {
        "stage": "topology",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "triangles": total_tris,
            "triangleBudget": None if (high_poly or tri_limit is None) else tri_limit,
            "category": category,
            "platform": platform,
            "nonManifoldEdges": total_nm,
            "boundaryEdges": total_bdy,
            "duplicateFaces": total_dup,
            "interiorFaces": total_int,
            "degenerateFaces": total_deg,
            "inwardFaces": total_inw,
            "ngonFaces": ngon_count,
            "parts": part_summaries,
        },
    }


def _uv_island_ids(uv_tris: np.ndarray) -> np.ndarray:
    """Assign connected UV island IDs (1..K) to triangles (T, 3, 2) by shared quantized UV vertices."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n_t = len(uv_tris)
    if n_t == 0:
        return np.zeros(0, dtype=np.int32)
    pts = uv_tris.reshape(-1, 2)
    q = np.rint(pts * 10000.0).astype(np.int64)
    _, vid = np.unique(q, axis=0, return_inverse=True)
    vid = vid.ravel().reshape(n_t, 3)
    n_v = int(vid.max()) + 1
    # Build triangle-vertex bipartite graph or vertex adjacency via edges
    e0 = np.concatenate([vid[:, 0], vid[:, 1], vid[:, 2]])
    e1 = np.concatenate([vid[:, 1], vid[:, 2], vid[:, 0]])
    g = csr_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(n_v, n_v))
    _, v_labels = connected_components(g, directed=False)
    return (v_labels[vid[:, 0]] + 1).astype(np.int32)


def _measure_island_padding(
    uv_tris: np.ndarray,
    island_ids: np.ndarray,
    group_ids: np.ndarray,
    map_size: int,
    required_pad_px: float,
    grid_size: int = 512,
) -> tuple[float, float]:
    """Measure exact inter-island UV padding in pixels at `map_size` and % of island border samples violating padding.

    Samples UV island boundary edges in exact `[0, map_size]` texel coordinates and uses `cKDTree.query_ball_point`
    so even 4096x4096 atlases with 4-8 px gaps are measured without rasterization quantization error.
    Islands sharing the same `group_id >= 0` (intentional shared UV groups) are merged before checking.
    """
    from scipy.spatial import cKDTree

    if len(uv_tris) == 0:
        return 0.0, 0.0

    # Merge intentional shared UV groups into one label so they don't trigger false 0px padding violations
    eff_ids = island_ids.copy()
    grp_rep: dict[int, int] = {}
    for i in range(len(eff_ids)):
        g = int(group_ids[i])
        if g >= 0:
            rep = grp_rep.setdefault(g, int(eff_ids[i]))
            eff_ids[i] = rep

    unique_islands = np.unique(eff_ids)
    if len(unique_islands) <= 1:
        return float(map_size), 0.0

    # Extract UV boundary edges (edges appearing once in quantized UV space within each island)
    quv = np.rint(uv_tris * 10000.0).astype(np.int64)
    e_q = np.vstack([quv[:, [0, 1]], quv[:, [1, 2]], quv[:, [2, 0]]])
    e_f = np.vstack([uv_tris[:, [0, 1]], uv_tris[:, [1, 2]], uv_tris[:, [2, 0]]])
    e_isl = np.tile(eff_ids, 3)

    swap = (e_q[:, 0, 0] > e_q[:, 1, 0]) | ((e_q[:, 0, 0] == e_q[:, 1, 0]) & (e_q[:, 0, 1] > e_q[:, 1, 1]))
    canon = np.where(swap[:, None, None], e_q[:, ::-1, :], e_q).reshape(-1, 4)
    # Key includes island id so touching islands keep their own boundary edges
    keys = np.column_stack([e_isl, canon])
    _, idx_u, cnt_u = np.unique(keys, axis=0, return_index=True, return_counts=True)
    bdy_sel = idx_u[cnt_u == 1]
    if len(bdy_sel) == 0:
        return float(map_size), 0.0

    bdy_segs = e_f[bdy_sel] * float(map_size)  # (B, 2, 2) in exact texture pixels
    bdy_isl = e_isl[bdy_sel]

    # Sample along each boundary edge so spacing <= max(2.0, required_pad_px * 0.5) px (capped per edge)
    p0 = bdy_segs[:, 0, :]
    p1 = bdy_segs[:, 1, :]
    seg_lens = np.linalg.norm(p1 - p0, axis=1)
    step = max(2.0, float(required_pad_px) * 0.5)
    n_sub = np.clip(np.ceil(seg_lens / step).astype(np.int32), 1, 32)

    pts_list = [p0, p1]
    isl_list = [bdy_isl, bdy_isl]
    # Add interior points for edges longer than `step`
    long_mask = n_sub > 1
    if long_mask.any():
        long_idx = np.flatnonzero(long_mask)
        for k_sub in np.unique(n_sub[long_idx]):
            sel = long_idx[n_sub[long_idx] == k_sub]
            ts = np.linspace(0.0, 1.0, int(k_sub) + 1)[1:-1]
            # (len(sel), len(ts), 2)
            interp = p0[sel, None, :] + ts[None, :, None] * (p1[sel] - p0[sel])[:, None, :]
            pts_list.append(interp.reshape(-1, 2))
            isl_list.append(np.repeat(bdy_isl[sel], len(ts)))

    samples = np.vstack(pts_list)
    sample_isl = np.concatenate(isl_list)

    # Cap total samples deterministically if huge mesh
    if len(samples) > 30000:
        stride = max(1, len(samples) // 30000)
        samples = samples[::stride]
        sample_isl = sample_isl[::stride]

    tree = cKDTree(samples)
    search_r = max(float(required_pad_px) * 2.0, 16.0)
    pairs = tree.query_pairs(r=search_r, output_type="ndarray")
    if len(pairs) == 0:
        return round(search_r, 2), 0.0

    diff_isl = sample_isl[pairs[:, 0]] != sample_isl[pairs[:, 1]]
    if not diff_isl.any():
        return round(search_r, 2), 0.0

    cross_pairs = pairs[diff_isl]
    dists = np.linalg.norm(samples[cross_pairs[:, 0]] - samples[cross_pairs[:, 1]], axis=1)
    min_gap = float(dists.min())
    viol_pairs = cross_pairs[dists < float(required_pad_px)]
    if len(viol_pairs) == 0:
        return round(min_gap, 2), 0.0

    viol_pts = np.unique(viol_pairs.ravel())
    close_pct = 100.0 * float(len(viol_pts)) / float(max(1, len(samples)))
    return round(min_gap, 2), round(close_pct, 2)


def _measure_flat_visible_seams(
    points: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    *,
    flat_dihedral_deg: float = 15.0,
) -> tuple[float, float]:
    """Return (flat_visible_seam_length_m, total_seam_length_m) for one mesh primitive.

    A UV seam is a manifold 3D edge whose two adjacent triangles have split UV coordinates (> 1e-4).
    If the two adjacent triangles are nearly coplanar (dihedral angle < flat_dihedral_deg) AND their average
    normal is not underside-hidden (ny > -0.5), that seam slices across a flat visible face.
    """
    if uv is None or len(faces) == 0 or len(points) == 0:
        return 0.0, 0.0
    span = float(max(np.ptp(points, axis=0).max(), 1e-6))
    eps = max(span * 1e-5, 1e-6)
    _, weld = np.unique(np.rint(points / eps).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    n_w = int(weld.max()) + 1

    half_orig = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    tri_id = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    w0, w1 = weld[half_orig[:, 0]], weld[half_orig[:, 1]]
    valid = w0 != w1
    if not valid.any():
        return 0.0, 0.0
    half_orig, tri_id, w0, w1 = half_orig[valid], tri_id[valid], w0[valid], w1[valid]

    lo = np.minimum(w0, w1)
    hi = np.maximum(w0, w1)
    key = lo * n_w + hi
    order = np.argsort(key)
    _, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    man = counts == 2
    if not man.any():
        return 0.0, 0.0
    ia = order[starts[man]]
    ib = order[starts[man] + 1]
    ta, tb = tri_id[ia], tri_id[ib]
    diff = ta != tb
    if not diff.any():
        return 0.0, 0.0
    ia, ib, ta, tb = ia[diff], ib[diff], ta[diff], tb[diff]

    a_v0 = np.where(w0[ia] <= w1[ia], half_orig[ia, 0], half_orig[ia, 1])
    a_v1 = np.where(w0[ia] <= w1[ia], half_orig[ia, 1], half_orig[ia, 0])
    b_v0 = np.where(w0[ib] <= w1[ib], half_orig[ib, 0], half_orig[ib, 1])
    b_v1 = np.where(w0[ib] <= w1[ib], half_orig[ib, 1], half_orig[ib, 0])

    is_seam = (
        (np.linalg.norm(uv[a_v0] - uv[b_v0], axis=1) >= 1e-4)
        | (np.linalg.norm(uv[a_v1] - uv[b_v1], axis=1) >= 1e-4)
    )
    if not is_seam.any():
        return 0.0, 0.0

    edge_len = np.linalg.norm(points[a_v1[is_seam]] - points[a_v0[is_seam]], axis=1)
    total_seam_len = float(edge_len.sum())

    # Compute face normals for seam-adjacent triangles
    pa = points[faces[ta[is_seam]]]
    pb = points[faces[tb[is_seam]]]
    na = np.cross(pa[:, 1] - pa[:, 0], pa[:, 2] - pa[:, 0])
    nb = np.cross(pb[:, 1] - pb[:, 0], pb[:, 2] - pb[:, 0])
    na = na / np.maximum(np.linalg.norm(na, axis=1, keepdims=True), 1e-12)
    nb = nb / np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
    cos_flat = math.cos(math.radians(flat_dihedral_deg))
    is_flat = np.einsum("ij,ij->i", na, nb) > cos_flat
    avg_n = 0.5 * (na + nb)
    is_visible = avg_n[:, 1] > -0.5  # not underside-hidden
    flat_vis_len = float(edge_len[is_flat & is_visible].sum())
    return flat_vis_len, total_seam_len


def check_uvs(
    glb_path: str | Path,
    *,
    platform: str = "pc",
    target_texel_density: float | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 3: Comprehensive UV quality audit against `game_budgets.json` thresholds.

    Checks:
      1. no_overlap: accidental overlap between non-shared UV islands <= maxOverlapAreaPct
      2. every_face_mapped: 100% of non-degenerate triangles have valid non-zero-area UVs
      3. angle_stretch: p95 angle distortion <= maxAngleStretchP95 & area above limit <= maxAngleStretchAboveLimitPct
      4. area_distortion: p95 area scale distortion <= maxAreaDistortionP95
      5. texel_density_uniformity: p90 / p10 <= maxTexelDensityP90P10Ratio
      6. texel_density_budget: p50 within [minRatio, maxRatio] * budget texelDensity
      7. island_padding: inter-island padding >= scaled minPaddingPx (at most maxCloseBorderPct violating border)
      8. packing_efficiency: UV coverage >= minPackingEfficiency
      9. seam_placement: flat visible face seam length % <= maxFlatVisibleSeamPct
    The last two cost memory or are only a place where a seam could show. They are listed in `warnings` and refuse nothing.
    """
    from .deliver import load_game_budgets
    from .store import Problem
    from .delivery_audit import _geometry, _get, _instances
    from .delivery_diagnostics import (
        _extract_base_image_idx,
        _extract_base_image_size,
        _UVGroups,
        _rasterize_uv_triangles,
        _triangle_uv_metrics,
        _weighted_percentile,
    )
    from .motion_edit import _read_accessor

    cfg = {**load_stage_thresholds("uv"), **(thresholds or {})}
    if target_texel_density is not None:
        target_td = float(target_texel_density)
    else:
        td_map = load_game_budgets().get("texelDensity") or {}
        plat_key = str(platform or "").strip().lower()
        if plat_key not in td_map:
            raise Problem(422, f"Unsupported platform {platform!r} (allowed: {', '.join(sorted(td_map))})")
        target_td = float(td_map[plat_key])

    max_ov_pct = float(cfg.get("maxOverlapAreaPct", 0.5))
    min_mapped_pct = float(cfg.get("minMappedFacePct", 100.0))
    ang_lim = float(cfg.get("angleStretchRatioLimit", 2.5))
    max_ang_p95 = float(cfg.get("maxAngleStretchP95", 3.0))
    max_ang_area_pct = float(cfg.get("maxAngleStretchAboveLimitPct", 10.0))
    max_area_p95 = float(cfg.get("maxAreaDistortionP95", 2.5))
    max_td_ratio = float(cfg.get("maxTexelDensityP90P10Ratio", 2.5))
    td_min_ratio = float(cfg.get("texelDensityBudgetMinRatio", 0.5))
    td_max_ratio = float(cfg.get("texelDensityBudgetMaxRatio", 4.0))
    min_pad_1024 = float(cfg.get("minPaddingPxAt1024", 2.0))
    max_close_bdy_pct = float(cfg.get("maxCloseBorderPct", 5.0))
    min_packing = float(cfg.get("minPackingEfficiency", 0.40))
    flat_deg = float(cfg.get("flatSeamDihedralDeg", 15.0))
    max_flat_seam_pct = float(cfg.get("maxFlatVisibleSeamPct", 15.0))

    doc = _load_glb(Path(glb_path))
    gltf = doc.gltf

    total_faces = 0
    mapped_faces = 0
    all_ang: list[np.ndarray] = []
    all_tpm: list[np.ndarray] = []
    all_area: list[np.ndarray] = []
    all_uv_tris: list[np.ndarray] = []
    all_grp_ids: list[np.ndarray] = []
    all_set_ids: list[np.ndarray] = []
    set_sizes: dict[int, int] = {}
    img_size_cache: dict[int, tuple[int, int]] = {}
    from .tile_uv import TileSets, base_coordinate, raster_tile

    uv_groups = _UVGroups()
    tile_sets = TileSets(doc)

    flat_seam_len = 0.0
    total_seam_len = 0.0

    for _, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        node_ex = node.get("extras") if isinstance(node.get("extras"), dict) else {}
        mesh_ex = mesh.get("extras") if isinstance(mesh.get("extras"), dict) else {}
        grp_key = node_ex.get("sharedUVGroup") or mesh_ex.get("sharedUVGroup")

        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            live = areas > 1e-12
            faces = faces[live]
            areas = areas[live]
            n_f = len(faces)
            if n_f == 0:
                continue
            total_faces += n_f

            coordinate=base_coordinate(doc,prim)
            if coordinate not in prim["attributes"]:
                continue
            uv = _read_accessor(doc, prim["attributes"][coordinate], "VEC2").astype(np.float64)
            if len(uv) != len(pts) or not np.isfinite(uv).all():
                continue

            tex_sz = _extract_base_image_size(doc, prim, img_size_cache)
            sid = _extract_base_image_idx(doc, prim)
            set_sizes[sid] = max(set_sizes.get(sid, 0), max(tex_sz))
            tile_sets.add(sid, prim, uv, faces)

            ang_r, tpm_f, valid_f = _triangle_uv_metrics(pts, faces, areas, uv, tex_sz)
            mapped_faces += int(valid_f.sum())
            if valid_f.any():
                all_ang.append(ang_r[valid_f])
                all_tpm.append(tpm_f[valid_f])
                all_area.append(areas[valid_f])
                uv_t = uv[faces[valid_f]]
                all_uv_tris.append(uv_t)
                all_grp_ids.append(uv_groups.ids(prim, grp_key, uv_t))
                all_set_ids.append(np.full(len(uv_t), sid, dtype=np.int32))

            fs_len, ts_len = _measure_flat_visible_seams(pts, faces, uv, flat_dihedral_deg=flat_deg)
            flat_seam_len += fs_len
            total_seam_len += ts_len

    mapped_pct = round(100.0 * mapped_faces / max(1, total_faces), 2)

    if all_ang:
        ang_all = np.concatenate(all_ang)
        tpm_all = np.concatenate(all_tpm)
        area_all = np.concatenate(all_area)
        uv_tris_all = np.concatenate(all_uv_tris, axis=0)
        grp_all = np.concatenate(all_grp_ids)
        set_all = np.concatenate(all_set_ids)

        p10 = _weighted_percentile(tpm_all, area_all, 10.0)
        p50 = _weighted_percentile(tpm_all, area_all, 50.0)
        p90 = _weighted_percentile(tpm_all, area_all, 90.0)
        td_ratio = float(p90 / max(p10, 1e-6))

        area_ratios = np.maximum(tpm_all / max(p50, 1e-6), max(p50, 1e-6) / np.maximum(tpm_all, 1e-6))
        p95_ang = _weighted_percentile(ang_all, area_all, 95.0)
        p95_area = _weighted_percentile(area_ratios, area_all, 95.0)
        above_lim_pct = float(100.0 * area_all[ang_all > ang_lim].sum() / max(float(area_all.sum()), 1e-12))

        # Per texture set: overlap, packing efficiency, island padding
        uniq_sets = [int(s) for s in np.unique(set_all)]
        cov_px = acc_px = shr_px = 0
        pack_effs: list[float] = []
        tile_coverage: list[float] = []
        min_pad_seen = float("inf")
        worst_close_pct = 0.0
        req_pad_seen = min_pad_1024
        raster_sz = 512

        for sid in uniq_sets:
            sm = set_all == sid
            uv_s = uv_tris_all[sm]
            grp_s = grp_all[sm]
            map_sz = int(set_sizes.get(sid, 1024))
            if sid in tile_sets:
                r_s = raster_tile(uv_s, raster_sz)
            else:
                r_s = _rasterize_uv_triangles(uv_s, raster_sz, group_ids=grp_s)
            cov_s = int(r_s["coverage"].sum())
            cov_px += cov_s
            acc_px += int(r_s["overlap_accidental"].sum())
            shr_px += int(r_s["overlap_shared"].sum())
            # The verified binding determines whether a texture repeats.
            # Small atlases have real islands too. Never average the area of
            # a periodic sample into the packing of dedicated UV sheets.
            if sid in tile_sets:
                tile_coverage.append(cov_s / float(raster_sz * raster_sz))
            else:
                req_pad = max(2.0, min_pad_1024 * (map_sz / 1024.0))
                req_pad_seen = max(req_pad_seen, req_pad)
                pack_effs.append(cov_s / float(raster_sz * raster_sz))
                isl_ids = _uv_island_ids(uv_s)
                mp_px, cb_pct = _measure_island_padding(uv_s, isl_ids, grp_s, map_sz, req_pad, grid_size=512)
                min_pad_seen = min(min_pad_seen, mp_px)
                worst_close_pct = max(worst_close_pct, cb_pct)

        overlap_pct = round(100.0 * acc_px / max(1, cov_px), 3)
        shared_pct = round(100.0 * shr_px / max(1, cov_px), 3)
        packing_eff = round(float(np.mean(pack_effs)) if pack_effs else 0.0, 4)
        min_pad_px = round(min_pad_seen if math.isfinite(min_pad_seen) else 0.0, 2)
    else:
        p10 = p50 = p90 = td_ratio = 0.0
        p95_ang = p95_area = above_lim_pct = 0.0
        overlap_pct = shared_pct = 0.0
        packing_eff = 0.0
        min_pad_px = 0.0
        worst_close_pct = 100.0
        req_pad_seen = min_pad_1024

    flat_seam_pct = round(100.0 * flat_seam_len / max(total_seam_len, 1e-9), 2) if total_seam_len > 1e-9 else 0.0

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    add_check(
        "no_overlap",
        overlap_pct <= max_ov_pct,
        overlap_pct,
        f"<= {max_ov_pct}%",
        f"accidental overlap={overlap_pct:.2f}% (shared={shared_pct:.2f}%)",
    )
    add_check(
        "every_face_mapped",
        mapped_pct >= min_mapped_pct,
        mapped_pct,
        f">= {min_mapped_pct:.1f}%",
        f"{mapped_faces}/{total_faces} faces mapped ({mapped_pct:.2f}%)",
    )
    add_check(
        "angle_stretch",
        (p95_ang <= max_ang_p95) and (above_lim_pct <= max_ang_area_pct),
        round(p95_ang, 3),
        f"p95<={max_ang_p95}x, >{ang_lim}x<={max_ang_area_pct}%",
        f"p95={p95_ang:.2f}x, area>{ang_lim}x={above_lim_pct:.2f}%",
    )
    add_check(
        "area_distortion",
        p95_area <= max_area_p95 and mapped_faces > 0,
        round(p95_area, 3),
        f"p95<={max_area_p95}x",
        f"p95 area scale ratio={p95_area:.2f}x",
    )
    add_check(
        "texel_density_uniformity",
        (p10 > 0.0) and (td_ratio <= max_td_ratio),
        round(td_ratio, 2),
        f"p90/p10<={max_td_ratio}x",
        f"p10={p10:.0f}, p50={p50:.0f}, p90={p90:.0f} px/m (ratio={td_ratio:.2f}x)",
    )
    td_lo = target_td * td_min_ratio
    td_hi = target_td * td_max_ratio
    add_check(
        "texel_density_budget",
        td_lo <= p50 <= td_hi,
        round(p50, 1),
        f"[{td_lo:.0f}, {td_hi:.0f}] px/m (target {target_td:.0f})",
        f"p50={p50:.0f} px/m vs budget {target_td:.0f} px/m ({platform})",
    )
    # A repeat has neither neighbouring atlas islands nor a unit square dedicated to this mesh.
    # Keep the sampled coverage as a fact, and exempt only independently verified all-repeat UV0.
    if all_ang and mapped_faces == total_faces and uniq_sets and all(sid in tile_sets for sid in uniq_sets):
        add_check("island_padding", True, None, "atlas only", "verified repeating maps; no atlas boundaries")
        checks[-1]["applicable"] = False
        add_check("packing_efficiency", True, None, "atlas only",
                  "verified repeating maps; the UV0 tile is shared and has no dedicated atlas area")
        checks[-1]["applicable"] = False
        min_pad_px = None
        # Preserve the observed periodic coverage for the all-tiled report.
        packing_eff = round(float(np.mean(tile_coverage)), 4)
    else:
        add_check(
            "island_padding",
            (min_pad_px >= req_pad_seen * 0.5) and (worst_close_pct <= max_close_bdy_pct),
            min_pad_px,
            f">={req_pad_seen:.0f}px (close border<={max_close_bdy_pct}%)",
            f"min_gap={min_pad_px:.1f}px, close_border={worst_close_pct:.1f}% (req {req_pad_seen:.0f}px)",
        )
        add_check(
            "packing_efficiency",
            packing_eff >= min_packing,
            round(packing_eff * 100.0, 2),
            f">= {min_packing * 100.0:.0f}%",
            f"UV coverage={packing_eff * 100.0:.1f}%",
        )
    add_check(
        "seam_placement",
        flat_seam_pct <= max_flat_seam_pct,
        flat_seam_pct,
        f"<= {max_flat_seam_pct:.0f}% flat visible",
        f"flat-visible seam length={flat_seam_pct:.1f}% ({flat_seam_len:.3f}/{total_seam_len:.3f}m)",
    )
    warnings = []
    for row in checks:
        if row["name"] in ("packing_efficiency", "seam_placement"):
            row["advisory"] = True
            if not row["passed"]:
                warnings.append(f"{row['name']}: {row['detail']}")
    defects = [text for text in defects if text not in warnings]

    bakes = tile_sets.measure_bakes(cfg)
    if bakes or tile_sets.atlas_errors:
        bad = [row for row in bakes if not row["ok"]]
        add_check("bake_atlas", not bad and not tile_sets.atlas_errors, len(bakes), "valid UV1",
                  str(tile_sets.atlas_errors[:2] or bad[:2] or "verified secondary UV maps"))
    return {
        "stage": "uv",
        "passed": all(c["passed"] or c.get("advisory") for c in checks),
        "checks": checks,
        "defects": defects,
        "warnings": warnings,
        "metrics": {
            "totalFaces": total_faces,
            "mappedFaces": mapped_faces,
            "mappedFacePct": mapped_pct,
            "overlapAreaPct": overlap_pct,
            "sharedIslandAreaPct": shared_pct,
            "p95AngleRatio": round(p95_ang, 3),
            "aboveAngleLimitAreaPct": round(above_lim_pct, 2),
            "p95AreaRatio": round(p95_area, 3),
            "texelDensityP10": round(p10, 1),
            "texelDensityP50": round(p50, 1),
            "texelDensityP90": round(p90, 1),
            "texelDensityRatio": round(td_ratio, 2),
            "targetTexelDensity": target_td,
            "minPaddingPx": min_pad_px,
            "verifiedTiledSets": sum(tile_sets.sets.values()),
            "bakeAtlases": bakes,
            "requiredPaddingPx": round(req_pad_seen, 1),
            "closeBorderPct": worst_close_pct,
            "packingEfficiencyPct": round(packing_eff * 100.0, 2),
            "flatVisibleSeamPct": flat_seam_pct,
            "textureSetCount": len(set_sizes),
        },
    }


def _glb_lod_snapshot(glb_path: Path) -> dict[str, Any]:
    """Extract world triangles, boundary edge count, material slots, and UV mapped coverage for one LOD GLB."""
    from .delivery_audit import _geometry, _get, _instances
    from .motion_edit import _read_accessor

    doc = _load_glb(glb_path)
    gltf = doc.gltf
    tri_blocks: list[np.ndarray] = []
    total_tris = 0
    mapped_tris = 0
    has_uv_attr = False
    boundary_edges = 0
    material_slots: set[int] = set()
    material_names: list[str] = []
    mats = gltf.get("materials") or []
    # LOD files have independent glTF tables. A baked atlas may also split a
    # shared finish into multiple slots. Track the verified material bound to
    # each mesh node, not the arbitrary position of that slot in the file.
    from .tile_uv import TileSets, base_coordinate
    tiled = TileSets(doc)
    bindings: set[tuple[str,str]] = set()
    verified = {}
    if mats and all(m.get("extras",{}).get("studioTile") for m in mats):
        for i,mat in enumerate(mats):
            if tiled._inspect(i):
                desc=mat["extras"]["studioTile"]
                verified[i]=json.dumps([desc["parameters"],desc["maps"][0]],separators=(",",":"))

    for _, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        pts_list, faces_list = [], []
        off = 0
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            tri_blocks.append(pts[faces].astype(np.float64))
            pts_list.append(pts)
            faces_list.append(faces + off)
            off += len(pts)
            total_tris += len(faces)
            if "material" in prim:
                mi = int(prim["material"])
                material_slots.add(mi)
                if mi in verified:
                    bindings.add((node.get("name",""),verified[mi]))
                if 0 <= mi < len(mats):
                    mn = mats[mi].get("name") or f"Mat_{mi}"
                    if mn not in material_names:
                        material_names.append(mn)
            coordinate=base_coordinate(doc,prim)
            if coordinate in prim["attributes"]:
                has_uv_attr = True
                uv = _read_accessor(doc, prim["attributes"][coordinate], "VEC2").astype(np.float64)
                if len(uv) == len(pts):
                    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
                    uv_a2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
                    mapped_tris += int((uv_a2 > 1e-12).sum())
        if faces_list:
            topo = _analyze_part_topology(np.vstack(pts_list), np.vstack(faces_list), None)
            boundary_edges += len(topo["boundaryEdges"])

    all_tris = np.concatenate(tri_blocks, axis=0) if tri_blocks else np.zeros((0, 3, 3), dtype=np.float64)
    return {
        "triangles": total_tris,
        "trisWorld": all_tris,
        "boundaryEdges": boundary_edges,
        "hasUv": has_uv_attr,
        "uvMappedPct": round(100.0 * mapped_tris / max(1, total_tris), 2),
        "materialSlots": sorted(material_slots),
        "materialNames": sorted(material_names),
        "verifiedBindings":bindings if verified and material_slots<=verified.keys() else set(),
    }


def _silhouette_union(screen: np.ndarray, size: int) -> np.ndarray:
    """Exact OR of integer OpenCV triangle masks, including edge-on faces."""
    import cv2

    mask = np.zeros((size, size), dtype=np.uint8)
    if len(screen) < 2048 or size > 2048:
        for tri in screen:
            cv2.fillConvexPoly(mask, tri, 1)
        return mask > 0

    # At game preview sizes most triangles project to one or two pixels.
    # Mark their vertices in bulk. In a 2x2 box every covered pixel is
    # already a vertex. Avoid the even-odd cancellation of cv2.fillPoly.
    pts = screen.reshape(-1, 2)
    x, y = pts.T
    inside = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    if np.all(inside):
        mask[y, x] = 1
    else:
        mask[y[inside], x[inside]] = 1
    left, top = np.minimum(np.minimum(screen[:, 0], screen[:, 1]), screen[:, 2]).T
    right, bottom = np.maximum(np.maximum(screen[:, 0], screen[:, 1]), screen[:, 2]).T
    # Clipping can round new edge endpoints. Leave clipped triangles to
    # OpenCV, and reject only boxes entirely outside the viewport.
    clipped = (left < 0) | (top < 0) | (right >= size) | (bottom >= size)
    if np.any(clipped):
        partial = clipped & (right >= 0) & (bottom >= 0) & (left < size) & (top < size)
        for tri in screen[partial]:
            cv2.fillConvexPoly(mask, tri, 1)

    w, h = right - left, bottom - top
    remaining = ~clipped & ((w > 1) | (h > 1))
    # Draw broad patches first, then skip a triangle only if *every*
    # pixel in its bounding box is already covered. Rebuild the integral
    # of empty pixels after each batch to catch interior occlusion.
    for width in (16, 6, 2):
        batch = remaining & ((w >= width) | (h >= width))
        remaining &= ~batch
        indices = np.flatnonzero(batch)
        for start in range(0, len(indices), 16384):
            ids = indices[start : start + 16384]
            free = cv2.integral(1 - mask)
            x0, y0, x1, y1 = left[ids], top[ids], right[ids] + 1, bottom[ids] + 1
            empty = free[y1, x1] - free[y1, x0] - free[y0, x1] + free[y0, x0]
            for tri in screen[ids[empty > 0]]:
                cv2.fillConvexPoly(mask, tri, 1)
    return mask > 0


def _rasterize_silhouette_views(
    tris_world: np.ndarray,
    size: int,
    anchors: dict[str, tuple[np.ndarray, float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, float]]]:
    """Rasterize 4 fixed orthographic silhouettes (front, right, top, threeQuarter) at `size`x`size` pixels."""
    cameras = {
        "front": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).T,
        "right": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]).T,
        "top": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).T,
        "threeQuarter": np.array([[1.0, 0.0, -1.0], [-0.5, 1.2, -0.5]]).T,
    }
    used_anchors: dict[str, tuple[np.ndarray, float]] = {} if anchors is None else dict(anchors)
    masks: dict[str, np.ndarray] = {}
    pts = tris_world.reshape(-1, 3)

    for name, axes in cameras.items():
        basis = axes / np.linalg.norm(axes, axis=0)
        proj = pts @ basis
        if name in used_anchors:
            origin, scale_unit = used_anchors[name]
        else:
            lo = proj.min(axis=0)
            extent = proj.max(axis=0) - lo
            origin = lo + extent * 0.5
            scale_unit = 0.88 / max(float(extent.max()), 1e-10)
            used_anchors[name] = (origin, scale_unit)
        scale = scale_unit * float(size)
        screen = np.rint((proj - origin) * scale + (size - 1) * 0.5).astype(np.int32).reshape(-1, 3, 2)
        # Flip Y so up is top of image
        screen[:, :, 1] = (size - 1) - screen[:, :, 1]
        masks[name] = _silhouette_union(screen, size)
    return masks, used_anchors


def check_lods(
    lod_paths: list[str | Path],
    target_ratios: list[float] | None = None,
    *,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 4: Check LOD chain for triangle ratio accuracy, screen-size silhouette preservation, UVs/materials, and holes."""
    cfg = {**load_stage_thresholds("lod"), **(thresholds or {})}
    rel_tol = float(cfg.get("ratioRelTol", 0.25))
    abs_tol = float(cfg.get("ratioAbsTol", 0.10))
    screen_sizes = [int(s) for s in (cfg.get("screenSizesPx") or [256, 128, 64, 32])]
    min_iou = float(cfg.get("minSilhouetteIoUPct", 92.0))
    max_new_bdy = int(cfg.get("maxNewBoundaryEdges", 0))
    min_uv_pct = float(cfg.get("minUvMappedPct", 99.0))

    paths = [Path(p) for p in lod_paths]
    if len(paths) < 2:
        raise ValueError("check_lods requires at least 2 LOD files (LOD0 and LOD1)")
    ratios = list(target_ratios) if target_ratios is not None else [1.0 / (2 ** i) for i in range(len(paths))]

    snaps = [_glb_lod_snapshot(p) for p in paths]
    lod0 = snaps[0]
    base_tris = max(1, lod0["triangles"])

    # Anchors use world units and can be derived on the first comparison.
    anchors = None

    level_rows: list[dict[str, Any]] = []
    ratio_ok = True
    sil_ok = True
    uv_mat_ok = True
    holes_ok = True

    worst_ratio_err = 0.0
    worst_sil_iou = 100.0
    worst_new_holes = 0
    ratio_issues: list[str] = []
    sil_issues: list[str] = []
    uv_mat_issues: list[str] = []
    hole_issues: list[str] = []

    for lvl, (snap, tgt) in enumerate(zip(snaps, ratios)):
        scr = screen_sizes[min(lvl, len(screen_sizes) - 1)]
        actual_ratio = snap["triangles"] / float(base_tris)
        err = abs(actual_ratio - float(tgt))
        allowed = max(abs_tol, rel_tol * float(tgt))

        if lvl == 0:
            sil_scores = {"front": 100.0, "right": 100.0, "top": 100.0, "threeQuarter": 100.0}
            lvl_min_iou = 100.0
        else:
            ref_masks, anchors = _rasterize_silhouette_views(lod0["trisWorld"], scr, anchors)
            cur_masks, _ = _rasterize_silhouette_views(snap["trisWorld"], scr, anchors)
            sil_scores = {}
            for vn in ref_masks:
                a, b = ref_masks[vn], cur_masks[vn]
                union = int((a | b).sum())
                sil_scores[vn] = round(100.0 * int((a & b).sum()) / max(1, union), 2)
            lvl_min_iou = min(sil_scores.values())
            worst_sil_iou = min(worst_sil_iou, lvl_min_iou)
            if lvl_min_iou < min_iou:
                sil_ok = False
                wv = min(sil_scores, key=sil_scores.get)
                sil_issues.append(f"LOD{lvl}@{scr}px {wv}={lvl_min_iou:.1f}%<{min_iou:.0f}%")

            worst_ratio_err = max(worst_ratio_err, err)
            if err > allowed or snap["triangles"] > snaps[lvl - 1]["triangles"]:
                ratio_ok = False
                ratio_issues.append(f"LOD{lvl} ratio={actual_ratio:.2f} vs target {tgt:.2f} (±{allowed:.2f})")

        new_bdy = max(0, snap["boundaryEdges"] - lod0["boundaryEdges"])
        worst_new_holes = max(worst_new_holes, new_bdy)
        if new_bdy > max_new_bdy:
            holes_ok = False
            hole_issues.append(f"LOD{lvl} +{new_bdy} new boundary edges")

        if lod0.get("verifiedBindings"):
            missing_mats = sorted(lod0["verifiedBindings"]-snap["verifiedBindings"])
        else:
            missing_mats = sorted(set(lod0["materialSlots"]) - set(snap["materialSlots"]))
        uv_lost = lod0["hasUv"] and (not snap["hasUv"] or snap["uvMappedPct"] < min_uv_pct)
        if missing_mats or uv_lost:
            uv_mat_ok = False
            parts_msg = []
            if missing_mats:
                parts_msg.append(f"missing mats {missing_mats}")
            if uv_lost:
                parts_msg.append(f"UV mapped={snap['uvMappedPct']:.1f}%")
            uv_mat_issues.append(f"LOD{lvl}: " + ", ".join(parts_msg))

        level_rows.append({
            "level": lvl,
            "file": paths[lvl].name,
            "screenSizePx": scr,
            "triangles": snap["triangles"],
            "targetRatio": round(float(tgt), 3),
            "actualRatio": round(actual_ratio, 3),
            "silhouetteIoU": sil_scores,
            "minSilhouetteIoU": lvl_min_iou,
            "boundaryEdges": snap["boundaryEdges"],
            "newBoundaryEdges": new_bdy,
            "hasUv": snap["hasUv"],
            "uvMappedPct": snap["uvMappedPct"],
            "materialSlotCount": len(snap["materialSlots"]),
            "missingMaterials": missing_mats,
        })

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    add_check(
        "ratio_accuracy",
        ratio_ok,
        round(worst_ratio_err, 3),
        f"|r-tgt|<=max({abs_tol:.2f},{rel_tol:.0%}*tgt)",
        "all LOD ratios near target" if ratio_ok else "; ".join(ratio_issues),
    )
    add_check(
        "silhouette_at_screen_size",
        sil_ok,
        round(worst_sil_iou, 2),
        f">= {min_iou:.1f}%",
        f"min silhouette IoU={worst_sil_iou:.1f}%" if sil_ok else "; ".join(sil_issues),
    )
    add_check(
        "materials_and_uvs_kept",
        uv_mat_ok,
        len(uv_mat_issues),
        f"0 lost slots, UV>={min_uv_pct:.0f}%",
        "all material slots & UVs preserved" if uv_mat_ok else "; ".join(uv_mat_issues),
    )
    add_check(
        "no_new_holes",
        holes_ok,
        worst_new_holes,
        f"<= {max_new_bdy} new boundary edges",
        f"max new boundary edges={worst_new_holes}" if holes_ok else "; ".join(hole_issues),
    )

    return {
        "stage": "lod",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "levels": level_rows,
            "worstRatioError": round(worst_ratio_err, 3),
            "worstSilhouetteIoU": round(worst_sil_iou, 2),
            "worstNewBoundaryEdges": worst_new_holes,
        },
    }


def _hull_to_manifold(points: np.ndarray):
    """Build a closed outward-oriented manifold3d.Manifold + SciPy ConvexHull from 3D points."""
    import manifold3d as md
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    verts = points[hull.vertices]
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices), dtype=np.int64)
    simplices = remap[hull.simplices]
    # Ensure outward CCW winding relative to interior centroid
    ctr = verts.mean(axis=0)
    a, b, c = verts[simplices[:, 0]], verts[simplices[:, 1]], verts[simplices[:, 2]]
    n = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", n, a - ctr) < 0
    if flip.any():
        simplices = simplices.copy()
        simplices[flip] = simplices[flip][:, ::-1]
    solid = md.Manifold(
        md.Mesh64(
            np.ascontiguousarray(verts, dtype=np.float64),
            np.ascontiguousarray(simplices, dtype=np.uint64),
        )
    )
    return hull, verts, simplices, solid


def _collider_world_points(piece: dict[str, Any]) -> np.ndarray:
    pts = np.asarray(piece["points"], dtype=np.float64)
    mat = piece.get("matrix")
    if mat is not None:
        # engine_lods writes matrix = world.T.ravel() (column-major glTF order)
        m = np.asarray(mat, dtype=np.float64).reshape(4, 4).T
        pts = pts @ m[:3, :3].T + m[:3, 3]
    return pts


def _protrusions(points, halfspaces):
    """Exact signed-plane test with bounded scratch space, including seam duplicates."""
    from .mesh_clearance import _weld

    if not len(points):
        return np.empty(0, dtype=np.float64)
    unique, indices = _weld(points)
    outside = np.full(len(unique), np.inf, dtype=np.float64)
    active = np.arange(len(unique))
    for normals, offsets in halfspaces:
        # The minimum cannot improve beyond zero. Test all remaining
        # vertices against every original plane, in ~8 MiB batches.
        count = max(1, (1 << 20) // max(1, len(normals)))
        for start in range(0, len(active), count):
            ids = active[start:start + count]
            distance = unique[ids] @ normals.T
            distance += offsets
            outside[ids] = np.minimum(outside[ids], np.maximum(0., distance.max(axis=1)))
        active = active[outside[active] > 0.]
        if not len(active):
            break
    return outside[indices]


def check_collision(
    visual_glb: str | Path,
    colliders: list[dict[str, Any]],
    *,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 5: Verify convex pieces, piece/vertex/face budgets, visual containment, and overshoot volume."""
    import manifold3d as md
    from scipy.spatial import QhullError

    from .delivery_audit import _geometry, _get, _instances
    from .mesh_clearance import _solid

    cfg = {**load_stage_thresholds("collision"), **(thresholds or {})}
    max_pieces = int(cfg.get("maxPieces", 32))
    max_verts = int(cfg.get("maxVerticesPerPiece", 64))
    max_faces = int(cfg.get("maxFacesPerPiece", 64))
    conv_vol_min = float(cfg.get("convexityVolRatioMin", 0.98))
    cont_rel = float(cfg.get("containmentTolRel", 0.02))
    cont_abs_min = float(cfg.get("containmentTolAbsMinMeters", 0.005))
    max_overshoot = float(cfg.get("maxOvershootVolumeRatio", 0.60))

    doc = _load_glb(Path(visual_glb))
    gltf = doc.gltf

    vis_pts_list: list[np.ndarray] = []
    vis_solids: list[Any] = []
    for _, node, world, _ in _instances(gltf):
        mesh = _get(gltf["meshes"], node["mesh"])
        pts_l, faces_l = [], []
        off = 0
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = _geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            pts_l.append(pts.astype(np.float64))
            faces_l.append(faces.astype(np.int64) + off)
            off += len(pts)
        if not faces_l:
            continue
        p_all = np.vstack(pts_l)
        f_all = np.vstack(faces_l)
        vis_pts_list.append(p_all[np.unique(f_all)])
        s = _solid(p_all, f_all)
        if s is not None:
            vis_solids.append(s)

    if not vis_pts_list:
        raise ValueError("Visual GLB has no geometry for collision check")
    all_vis_pts = np.vstack(vis_pts_list)
    lo, hi = all_vis_pts.min(axis=0), all_vis_pts.max(axis=0)
    longest = float(max((hi - lo).max(), 1e-6))
    cont_tol = max(cont_abs_min, cont_rel * longest)

    # Visual solid union volume
    vis_union = None
    if vis_solids:
        vis_union = vis_solids[0] if len(vis_solids) == 1 else md.Manifold.batch_boolean(vis_solids, md.OpType.Add)
        if vis_union.status() != md.Error.NoError or vis_union.volume() <= 0:
            vis_union = None
    visual_vol = float(vis_union.volume()) if vis_union is not None else float(np.prod(np.maximum(hi - lo, 1e-6)))

    piece_rows: list[dict[str, Any]] = []
    collider_solids: list[Any] = []
    halfspaces: list[tuple[float, np.ndarray, np.ndarray]] = []  # volume, normals, offsets
    non_convex_pieces: list[str] = []
    over_budget_pieces: list[str] = []
    max_v_seen = 0
    max_f_seen = 0

    for ci, piece in enumerate(colliders):
        pname = str(piece.get("name") or f"Collider_{ci}")
        pts = _collider_world_points(piece)
        if len(pts) < 4 or not np.isfinite(pts).all():
            non_convex_pieces.append(f"{pname}(invalid points)")
            piece_rows.append({"name": pname, "convex": False, "vertices": len(pts), "faces": 0, "volume": 0.0})
            continue
        try:
            hull, h_verts, h_tris, h_solid = _hull_to_manifold(pts)
        except (QhullError, ValueError) as exc:
            non_convex_pieces.append(f"{pname}({exc})")
            piece_rows.append({"name": pname, "convex": False, "vertices": len(pts), "faces": 0, "volume": 0.0})
            continue

        # Count unique coplanar faces (convex polygon faces) vs simplices and hull vertices
        n_verts = len(pts) if piece.get("faces") is not None else len(h_verts)
        # Merge coplanar hull equations to count true convex polygon faces (e.g., a box has 6 faces, not 12 tris)
        eq_q = np.rint(hull.equations * 1e4).astype(np.int64)
        n_poly_faces = int(len(np.unique(eq_q, axis=0)))
        max_v_seen = max(max_v_seen, n_verts)
        max_f_seen = max(max_f_seen, n_poly_faces)

        # Convexity verification: if explicit faces were given (e.g., from Blender DECIMATE or concave mesh),
        # check that the piece mesh's volume matches its convex hull volume (>= convexityVolRatioMin)
        # AND every vertex lies on/near the convex hull boundary (no interior concave dents).
        is_convex = True
        vol_ratio = 1.0
        if piece.get("faces") is not None:
            p_faces = np.asarray(piece["faces"], dtype=np.int64)
            p_solid = _solid(pts, p_faces)
            if p_solid is None or hull.volume <= 1e-12:
                is_convex = False
                vol_ratio = 0.0
            else:
                vol_ratio = float(p_solid.volume()) / float(hull.volume)
                if vol_ratio < conv_vol_min:
                    is_convex = False
        if not is_convex:
            non_convex_pieces.append(f"{pname}(volRatio={vol_ratio:.2f})")

        if n_verts > max_verts or n_poly_faces > max_faces:
            over_budget_pieces.append(f"{pname}(V={n_verts},F={n_poly_faces})")

        if h_solid.status() == md.Error.NoError and h_solid.volume() > 0:
            collider_solids.append(h_solid)
        # hull.equations: rows [nx, ny, nz, offset] with outward unit normal, inside iff n.x + offset <= 0
        halfspaces.append((float(hull.volume), hull.equations[:, :3], hull.equations[:, 3]))
        piece_rows.append({
            "name": pname,
            "convex": is_convex,
            "convexVolRatio": round(vol_ratio, 4),
            "vertices": n_verts,
            "faces": n_poly_faces,
            "volume": round(float(hull.volume), 6),
        })

    # Containment: for every visual vertex, compute min across pieces of max_plane(n.x + d)
    if halfspaces:
        halfspaces.sort(key=lambda item: -item[0])
        min_out = _protrusions(all_vis_pts, [(n, d) for _, n, d in halfspaces])
        max_protrusion = float(min_out.max())
        outside_pct = round(100.0 * float((min_out > cont_tol).sum()) / float(max(1, len(min_out))), 2)
    else:
        max_protrusion = longest
        outside_pct = 100.0

    # Overshoot empty volume via exact manifold3d union/difference
    if collider_solids:
        col_union = collider_solids[0] if len(collider_solids) == 1 else md.Manifold.batch_boolean(collider_solids, md.OpType.Add)
        collider_vol = float(col_union.volume()) if col_union.status() == md.Error.NoError else sum(r["volume"] for r in piece_rows)
        if vis_union is not None and col_union.status() == md.Error.NoError:
            diff = col_union - vis_union
            empty_vol = float(diff.volume()) if diff.status() == md.Error.NoError else max(0.0, collider_vol - visual_vol)
        else:
            empty_vol = max(0.0, collider_vol - visual_vol)
    else:
        collider_vol = 0.0
        empty_vol = 0.0

    overshoot_ratio = float(empty_vol / max(visual_vol, 1e-9))

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    add_check(
        "convex_pieces",
        len(colliders) > 0 and len(non_convex_pieces) == 0,
        len(non_convex_pieces),
        f"0 non-convex (volRatio>={conv_vol_min})",
        "all pieces strictly convex" if (len(colliders) > 0 and not non_convex_pieces) else (
            "no colliders" if not colliders else "non-convex: " + ", ".join(non_convex_pieces[:4])
        ),
    )
    budget_ok = (1 <= len(colliders) <= max_pieces) and (len(over_budget_pieces) == 0)
    add_check(
        "piece_and_vertex_budget",
        budget_ok,
        f"{len(colliders)}p/{max_v_seen}v/{max_f_seen}f",
        f"<={max_pieces}p, <={max_verts}v, <={max_faces}f",
        f"{len(colliders)} pieces, max V={max_v_seen}, max F={max_f_seen}" if budget_ok else (
            f"pieces={len(colliders)}>{max_pieces}" if len(colliders) > max_pieces else ", ".join(over_budget_pieces[:4])
        ),
    )
    cont_ok = (max_protrusion <= cont_tol) and (outside_pct == 0.0)
    add_check(
        "visual_containment",
        cont_ok,
        round(max_protrusion, 4),
        f"<= {cont_tol:.4f}m (0% outside)",
        f"max protrusion={max_protrusion:.4f}m ({outside_pct:.1f}% verts outside tol={cont_tol:.4f}m)",
    )
    ov_ok = (len(colliders) > 0) and (overshoot_ratio <= max_overshoot)
    add_check(
        "overshoot_volume",
        ov_ok,
        round(overshoot_ratio * 100.0, 1),
        f"<= {max_overshoot * 100.0:.0f}% of visual vol",
        f"overshoot={empty_vol:.4f}m³ ({overshoot_ratio * 100.0:.1f}% of visual {visual_vol:.4f}m³)",
    )

    return {
        "stage": "collision",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "pieceCount": len(colliders),
            "maxVerticesPerPiece": max_v_seen,
            "maxFacesPerPiece": max_f_seen,
            "nonConvexCount": len(non_convex_pieces),
            "maxProtrusionMeters": round(max_protrusion, 5),
            "containmentTolMeters": round(cont_tol, 5),
            "outsideVertexPct": outside_pct,
            "visualVolumeM3": round(visual_vol, 6),
            "colliderVolumeM3": round(collider_vol, 6),
            "overshootVolumeM3": round(empty_vol, 6),
            "overshootPct": round(overshoot_ratio * 100.0, 2),
            "pieces": piece_rows,
        },
    }


def check_joints(
    glb_path: str | Path,
    raw_joints: dict[str, dict[str, Any]],
    *,
    expected_children: dict[str, list[str]] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 6: Joint quality checks using existing clearance sweep + pivot-on-axis, limits, and child-follow checks."""
    from . import joints as _joints

    cfg = {**load_stage_thresholds("joints"), **(thresholds or {})}
    pivot_axis_tol = float(cfg.get("pivotOnAxisTolMeters", 0.02))
    origin_box_rel = float(cfg.get("originBoxRelTol", 0.15))
    max_shortfall_pct = float(cfg.get("maxRangeShortfallPct", 0.0))
    child_tol = float(cfg.get("childFollowTolMeters", 0.0005))

    glb = Path(glb_path)
    names = _joints.part_names(glb)
    specs = _joints.declare(raw_joints, names)
    pivots = _joints._pivots(glb)

    # Load per-part world AABBs for pivot/origin proximity check
    from .quality_render import load_scene

    owners: list[str] = []
    scene = load_scene(glb, owners=owners, geometry_only=True)[0]
    block = _joints.check(glb, specs, geometry=(scene, owners), seconds=25.0)
    records = block["joints"]
    part_pts: dict[str, list[np.ndarray]] = {}
    for (prim, _), owner in zip(scene, owners, strict=True):
        part_pts.setdefault(owner, []).append(prim.points[np.unique(prim.indices)])
    part_boxes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for pname, plist in part_pts.items():
        pts = np.vstack(plist).astype(np.float64)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        part_boxes[pname] = (lo, hi, float(max((hi - lo).max(), 1e-6)))

    pivot_issues: list[str] = []
    limit_issues: list[str] = []
    clearance_issues: list[str] = []
    child_issues: list[str] = []
    worst_pivot_err = 0.0
    worst_shortfall = 0.0
    total_hits = 0
    worst_child_err = 0.0

    joint_rows: list[dict[str, Any]] = []
    moving = [r for r in records if r["type"] != "fixed"]

    for rec in moving:
        jname = rec["name"]
        jtype = rec["type"]
        origin = np.asarray(rec.get("origin", pivots.get(jname, [0.0, 0.0, 0.0])), dtype=np.float64)
        axis = np.asarray(rec["axis"], dtype=np.float64)
        node_piv = np.asarray(pivots.get(jname, [0.0, 0.0, 0.0]), dtype=np.float64)

        # 1. Pivot on axis & origin near moving part bounds
        if jtype in ("hinge", "spin"):
            d_piv_axis = _point_to_line_distance(node_piv, origin, axis)
            lo, hi, plen = part_boxes.get(jname, (origin, origin, 1.0))
            d_orig_box = _point_to_aabb_distance(origin, lo, hi)
            box_lim = max(pivot_axis_tol, origin_box_rel * plen)
            piv_err = max(d_piv_axis, max(0.0, d_orig_box - box_lim))
            worst_pivot_err = max(worst_pivot_err, d_piv_axis, d_orig_box)
            piv_ok = (d_piv_axis <= pivot_axis_tol) and (d_orig_box <= box_lim)
            if not piv_ok:
                parts_m = []
                if d_piv_axis > pivot_axis_tol:
                    parts_m.append(f"node pivot {d_piv_axis:.3f}m off axis (>{pivot_axis_tol}m)")
                if d_orig_box > box_lim:
                    parts_m.append(f"origin {d_orig_box:.3f}m outside part box (>{box_lim:.3f}m)")
                pivot_issues.append(f"{jname}: " + ", ".join(parts_m))
        else:
            d_piv_axis = 0.0
            d_orig_box = 0.0
            piv_ok = True

        # 2. Limits respected (clear range matches declared range)
        d_lo, d_hi = [float(v) for v in rec["declaredRange"]]
        c_lo, c_hi = [float(v) for v in rec["range"]]
        d_span = max(d_hi - d_lo, 1e-9)
        c_span = max(c_hi - c_lo, 0.0)
        shortfall_pct = round(max(0.0, 100.0 * (d_span - c_span) / d_span), 2)
        worst_shortfall = max(worst_shortfall, shortfall_pct)
        lim_ok = (d_lo <= 0.0 <= d_hi) and (shortfall_pct <= max_shortfall_pct)
        if not lim_ok:
            limit_issues.append(f"{jname}: clear [{c_lo:g},{c_hi:g}] vs declared [{d_lo:g},{d_hi:g}] (-{shortfall_pct:.1f}%)")

        # 3. Clearance through range (existing joints.check sweep)
        hits = list(rec.get("hits") or [])
        verified = bool(rec.get("verified"))
        total_hits += len(hits)
        clr_ok = verified and len(hits) == 0
        if not clr_ok:
            if not verified:
                clearance_issues.append(f"{jname}: unverified ({rec.get('reason', 'unknown')})")
            else:
                h0 = hits[0]
                clearance_issues.append(f"{jname}: hits {h0['with']} at {h0['at']:g}")

        # 4. Child parts follow rigidly across min / rest / max
        grp = _joints._group(jname, records)
        declared_children = sorted(grp - {jname})
        exp_ch = list((expected_children or {}).get(jname) or [])
        missing_ch = [c for c in exp_ch if c not in grp]
        if missing_ch:
            child_issues.append(f"{jname}: expected child(ren) not following: {', '.join(missing_ch)}")

        # Rigid transform invariance check for all following children at min, rest=0, max
        ch_err_j = 0.0
        if declared_children and jname in part_boxes:
            p_ctr = 0.5 * (part_boxes[jname][0] + part_boxes[jname][1])
            for ch in declared_children:
                if ch not in part_boxes:
                    continue
                c_ctr = 0.5 * (part_boxes[ch][0] + part_boxes[ch][1])
                base_dist = float(np.linalg.norm(c_ctr - p_ctr))
                for val in (d_lo, 0.0, d_hi):
                    m = _joints._matrix(rec, val)
                    p_m = p_ctr @ m[:, :3].T + m[:, 3]
                    c_m = c_ctr @ m[:, :3].T + m[:, 3]
                    err = abs(float(np.linalg.norm(c_m - p_m)) - base_dist)
                    ch_err_j = max(ch_err_j, err)
            worst_child_err = max(worst_child_err, ch_err_j)
            if ch_err_j > child_tol:
                child_issues.append(f"{jname}: child drift {ch_err_j:.5f}m > {child_tol}m")

        joint_rows.append({
            "name": jname,
            "type": jtype,
            "axis": rec["axis"],
            "origin": [round(float(v), 5) for v in origin],
            "declaredRange": [d_lo, d_hi],
            "clearRange": [c_lo, c_hi],
            "shortfallPct": shortfall_pct,
            "pivotToAxisDist": round(d_piv_axis, 5),
            "originToBoxDist": round(d_orig_box, 5),
            "verified": verified,
            "method": rec.get("method"),
            "hits": hits,
            "children": declared_children,
            "missingExpectedChildren": missing_ch,
            "passed": bool(piv_ok and lim_ok and clr_ok and not missing_ch and ch_err_j <= child_tol),
        })

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    add_check(
        "pivot_on_axis",
        len(pivot_issues) == 0,
        round(worst_pivot_err, 4),
        f"axis<={pivot_axis_tol}m, box<={origin_box_rel:.0%}*L",
        "all pivots on joint axes & within parts" if not pivot_issues else "; ".join(pivot_issues),
    )
    add_check(
        "limits_respected",
        len(limit_issues) == 0,
        round(worst_shortfall, 1),
        f"shortfall <= {max_shortfall_pct:.0f}%",
        "full declared range clear" if not limit_issues else "; ".join(limit_issues),
    )
    add_check(
        "clearance_through_range",
        len(clearance_issues) == 0,
        total_hits,
        "0 hits, all verified",
        "zero collisions across travel" if not clearance_issues else "; ".join(clearance_issues),
    )
    add_check(
        "child_parts_follow",
        len(child_issues) == 0,
        round(worst_child_err, 5),
        f"0 detached, drift<={child_tol}m",
        "all children follow parent rigidly" if not child_issues else "; ".join(child_issues),
    )

    return {
        "stage": "joints",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "movingJointCount": len(moving),
            "totalHits": total_hits,
            "worstPivotErrorMeters": round(worst_pivot_err, 5),
            "worstRangeShortfallPct": round(worst_shortfall, 2),
            "worstChildDriftMeters": round(worst_child_err, 6),
            "joints": joint_rows,
            "rawBlock": block,
        },
    }


def _norm_export_name(name: str) -> str:
    """Normalize object/material name across GLB/FBX/USD (fold '-' to '_' and strip trailing Blender '.001')."""
    import re

    cleaned = re.sub(r"\.\d{3}$", "", str(name).strip())
    return cleaned.lower().replace("-", "_")


def check_export_roundtrip(
    expected: dict[str, Any],
    reimported: dict[str, Any],
    *,
    fmt: str,
    engine: str,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage 7: Verify scale, per-axis extents (axes), names, material slots, texture refs, and counts after re-import.

    `expected` and `reimported` dicts carry:
      - triangles: int
      - lodCount: int
      - longest: float
      - size: [dx, dy, dz]
      - names: list[str]
      - materialSlots: list[str] (or materialCount: int)
      - textureRefCount: int
      - nodeScales: optional list[[sx, sy, sz]]
      - ngons: optional int
    """
    cfg = {**load_stage_thresholds("export"), **(thresholds or {})}
    max_tri_err = float(cfg.get("maxTriangleErrPct", 1.0))
    max_scale_err = float(cfg.get("maxScaleErrPct", 0.5))
    max_axis_err = float(cfg.get("maxAxisSizeErrPct", 1.0))
    max_node_scale_err = float(cfg.get("maxNodeScaleErr", 0.001))
    req_names = bool(cfg.get("requireNamesPreserved", True))
    req_mats = bool(cfg.get("requireMaterialSlotsPreserved", True))
    req_tex = bool(cfg.get("requireTextureRefsPreserved", True))
    min_tex_retention = float(cfg.get("minTextureRefRetentionRatio", 0.90))

    exp_tris = int(expected.get("triangles", 0))
    re_tris = int(reimported.get("triangles", 0))
    tri_err_pct = round(100.0 * abs(re_tris - exp_tris) / float(max(1, exp_tris)), 3)

    exp_lod = int(expected.get("lodCount", 1))
    re_lod = int(reimported.get("lodCount", 1))
    re_ngons = int(reimported.get("ngons", 0))

    exp_longest = float(expected.get("longest", 0.0))
    re_longest = float(reimported.get("longest", 0.0))
    scale_err_pct = round(100.0 * abs(re_longest - exp_longest) / float(max(1e-6, exp_longest)), 3)

    re_scales = reimported.get("nodeScales") or []
    worst_node_scale = 0.0
    for sc in re_scales:
        if len(sc) == 3:
            worst_node_scale = max(worst_node_scale, max(abs(float(v) - 1.0) for v in sc))

    exp_size = np.asarray(expected.get("size") or [exp_longest, exp_longest, exp_longest], dtype=np.float64)
    re_size = np.asarray(reimported.get("size") or [re_longest, re_longest, re_longest], dtype=np.float64)
    axis_errs = 100.0 * np.abs(re_size - exp_size) / np.maximum(exp_size, 1e-4)
    max_axis_err_pct = round(float(axis_errs.max()), 3)

    exp_names = {_norm_export_name(n) for n in (expected.get("names") or []) if n}
    re_names = {_norm_export_name(n) for n in (reimported.get("names") or []) if n}
    missing_names = sorted(exp_names - re_names)

    exp_mats = list(expected.get("materialSlots") or [])
    re_mats = list(reimported.get("materialSlots") or [])
    exp_mat_cnt = int(expected.get("materialCount", len(exp_mats)))
    re_mat_cnt = int(reimported.get("materialCount", len(re_mats)))
    missing_mats = sorted({_norm_export_name(m) for m in exp_mats} - {_norm_export_name(m) for m in re_mats}) if exp_mats else []

    exp_tex_refs = int(expected.get("textureRefCount", 0))
    re_tex_refs = int(reimported.get("textureRefCount", 0))
    raw_explained = int(reimported.get("explainedUnsupportedTextureRefs", 0))
    explained_maps = list(reimported.get("explainedUnsupportedMaps") or [])
    format_notices = [str(n) for n in (reimported.get("notices") or []) if str(n).strip()]
    # Only count format-unsupported maps as explained when explicitly documented with delivery notices!
    has_valid_explanation = bool(explained_maps) and bool(format_notices)
    explained_tex_refs = min(exp_tex_refs, max(0, raw_explained)) if has_valid_explanation else 0
    supported_exp_tex = max(0, exp_tex_refs - explained_tex_refs)
    min_req_tex = int(math.ceil(supported_exp_tex * min_tex_retention)) if supported_exp_tex > 0 else 0
    tex_retention_pct = round(100.0 * min(re_tex_refs, supported_exp_tex) / float(max(1, supported_exp_tex)), 1) if supported_exp_tex > 0 else 100.0

    checks: list[dict[str, Any]] = []
    defects: list[str] = []

    def add_check(name: str, passed: bool, value: Any, threshold: str, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail})
        if not passed:
            defects.append(f"{name}: {detail}")

    scale_ok = (scale_err_pct <= max_scale_err) and (worst_node_scale <= max_node_scale_err)
    add_check(
        "scale_preserved",
        scale_ok,
        scale_err_pct,
        f"len<={max_scale_err}%, |nodeS-1|<={max_node_scale_err}",
        f"longest {re_longest:.4f}m vs {exp_longest:.4f}m ({scale_err_pct:.2f}%), nodeScaleErr={worst_node_scale:.4f}",
    )

    axes_ok = max_axis_err_pct <= max_axis_err
    add_check(
        "axes_preserved",
        axes_ok,
        max_axis_err_pct,
        f"per-axis <= {max_axis_err}%",
        f"size={[round(float(v), 4) for v in re_size]} vs {[round(float(v), 4) for v in exp_size]} (max err {max_axis_err_pct:.2f}%)",
    )

    names_ok = (not req_names) or (len(missing_names) == 0)
    add_check(
        "names_preserved",
        names_ok,
        len(missing_names),
        "0 missing names",
        f"{len(re_names)}/{len(exp_names)} names matched" if names_ok else f"missing names: {', '.join(missing_names[:4])}",
    )

    mount_metrics={}
    if expected.get("mounts"):
        before=expected["mounts"]
        after=reimported.get("mounts") or {}
        broken=[]
        lost=[]
        worst=0.
        limit=max(1.e-5,exp_longest*1.e-5)
        for name,src in before.items():
            dst=after.get(name)
            if not dst or dst.get("parent")!=src.get("parent"):
                broken.append(name)
            else:
                gap=float(np.linalg.norm(np.subtract(src["pivot"],dst["pivot"])))
                if not math.isfinite(gap) or gap>limit:
                    broken.append(name)
                if math.isfinite(gap):
                    worst=max(worst,gap)
            if (not dst or dst.get("uvLayers",0)<src.get("uvLayers",0)
                    or (src.get("vertexColors") and not dst.get("vertexColors"))):
                lost.append(name)
        add_check("mounts_preserved",not broken,len(broken),f"same parent and pivot within {limit:.7f}m",
                  f"{len(before)} mounts, max error={worst:.7f}m, changed={broken[:5]}")
        add_check("vertex_layers_preserved",not lost,len(lost),"all UV sets and vertex colour retained",
                  f"missing channels on {lost[:5]}")
        mount_metrics={"mountCount":len(before),"worstPivotErrorM":worst,"brokenMounts":broken,
                       "missingVertexLayers":lost}

    mats_ok = (not req_mats) or (re_mat_cnt >= exp_mat_cnt and len(missing_mats) == 0)
    add_check(
        "material_slots_preserved",
        mats_ok,
        re_mat_cnt,
        f">= {exp_mat_cnt} slots, names kept",
        f"{re_mat_cnt}/{exp_mat_cnt} slots" + ("" if not missing_mats else f" missing={missing_mats[:3]}"),
    )

    tex_ok = (not req_tex) or (re_tex_refs >= min_req_tex)
    explained_channels = sorted({str(m.get("channel") or "unsupported") for m in explained_maps if isinstance(m, dict)})
    tex_detail = f"{re_tex_refs}/{supported_exp_tex} tex refs ({tex_retention_pct:.1f}%)"
    if explained_tex_refs > 0:
        tex_detail += f" (+{explained_tex_refs} explained format-unsupported: {', '.join(explained_channels)})"
    add_check(
        "texture_refs_preserved",
        tex_ok,
        tex_retention_pct,
        f">= {min_tex_retention * 100.0:.0f}% ({min_req_tex}/{supported_exp_tex})",
        tex_detail,
    )

    counts_ok = (tri_err_pct <= max_tri_err) and (re_lod == exp_lod) and (re_ngons == 0)
    add_check(
        "counts_preserved",
        counts_ok,
        tri_err_pct,
        f"tris<={max_tri_err}%, LODs={exp_lod}, ngons=0",
        f"tris={re_tris}/{exp_tris} ({tri_err_pct:.2f}%), LODs={re_lod}/{exp_lod}, ngons={re_ngons}",
    )

    return {
        "stage": "export",
        "format": fmt,
        "engine": engine,
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "defects": defects,
        "metrics": {
            "format": fmt,
            "engine": engine,
            "expectedTriangles": exp_tris,
            **mount_metrics,
            "reimportedTriangles": re_tris,
            "triangleErrPct": tri_err_pct,
            "expectedLodCount": exp_lod,
            "reimportedLodCount": re_lod,
            "expectedSize": [round(float(v), 4) for v in exp_size],
            "reimportedSize": [round(float(v), 4) for v in re_size],
            "scaleErrPct": scale_err_pct,
            "maxAxisErrPct": max_axis_err_pct,
            "nodeScaleErr": round(worst_node_scale, 5),
            "missingNames": missing_names,
            "expectedMaterialCount": exp_mat_cnt,
            "reimportedMaterialCount": re_mat_cnt,
            "missingMaterials": missing_mats,
            "expectedTextureRefs": exp_tex_refs,
            "supportedExpectedTextureRefs": supported_exp_tex,
            "reimportedTextureRefs": re_tex_refs,
            "explainedUnsupportedTextureRefs": explained_tex_refs,
            "explainedUnsupportedMaps": explained_maps,
            "notices": format_notices,
            "ngons": re_ngons,
        },
    }

